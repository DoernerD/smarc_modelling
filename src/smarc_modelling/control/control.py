# acados OCP formulations for SAM: path following (MPCC, class NMPC) and the
# area-turn mode (class AreaTurnNMPC).
#
# Every tuning number comes from the controller configuration
# (control/config/mpcc_default.yaml or area_turn_default.yaml, loaded by
# mpcc_config). Platform values (tank walls, hull half-length, the pitch limit
# that keeps the DVL's bottom lock) come from the platform file. Design notes
# and reverted experiments are in control/MPCC_NOTES.md; the tuning history is
# in git.
import os
import sys

import casadi as ca
import numpy as np
from acados_template import (
    AcadosModel,
    AcadosOcp,
    AcadosOcpSolver,
    AcadosSim,
    AcadosSimSolver,
)

from smarc_modelling.control import mpcc_config
from smarc_modelling.vehicles import sam_actuators

# Bound used for "switched off" constraints (never active).
_INACTIVE = 1e9


def platform_limits(limits):
    """Platform limits with defaults filled in: {"walls", "hull_nose",
    "hull_tail", "pitch_max_deg"}. hull_nose / hull_tail: distance from the
    vehicle origin (base_link, CO) forward to the nose tip and back to the
    rearmost point, along the hull axis (m). `limits` is the platform dict (or
    a subset of it); a legacy single hull_half_length sets both."""
    lim = dict(limits or {})
    plat = dict(lim.get("limits") or {})
    half = plat.get("hull_half_length", lim.get("hull_half_length", 0.75))
    return {
        "walls": lim.get("walls"),
        "hull_nose": float(plat.get("hull_nose", lim.get("hull_nose", half))),
        "hull_tail": float(plat.get("hull_tail", lim.get("hull_tail", half))),
        "pitch_max_deg": plat.get("pitch_max_deg", lim.get("pitch_max_deg")),
    }


class NMPC:
    """MPCC path following.

    State  x = [eta(7), nu(6), actuator commands(6), theta, v_theta, lagged actuator positions(n_lag)]
    Control u = [actuator command rates(6), delta_v_theta]

    The commands are what the controller sends; for an actuator with a lag
    (sam_actuators, tau > 0) the vehicle model is driven by the lagged
    position state, otherwise by the command itself. The two propeller
    commands are in n2 units (s = n|n| / sam_actuators.N2_SCALE_RPM, the
    model's thrust_input "n2"): thrust is linear in them, so the model is
    smooth through zero thrust. The controller maps them to RPM outside the
    solver, deadband included (controller_base.ThrusterMap).
    """
    N_PHYS_STATES = 19
    N_PHYS_CONTROLS = 6
    IDX_THETA = 19
    IDX_VTHETA = 20
    IDX_LAG0 = 21
    MODEL_NAME = "SAM_equation_system"

    # Nonlinear constraints (con_h), path mode.
    H_NAMES = ["brake", "track", "pitch",
               "nose_x", "nose_y", "nose_z", "tail_x", "tail_y", "tail_z"]
    IDX_BRAKE, IDX_TRACK, IDX_PITCH = 0, 1, 2
    IDX_BODY = 3
    N_SBX = 5  # soft state bounds: x, y, z, surge, theta (entries 0-3 and 10 of _idxbx)

    def __init__(self, casadi_model, Ts, N_horizon, update_solver_settings, config=None, walls=None,
                 limits=None, control_period=None):
        """
        :param casadi_model: SAM_casadi instance (the controller's model)
        :param Ts: step (s); overrides config ocp.step
        :param N_horizon: stages; overrides config ocp.horizon
        :param update_solver_settings: True = always generate and build the solver
        :param config: config dict (mpcc_config.load_config()); None = default file
        :param walls: platform tank walls {"x": [..], "y": [..], "z": [..]}
        :param limits: platform dict or {"limits": {"hull_nose", "hull_tail", "pitch_max_deg"}}
        :param control_period: period of the one-step integrator that gives the
            published command (s); None = Ts
        """
        self.control_period = float(Ts if control_period is None else control_period)
        cfg = self._default_config() if config is None else config
        cfg = dict(cfg)
        cfg["ocp"] = dict(cfg["ocp"], horizon=int(N_horizon), step=float(Ts))
        self.cfg = cfg
        self.limits = platform_limits(limits)
        self.walls = walls if walls is not None else self.limits["walls"]
        self.limits["walls"] = self.walls
        self._casadi_model = casadi_model
        self.act_laws = sam_actuators.laws(casadi_model.params)
        self.lag_keys = sam_actuators.lagged(casadi_model.params)
        self.idx_lag = {k: self.IDX_LAG0 + j for j, k in enumerate(self.lag_keys)}

        self.ocp = AcadosOcp()
        self.model = self.export_dynamics_model(casadi_model)
        self.ocp.model = self.model
        self.nx = self.model.x.rows()
        self.nu = self.model.u.rows()
        self.Ts = Ts
        self.Tf = Ts * N_horizon
        self.N_horizon = N_horizon
        self.update_solver = update_solver_settings

        self.n_params = self._n_params()
        self.ocp.parameter_values = np.zeros((self.n_params,))
        self.model.p = ca.MX.sym("p", self.n_params)

        self._build_cost()
        self._build_constraints()
        self._set_solver_options()

        # One-step integrator of the same model (the controller's next-state
        # prediction, one control period ahead).
        self.sim = AcadosSim()
        self.sim.model = self.model
        self.sim.parameter_values = np.zeros(self.n_params)
        self.sim.solver_options.T = self.control_period
        self.sim.solver_options.integrator_type = "ERK"

    # ---------------- formulation pieces shared by both modes ----------------

    @staticmethod
    def _default_config():
        return mpcc_config.load_config()

    def export_dynamics_model(self, casadi_model):
        n_lag = len(self.lag_keys)
        x_sym = ca.MX.sym("x", self.N_PHYS_STATES + 2 + n_lag, 1)
        u_sym = ca.MX.sym("u_sym", self.N_PHYS_CONTROLS + 1, 1)
        x_dot_sym = ca.MX.sym("x_dot", self.N_PHYS_STATES + 2 + n_lag, 1)

        x_dot = casadi_model.dynamics(export=True)
        keys = sam_actuators.ACT_KEYS
        act_pos = ca.vertcat(*[x_sym[self.idx_lag[k]] if k in self.idx_lag else x_sym[13 + i]
                               for i, k in enumerate(keys)])
        lag_dot = [sam_actuators.rate(x_sym[self.idx_lag[k]], x_sym[13 + keys.index(k)],
                                      self.act_laws[k][0], self.act_laws[k][1])
                   for k in self.lag_keys]
        f_expl = ca.vertcat(
            x_dot(x_sym[:13], act_pos),        # 13 physical state derivatives
            u_sym[:6],                         # 6 command rates
            x_sym[self.IDX_VTHETA],            # theta_dot = v_theta
            u_sym[6],                          # v_theta_dot = delta_v_theta
            *lag_dot,                          # lagged actuator positions
        )
        model = AcadosModel()
        model.name = self.MODEL_NAME
        model.x = x_sym
        model.xdot = x_dot_sym
        model.u = u_sym
        model.f_expl_expr = f_expl
        model.f_impl_expr = x_dot_sym - f_expl
        return model

    @staticmethod
    def forward_axis(x):
        """Body x axis in the world frame (first column of R(q))."""
        q0, q1, q2, q3 = x[3], x[4], x[5], x[6]
        return (1 - 2 * (q2**2 + q3**2),
                2 * (q1 * q2 + q0 * q3),
                2 * (q1 * q3 - q0 * q2))

    def body_points(self, x, nose_length, tail_length):
        """Nose and tail points on the hull axis: nose_length ahead of CO,
        tail_length behind it."""
        f = self.forward_axis(x)
        nose = [x[i] + nose_length * f[i] for i in range(3)]
        tail = [x[i] - tail_length * f[i] for i in range(3)]
        return nose, tail

    def body_point_bounds(self, cfg, walls):
        """(lh, uh) of [nose x, y, z, tail x, y, z]: inside the walls by the
        clearance; z from the surface limit to the floor minus the clearance.
        Inactive unless bounds.limits uses body points."""
        mode = cfg["bounds"]["limits"]
        if mode not in ("box", "body_points", "both"):
            raise ValueError(f"bounds.limits = {mode!r}: box | body_points | both")
        if mode == "box":
            return np.full(6, -_INACTIVE), np.full(6, _INACTIVE)
        if walls is None:
            raise ValueError("bounds.limits uses body points but the platform gives no walls")
        c = float(cfg["bounds"]["body_points"]["clearance"])
        sz = float(cfg["bounds"]["position_box"]["surface_z"])
        lo = [walls["x"][0] + c, walls["y"][0] + c, sz]
        hi = [walls["x"][1] - c, walls["y"][1] - c, walls["z"][1] - c]
        return np.array(lo + lo, float), np.array(hi + hi, float)

    def pitch_bound(self, cfg):
        """sin of the platform pitch limit (DVL bottom lock), or inactive."""
        if not cfg["addons"]["pitch_limit"]["enabled"]:
            return _INACTIVE
        deg = self.limits["pitch_max_deg"]
        if deg is None:
            raise ValueError("pitch limit enabled but the platform gives no limits.pitch_max_deg")
        return float(np.sin(np.deg2rad(float(deg))))

    def rate_bound_cmd(self, cfg, key):
        """Bound on a command rate: an unlagged actuator is limited by its
        identified rate; a lagged one (the lag carries the rate limit) by the
        configured command slew."""
        r = cfg["bounds"]["rate"]
        tau, rate = self.act_laws[key]
        if key in ("vbs", "lcg"):
            if tau > 0.0:
                return float(r["lagged_command"])
            return float(rate) if rate > 0 else float(r["lagged_command"])
        return float(r["thrust_vector"])

    def control_bounds(self, cfg):
        ub = np.array([self.rate_bound_cmd(cfg, "vbs"), self.rate_bound_cmd(cfg, "lcg"),
                       self.rate_bound_cmd(cfg, "stern"), self.rate_bound_cmd(cfg, "rudder"),
                       cfg["bounds"]["rate"]["delta_v_theta"]], dtype=float)
        return -ub, ub

    def state_bounds(self, cfg, walls=None):
        """Position box (soft), surge (soft), commands (hard), v_theta (hard).
        The box is inactive when bounds.limits = body_points."""
        b = cfg["bounds"]
        if b["limits"] == "body_points":
            pos_lo, pos_hi = [-_INACTIVE] * 3, [_INACTIVE] * 3
        else:
            pos_lo, pos_hi = mpcc_config.position_box(cfg, walls)
        tv = np.deg2rad(float(b["thrust_vector_deg"]))
        surge_min, surge_max = float(b["surge"][0]), float(b["surge"][1])
        conv = sam_actuators.rpm_to_n2 if getattr(self._casadi_model, "thrust_input", "rpm") == "n2" else float
        n2_lo, n2_hi = conv(float(b["rpm"][0])), conv(float(b["rpm"][1]))
        act_lbx = np.array([b["vbs"][0], b["lcg"][0], -tv, -tv, n2_lo, n2_lo], dtype=float)
        act_ubx = np.array([b["vbs"][1], b["lcg"][1], tv, tv, n2_hi, n2_hi], dtype=float)
        lbx = np.r_[np.array(pos_lo, dtype=float), [surge_min], act_lbx, [0.0]]
        ubx = np.r_[np.array(pos_hi, dtype=float), [surge_max], act_ubx, [self.v_theta_max(cfg)]]
        if self.IDX_THETA in self._idxbx():
            # Progress stays on the path: 0 <= theta <= path length (set_theta_max).
            lbx = np.r_[lbx[:-1], [0.0], lbx[-1:]]
            ubx = np.r_[ubx[:-1], [getattr(self, "theta_max", _INACTIVE)], ubx[-1:]]
        return lbx, ubx

    @staticmethod
    def v_theta_max(cfg):
        return float(cfg["bounds"]["surge"][1])

    def _idxbx(self):
        """Bounded states: position (soft), surge (soft), the six commands,
        theta (path mode: 0 .. path length, so the linearised reference is
        never used beyond the end of the path), v_theta."""
        return np.r_[[0, 1, 2], [7], [13, 14, 15, 16, 17, 18], [self.IDX_THETA], [self.IDX_VTHETA]]

    def _idxsbx(self):
        """Which entries of _idxbx are soft: position, surge, theta. Theta is
        soft because x0 carries the previous v_theta: at the end of the path a
        hard bound made stage 1 infeasible (QP failure)."""
        return np.r_[np.arange(4), [10]]

    def set_theta_max(self, solver, theta_max):
        """Upper bound on progress (the path length), stages 1..N."""
        self.theta_max = float(theta_max)
        lbx, ubx = self.state_bounds(self.cfg, self.walls)
        for k in range(1, self.N_horizon + 1):
            self._set_bound(solver, k, "lbx", lbx)
            self._set_bound(solver, k, "ubx", ubx)

    def _set_solver_options(self):
        so = self.cfg["ocp"]["solver"]
        o = self.ocp.solver_options
        o.N_horizon = self.N_horizon
        o.tf = self.Tf
        o.qp_solver = so["qp_solver"]
        o.hpipm_mode = so["hpipm_mode"]
        o.hessian_approx = so["hessian_approx"]
        o.integrator_type = so["integrator_type"]
        o.sim_method_newton_iter = int(so["sim_method_newton_iter"])
        o.nlp_solver_type = so["nlp_solver_type"]
        o.nlp_solver_max_iter = int(so["nlp_solver_max_iter"])
        o.tol = float(so["tol"])
        o.qp_tol = float(so["qp_tol"])
        o.globalization = so["globalization"]
        o.levenberg_marquardt = float(so["levenberg_marquardt"])
        # Optional (absent = acados defaults: 50 QP iterations, cond_N = N).
        if so.get("qp_solver_iter_max") is not None:
            o.qp_solver_iter_max = int(so["qp_solver_iter_max"])
        if so.get("sim_method_num_steps") is not None:
            # RK4 sub-steps per stage. One RK4 step of 0.3 s is unstable for
            # this model with roll excited (QP NaN); 0.2 s with one step is fine.
            o.sim_method_num_steps = int(so["sim_method_num_steps"])
        if so.get("qp_solver_cond_N") is not None:
            o.qp_solver_cond_N = int(so["qp_solver_cond_N"])

    # ---------------- path-mode formulation ----------------

    def _n_params(self):
        # p = [state_ref(nx), control_ref(nu), goal_pos(3), t_hat(3), theta_hat(1),
        #      t_local_hat(3), hull_nose(1), hull_tail(1)]
        # t_hat (lookahead tangent) feeds the cost; t_local_hat (tangent at
        # theta_hat) feeds the track constraint.
        self.IDX_P_GOAL = self.nx + self.nu
        self.IDX_P_T = self.IDX_P_GOAL + 3
        self.IDX_P_HULL = self.IDX_P_T + 7     # nose, tail
        return self.nx + self.nu + 12

    def stage_weights(self, cfg):
        return mpcc_config.stage_weights(cfg)

    def terminal_weights(self, cfg):
        return self.stage_weights(cfg) + [float(cfg["weights"]["terminal_heave"])]

    def _build_cost(self):
        cfg = self.cfg
        # Stage residual: [e_c_vec(3), e_l, v_theta, e_heading, e_pitch, e_sync,
        #                  rudder, stern, yaw_rate, prop_balance, u(7)] = 19
        # Terminal:       [same 12, heave velocity] = 13
        Q = np.diag(np.array(self.stage_weights(cfg)))
        R = np.diag(np.array(mpcc_config.rate_weights(cfg)))
        y = self.compute_stage_cost(self.model.x, self.model.u, self.model.p, terminal=False)
        y_e = self.compute_stage_cost(self.model.x, self.model.u, self.model.p, terminal=True)
        self.n_stage_cost = y.rows()
        self.n_terminal_cost = y_e.rows()
        self.ocp.cost.cost_type = "NONLINEAR_LS"
        self.ocp.cost.W = np.eye(Q.shape[0] + R.shape[0])  # canonical; real weights at run time
        self.ocp.model.cost_y_expr = y
        self.ocp.cost.yref = np.zeros((self.n_stage_cost,))
        self.ocp.cost.cost_type_e = "NONLINEAR_LS"
        self.ocp.cost.W_e = np.eye(self.n_terminal_cost)
        self.ocp.model.cost_y_expr_e = y_e
        self.ocp.cost.yref_e = np.zeros((self.n_terminal_cost,))

    def _h_exprs(self):
        """Nonlinear constraint expressions, H_NAMES order."""
        cfg = self.cfg
        x, p = self.model.x, self.model.p
        # Brake funnel: u^2 - 2*a_brake*(|p - goal| + d_eps) <= 0. The controller
        # puts goal_pos at the remaining path length ahead, so it acts on path distance.
        a_brake = float(cfg["addons"]["brake_funnel"]["a_brake"])
        d_eps = float(cfg["addons"]["brake_funnel"]["d_eps"])
        g = p[self.IDX_P_GOAL:self.IDX_P_GOAL + 3]
        dist_to_goal = ca.sqrt(ca.sumsqr(x[:3] - g) + float(cfg["ocp"]["goal_dist_eps"]))
        brake_h = x[7] ** 2 - 2.0 * a_brake * (dist_to_goal + d_eps)
        # Track tube: squared cross-track distance from p_ref, perpendicular to
        # the LOCAL tangent, <= radius^2.
        t_local = p[self.IDX_P_T + 4:self.IDX_P_T + 7]
        d = x[:3] - p[:3]
        e_c = d - ca.dot(d, t_local) * t_local
        h_track = ca.dot(e_c, e_c)
        # Pitch limit on sin(pitch) = -fwd_z (valid only while |pitch| < 90 deg).
        h_pitch = -self.forward_axis(x)[2]
        nose, tail = self.body_points(x, p[self.IDX_P_HULL], p[self.IDX_P_HULL + 1])
        return [brake_h, h_track, h_pitch] + nose + tail

    def h_bounds(self, cfg, walls=None):
        walls = self.walls if walls is None else walls
        a = cfg["addons"]
        lh = np.array([-_INACTIVE, 0.0, 0.0])
        uh = np.array([0.0, 0.0, 0.0])
        if not a["brake_funnel"]["enabled"]:
            uh[0] = _INACTIVE
        uh[1] = float(a["track_tube"]["radius"]) ** 2 if a["track_tube"]["enabled"] else _INACTIVE
        s = self.pitch_bound(cfg)
        lh[2], uh[2] = -s, s
        blo, bhi = self.body_point_bounds(cfg, walls)
        return np.r_[lh, blo], np.r_[uh, bhi]

    def slack_order(self):
        return ["pos_x", "pos_y", "pos_z", "surge", "theta", "brake", "track", "pitch"] + ["body"] * 6

    def slack_penalties(self, cfg):
        s = cfg["slack"]
        order = self.slack_order()
        return (np.array([float(s[k][0]) for k in order]), np.array([float(s[k][1]) for k in order]))

    def _build_constraints(self):
        """Constraint structure. The numbers compiled in are canonical
        placeholders (inactive bounds, unit weights and penalties):
        apply_runtime_settings writes every run-time value after loading, so
        a change of a run-time setting never forces a rebuild."""
        cfg = self.cfg
        c = self.ocp.constraints
        c.x0 = np.zeros((self.nx,))  # set every tick by the controller
        c.idxbu = np.array([0, 1, 2, 3, 6])
        c.lbu, c.ubu = np.full(5, -_INACTIVE), np.full(5, _INACTIVE)
        idxbx = self._idxbx()
        lbx, ubx = np.full(len(idxbx), -_INACTIVE), np.full(len(idxbx), _INACTIVE)
        c.idxbx, c.lbx, c.ubx = idxbx, lbx, ubx
        c.idxbx_e, c.lbx_e, c.ubx_e = idxbx, lbx, ubx
        idxsbx = self._idxsbx()
        c.idxsbx = idxsbx
        c.idxsbx_e = idxsbx
        h = ca.vertcat(*self._h_exprs())
        nh = h.rows()
        lh, uh = np.full(nh, -_INACTIVE), np.full(nh, _INACTIVE)
        self.ocp.model.con_h_expr = h
        self.ocp.model.con_h_expr_e = h
        c.lh, c.uh, c.lh_e, c.uh_e = lh, uh, lh, uh
        c.idxsh = np.arange(nh)
        c.idxsh_e = np.arange(nh)
        Z, z = np.ones(self.N_SBX + nh), np.ones(self.N_SBX + nh)
        cost = self.ocp.cost
        cost.Zl = cost.Zu = cost.Zl_e = cost.Zu_e = Z
        cost.zl = cost.zu = cost.zl_e = cost.zu_e = z

    def compute_stage_cost(self, x, u, p, terminal):
        """
        Stage and terminal cost residuals.

          Stage:    [e_c_vec(3), e_l, v_theta, e_heading, e_pitch, e_sync,
                     rudder, stern, yaw_rate, prop_balance, u_phys(6), delta_v_theta] = 19
          Terminal: [same first 12, heave velocity w] = 13

        prop_balance = s1 - s2 (n2 units): the two propellers' thrusts add up,
        so without it their split is free; the solver then ran them against
        each other (opposite signs on 7-22 % of the handoff-06 ticks), and with
        a deadband on one propeller its request could sit inside the deadband
        while the other made up for it.

        All residuals use t_hat, the lookahead tangent; the track constraint
        uses the local tangent. See MPCC_NOTES.md for why e_heading is the
        one-basin atan2 form and e_sync is signed.

        Valid while |pitch| < 90 deg: e_heading uses the horizontal projection
        of the forward axis (undefined at +/-90 deg, gradient ~ 1/cos(pitch)),
        e_pitch compares sines (sensitivity ~ cos(pitch)).
        """
        p_ref = p[:3]
        t_hat = p[self.IDX_P_T:self.IDX_P_T + 3]
        theta_hat = p[self.IDX_P_T + 3]
        theta = x[self.IDX_THETA]

        # Contour and lag errors against the path linearised at theta_hat.
        path_pos = p_ref + t_hat * (theta - theta_hat)
        pos_diff = x[:3] - path_pos
        e_l = ca.dot(pos_diff, t_hat)
        e_c_vec = pos_diff - e_l * t_hat

        fwd_x, fwd_y, fwd_z = self.forward_axis(x)
        cos_align = fwd_x * t_hat[0] + fwd_y * t_hat[1] + fwd_z * t_hat[2]

        # Signed yaw error to the tangent's horizontal projection.
        h_dot = fwd_x * t_hat[0] + fwd_y * t_hat[1]
        h_cross = fwd_x * t_hat[1] - fwd_y * t_hat[0]
        e_heading = ca.atan2(h_cross, h_dot)

        # Pitch error; the nose-pitch sign follows the travel direction (smooth sign of cos_align).
        smooth_sign = cos_align / ca.sqrt(cos_align**2 + float(self.cfg["ocp"]["smooth_sign_eps"]))
        e_pitch = smooth_sign * (-fwd_z) - (-t_hat[2])

        v_theta = x[self.IDX_VTHETA]
        e_sync = v_theta - x[7] * cos_align

        common = [e_c_vec, e_l, v_theta, e_heading, e_pitch, e_sync, x[16], x[15], x[12], x[17] - x[18]]
        if terminal:
            return ca.vertcat(*common, x[9])
        return ca.vertcat(*common, u[:self.N_PHYS_CONTROLS], u[self.N_PHYS_CONTROLS])

    # ---------------- run time ----------------

    def apply_runtime_settings(self, solver, cfg=None, walls=None):
        """Write every run-time setting of `cfg` into a built solver: weights,
        slack penalties, bounds and the add-on switches that act through them.
        Settings compiled into the solver ([R] in the config) are not touched."""
        cfg = cfg or self.cfg
        walls = self.walls if walls is None else walls
        N = self.N_horizon
        W = ca.diagcat(np.diag(self.stage_weights(cfg)), np.diag(mpcc_config.rate_weights(cfg))).full()
        W_e = np.diag(np.array(self.terminal_weights(cfg)))
        Z, z = self.slack_penalties(cfg)
        lbu, ubu = self.control_bounds(cfg)
        lbx, ubx = self.state_bounds(cfg, walls)
        lh, uh = self.h_bounds(cfg, walls)
        for k in range(N):
            solver.cost_set(k, "W", W)
            self._set_bound(solver, k, "lbu", lbu)
            self._set_bound(solver, k, "ubu", ubu)
        solver.cost_set(N, "W", W_e)
        # Stage 0 has no state bounds (x0 instead), no h constraints and no slacks.
        for k in range(1, N + 1):
            self._set_bound(solver, k, "lbx", lbx)
            self._set_bound(solver, k, "ubx", ubx)
            self._set_bound(solver, k, "lh", lh)
            self._set_bound(solver, k, "uh", uh)
            for field, val in (("Zl", Z), ("Zu", Z), ("zl", z), ("zu", z)):
                solver.cost_set(k, field, val)
        self.cfg = cfg
        self.walls = walls

    @staticmethod
    def _set_bound(solver, stage, field, value):
        """Set a bound vector, keeping the solver's own value wherever the new
        one differs only by rounding (the generated code stores bounds as
        decimal literals, which can be one ulp off the Python double)."""
        cur = np.asarray(solver.constraints_get(stage, field), dtype=float)
        value = np.asarray(value, dtype=float)
        keep = np.isclose(value, cur, rtol=1e-14, atol=0.0)
        solver.constraints_set(stage, field, np.where(keep, cur, value))

    def export_dir(self):
        """Build directory, keyed by everything compiled into the solver."""
        with np.printoptions(precision=17, threshold=sys.maxsize, linewidth=10**6):
            params = repr(getattr(self._casadi_model, "params", ""))
        key = mpcc_config.build_key(self.cfg, params + self.MODEL_NAME
                                    + (f"T{self.control_period!r}" if self.control_period != self.Ts else ""))
        return os.path.join(os.path.expanduser("~"), "acados_generated_code", f"mpcc_{key}")

    def setup(self):
        """Load the solver for this configuration, generating and building it
        if it does not exist yet (or if update_solver_settings is True).
        Returns (ocp_solver, integrator) with the run-time settings applied."""
        save_dir = self.export_dir()
        self.ocp.code_export_directory = save_dir
        self.sim.code_export_directory = save_dir
        solver_json = os.path.join(save_dir, "acados_ocp_" + self.model.name + ".json")
        sim_json = os.path.join(save_dir, "acados_sim_" + self.model.name + ".json")
        build = bool(self.update_solver) or not (os.path.exists(solver_json) and os.path.exists(sim_json))
        print(f"\033[92mNMPC setup: {'building' if build else 'loading'} {save_dir}\033[0m")
        os.makedirs(save_dir, exist_ok=True)
        acados_ocp_solver = AcadosOcpSolver(self.ocp, json_file=solver_json, generate=build, build=build)
        acados_integrator = AcadosSimSolver(self.sim, json_file=sim_json, generate=build, build=build)
        self.apply_runtime_settings(acados_ocp_solver)
        return acados_ocp_solver, acados_integrator

    def load_solver_copy(self):
        """A second, independent instance of the built OCP solver (same
        generated code, own memory), with the run-time settings applied. For
        work off the control tick (the area-turn stall watchdog)."""
        save_dir = self.export_dir()
        solver_json = os.path.join(save_dir, "acados_ocp_" + self.model.name + ".json")
        solver = AcadosOcpSolver(self.ocp, json_file=solver_json, generate=False, build=False)
        self.apply_runtime_settings(solver)
        return solver

    def set_track_radius(self, solver, r_track, stages=None):
        """Change the track tube radius at run time (scalar, or one per stage)."""
        if stages is None:
            stages = range(1, self.N_horizon + 1)
        r_sq = np.atleast_1d(np.asarray(r_track, dtype=float)) ** 2
        broadcast = r_sq.size == 1
        for i, k in enumerate(stages):
            uh = solver.constraints_get(k, "uh")
            uh[self.IDX_TRACK] = float(r_sq[0] if broadcast else r_sq[i])
            solver.constraints_set(k, "uh", uh)


class AreaTurnNMPC(NMPC):
    """Area-turn mode: change heading by a given angle while the nose and the
    tail stay inside a circle.

    Same state, model and actuator handling as NMPC; the progress variable
    theta is the heading change done (rad), and it drives the heading
    reference psi_ref = psi0 + dir * theta. No path terms.

    Parameters p = [centre_x, centre_y, psi0, dir, z_ref, hull_nose, hull_tail]
    Stage residual: [e_heading, v_theta, z - z_ref, sin(pitch), cross-hull
                     offset e_c, along-hull offset e_a, u, v, yaw_rate, rudder,
                     stern, prop_balance, u(7)] = 19
    Terminal:       [first 12, w] = 13
    Constraints (soft): pitch, body points vs walls (6),
                     nose and tail inside the circle (2), speed (1), cross-hull
                     offset |e_c| <= area.cross_offset_max (1).

    Cross-offset bound (handoff 06): the fix of the handoff-05 stall. Driving
    straight leaves e_c unchanged and de_c = -e_a dpsi, so at the bound the
    vehicle can always drive until the centre is ahead of or behind it on the
    side that makes the required turn reduce |e_c| (first order). At the
    bound with the nose (tail) on the circle, reversing (going forward) with
    the required turn moves that end inward and reduces |e_c|; nose and tail
    cannot both be on the circle (that needs a chord of 2 sqrt(r_in^2 - e_c^2),
    longer than the hull). So the feasible set has no trap, and the poses
    that trapped the vehicle (hull tangential far from the centre) are
    excluded. A cost on e_c alone (below) is reducible only at second order
    and did not prevent them within the horizon.

    Centre cost. The position term is the offset of the area
    centre from the hull's axis line (cross-hull offset e_c), with an
    optional weak along-hull term e_a; not the distance from the centre.
    Reason: SAM's tightest turn (radius rho ~ 2.4 m) is wider than the area.
    Along any motion, d(|P - O|^2 / 2)/ds = e_a and its second derivative is
    1 + kappa * e_c (|kappa| <= 1/rho), so at a pose with the hull tangential
    to the circle through its origin (e_a = 0) the distance cannot decrease
    unless rho < d: every such pose is a local minimum of a distance cost
    (and of a bound on the distance, and of the nose/tail circle bounds).
    The handoff-05 stall was this: hull tangential, nose and tail on the
    circle, nothing moves. A cost on e_c alone has no minimum there to second
    order (inferred, not shown), but in the handoff-06 runs it did not
    prevent the stall; the bound above does. The default weights (centre =
    centre_along) make this the old isotropic cost; the split is kept as an
    option.
    """
    MODEL_NAME = "SAM_area_turn"
    N_SBX = 4  # soft state bounds: x, y, z, surge
    H_NAMES = ["pitch", "nose_x", "nose_y", "nose_z", "tail_x", "tail_y", "tail_z",
               "circle_nose", "circle_tail", "speed", "cross_offset"]
    IDX_PITCH = 0
    IDX_BODY = 1
    IDX_CIRCLE = 7
    IDX_SPEED = 9
    IDX_CROSS = 10
    STAGE_KEYS = ["heading", "progress_speed", "depth", "pitch", "centre", "centre_along",
                  "surge", "sway", "yaw_rate", "rudder_angle", "stern_angle", "prop_balance"]

    @staticmethod
    def _default_config():
        return mpcc_config.load_config(kind="area_turn")

    def _n_params(self):
        self.IDX_P_CENTRE = 0
        self.IDX_P_PSI0 = 2
        self.IDX_P_DIR = 3
        self.IDX_P_ZREF = 4
        self.IDX_P_HULL = 5     # nose, tail
        return 7

    def stage_weights(self, cfg):
        w = cfg["weights"]
        return [float(w[k]) for k in self.STAGE_KEYS]

    def terminal_weights(self, cfg):
        w = cfg["weights"]
        return [float(w[k]) * float(w.get("terminal_scale", 1.0)) for k in self.STAGE_KEYS] \
            + [float(w["terminal_heave"])]

    @staticmethod
    def v_theta_max(cfg):
        return float(np.deg2rad(cfg["progress"]["turn_rate_max_deg"]))

    def _idxbx(self):
        """As before handoff 07: theta (the heading change) is not bounded."""
        return np.r_[[0, 1, 2], [7], [13, 14, 15, 16, 17, 18], [self.IDX_VTHETA]]

    def _idxsbx(self):
        return np.arange(self.N_SBX)

    def compute_stage_cost(self, x, u, p, terminal):
        psi_ref = p[self.IDX_P_PSI0] + p[self.IDX_P_DIR] * x[self.IDX_THETA]
        fwd_x, fwd_y, fwd_z = self.forward_axis(x)
        tx, ty = ca.cos(psi_ref), ca.sin(psi_ref)
        # Signed yaw error to psi_ref from the horizontal projection of the
        # forward axis (same form and same |pitch| < 90 deg validity as path mode).
        e_heading = ca.atan2(fwd_x * ty - fwd_y * tx, fwd_x * tx + fwd_y * ty)
        # Offset of the vehicle origin from the centre, split along and across
        # the horizontal hull axis (see the class docstring for why).
        e_along, e_cross = self.hull_offsets(x, p)
        common = [e_heading, x[self.IDX_VTHETA], x[2] - p[self.IDX_P_ZREF], -fwd_z,
                  e_cross, e_along,
                  x[7], x[8], x[12], x[16], x[15], x[17] - x[18]]
        if terminal:
            return ca.vertcat(*common, x[9])
        return ca.vertcat(*common, u[:self.N_PHYS_CONTROLS], u[self.N_PHYS_CONTROLS])

    def _h_exprs(self):
        cfg = self.cfg
        x, p = self.model.x, self.model.p
        nose, tail = self.body_points(x, p[self.IDX_P_HULL], p[self.IDX_P_HULL + 1])
        c = p[self.IDX_P_CENTRE:self.IDX_P_CENTRE + 2]
        circ_n = (nose[0] - c[0]) ** 2 + (nose[1] - c[1]) ** 2
        circ_t = (tail[0] - c[0]) ** 2 + (tail[1] - c[1]) ** 2
        speed = x[7] ** 2 + x[8] ** 2 + x[9] ** 2
        return ([-self.forward_axis(x)[2]]
                + nose + tail + [circ_n, circ_t, speed, self.hull_offsets(x, p)[1]])

    def hull_offsets(self, x, p):
        """(e_along, e_cross): offset of the vehicle origin from the area centre
        along and across the horizontal hull axis (m)."""
        fwd_x, fwd_y, _ = self.forward_axis(x)
        hn = ca.sqrt(fwd_x**2 + fwd_y**2 + 1e-9)
        dx, dy = x[0] - p[self.IDX_P_CENTRE], x[1] - p[self.IDX_P_CENTRE + 1]
        return (dx * fwd_x + dy * fwd_y) / hn, (dx * fwd_y - dy * fwd_x) / hn

    def pitch_bound(self, cfg):
        """The tighter of the platform limit and the mode's "near level" limit."""
        s_plat = NMPC.pitch_bound(self, cfg)
        lvl = cfg["area"]["pitch_level_deg"]
        s_lvl = float(np.sin(np.deg2rad(float(lvl)))) if lvl is not None else _INACTIVE
        return min(s_plat, s_lvl)

    def h_bounds(self, cfg, walls=None):
        walls = self.walls if walls is None else walls
        ar = cfg["area"]
        s = self.pitch_bound(cfg)
        lh, uh = np.array([-s]), np.array([s])
        blo, bhi = self.body_point_bounds(cfg, walls)
        r_in = float(ar["radius"]) - float(ar["clearance"])
        if r_in <= 0:
            raise ValueError("area.radius must exceed area.clearance")
        vmax = float(ar["speed_max"])
        cm = ar.get("cross_offset_max")
        cm = _INACTIVE if cm is None else float(cm)
        return (np.r_[lh, blo, [-_INACTIVE, -_INACTIVE, -_INACTIVE, -cm]],
                np.r_[uh, bhi, [r_in**2, r_in**2, vmax**2, cm]])

    def slack_order(self):
        return (["pos_x", "pos_y", "pos_z", "surge", "pitch"]
                + ["body"] * 6 + ["area", "area", "speed", "cross"])

    # ---------------- diagnostics ----------------

    def diagnostic_functions(self):
        """casadi Functions (x, u, p) -> stage residual, (x, p) -> terminal
        residual, (x, p) -> h, for breaking a solution down by cost term and
        constraint (AreaTurnController.diagnose)."""
        if getattr(self, "_diag_fns", None) is None:
            x, u, p = self.model.x, self.model.u, self.model.p
            self._diag_fns = (
                ca.Function("y", [x, u, p], [self.compute_stage_cost(x, u, p, terminal=False)]),
                ca.Function("y_e", [x, p], [self.compute_stage_cost(x, u, p, terminal=True)]),
                ca.Function("h", [x, p], [ca.vertcat(*self._h_exprs())]),
            )
        return self._diag_fns

    def residual_names(self):
        rate = ["rate_vbs", "rate_lcg", "rate_stern", "rate_rudder", "rate_rpm1", "rate_rpm2", "rate_v_theta"]
        stage = ["heading", "progress_speed", "depth", "pitch", "centre_cross", "centre_along", "surge", "sway",
                 "yaw_rate", "rudder_angle", "stern_angle", "prop_balance"]
        return stage + rate, stage + ["terminal_heave"]
