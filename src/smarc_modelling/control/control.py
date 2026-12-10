# acados MPCC formulation for SAM path following.
#
# Every number comes from the controller configuration
# (smarc_modelling/control/config/mpcc_default.yaml, loaded by mpcc_config).
# Design notes and the experiments that were tried and reverted are in
# control/MPCC_NOTES.md; the tuning history is in git.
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

# Bound used for "switched off" nonlinear constraints (never active).
_INACTIVE = 1e9


class NMPC:
    # Number of physical states / controls (before MPCC augmentation).
    N_PHYS_STATES = 19
    N_PHYS_CONTROLS = 6

    # Index of x, z and surge inside the state-bound vectors lbx/ubx.
    IDX_X_BOX = 0
    IDX_Z_BOX = 2
    # Order of the nonlinear constraints in con_h: brake, deadzone 1, deadzone 2, track, pitch.
    IDX_BRAKE, IDX_DZ1, IDX_DZ2, IDX_TRACK, IDX_PITCH = 0, 1, 2, 3, 4

    def __init__(self, casadi_model, Ts, N_horizon, update_solver_settings, config=None, walls=None):
        """
        :param casadi_model: SAM_casadi instance (the controller's model)
        :param Ts: step (s); overrides config ocp.step
        :param N_horizon: stages; overrides config ocp.horizon
        :param update_solver_settings: True = always generate and build the solver
        :param config: MPCC config dict (mpcc_config.load_config()); None = default file
        :param walls: platform tank walls {"x": [..], "y": [..], "z": [..]} for the position box
        """
        cfg = mpcc_config.load_config() if config is None else config
        cfg = dict(cfg)
        cfg["ocp"] = dict(cfg["ocp"], horizon=int(N_horizon), step=float(Ts))
        self.cfg = cfg
        self.walls = walls
        self._casadi_model = casadi_model

        self.ocp = AcadosOcp()
        self.model = self.export_dynamics_model(casadi_model)
        self.ocp.model = self.model
        self.nx = self.model.x.rows()
        self.nu = self.model.u.rows()
        self.Ts = Ts
        self.Tf = Ts * N_horizon
        self.N_horizon = N_horizon
        self.update_solver = update_solver_settings

        # ---------------- Parameters ----------------
        # p = [state_ref(21), control_ref(7), goal_pos(3), t_hat(3), theta_hat(1),
        #      t_local_hat(3)] = 38
        # t_hat (lookahead tangent) feeds the cost; t_local_hat (tangent at
        # theta_hat) feeds the track constraint.
        self.IDX_P_GOAL = self.nx + self.nu
        n_params = self.nx + self.nu + 10
        self.n_params = n_params
        self.ocp.parameter_values = np.zeros((n_params,))
        p_sym = ca.MX.sym("p", n_params)
        self.model.p = p_sym
        # Brake funnel and RPM deadzone values are compiled in ([R]): as
        # parameters they change the solver's rounding, so the default
        # would no longer reproduce the original controller exactly.
        a_brake_p = float(self.cfg["addons"]["brake_funnel"]["a_brake"])
        d_eps_p = float(self.cfg["addons"]["brake_funnel"]["d_eps"])
        rpm_dz_p = float(self.cfg["addons"]["rpm_deadzone"]["rpm"])

        # ---------------- Cost ----------------
        # Stage residual: [e_c_vec(3), e_l, v_theta, e_heading, e_pitch, e_sync,
        #                  rudder, stern, yaw_rate, u(7)] = 18
        # Terminal:       [same 11, heave velocity] = 12
        self.n_stage_cost = 11 + self.nu
        self.n_terminal_cost = 11 + 1
        Q = np.diag(np.array(mpcc_config.stage_weights(cfg)))
        R = np.diag(np.array(mpcc_config.rate_weights(cfg)))

        self.ocp.cost.yref = np.zeros((self.n_stage_cost,))
        self.ocp.cost.cost_type = "NONLINEAR_LS"
        self.ocp.cost.W = ca.diagcat(Q, R).full()
        self.ocp.model.cost_y_expr = self.compute_stage_cost(
            self.model.x, self.model.u, self.model.p, terminal=False
        )

        self.ocp.cost.cost_type_e = "NONLINEAR_LS"
        self.ocp.cost.W_e = ca.diagcat(Q, np.diag([float(cfg["weights"]["terminal_heave"])])).full()
        self.ocp.model.cost_y_expr_e = self.compute_stage_cost(
            self.model.x, self.model.u, self.ocp.model.p, terminal=True
        )
        self.ocp.cost.yref_e = np.zeros((self.n_terminal_cost,))

        # ---------------- Bounds ----------------
        self.ocp.constraints.x0 = np.zeros((self.nx,))  # set every tick by the controller
        lbu, ubu = self.control_bounds(cfg)
        self.ocp.constraints.lbu = lbu
        self.ocp.constraints.ubu = ubu
        self.ocp.constraints.idxbu = np.array([0, 1, 2, 3, 6])

        # State bounds: position(3), surge, actuators(6), v_theta.
        # Position and surge are soft (idxsbx); actuators and v_theta are hard.
        lbx, ubx = self.state_bounds(cfg, walls)
        idxbx = np.r_[[0, 1, 2], [7], [13, 14, 15, 16, 17, 18], [20]]
        self.ocp.constraints.idxbx = idxbx
        self.ocp.constraints.lbx = lbx
        self.ocp.constraints.ubx = ubx
        self.ocp.constraints.idxbx_e = idxbx
        self.ocp.constraints.lbx_e = lbx
        self.ocp.constraints.ubx_e = ubx
        idxsbx = np.array([0, 1, 2, 3])
        self.ocp.constraints.idxsbx = idxsbx
        self.ocp.constraints.idxsbx_e = idxsbx

        # ---------------- Nonlinear constraints (all soft) ----------------
        # Brake funnel: u^2 - 2*a_brake*(|p - goal| + d_eps) <= 0. The controller
        # puts goal_pos at the remaining path length ahead, so it acts on path distance.
        x_goal = self.model.p[self.IDX_P_GOAL + 0]
        y_goal = self.model.p[self.IDX_P_GOAL + 1]
        z_goal = self.model.p[self.IDX_P_GOAL + 2]
        dist_to_goal = ca.sqrt(
            (self.model.x[0] - x_goal) ** 2
            + (self.model.x[1] - y_goal) ** 2
            + (self.model.x[2] - z_goal) ** 2
            + float(cfg["ocp"]["goal_dist_eps"])
        )
        brake_h = self.model.x[7] ** 2 - 2.0 * a_brake_p * (dist_to_goal + d_eps_p)

        # RPM deadzone: t^2 (1 - t^2) <= 0 with t = rpm / rpm_dz, i.e. rpm = 0 or |rpm| >= rpm_dz.
        t1 = self.model.x[17] / rpm_dz_p
        t2 = self.model.x[18] / rpm_dz_p
        h_dz1 = t1**2 * (1.0 - t1**2)
        h_dz2 = t2**2 * (1.0 - t2**2)

        # Track tube: squared cross-track distance from p_ref, perpendicular to
        # the LOCAL tangent, <= radius^2.
        _idx_t = self.nx + self.nu + 3
        _t_hat = self.model.p[_idx_t : _idx_t + 3]
        _theta_hat = self.model.p[_idx_t + 3]
        _t_local_hat = self.model.p[_idx_t + 4 : _idx_t + 7]
        _theta = self.model.x[self.N_PHYS_STATES]
        _p_ref = self.model.p[:3]
        _path_pos_cost = _p_ref + _t_hat * (_theta - _theta_hat)
        _pos_diff_cost = self.model.x[:3] - _path_pos_cost
        _e_l_cost = ca.dot(_pos_diff_cost, _t_hat)
        self.model.e_c_vec = _pos_diff_cost - _e_l_cost * _t_hat  # cost-side, for diagnostics
        _pos_diff_track = self.model.x[:3] - _p_ref
        _e_l_track = ca.dot(_pos_diff_track, _t_local_hat)
        _e_c_track_vec = _pos_diff_track - _e_l_track * _t_local_hat
        h_track = ca.dot(_e_c_track_vec, _e_c_track_vec)
        self.r_track = float(cfg["addons"]["track_tube"]["radius"])

        # Pitch limit on sin(pitch) = 2 (q0 q2 - q1 q3).
        self.pitch_max_deg = float(cfg["addons"]["pitch_limit"]["max_deg"])
        q0_c = self.model.x[3]
        q1_c = self.model.x[4]
        q2_c = self.model.x[5]
        q3_c = self.model.x[6]
        h_pitch = 2.0 * (q0_c * q2_c - q1_c * q3_c)

        lh, uh = self.h_bounds(cfg)
        self.ocp.model.con_h_expr = ca.vertcat(brake_h, h_dz1, h_dz2, h_track, h_pitch)
        self.ocp.constraints.lh = lh
        self.ocp.constraints.uh = uh
        self.ocp.constraints.idxsh = np.arange(5)
        self.ocp.model.con_h_expr_e = ca.vertcat(brake_h, h_dz1, h_dz2, h_track, h_pitch)
        self.ocp.constraints.lh_e = lh
        self.ocp.constraints.uh_e = uh
        self.ocp.constraints.idxsh_e = np.arange(5)

        # Slack penalties, order [sbx x, y, z, surge | sh brake, dz1, dz2, track, pitch].
        Z, z = self.slack_penalties(cfg)
        self.ocp.cost.Zl = Z
        self.ocp.cost.Zu = Z
        self.ocp.cost.zl = z
        self.ocp.cost.zu = z
        self.ocp.cost.Zl_e = Z
        self.ocp.cost.Zu_e = Z
        self.ocp.cost.zl_e = z
        self.ocp.cost.zu_e = z

        # ---------------- Solver ----------------
        so = cfg["ocp"]["solver"]
        self.ocp.solver_options.N_horizon = self.N_horizon
        self.ocp.solver_options.tf = self.Tf
        self.ocp.solver_options.qp_solver = so["qp_solver"]
        self.ocp.solver_options.hpipm_mode = so["hpipm_mode"]
        self.ocp.solver_options.hessian_approx = so["hessian_approx"]
        self.ocp.solver_options.integrator_type = so["integrator_type"]
        self.ocp.solver_options.sim_method_newton_iter = int(so["sim_method_newton_iter"])
        self.ocp.solver_options.nlp_solver_type = so["nlp_solver_type"]
        self.ocp.solver_options.nlp_solver_max_iter = int(so["nlp_solver_max_iter"])
        self.ocp.solver_options.tol = float(so["tol"])
        self.ocp.solver_options.qp_tol = float(so["qp_tol"])
        self.ocp.solver_options.globalization = so["globalization"]
        self.ocp.solver_options.levenberg_marquardt = float(so["levenberg_marquardt"])

        # One-step integrator of the same model (the controller's next-state prediction).
        self.sim = AcadosSim()
        self.sim.model = self.model
        self.sim.parameter_values = np.zeros(n_params)
        self.sim.solver_options.T = float(Ts)
        self.sim.solver_options.integrator_type = "ERK"

    # ---------------- Run-time settings ----------------

    @staticmethod
    def control_bounds(cfg):
        r = cfg["bounds"]["rate"]
        ub = np.array([r["vbs"], r["lcg"], r["thrust_vector"], r["thrust_vector"], r["delta_v_theta"]], dtype=float)
        return -ub, ub

    @staticmethod
    def state_bounds(cfg, walls=None):
        b = cfg["bounds"]
        pos_lo, pos_hi = mpcc_config.position_box(cfg, walls)
        tv = np.deg2rad(float(b["thrust_vector_deg"]))
        surge_min, surge_max = float(b["surge"][0]), float(b["surge"][1])
        act_lbx = np.array([b["vbs"][0], b["lcg"][0], -tv, -tv, b["rpm"][0], b["rpm"][0]], dtype=float)
        act_ubx = np.array([b["vbs"][1], b["lcg"][1], tv, tv, b["rpm"][1], b["rpm"][1]], dtype=float)
        lbx = np.r_[np.array(pos_lo, dtype=float), [surge_min], act_lbx, [0.0]]
        ubx = np.r_[np.array(pos_hi, dtype=float), [surge_max], act_ubx, [surge_max]]
        return lbx, ubx

    @staticmethod
    def h_bounds(cfg):
        a = cfg["addons"]
        lh = np.array([-1e9, -1e9, -1e9, 0.0, 0.0])
        uh = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
        if not a["brake_funnel"]["enabled"]:
            uh[0] = _INACTIVE
        if not a["rpm_deadzone"]["enabled"]:
            uh[1] = uh[2] = _INACTIVE
        uh[3] = float(a["track_tube"]["radius"]) ** 2 if a["track_tube"]["enabled"] else _INACTIVE
        if a["pitch_limit"]["enabled"]:
            s = np.sin(np.deg2rad(float(a["pitch_limit"]["max_deg"])))
            lh[4], uh[4] = -s, s
        else:
            lh[4], uh[4] = -_INACTIVE, _INACTIVE
        return lh, uh

    @staticmethod
    def slack_penalties(cfg):
        s = cfg["slack"]
        order = ["pos_x", "pos_y", "pos_z", "surge", "brake", "rpm_deadzone", "rpm_deadzone", "track", "pitch"]
        Z = np.array([float(s[k][0]) for k in order])
        z = np.array([float(s[k][1]) for k in order])
        return Z, z

    def apply_runtime_settings(self, solver, cfg=None, walls=None):
        """Write every run-time setting of `cfg` into a built solver: weights,
        slack penalties, bounds and the add-on switches that act through them.
        Settings compiled into the solver ([R] in the config) are not touched."""
        cfg = cfg or self.cfg
        walls = self.walls if walls is None else walls
        N = self.N_horizon
        W = ca.diagcat(np.diag(mpcc_config.stage_weights(cfg)), np.diag(mpcc_config.rate_weights(cfg))).full()
        W_e = ca.diagcat(np.diag(mpcc_config.stage_weights(cfg)),
                         np.diag([float(cfg["weights"]["terminal_heave"])])).full()
        Z, z = self.slack_penalties(cfg)
        lbu, ubu = self.control_bounds(cfg)
        lbx, ubx = self.state_bounds(cfg, walls)
        lh, uh = self.h_bounds(cfg)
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
        one differs only by rounding. The generated code stores bounds as
        decimal literals, which can be one ulp off the Python double (7 deg
        becomes 0.12217304763960309); rewriting such a value would change the
        solver's arithmetic without changing the setting."""
        cur = np.asarray(solver.constraints_get(stage, field), dtype=float)
        value = np.asarray(value, dtype=float)
        keep = np.isclose(value, cur, rtol=1e-14, atol=0.0)
        solver.constraints_set(stage, field, np.where(keep, cur, value))

    def export_dynamics_model(self, casadi_model):
        # Augmented state: [physical(13), actuator_state(6), theta(1), v_theta(1)] = 21
        # Augmented control: [actuator_rates(6), delta_v_theta(1)] = 7
        x_sym = ca.MX.sym("x", self.N_PHYS_STATES + 2, 1)
        u_sym = ca.MX.sym("u_sym", self.N_PHYS_CONTROLS + 1, 1)
        x_dot_sym = ca.MX.sym("x_dot", self.N_PHYS_STATES + 2, 1)

        x_dot = casadi_model.dynamics(export=True)
        f_expl = ca.vertcat(
            x_dot(x_sym[:13], x_sym[13:19]),   # 13 physical state derivatives
            u_sym[:6],                         # 6 actuator rates
            x_sym[20],                         # theta_dot = v_theta
            u_sym[6],                          # v_theta_dot = delta_v_theta
        )
        f_impl = x_dot_sym - f_expl

        model = AcadosModel()
        model.name = "SAM_equation_system"
        model.x = x_sym
        model.xdot = x_dot_sym
        model.u = u_sym
        model.f_expl_expr = f_expl
        model.f_impl_expr = f_impl
        return model

    def export_dir(self):
        """Build directory, keyed by everything compiled into the solver."""
        # Fixed print options: repr() of the parameter arrays follows
        # np.set_printoptions, which the controller changes at run time.
        with np.printoptions(precision=17, threshold=sys.maxsize, linewidth=10**6):
            params = repr(getattr(self._casadi_model, "params", ""))
        key = mpcc_config.build_key(self.cfg, params)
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

    def set_track_radius(self, solver, r_track, stages=None):
        """Change the track tube radius at run time (scalar, or one per stage)."""
        if stages is None:
            stages = range(1, self.N_horizon + 1)
        r_sq = np.atleast_1d(np.asarray(r_track, dtype=float)) ** 2
        broadcast = r_sq.size == 1
        for i, k in enumerate(stages):
            val = float(r_sq[0] if broadcast else r_sq[i])
            uh = solver.constraints_get(k, "uh")
            uh[self.IDX_TRACK] = val
            solver.constraints_set(k, "uh", uh)

    def compute_stage_cost(self, x, u, p, terminal):
        """
        Stage and terminal cost residuals.

          Stage:    [e_c_vec(3), e_l, v_theta, e_heading, e_pitch, e_sync,
                     rudder, stern, yaw_rate, u_phys(6), delta_v_theta] = 18
          Terminal: [same first 11, heave velocity w] = 12

        All residuals use t_hat, the lookahead tangent (p[nx+nu+3 : nx+nu+6]);
        the track constraint uses the local tangent. See MPCC_NOTES.md for why
        e_heading is the one-basin atan2 form and e_sync is signed.
        """
        p_ref = p[:3]
        idx_t = x.rows() + u.rows() + 3   # skip ref_row + goal_pos
        t_hat = p[idx_t : idx_t + 3]
        theta_hat = p[idx_t + 3]
        theta = x[self.N_PHYS_STATES]

        # Contour and lag errors against the path linearised at theta_hat.
        path_pos = p_ref + t_hat * (theta - theta_hat)
        pos_diff = x[:3] - path_pos
        e_l = ca.dot(pos_diff, t_hat)
        e_c_vec = pos_diff - e_l * t_hat

        # Vehicle forward axis (first column of the rotation matrix).
        q0_s, q1_s, q2_s, q3_s = x[3], x[4], x[5], x[6]
        fwd_x = 1 - 2 * (q2_s**2 + q3_s**2)
        fwd_y = 2 * (q1_s * q2_s + q0_s * q3_s)
        fwd_z = 2 * (q1_s * q3_s - q0_s * q2_s)
        cos_align = fwd_x * t_hat[0] + fwd_y * t_hat[1] + fwd_z * t_hat[2]

        # Signed yaw error to the tangent's horizontal projection.
        h_dot = fwd_x * t_hat[0] + fwd_y * t_hat[1]
        h_cross = fwd_x * t_hat[1] - fwd_y * t_hat[0]
        e_heading = ca.atan2(h_cross, h_dot)

        # Pitch error; the nose-pitch sign follows the travel direction (smooth sign of cos_align).
        smooth_sign = cos_align / ca.sqrt(cos_align**2 + float(self.cfg["ocp"]["smooth_sign_eps"]))
        e_pitch = smooth_sign * (-fwd_z) - (-t_hat[2])

        # Progress speed (target set per stage through yref).
        v_theta = x[self.N_PHYS_STATES + 1]

        # Progress speed vs along-path vehicle speed (signed).
        v_along = x[7] * cos_align
        e_sync = v_theta - v_along

        e_rudder_auth = x[16]
        e_stern_auth = x[15]
        yaw_rate = x[12]

        if terminal:
            return ca.vertcat(
                e_c_vec, e_l, v_theta, e_heading, e_pitch, e_sync,
                e_rudder_auth, e_stern_auth,
                yaw_rate,
                x[9],
            )
        else:
            return ca.vertcat(
                e_c_vec, e_l, v_theta, e_heading, e_pitch, e_sync,
                e_rudder_auth, e_stern_auth,
                yaw_rate,
                u[:self.N_PHYS_CONTROLS], u[self.N_PHYS_CONTROLS],
            )

    def x_error(self, x, u, ref, terminal):
        """
        MPCC cost residual.

        Stage  (terminal=False): [e_c_vec(3), e_l(1), e_heading(1), v_theta(1), u_phys(6)] = 12
            Contour/lag errors from a locally-linearized path.  e_heading aligns
            the vehicle's forward axis with the path tangent, preventing lateral
            drift and overshoots at turns.  v_theta is the raw progress speed —
            the controller sets yref[5] = v_target so the quadratic cost acts as
            a progress reward.

        Terminal (terminal=True): [pos_error(3), q_att_error(4), vel_error(6)] = 13
            Position + heading + velocity tracking to the final waypoint.
        """
        if terminal:
            pos_error = x[:3] - ref[:3]

            q1 = ref[3:7]
            q1 = q1 / ca.norm_2(q1)
            q2 = x[3:7]
            q_conj = ca.vertcat(q2[0], -q2[1], -q2[2], -q2[3])
            q2 = q_conj / ca.norm_2(q2)

            q_w = q1[0] * q2[0] - q1[1] * q2[1] - q1[2] * q2[2] - q1[3] * q2[3]
            q_x = q1[0] * q2[1] + q1[1] * q2[0] + q1[2] * q2[3] - q1[3] * q2[2]
            q_y = q1[0] * q2[2] - q1[1] * q2[3] + q1[2] * q2[0] + q1[3] * q2[1]
            q_z = q1[0] * q2[3] + q1[1] * q2[2] - q1[2] * q2[1] + q1[3] * q2[0]

            q_error = ca.vertcat(q_w, q_x, q_y, q_z)
            q_error = ca.if_else(q_w < 0, -q_error, q_error)
            q_att_error = ca.vertcat(
                1.0 - q_error[0], q_error[1], q_error[2], q_error[3]
            )
            vel_error = x[7:13] - ref[7:13]
            return ca.vertcat(pos_error, q_att_error, vel_error)

        # ---- MPCC stage cost ----
        p_ref = ref[:3]
        idx_t = self.nx + self.nu + 3          # start of t_hat in param vector
        t_hat = ref[idx_t : idx_t + 3]
        theta_hat = ref[idx_t + 3]
        theta = x[self.N_PHYS_STATES]          # x[19]

        path_pos = p_ref + t_hat * (theta - theta_hat)
        pos_diff = x[:3] - path_pos
        e_l = ca.dot(pos_diff, t_hat)
        e_c_vec = pos_diff - e_l * t_hat

        # Heading alignment: vehicle forward axis (from quaternion) vs path tangent.
        # e_heading = 0 when aligned, 2 when facing backward.
        q0, q1q, q2q, q3q = x[3], x[4], x[5], x[6]
        fwd_x = 1 - 2 * (q2q**2 + q3q**2)
        fwd_y = 2 * (q1q * q2q + q0 * q3q)
        fwd_z = 2 * (q1q * q3q - q0 * q2q)
        e_heading = 1 - (fwd_x * t_hat[0] + fwd_y * t_hat[1] + fwd_z * t_hat[2])

        v_theta = u[self.N_PHYS_CONTROLS]      # u[6]

        return ca.vertcat(e_c_vec, e_l, e_heading, v_theta, u[:self.N_PHYS_CONTROLS])
