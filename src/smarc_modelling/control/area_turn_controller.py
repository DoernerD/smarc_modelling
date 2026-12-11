"""Area-turn controller for SAM, without ROS: change heading by a given angle
while the nose and the tail stay inside a circle (control.AreaTurnNMPC).

    cfg = load_config(kind="area_turn")            # or a file with mode: area_turn
    ctrl = AreaTurnController(cfg, walls=..., limits=platform)
    out = ctrl.step(x13, vbs_fb, lcg_fb)           # same interface as MPCCController
    out.command, out.completed

Progress theta is the heading change done, measured: the unwrapped yaw since
the start, times the turn direction, clipped to [0, heading change]. The
solver predicts theta forward with v_theta (rad/s) and is rewarded for a
turn-rate target; the heading reference psi0 + dir * theta follows. Shares
the actuator handling, the failure and resume behaviour and the trace format
with path following (controller_base, mpcc_controller.TRACE_HEADER).
"""

import math

import numpy as np

from smarc_modelling.control.control import AreaTurnNMPC
from smarc_modelling.control.controller_base import ControllerBase
from smarc_modelling.control.mpcc_config import load_config
from smarc_modelling.control.mpcc_controller import TRACE_HEADER, StepResult


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class AreaTurnController(ControllerBase):
    nmpc_class = AreaTurnNMPC

    def __init__(self, cfg=None, walls=None, limits=None, build=False, rate=0.1, log=None, model_params=None):
        cfg = load_config(kind="area_turn") if cfg is None else cfg
        if limits is None and walls is not None:
            limits = {"walls": walls}
        ControllerBase.__init__(self, cfg, walls=walls, limits=limits, build=build, rate=rate, log=log,
                                model_params=model_params)
        a = cfg["area"]
        self.total = math.radians(float(a["heading_change_deg"]))
        self.direction = 1.0 if float(a["direction"]) >= 0 else -1.0
        self.centre = None if a["centre"] is None else np.array(a["centre"], float)
        self.z_ref = None if a["depth"] is None else float(a["depth"])
        self.psi0 = None
        self._yaw_prev = None
        self._yaw_unwrapped = 0.0
        self.theta = 0.0          # heading change done (rad, clipped)
        self.turned = 0.0         # heading change done (rad, unclipped)
        self.v_theta = math.radians(cfg["init"]["v_theta_deg"])
        self.theta_hat = np.zeros(self.N_horizon + 1)
        self._debounce = 0
        self.tv_map = lambda stern, rudder: (stern, rudder)
        self.ref = np.zeros((self.N_horizon, self.nx + self.nu))   # wrapper compatibility

    # ---- progress --------------------------------------------------------------

    def _measure(self, x13):
        yaw = yaw_of(x13[3:7])
        if self._yaw_prev is None:
            self._yaw_unwrapped = yaw
        else:
            d = (yaw - self._yaw_prev + math.pi) % (2 * math.pi) - math.pi
            self._yaw_unwrapped += d
        self._yaw_prev = yaw
        if self.psi0 is None:
            self.psi0 = self._yaw_unwrapped
        self.turned = self.direction * (self._yaw_unwrapped - self.psi0)
        self.theta = float(np.clip(self.turned, 0.0, self.total))

    def _params(self):
        lim = self.nmpc.limits
        return np.r_[self.centre, self.psi0, self.direction, self.z_ref, lim["hull_nose"], lim["hull_tail"]]

    def _targets(self):
        """theta_hat per stage (propagated at the target rate) and the
        progress-speed target, ramped to 0 over the last ramp_deg."""
        pr = self.cfg["progress"]
        w = math.radians(pr["turn_rate_target_deg"])
        ramp = math.radians(pr["ramp_deg"])
        th = self.theta
        targets = []
        for k in range(self.N_horizon + 1):
            remaining = max(self.total - th, 0.0)
            tgt = min(w, w * remaining / ramp) if ramp > 0 else (w if remaining > 0 else 0.0)
            targets.append(tgt)
            self.theta_hat[k] = th
            th = min(th + tgt * self.mpc_rate, self.total)
        return targets

    def _set_params_and_yref(self):
        p = self._params()
        targets = self._targets()
        for k in range(self.N_horizon):
            self.ocp_solver.set(k, "p", p)
            y = np.zeros(self.nmpc.n_stage_cost)
            y[1] = targets[k]
            self.ocp_solver.cost_set(k, "yref", y)
        self.ocp_solver.set(self.N_horizon, "p", p)
        ye = np.zeros(self.nmpc.n_terminal_cost)
        ye[1] = targets[-1]
        self.ocp_solver.cost_set(self.N_horizon, "yref", ye)

    def get_state_array(self, x13, vbs, lcg):
        x = np.zeros(self.nx)
        x[:13] = x13
        self.fill_actuators(x, vbs, lcg)
        x[self.nmpc.IDX_THETA] = self.theta
        x[self.nmpc.IDX_VTHETA] = min(max(self.v_theta, 0.0), self.nmpc.v_theta_max(self.cfg))
        return x

    def _seed(self, x0):
        rpm_warm = float(self.cfg["init"]["rpm_warm"])
        v0 = x0[self.nmpc.IDX_VTHETA]
        for k in range(self.N_horizon + 1):
            xk = x0.copy()
            if k > 0:
                xk[17] = xk[18] = rpm_warm
            xk[self.nmpc.IDX_THETA] = min(self.theta + k * self.mpc_rate * v0, self.total)
            self.ocp_solver.set(k, "x", xk)
        for k in range(self.N_horizon):
            self.ocp_solver.set(k, "u", np.zeros(self.nu))

    def reseed(self, x_current):
        try:
            self.ocp_solver.reset()
        except Exception:
            pass
        self.v_theta = math.radians(self.cfg["init"]["v_theta_deg"])
        x_current[self.nmpc.IDX_VTHETA] = self.v_theta
        self._seed(x_current)
        self._set_params_and_yref()

    def initialize(self, x13, vbs, lcg):
        if self.centre is None:
            self.centre = np.array(x13[:2], float)
        if self.z_ref is None:
            self.z_ref = float(x13[2])
        self._measure(x13)
        x0 = self.get_state_array(x13, vbs, lcg)
        try:
            self.ocp_solver.reset()
        except Exception:
            pass
        self._seed(x0)
        self._set_params_and_yref()
        self.ocp_solver.set(0, "lbx", x0)
        self.ocp_solver.set(0, "ubx", x0)
        status = -1
        for _ in range(int(self.cfg["init"]["warmup_solves"])):
            status = self.ocp_solver.solve()
            if status == 0:
                break
        self._loginfo(f"Area turn: centre ({self.centre[0]:.2f}, {self.centre[1]:.2f}), radius "
                      f"{self.cfg['area']['radius']}, turn {math.degrees(self.total):.0f} deg, depth "
                      f"{self.z_ref:.2f}; warm-up status {status}")
        self._initialized = True

    # ---- one tick ----------------------------------------------------------------

    def set_path(self, trajectory):
        """Path mode compatibility: ignored (the area comes from the config)."""

    def set_waypoint(self, pos, quat_wxyz):
        """Path mode compatibility: ignored."""

    def step(self, x13, vbs, lcg, trace_time=None, debug=False):
        t0 = self.now()
        self.tick += 1
        x13 = np.asarray(x13, float)
        if not self._initialized:
            self.initialize(x13, vbs, lcg)
        else:
            self._measure(x13)
        x_current = self.get_state_array(x13, vbs, lcg)
        if np.any(np.isnan(x_current)):
            self.record_published(self.emergency)
            return StepResult(command=dict(self.emergency), emergency=True, x_current=x_current,
                              ctrl_state=self.ctrl_state)
        self._set_params_and_yref()

        def set_x0():
            self.ocp_solver.set(0, "lbx", x_current)
            self.ocp_solver.set(0, "ubx", x_current)
        set_x0()
        self.rpm_kick(needed=abs(self.turned - self.total) > math.radians(self.cfg["completion"]["heading_tol_deg"]))
        ts = self.now()
        status, ok = self.solve_with_failure_handling(x_current, set_x0)
        te = self.now()
        command, sol = self.command_from_solution(x_current)
        emergency = (not ok) or command is None
        published = dict(self.emergency) if emergency else command
        row = None
        if trace_time is not None:
            t_rel, now = trace_time()
            row = self.trace_row(t_rel, now, x_current, sol, status, te - ts, vbs, lcg) \
                + self.common_trace(x_current, published, emergency, vbs, lcg)
        self.record_published(published)
        if not emergency and sol is not None:
            self.v_theta = float(sol[self.nmpc.IDX_VTHETA])

        c = self.cfg["completion"]
        done = (abs(self.turned - self.total) < math.radians(c["heading_tol_deg"])
                and abs(x13[12]) < math.radians(c["yaw_rate_deg"])
                and np.linalg.norm(x13[7:10]) < c["speed"])
        self._debounce = self._debounce + 1 if done else 0
        completed = self._debounce >= int(c["debounce"])
        if completed:
            self._loginfo_once("Area turn complete — signalling COMPLETED")
        info = (f"\nAREA TURN: status {status} ({self.ctrl_state}{', EMERGENCY' if emergency else ''}), "
                f"turned {math.degrees(self.turned):.1f}/{math.degrees(self.total):.0f} deg, "
                f"v_theta {math.degrees(self.v_theta):.2f} deg/s, solve {te - ts:.3f} s, "
                f"loop {self.now() - t0:.3f} s\n")
        return StepResult(command=published, status=status, emergency=emergency, mpc_solution=sol,
                          x_current=x_current, completed=completed, traj_idx=int(completed),
                          solve_time=te - ts, info=info, trace_row=row, ctrl_state=self.ctrl_state)

    def trace_row(self, t_rel, now, x, sol, status, solve_time, vbs_fb, lcg_fb):
        """The path-mode columns, filled where they mean something in this mode
        (theta in rad, ref_yaw_deg = psi_ref, yaw_err_deg = heading error)."""
        nan = float("nan")
        yaw = yaw_of(x[3:7])
        psi_ref = self.psi0 + self.direction * self.theta
        err = (yaw - psi_ref + math.pi) % (2 * math.pi) - math.pi
        cmd = sol if sol is not None else np.full(self.nx, nan)
        vals = {
            "t": f"{t_rel:.4f}", "wall_time": f"{now:.4f}", "status": self.status_name(status),
            "x": x[0], "y": x[1], "z": x[2], "qw": x[3], "qx": x[4], "qy": x[5], "qz": x[6],
            "yaw_deg": math.degrees(yaw), "u": x[7], "v": x[8], "w": x[9],
            "p_ang": x[10], "q_ang": x[11], "r_ang": x[12], "vbs": vbs_fb, "lcg": lcg_fb,
            "stern": x[15], "rudder": x[16], "rpm1": x[17], "rpm2": x[18],
            "theta": self.theta, "v_theta": self.v_theta,
            "ref_x": self.centre[0], "ref_y": self.centre[1], "ref_z": self.z_ref,
            "ref_yaw_deg": math.degrees(psi_ref), "yaw_err_deg": math.degrees(err),
            "cmd_stern": cmd[15], "cmd_rudder": cmd[16], "cmd_rpm1": cmd[17], "cmd_rpm2": cmd[18],
            "solve_time_s": f"{solve_time:.5f}", "depth_locked": 0, "wall_locked": 0,
            "traj_idx": int(self._debounce > 0), "traj_len": 1,
        }
        n_path = TRACE_HEADER.index("t_local_z") + 1
        out = []
        for k in TRACE_HEADER[:n_path]:
            v = vals.get(k, nan)
            out.append(v if isinstance(v, (str, int)) else f"{float(v):.5f}")
        return out

    def spline_points(self):
        return None
