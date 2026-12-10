"""MPCC path-following controller for SAM, without ROS.

The logic of sam_diving_controller's DiveControllerMPC: reference and tangent
construction, path projection, solver parameters and targets, the solve and
its recovery, the progress update, the completion check and the actuator
state estimators. The ROS node wraps it (message conversion, platform signs,
publishing); the Python closed-loop simulation (closed_loop_sim.py) drives it
directly.

Conventions: state in the mocap frame, z down, body FRD (the model's).
Commands and feedback in model convention; platform signs are applied by the
caller.

    ctrl = MPCCController(cfg, walls=platform_walls)
    ctrl.set_path(waypoints)                 # (N, >=3) x, y, z [, qw, qx, qy, qz, ...]
    out = ctrl.step(x13, vbs_fb, lcg_fb)     # x13 = [x y z qw qx qy qz u v w p q r]
    out.command                              # dict or None (= set actuators neutral)
"""

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation as R

from smarc_modelling.control.control import NMPC
from smarc_modelling.control.mpcc_config import load_config
from smarc_modelling.vehicles.SAM_casadi import SAM_casadi
from smarc_modelling.vehicles.sam_params import load_params

ACADOS_STATUS = {
    0: "ACADOS_SUCCESS",
    1: "ACADOS_NAN_DETECTED",
    2: "ACADOS_MAXITER",
    3: "ACADOS_MINSTEP",
    4: "ACADOS_QP_FAILURE",
    5: "ACADOS_READY",
    6: "ACADOS_UNBOUNDED",
}

# Per-tick trace columns (same as the ROS controller's debug_trace_csv_path).
TRACE_HEADER = [
    "t", "wall_time",
    "status",
    "x", "y", "z",
    "qw", "qx", "qy", "qz", "yaw_deg",
    "u", "v", "w", "p_ang", "q_ang", "r_ang",
    "vbs", "lcg",
    "stern", "rudder", "rpm1", "rpm2",
    "theta", "v_theta",
    "ref_x", "ref_y", "ref_z", "ref_yaw_deg",
    "t_hat_x", "t_hat_y", "t_hat_z", "cos_align",
    "e_c", "e_l", "e_sync", "yaw_err_deg",
    "cmd_stern", "cmd_rudder", "cmd_rpm1", "cmd_rpm2",
    "solve_time_s",
    "depth_locked", "wall_locked",
    "traj_idx", "traj_len",
    # Track-constraint diagnostics: what the tube sees (local tangent) vs the
    # true distance to the spline, worst stage over the horizon.
    "e_c_local",
    "path_dist_actual",
    "track_h_max", "track_h_stage",
    "track_su_max", "track_su_stage",
    "theta_pred_minus_hat_max",
    "t_local_x", "t_local_y", "t_local_z",
]


@dataclass
class StepResult:
    command: Optional[dict]          # model convention; None = set actuators neutral
    status: int = -1                 # acados status after recovery (-1: no solve)
    mpc_solution: Optional[np.ndarray] = None  # integrator next state (21)
    x_current: Optional[np.ndarray] = None
    completed: bool = False
    traj_idx: int = 0                # progress index for the action server
    solve_time: float = 0.0
    info: str = ""                   # the per-tick NMPC INFO text
    timings: dict = field(default_factory=dict)
    trace_row: Optional[list] = None  # when step(trace_time=...) is given
    debug: Optional[str] = None       # when step(debug=True) and the solve succeeded


def _noop_log(level, msg):
    pass


class MPCCController:
    def __init__(self, cfg=None, walls=None, build=False, rate=0.1,
                 interpolators=("cubic", "cubic", "cubic"), ref_is_trajectory=True,
                 log: Callable[[str, str], None] = None, model_params=None):
        """
        :param cfg: MPCC config dict (mpcc_config.load_config()); None = default
        :param walls: platform tank walls, for the position box
        :param build: always regenerate and rebuild the solver
        :param rate: control period (s); the estimators and theta propagation use it
        :param interpolators: path interpolator per axis, "cubic" or "pchip"
        :param ref_is_trajectory: path following (True) or single-waypoint mode
        :param log: callback(level, message), level in info / warn / info_once
        :param model_params: the model's parameter set: None or "default"
            (sam_params.py), "sim" (vehicles/params/sam_sim.yaml) or a file
        """
        self.cfg = load_config() if cfg is None else cfg
        cfg = self.cfg
        self._dt = rate
        self._log = log or _noop_log
        self.ref_is_traj = ref_is_trajectory
        self._mpcc_x_interp, self._mpcc_y_interp, self._mpcc_z_interp = [
            k.lower() for k in interpolators]
        # Maps (stern, rudder) model angles to what the caller publishes; only
        # used for the trace's cmd_stern / cmd_rudder columns.
        self.tv_map = lambda stern, rudder: (stern, rudder)

        self.pred_mpc = []
        self.traj_len = 0
        self.traj_index = 0
        self.trajectory = None

        # Actuator state estimators (no feedback for these), model convention.
        self.a_hat_stern = 0.0
        self.a_hat_rudder = 0.0
        self.rpm_hat_1 = 0.0
        self.rpm_hat_2 = 0.0

        self._vel_stop_threshold = cfg["completion"]["speed"]
        self._final_pos_tolerance = cfg["completion"]["position"]
        self._completion_debounce_required = cfg["completion"]["debounce"]
        self._completion_debounce_count = 0

        self.model_params = model_params or "default"
        sam = SAM_casadi(dt=self._dt, params=load_params(model_params))
        self.N_horizon = int(cfg["ocp"]["horizon"])
        self.mpc_rate = float(cfg["ocp"]["step"])
        self.nmpc = NMPC(sam, self.mpc_rate, self.N_horizon, update_solver_settings=build,
                         config=cfg, walls=walls)
        self.nx = self.nmpc.nx
        self.nu = self.nmpc.nu
        self.simU = np.zeros(self.nu)
        self.wp_array = np.zeros(self.nx + self.nu)
        self.ref = np.zeros((self.N_horizon, (self.nx + self.nu)))
        self._goal_pos = np.zeros(3)  # brake-funnel goal (see _update_goal_pos_from_arc_length)

        # Progress state.
        self.theta = 0.0
        self.v_theta = cfg["init"]["v_theta"]
        self.delta_v_theta = 0.0
        self.theta_total = 0.0
        self.arc_lengths = None
        self.path_t_hat = np.zeros((self.N_horizon, 3))     # cost tangent per stage
        self.path_t_local = np.zeros((self.N_horizon, 3))   # tube tangent per stage
        self.path_theta_hat = np.zeros(self.N_horizon)      # linearisation point per stage
        self._terminal_t_local = np.zeros(3)
        self._v_target = cfg["progress"]["v_target"]
        self._depth_locked = False
        self._wall_locked = False

        self._spl_x = self._spl_y = self._spl_z = None
        self.spl_eval_x = self.spl_eval_y = self.spl_eval_z = None
        self.n_eval = 100

        self.ocp_solver, self.integrator = self.nmpc.setup()
        self._initialized = False
        self._once = set()

    # ---- logging -------------------------------------------------------------

    def _loginfo(self, s):
        self._log("info", s)

    def _logwarn(self, s):
        self._log("warn", s)

    def _loginfo_once(self, s):
        self._log("info_once", s)

    # ---- inputs --------------------------------------------------------------

    @property
    def initialized(self):
        return self._initialized

    def set_path(self, trajectory):
        """Load the path: (N, >=3) array, columns x, y, z [, qw, qx, qy, qz, u, v, w, p, q, r, ...]
        in the mocap frame (z down). Ignored once the controller is initialised
        (the ROS controller has always behaved this way)."""
        if self._initialized:
            return
        self.trajectory = np.array(trajectory, dtype=float)
        self.traj_len = self.trajectory.shape[0]
        n_phys = self.nmpc.N_PHYS_STATES
        if self.trajectory.shape[1] < n_phys:
            pad = np.zeros((self.traj_len, n_phys - self.trajectory.shape[1]))
            self.trajectory = np.concatenate((self.trajectory, pad), axis=1)
        theta_col = np.zeros((self.traj_len, 1))
        Uref = np.zeros((self.traj_len, self.nu))
        self.trajectory = np.concatenate((self.trajectory, theta_col, Uref), axis=1)
        self._goal_pos = self.trajectory[-1, :3].copy()
        self._completion_debounce_count = 0
        self._compute_arc_lengths()

    def set_waypoint(self, pos, quat_wxyz):
        """Single-waypoint mode target (ref_is_trajectory=False)."""
        ref = np.zeros(self.nx + self.nu)
        ref[0:3] = pos
        ref[3:7] = quat_wxyz
        ref[7] = 0.2   # nominal cruise speed (terminal cost)
        ref[13] = 50   # VBS neutral
        ref[14] = 50   # LCG neutral
        self.wp_array = ref
        self._goal_pos = np.array(pos, dtype=float)

    def get_state_array(self, x13, vbs, lcg, is_init_state=False):
        """Augmented state (21): physical(13), VBS, LCG, estimated stern,
        rudder, rpm1, rpm2, theta, v_theta."""
        x = np.zeros(self.nx)
        x[:13] = x13
        x[13] = vbs
        x[14] = lcg
        x[15] = self.a_hat_stern
        x[16] = self.a_hat_rudder
        x[17] = self.rpm_hat_1
        x[18] = self.rpm_hat_2
        x[19] = self.theta
        x[20] = self.v_theta
        if is_init_state and not self.ref_is_traj:
            x[17] = 1e-6
            x[18] = 1e-6
        return x

    # ---- one control tick ----------------------------------------------------

    def step(self, x13, vbs, lcg, trace_time=None, debug=False):
        """One control tick. x13: [x y z qw qx qy qz u v w p q r] (mocap, FRD);
        vbs, lcg: feedback in model convention.

        trace_time: callable returning (t, wall_time) for the trace row; the
        row is built after the solve and before the progress update, as the
        ROS controller always wrote it. None = no trace row.
        debug: also return the reference-vs-state text (successful solves)."""
        t_loop_start = time.time()
        cfg = self.cfg
        x13 = np.asarray(x13, dtype=float)
        self._x13 = x13

        if not self._initialized:
            self.initialize_mpc(x13, vbs, lcg)

        x_current = self.get_state_array(x13, vbs, lcg, is_init_state=self._initialized)
        start_ref_time = time.time()
        self.get_current_ref_array()
        end_ref_time = time.time()
        np.set_printoptions(precision=3)

        if np.any(np.isnan(x_current)):
            nan_idx = np.where(np.isnan(x_current))[0]
            self._logwarn(f"NaN in x_current at indices {nan_idx} — skipping solve")
            return StepResult(command=None, x_current=x_current)

        # Depth lock: once deep enough, raise the box z_min (no resurfacing).
        dl = cfg["addons"]["depth_lock"]
        z_now = x_current[2]
        if dl["enabled"] and not self._depth_locked and z_now >= dl["threshold"]:
            self._depth_locked = True
            self._loginfo(f"Depth lock armed at z={z_now:.2f} m (threshold={dl['threshold']}, min={dl['min']})")
        if self._depth_locked:
            idx = self.nmpc.IDX_Z_BOX
            for k in range(1, self.N_horizon + 1):
                lbx = self.ocp_solver.constraints_get(k, "lbx")
                if lbx[idx] < dl["min"]:
                    lbx[idx] = dl["min"]
                    self.ocp_solver.constraints_set(k, "lbx", lbx)

        # Wall lock: once clear of the start wall, raise the box x_min.
        wl = cfg["addons"]["wall_lock"]
        x_now = x_current[0]
        if wl["enabled"] and not self._wall_locked and x_now >= wl["threshold"]:
            self._wall_locked = True
            self._loginfo(f"Wall lock armed at x={x_now:.2f} m (threshold={wl['threshold']}, min={wl['min']})")
        if self._wall_locked:
            idx = self.nmpc.IDX_X_BOX
            for k in range(1, self.N_horizon + 1):
                lbx = self.ocp_solver.constraints_get(k, "lbx")
                if lbx[idx] < wl["min"]:
                    lbx[idx] = wl["min"]
                    self.ocp_solver.constraints_set(k, "lbx", lbx)

        # Parameters and progress-speed targets per stage.
        self._set_stage_params_and_yref()
        p_terminal = self._terminal_params()
        self.ocp_solver.set(self.N_horizon, "p", p_terminal)
        yref_e = np.zeros(self.nmpc.n_terminal_cost)
        yref_e[4] = cfg["progress"]["terminal_v_theta"]
        self.ocp_solver.cost_set(self.N_horizon, "yref", yref_e)

        self.ocp_solver.set(0, "lbx", x_current)
        self.ocp_solver.set(0, "ubx", x_current)

        start_time = time.time()
        status = self.ocp_solver.solve()
        end_time = time.time()

        if status != 0:
            stat_name = ACADOS_STATUS.get(status, f"UNKNOWN({status})")
            qnorm = np.linalg.norm(x_current[3:7])
            self._logwarn(
                f"Solver failed: {stat_name} | "
                f"pos=({x_current[0]:.2f},{x_current[1]:.2f},{x_current[2]:.2f}) "
                f"vel=({x_current[7]:.3f},{x_current[8]:.3f},{x_current[9]:.3f}) "
                f"qnorm={qnorm:.4f} "
                f"lcg={x_current[14]:.1f} vbs={x_current[13]:.1f} "
                f"rpm=({x_current[17]:.0f},{x_current[18]:.0f}) "
                f"stern={x_current[15]:.4f} rudder={x_current[16]:.4f} "
                f"theta={self.theta:.2f}/{self.theta_total:.2f} "
                f"v_theta={self.v_theta:.3f}"
            )
            # Light recovery: more SQP iterations on the current iterate.
            for attempt in range(cfg["recovery"]["light_solves"]):
                status = self.ocp_solver.solve()
                if status == 0:
                    self._loginfo(f"Light recovery after {attempt+1} extra iterations")
                    break
            # Heavy recovery: reset and re-seed at the current state.
            if status != 0:
                self._logwarn("Light recovery failed, performing full reset")
                try:
                    self.ocp_solver.reset()
                except Exception:
                    pass
                for stg in range(self.N_horizon + 1):
                    self.ocp_solver.set(stg, "x", x_current)
                for stg in range(self.N_horizon):
                    self.ocp_solver.set(stg, "u", np.zeros(self.nu))
                self.ocp_solver.set(0, "lbx", x_current)
                self.ocp_solver.set(0, "ubx", x_current)
                for stg in range(self.N_horizon):
                    self.ocp_solver.set(stg, "p", self._stage_params(stg))
                self.ocp_solver.set(self.N_horizon, "p", p_terminal)
                for attempt in range(cfg["recovery"]["heavy_solves"]):
                    status = self.ocp_solver.solve()
                    if status == 0:
                        self._loginfo(f"Heavy recovery after {attempt+1} re-solves")
                        break
            end_time = time.time()

        self.simU = self.ocp_solver.get(0, "u")
        simX = self.ocp_solver.get(0, "x")
        self.pred_mpc = [self.ocp_solver.get(j, "x") for j in range(self.N_horizon + 1)]

        # Commanded actuator positions: the model's state one step ahead.
        mpc_solution = self.integrator.simulate(x=x_current, u=self.simU)
        if mpc_solution is None:
            command = None
        elif status != 0:
            self._logwarn("Recovery failed — setting actuators neutral")
            command = None
        else:
            rpm_lo, rpm_hi = cfg["bounds"]["rpm"]
            command = {
                "vbs": mpc_solution[13],
                "lcg": mpc_solution[14],
                "stern": mpc_solution[15],
                "rudder": mpc_solution[16],
                "rpm1": np.clip(mpc_solution[17], rpm_lo, rpm_hi),
                "rpm2": np.clip(mpc_solution[18], rpm_lo, rpm_hi),
            }
        dbg = None
        if debug and command is not None:
            dbg = self.debug_text(x_current, mpc_solution=mpc_solution, solver_status=status)
        row = None
        if trace_time is not None:
            t_rel, now = trace_time()
            row = self.trace_row(t_rel, now, x_current, mpc_solution, status, end_time - start_time)

        # Estimators: integrate the commanded rates (also after a failed solve).
        u_k = self.ocp_solver.get(0, "u")
        tv_clip = cfg["estimator"]["thrust_vector_clip"]
        rpm_lo, rpm_hi = cfg["bounds"]["rpm"]
        self.a_hat_stern = np.clip(self.a_hat_stern + self._dt * u_k[2], -tv_clip, tv_clip)
        self.a_hat_rudder = np.clip(self.a_hat_rudder + self._dt * u_k[3], -tv_clip, tv_clip)
        self.rpm_hat_1 = np.clip(self.rpm_hat_1 + self._dt * u_k[4], rpm_lo, rpm_hi)
        self.rpm_hat_2 = np.clip(self.rpm_hat_2 + self._dt * u_k[5], rpm_lo, rpm_hi)
        self.delta_v_theta = u_k[6]

        # Progress update (successful solves only).
        start_theta_time = time.time()
        if mpc_solution is not None and status == 0 and self.ref_is_traj and self.theta_total > 0:
            p_now = x_current[:3]
            pj = cfg["progress"]["projection"]
            search_window = max(pj["window_min"], self.v_theta * self._dt * pj["window_ticks"])
            theta_proj = self._project_onto_path(p_now, theta_hint=self.theta, window=search_window)
            theta_old = self.theta
            if cfg["addons"]["progress_ratchet"]["enabled"]:
                self.theta = np.clip(max(theta_proj, theta_old), 0.0, self.theta_total)
            else:
                self.theta = np.clip(theta_proj, 0.0, self.theta_total)
            v_theta_solver = float(mpc_solution[self.nmpc.N_PHYS_STATES + 1])
            if cfg["addons"]["progress_speed_floor"]["enabled"]:
                self.v_theta = max(v_theta_solver, cfg["addons"]["progress_speed_floor"]["value"])
            else:
                self.v_theta = v_theta_solver
        end_theta_time = time.time()
        theta_solver = float(self.ocp_solver.get(1, "x")[self.nmpc.N_PHYS_STATES])

        # Completion: near the path end, slow and close to the last waypoint,
        # for `debounce` consecutive ticks.
        completed = False
        theta_near_end = (
            self.theta_total > 0 and self.theta >= self.theta_total - cfg["completion"]["near_end"]
        )
        if self.ref_is_traj and theta_near_end:
            total_speed = np.linalg.norm(x_current[7:10])
            d_to_final = np.linalg.norm(x_current[:3] - self.trajectory[-1, :3])
            stopped = total_speed < self._vel_stop_threshold
            at_goal = d_to_final < self._final_pos_tolerance
            self._loginfo(
                f"Final WP: speed={total_speed:.3f} m/s, d={d_to_final:.3f} m, "
                f"debounce={self._completion_debounce_count}/{self._completion_debounce_required}"
            )
            if stopped and at_goal:
                self._completion_debounce_count += 1
            else:
                self._completion_debounce_count = 0
            if self._completion_debounce_count >= self._completion_debounce_required:
                self._loginfo_once("Trajectory complete — signalling COMPLETED")
                completed = True
                traj_idx = self.traj_len
            else:
                traj_idx = max(0, self.traj_len - 1)
        else:
            traj_idx = self.traj_index

        t_loop = time.time() - t_loop_start
        np.set_printoptions(precision=3)
        s = f"\nNMPC INFO\n"
        s += f"NMPC solver status: {status}\n"
        s += f"MPC solve time: {end_time - start_time:.3f} s, \n"
        s += f"Ref loop time: {end_ref_time - start_ref_time:.3f} s\n"
        s += f"Theta loop time: {end_theta_time - start_theta_time:.3f} s\n"
        s += f"Loop time: {t_loop:.3f} s, dt: {self._dt:.3f} s\n"
        s += f"MPC pred: x: {simX[0]:.3f}, y: {simX[1]:.3f}, z: {simX[2]:.3f}\n"
        s += f"current state: x: {x_current[0]:.3f}, y: {x_current[1]:.3f}, z: {x_current[2]:.3f}\n"
        s += f"velocities: u: {x_current[7]:.3f}, v: {x_current[8]:.3f}, w: {x_current[9]:.3f}\n"
        s += f"refs: x: {self.ref[0, 0]:.3f}, y: {self.ref[0, 1]:.3f}, z: {self.ref[0, 2]:.3f}\n"
        s += (f"theta: {self.theta:.3f}/{self.theta_total:.3f} (solver: {theta_solver:.3f}), "
              f"v_theta: {self.v_theta:.3f} (solver: {mpc_solution[self.nmpc.N_PHYS_STATES + 1]:.3f}), "
              f"delta_v_theta: {self.delta_v_theta:.3f}\n")
        tr = self._terminal_ref[:3]
        s += f"traj idx: {self.traj_index}/{self.traj_len}, term_ref: ({tr[0]:.2f}, {tr[1]:.2f}, {tr[2]:.2f})\n"
        s += (f"u_vbs = {mpc_solution[13]:.3f}, u_lcg = {mpc_solution[14]:.3f} "
              f"(state: vbs={x_current[13]:.1f}, lcg={x_current[14]:.1f})\n")
        u_stern, u_rudder = self.tv_map(mpc_solution[15], mpc_solution[16])
        s += f"MPC Output: u_stern = {u_stern:.3f} u_rudder = {u_rudder:.3f}\n"
        s += f" u_rpm1 = {mpc_solution[17]:.3f} u_rpm2 = {mpc_solution[18]:.3f}\n"

        return StepResult(
            command=command, status=status, mpc_solution=mpc_solution, x_current=x_current,
            completed=completed, traj_idx=int(traj_idx), solve_time=end_time - start_time, info=s,
            timings=dict(ref=end_ref_time - start_ref_time, theta=end_theta_time - start_theta_time,
                         loop=t_loop),
            trace_row=row, debug=dbg,
        )

    # ---- solver inputs -------------------------------------------------------

    def _stage_params(self, stage):
        """Parameter vector of one stage (layout in control.NMPC)."""
        ref_row = self.ref[stage, :] if stage < self.ref.shape[0] else self.ref[-1, :]
        return np.r_[ref_row, self._goal_pos,
                     self.path_t_hat[stage], self.path_theta_hat[stage],
                     self.path_t_local[stage]]

    def _terminal_params(self, terminal_ref=None):
        if terminal_ref is None:
            terminal_ref = getattr(self, '_terminal_ref', self.ref[-1, :])
        return np.r_[terminal_ref, self._goal_pos,
                     self.path_t_hat[-1], self.path_theta_hat[-1],
                     self._terminal_t_local]

    def _set_stage_params_and_yref(self):
        """Stage parameters, and the progress-speed target per stage: v_target,
        ramped down to the floor over the last `distance` of path when
        addons.end_speed_ramp is on."""
        ramp = self.cfg["addons"]["end_speed_ramp"]
        for stage in range(self.N_horizon):
            self.ocp_solver.set(stage, "p", self._stage_params(stage))
            yref_k = np.zeros(self.nmpc.n_stage_cost)
            if self.ref_is_traj and self.theta_total > 0 and ramp["enabled"]:
                remaining_k = max(self.theta_total - self.path_theta_hat[stage], 0.0)
                yref_k[4] = max(ramp["floor"], self._v_target * (remaining_k / ramp["distance"]))
            else:
                yref_k[4] = self._v_target
            self.ocp_solver.cost_set(stage, "yref", yref_k)

    def initialize_mpc(self, x13, vbs, lcg):
        """Seed the solver: positions interpolated toward the first target,
        theta projected onto the path, a few warm-up solves."""
        cfg = self.cfg
        try:
            self.ocp_solver.reset()
        except Exception:
            pass
        self._depth_locked = False
        self._wall_locked = False
        self._x13 = np.asarray(x13, dtype=float)

        x0 = self.get_state_array(x13, vbs, lcg, is_init_state=not self._initialized)

        target_pos = None
        if self.ref_is_traj and self.trajectory is not None:
            target_pos = self.trajectory[0, :3]
        elif not self.ref_is_traj:
            target_pos = self.wp_array[:3]

        v_init = cfg["init"]["v_theta"]
        rpm_warm = cfg["init"]["rpm_warm"]
        self.rpm_hat_1 = rpm_warm
        self.rpm_hat_2 = rpm_warm

        if self.ref_is_traj and self.theta_total > 0:
            self.theta = self._project_onto_path(x0[:3])
            self.theta = np.clip(self.theta, 0.0, self.theta_total)
            self._loginfo(f"Init theta projected to {self.theta:.3f}/{self.theta_total:.3f}")

        for stage in range(self.N_horizon + 1):
            x_init = x0.copy()
            if target_pos is not None:
                t = stage / self.N_horizon
                x_init[:3] = x0[:3] + t * (target_pos - x0[:3])
            x_init[17] = rpm_warm
            x_init[18] = rpm_warm
            x_init[19] = min(self.theta + stage * self._dt * v_init, self.theta_total)
            x_init[20] = v_init
            self.ocp_solver.set(stage, "x", x_init)

        u_init = np.zeros(self.nu)
        u_init[6] = cfg["init"]["delta_v_theta"]
        for stage in range(self.N_horizon):
            self.ocp_solver.set(stage, "u", u_init)

        self.ocp_solver.set(0, "lbx", x0)
        self.ocp_solver.set(0, "ubx", x0)
        self.get_current_ref_array()
        self._set_stage_params_and_yref()
        # The warm-up uses the last stage's reference for the terminal stage.
        self.ocp_solver.set(self.N_horizon, "p", self._terminal_params(self.ref[-1, :]))
        yref_e = np.zeros(self.nmpc.n_terminal_cost)
        yref_e[4] = cfg["progress"]["terminal_v_theta"]
        self.ocp_solver.cost_set(self.N_horizon, "yref", yref_e)

        for i in range(cfg["init"]["warmup_solves"]):
            status = self.ocp_solver.solve()
            if status == 0:
                break
        self._loginfo(f"MPC warm-up: {i+1} solves, final status={status}")
        self._initialized = True

    # ---- path geometry -------------------------------------------------------

    def _build_axis_interpolator(self, s, values, bc, kind, axis_label):
        if kind == "pchip":
            return PchipInterpolator(s, values)
        if kind != "cubic":
            self._logwarn(f"Unknown mpcc_{axis_label}_interpolator='{kind}', falling back to cubic")
        return CubicSpline(s, values, bc_type=bc)

    def _compute_arc_lengths(self):
        """Cumulative arc lengths at the waypoints and one interpolator per
        axis (arc length -> coordinate)."""
        self.arc_lengths = np.zeros(self.traj_len)
        for i in range(1, self.traj_len):
            self.arc_lengths[i] = self.arc_lengths[i - 1] + np.linalg.norm(
                self.trajectory[i, :3] - self.trajectory[i - 1, :3]
            )
        self.theta_total = self.arc_lengths[-1]
        s = self.arc_lengths
        bc = "not-a-knot" if self.traj_len >= 3 else "natural"
        self._spl_x = self._build_axis_interpolator(s, self.trajectory[:, 0], bc, self._mpcc_x_interp, "x")
        self._spl_y = self._build_axis_interpolator(s, self.trajectory[:, 1], bc, self._mpcc_y_interp, "y")
        self._spl_z = self._build_axis_interpolator(s, self.trajectory[:, 2], bc, self._mpcc_z_interp, "z")
        self._loginfo(
            f"MPCC spline built: {self.traj_len} waypoints, "
            f"theta_total={self.theta_total:.3f} m "
            f"(interp: x={self._mpcc_x_interp}, y={self._mpcc_y_interp}, z={self._mpcc_z_interp})"
        )
        self.spl_eval_x = self._spl_x(np.linspace(0.0, self.theta_total, self.n_eval))
        self.spl_eval_y = self._spl_y(np.linspace(0.0, self.theta_total, self.n_eval))
        self.spl_eval_z = self._spl_z(np.linspace(0.0, self.theta_total, self.n_eval))

    def _get_path_geometry(self, theta_query):
        """(position, unit tangent, clamped theta) at an arc length."""
        theta_q = np.clip(theta_query, 0.0, self.theta_total)
        p_ref = np.array([
            float(self._spl_x(theta_q)),
            float(self._spl_y(theta_q)),
            float(self._spl_z(theta_q)),
        ])
        dp = np.array([
            float(self._spl_x(theta_q, 1)),
            float(self._spl_y(theta_q, 1)),
            float(self._spl_z(theta_q, 1)),
        ])
        norm = np.linalg.norm(dp) + 1e-12
        return p_ref, dp / norm, theta_q

    def _project_onto_path(self, pos, theta_hint=None, window=None):
        """Arc length of the closest path point: bounded 1-D search in a window
        of width `window` centred on theta_hint (whole path without a hint)."""
        pos = np.asarray(pos, dtype=float)
        if theta_hint is not None and window is not None:
            half = 0.5 * window
            lo = max(theta_hint - half, 0.0)
            hi = min(theta_hint + half, self.theta_total)
        else:
            lo, hi = 0.0, self.theta_total
        if hi - lo < 1e-12:
            return lo

        def _dist_sq(theta):
            dx = float(self._spl_x(theta)) - pos[0]
            dy = float(self._spl_y(theta)) - pos[1]
            dz = float(self._spl_z(theta)) - pos[2]
            return dx * dx + dy * dy + dz * dz

        pj = self.cfg["progress"]["projection"]
        result = minimize_scalar(_dist_sq, bounds=(lo, hi), method="bounded",
                                 options={"xatol": pj["xatol"], "maxiter": pj["maxiter"]})
        return float(result.x)

    def get_current_ref_array(self):
        """Per-stage path reference: theta_hat propagated through the horizon,
        p_ref and tangents from the spline, terminal reference, brake goal."""
        x13 = self._x13
        q_current_wxyz = np.array(x13[3:7])

        if self.ref_is_traj:
            # theta_hat: propagated at the progress target (capped by the surge
            # limit), independent of the solver's v_theta, clamped at the end.
            cfg = self.cfg
            theta_i = self.theta
            N_half = self.N_horizon // 2
            v_theta_max = cfg["bounds"]["surge"][1]
            v_lookahead = min(self._v_target, v_theta_max)
            v_near = v_lookahead
            v_far = v_lookahead
            for stage in range(self.N_horizon):
                v_stage = v_near if stage < N_half else v_far
                theta_i = min(theta_i + v_stage * self._dt, self.theta_total)
                self.path_theta_hat[stage] = theta_i

            # Cost tangent `lookahead_tangent.distance` ahead unless it points
            # backwards relative to the local one, or the add-on is off.
            la = cfg["addons"]["lookahead_tangent"]
            heading_offset = la["distance"]
            self.ref = np.zeros((self.N_horizon, self.nx + self.nu))
            for stage in range(self.N_horizon):
                p_ref, t_local, _ = self._get_path_geometry(self.path_theta_hat[stage])
                if la["enabled"]:
                    theta_ahead = min(self.path_theta_hat[stage] + heading_offset, self.theta_total)
                    _, t_ahead, _ = self._get_path_geometry(theta_ahead)
                    t_hat = t_ahead if np.dot(t_local, t_ahead) > 0.0 else t_local
                else:
                    t_hat = t_local
                self.ref[stage, :3] = p_ref
                self.path_t_hat[stage] = t_hat
                self.path_t_local[stage] = t_local
                # Reference quaternion from t_hat, for display only.
                yaw = np.arctan2(t_hat[1], t_hat[0])
                pitch = -np.arcsin(np.clip(t_hat[2], -1.0, 1.0))
                cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
                cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
                self.ref[stage, 3] = cy * cp
                self.ref[stage, 4] = -sy * sp
                self.ref[stage, 5] = cy * sp
                self.ref[stage, 6] = sy * cp

            theta_terminal = min(self.path_theta_hat[-1] + v_far * self._dt, self.theta_total)
            p_term, t_term_local, _ = self._get_path_geometry(theta_terminal)
            if la["enabled"]:
                theta_term_ahead = min(theta_terminal + heading_offset, self.theta_total)
                _, t_term_ahead, _ = self._get_path_geometry(theta_term_ahead)
                t_term = t_term_ahead if np.dot(t_term_local, t_term_ahead) > 0.0 else t_term_local
            else:
                t_term = t_term_local
            self._terminal_t_local = t_term_local

            self._terminal_ref = np.zeros(self.nx + self.nu)
            self._terminal_ref[:3] = p_term
            yaw_t = np.arctan2(t_term[1], t_term[0])
            pitch_t = -np.arcsin(np.clip(t_term[2], -1.0, 1.0))
            cy_t, sy_t = np.cos(yaw_t / 2), np.sin(yaw_t / 2)
            cp_t, sp_t = np.cos(pitch_t / 2), np.sin(pitch_t / 2)
            self._terminal_ref[3] = cy_t * cp_t
            self._terminal_ref[4] = -sy_t * sp_t
            self._terminal_ref[5] = cy_t * sp_t
            self._terminal_ref[6] = sy_t * cp_t

            self._enforce_reference_quaternion_continuity(q_current_wxyz)
            self._update_goal_pos_from_arc_length(np.array(x13[:3]))

            if self.arc_lengths is not None and self.theta_total > 0:
                self.traj_index = int(np.searchsorted(self.arc_lengths, self.theta, side="right") - 1)
                self.traj_index = np.clip(self.traj_index, 0, self.traj_len - 1)
            return

        # Waypoint mode: straight line from the current position to the waypoint.
        self.ref = np.zeros((self.N_horizon, self.nx + self.nu))
        self.ref[:, :] = self.wp_array
        wp_pos = self.wp_array[:3]
        diff = wp_pos - np.array(x13[:3])
        norm = np.linalg.norm(diff) + 1e-8
        t_hat = diff / norm
        self.path_t_hat[:] = t_hat
        self.path_t_local[:] = t_hat
        self._terminal_t_local = t_hat
        self.path_theta_hat[:] = 0.0
        self.theta_total = norm
        self._terminal_ref = self.wp_array.copy()
        self._terminal_ref[7:13] = 0.0
        self._enforce_reference_quaternion_continuity(q_current_wxyz)

    def _update_goal_pos_from_arc_length(self, p_current):
        """Brake-funnel goal: along the line to the last waypoint, at the
        remaining path length, so the funnel acts on path distance."""
        final_pos = self.trajectory[-1, :3]
        euclidean = np.linalg.norm(p_current - final_pos)
        arc = max(self.theta_total - self.theta, 0.0)
        if arc > euclidean and euclidean > 1e-3:
            direction = (final_pos - p_current) / euclidean
            self._goal_pos = p_current + direction * arc
        else:
            self._goal_pos = final_pos.copy()

    def _enforce_reference_quaternion_continuity(self, q_current_wxyz):
        if self.ref is None or self.ref.shape[0] == 0:
            return
        prev_q = self._normalize_quat_wxyz(q_current_wxyz)
        for i in range(self.ref.shape[0]):
            q_i = self._align_quat_hemisphere(self.ref[i, 3:7], prev_q)
            self.ref[i, 3:7] = q_i
            prev_q = q_i

    @staticmethod
    def _normalize_quat_wxyz(q):
        n = np.linalg.norm(q)
        if n < 1e-9:
            return np.array([1.0, 0.0, 0.0, 0.0])
        return q / n

    def _align_quat_hemisphere(self, q_wxyz, q_ref_wxyz):
        q = self._normalize_quat_wxyz(q_wxyz)
        q_ref = self._normalize_quat_wxyz(q_ref_wxyz)
        return -q if np.dot(q, q_ref) < 0.0 else q

    # ---- diagnostics ---------------------------------------------------------

    @staticmethod
    def _yaw_from_state_quat(q_wxyz):
        if np.any(np.isnan(q_wxyz)) or len(q_wxyz) < 4:
            return np.nan
        q_xyzw = [q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]]
        return R.from_quat(q_xyzw).as_euler("xyz")[2]

    def path_errors(self, x, ref, t_hat, theta_hat):
        """Contour vector and lag error of x against the linearised path."""
        theta_val = float(x[self.nmpc.N_PHYS_STATES]) if len(x) > self.nmpc.N_PHYS_STATES else 0.0
        path_pos = np.asarray(ref[:3], dtype=float) + t_hat * (theta_val - theta_hat)
        pos_diff = np.array(x[:3], dtype=float) - path_pos
        e_l_val = float(np.dot(pos_diff, t_hat))
        return pos_diff - e_l_val * t_hat, e_l_val

    def trace_row(self, t_rel, now, x_current, mpc_solution, solver_status, solve_time):
        """One trace row (strings, TRACE_HEADER order)."""
        r = self.ref[0, :] if (self.ref is not None and self.ref.shape[0] > 0) else None
        t_hat0 = self.path_t_hat[0] if self.path_t_hat is not None else (0.0, 0.0, 0.0)
        t_local0 = (self.path_t_local[0] if self.path_t_local is not None and len(self.path_t_local) > 0
                    else t_hat0)

        yaw_cur = self._yaw_from_state_quat(x_current[3:7])
        yaw_ref = self._yaw_from_state_quat(r[3:7]) if r is not None else float("nan")
        yaw_err = np.arctan2(np.sin(yaw_cur - yaw_ref), np.cos(yaw_cur - yaw_ref)) \
            if r is not None else float("nan")

        q = x_current[3:7]
        fwd_x = 1.0 - 2.0 * (q[2] ** 2 + q[3] ** 2)
        fwd_y = 2.0 * (q[1] * q[2] + q[0] * q[3])
        fwd_z = 2.0 * (q[1] * q[3] - q[0] * q[2])
        cos_align = float(fwd_x * t_hat0[0] + fwd_y * t_hat0[1] + fwd_z * t_hat0[2])

        if r is not None:
            e_c_vec, e_l = self.path_errors(x_current, r, t_hat0, self.path_theta_hat[0])
            e_c = float(np.linalg.norm(e_c_vec))
        else:
            e_c = e_l = float("nan")

        if mpc_solution is not None:
            v_theta_solver = float(mpc_solution[self.nmpc.N_PHYS_STATES + 1])
            cmd_stern, cmd_rudder = self.tv_map(mpc_solution[15], mpc_solution[16])
            cmd_rpm1 = float(mpc_solution[17])
            cmd_rpm2 = float(mpc_solution[18])
        else:
            v_theta_solver = float("nan")
            cmd_stern = cmd_rudder = cmd_rpm1 = cmd_rpm2 = float("nan")

        v_along = float(x_current[7]) * cos_align
        e_sync = v_theta_solver - v_along

        if r is not None:
            p_ref0 = np.asarray(r[:3], dtype=float)
            t_loc0 = np.asarray(t_local0, dtype=float)
            pos_diff0 = x_current[:3] - p_ref0
            e_l_loc0 = float(np.dot(pos_diff0, t_loc0))
            e_c_local0 = float(np.linalg.norm(pos_diff0 - e_l_loc0 * t_loc0))
        else:
            e_c_local0 = float("nan")

        try:
            if self.spl_eval_x is not None and self.spl_eval_x.size > 0:
                dx = self.spl_eval_x - x_current[0]
                dy = self.spl_eval_y - x_current[1]
                dz = self.spl_eval_z - x_current[2]
                path_dist_actual = float(np.sqrt((dx * dx + dy * dy + dz * dz).min()))
            else:
                path_dist_actual = float("nan")
        except Exception:
            path_dist_actual = float("nan")

        # Track h and its slack over the predicted horizon. Slack layout per
        # stage is [sbx(4) | sh(5)]; the track constraint's slack is index 7.
        track_h_max = track_su_max = theta_pred_minus_hat_max = float("nan")
        track_h_stage = track_su_stage = -1
        try:
            h_max, h_arg, su_max, su_arg, dt_max = -np.inf, -1, -np.inf, -1, 0.0
            for k in range(self.N_horizon + 1):
                xk = self.ocp_solver.get(k, "x")
                p_ref_k = self.ref[k, :3] if k < self.ref.shape[0] else self.ref[-1, :3]
                t_loc_k = self.path_t_local[k] if k < self.N_horizon else self._terminal_t_local
                diff_k = xk[:3] - np.asarray(p_ref_k, dtype=float)
                e_l_k = float(np.dot(diff_k, t_loc_k))
                e_c_k = diff_k - e_l_k * t_loc_k
                h_k = float(np.dot(e_c_k, e_c_k))
                if h_k > h_max:
                    h_max, h_arg = h_k, k
                theta_hat_k = self.path_theta_hat[k] if k < self.N_horizon else self.path_theta_hat[-1]
                dt_k = abs(float(xk[self.nmpc.N_PHYS_STATES]) - float(theta_hat_k))
                dt_max = max(dt_max, dt_k)
                try:
                    su_k = self.ocp_solver.get(k, "su")
                    if su_k is not None and len(su_k) > 7:
                        sk = float(su_k[7])
                        if sk > su_max:
                            su_max, su_arg = sk, k
                except Exception:
                    pass
            if h_max > -np.inf:
                track_h_max, track_h_stage = h_max, h_arg
            if su_max > -np.inf:
                track_su_max, track_su_stage = su_max, su_arg
            theta_pred_minus_hat_max = dt_max
        except Exception:
            pass

        status_str = ACADOS_STATUS.get(solver_status, f"UNKNOWN({solver_status})") \
            if solver_status is not None else "n/a"
        return [
            f"{t_rel:.4f}", f"{now:.4f}",
            status_str,
            f"{x_current[0]:.4f}", f"{x_current[1]:.4f}", f"{x_current[2]:.4f}",
            f"{q[0]:.6f}", f"{q[1]:.6f}", f"{q[2]:.6f}", f"{q[3]:.6f}",
            f"{np.rad2deg(yaw_cur):.3f}",
            f"{x_current[7]:.4f}", f"{x_current[8]:.4f}", f"{x_current[9]:.4f}",
            f"{x_current[10]:.4f}", f"{x_current[11]:.4f}", f"{x_current[12]:.4f}",
            f"{x_current[13]:.3f}", f"{x_current[14]:.3f}",
            f"{x_current[15]:.4f}", f"{x_current[16]:.4f}",
            f"{x_current[17]:.1f}", f"{x_current[18]:.1f}",
            f"{self.theta:.4f}", f"{self.v_theta:.4f}",
            f"{r[0]:.4f}" if r is not None else "nan",
            f"{r[1]:.4f}" if r is not None else "nan",
            f"{r[2]:.4f}" if r is not None else "nan",
            f"{np.rad2deg(yaw_ref):.3f}" if r is not None else "nan",
            f"{t_hat0[0]:+.4f}", f"{t_hat0[1]:+.4f}", f"{t_hat0[2]:+.4f}",
            f"{cos_align:+.4f}",
            f"{e_c:.4f}", f"{e_l:+.4f}", f"{e_sync:+.4f}",
            f"{np.rad2deg(yaw_err):+.3f}" if r is not None else "nan",
            f"{cmd_stern:+.4f}", f"{cmd_rudder:+.4f}",
            f"{cmd_rpm1:+.1f}", f"{cmd_rpm2:+.1f}",
            f"{solve_time:.5f}",
            int(self._depth_locked), int(self._wall_locked),
            int(self.traj_index), int(self.traj_len),
            f"{e_c_local0:.4f}",
            f"{path_dist_actual:.4f}",
            f"{track_h_max:.6f}", int(track_h_stage),
            f"{track_su_max:.6f}", int(track_su_stage),
            f"{theta_pred_minus_hat_max:.4f}",
            f"{t_local0[0]:+.4f}", f"{t_local0[1]:+.4f}", f"{t_local0[2]:+.4f}",
        ]

    def debug_text(self, x_current, mpc_solution=None, solver_status=None):
        """Reference vs state summary (the ROS debug_print_ref_state output)."""
        if self.ref is None or self.ref.shape[0] == 0:
            return "REF_STATE_DBG: no reference set"
        r = self.ref[0, :]
        yaw_ref = self._yaw_from_state_quat(r[3:7])
        yaw_cur = self._yaw_from_state_quat(x_current[3:7])
        yaw_err = np.arctan2(np.sin(yaw_cur - yaw_ref), np.cos(yaw_cur - yaw_ref))
        t_hat0 = self.path_t_hat[0]
        e_c_vec, e_l = self.path_errors(x_current, r, t_hat0, self.path_theta_hat[0])
        q = x_current[3:7]
        fwd_x = 1.0 - 2.0 * (q[2] ** 2 + q[3] ** 2)
        fwd_y = 2.0 * (q[1] * q[2] + q[0] * q[3])
        fwd_z = 2.0 * (q[1] * q[3] - q[0] * q[2])
        cos_align = float(fwd_x * t_hat0[0] + fwd_y * t_hat0[1] + fwd_z * t_hat0[2])
        v_theta_solver = (float(mpc_solution[self.nmpc.N_PHYS_STATES + 1])
                          if mpc_solution is not None else float("nan"))
        e_sync = v_theta_solver - float(x_current[7]) * cos_align
        lines = [
            "========== MPCC DEBUG ==========",
            f"  theta: {self.theta:.3f}/{self.theta_total:.3f}  traj_idx: {self.traj_index}/{self.traj_len}",
            f"  REF  pos=({r[0]:.3f}, {r[1]:.3f}, {r[2]:.3f})  yaw={np.rad2deg(yaw_ref):.1f} deg",
            f"  STATE pos=({x_current[0]:.3f}, {x_current[1]:.3f}, {x_current[2]:.3f})  yaw={np.rad2deg(yaw_cur):.1f} deg",
            f"  vel   u,v,w=({x_current[7]:.3f}, {x_current[8]:.3f}, {x_current[9]:.3f})",
            f"  act   stern={x_current[15]:.3f}  rudder={x_current[16]:.3f}  "
            f"rpm=({x_current[17]:.0f}, {x_current[18]:.0f})",
            f"  t_hat=({t_hat0[0]:+.3f}, {t_hat0[1]:+.3f}, {t_hat0[2]:+.3f})  cos_align={cos_align:+.3f}",
            f"  MPCC  e_c={np.linalg.norm(e_c_vec):.4f}  e_l={e_l:+.4f}  "
            f"e_sync={e_sync:+.4f}  yaw_err={np.rad2deg(yaw_err):+.1f} deg",
        ]
        if mpc_solution is not None:
            cmd_stern, cmd_rudder = self.tv_map(mpc_solution[15], mpc_solution[16])
            lines.append(f"  cmd   stern={cmd_stern:+.4f}  rudder={cmd_rudder:+.4f}  "
                         f"rpm=({mpc_solution[17]:+.0f}, {mpc_solution[18]:+.0f})")
        return "\n".join(lines)

    def spline_points(self):
        if self.spl_eval_x is None:
            return None
        return np.column_stack((self.spl_eval_x, self.spl_eval_y, self.spl_eval_z))
