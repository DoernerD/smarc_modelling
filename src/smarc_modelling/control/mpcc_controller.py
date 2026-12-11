"""MPCC path-following controller for SAM, without ROS.

The logic of sam_diving_controller's DiveControllerMPC: reference and tangent
construction, path projection, solver parameters and targets, the solve and
its failure handling (controller_base), the progress update, the completion
check and the actuator state handed to the solver. The ROS node wraps it
(message conversion, platform signs, publishing); the Python closed-loop
simulation (closed_loop_sim.py) drives it directly.

Conventions: state in the mocap frame, z down, body FRD (the model's).
Commands and feedback in model convention; platform signs are applied by the
caller.

    ctrl = MPCCController(cfg, walls=platform_walls, limits=platform)
    ctrl.set_path(waypoints)                 # (N, >=3) x, y, z [, qw, qx, qy, qz, ...]
    out = ctrl.step(x13, vbs_fb, lcg_fb)     # x13 = [x y z qw qx qy qz u v w p q r]
    out.command                              # what to publish (model convention, clipped);
                                             # cfg.failure.emergency on a failed tick
"""

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation as R

from smarc_modelling.control.control import NMPC
from smarc_modelling.control.controller_base import (
    ACADOS_STATUS, ACT_KEYS, ACTIVE, COMMON_TRACE_COLS, RESUMING, ControllerBase)
from smarc_modelling.control.mpcc_config import load_config

# Per-tick trace columns (same as the ROS controller's debug_trace_csv_path).
# vbs, lcg: actuator feedback. stern, rudder, rpm1, rpm2: the solver's stage-0
# actuator state. cmd_*: the solver's next command state (internal, before
# clipping, also on failed ticks). pub_*: what was published.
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
    "traj_idx", "traj_len",
    # Track-constraint diagnostics: what the tube sees (local tangent) vs the
    # true distance to the spline, worst stage over the horizon.
    "e_c_local",
    "path_dist_actual",
    "track_h_max", "track_h_stage",
    "track_su_max", "track_su_stage",
    "theta_pred_minus_hat_max",
    "t_local_x", "t_local_y", "t_local_z",
] + COMMON_TRACE_COLS


@dataclass
class StepResult:
    command: Optional[dict]          # what to publish, model convention, clipped (emergency on failure)
    status: int = -1                 # acados status of the tick's last solve (-1: no solve)
    emergency: bool = False          # True: command is cfg.failure.emergency (VBS 0)
    mpc_solution: Optional[np.ndarray] = None  # integrator next state
    x_current: Optional[np.ndarray] = None
    completed: bool = False
    traj_idx: int = 0                # progress index for the action server
    solve_time: float = 0.0
    info: str = ""                   # the per-tick NMPC INFO text
    timings: dict = field(default_factory=dict)
    trace_row: Optional[list] = None  # when step(trace_time=...) is given
    debug: Optional[str] = None       # when step(debug=True) and the solve succeeded
    ctrl_state: str = ACTIVE


class MPCCController(ControllerBase):
    nmpc_class = NMPC

    def __init__(self, cfg=None, walls=None, build=False, rate=0.1,
                 interpolators=("cubic", "cubic", "cubic"), ref_is_trajectory=True,
                 log: Callable[[str, str], None] = None, model_params=None, limits=None):
        """
        :param cfg: MPCC config dict (mpcc_config.load_config()); None = default
        :param walls: platform tank walls, for the position limits
        :param limits: platform dict (or {"limits": {...}}): hull half-length, pitch limit
        :param build: always regenerate and rebuild the solver
        :param rate: control period (s); the estimators and theta propagation use it
        :param interpolators: path interpolator per axis, "cubic" or "pchip"
        :param ref_is_trajectory: path following (True) or single-waypoint mode
        :param log: callback(level, message), level in info / warn / info_once
        :param model_params: the model's parameter set: None or "default"
            (sam_params.py), "sim" (vehicles/params/sam_sim.yaml) or a file
        """
        cfg = load_config() if cfg is None else cfg
        if limits is None and walls is not None:
            limits = {"walls": walls}
        ControllerBase.__init__(self, cfg, walls=walls, limits=limits, build=build, rate=rate, log=log,
                                model_params=model_params)
        self.ref_is_traj = ref_is_trajectory
        self._mpcc_x_interp, self._mpcc_y_interp, self._mpcc_z_interp = [k.lower() for k in interpolators]
        # Maps (stern, rudder) model angles to what the caller publishes; only
        # used for the trace's cmd_stern / cmd_rudder columns.
        self.tv_map = lambda stern, rudder: (stern, rudder)

        self.traj_len = 0
        self.traj_index = 0
        self.trajectory = None

        self._completion_debounce_count = 0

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

        self._spl_x = self._spl_y = self._spl_z = None
        self.spl_eval_x = self.spl_eval_y = self.spl_eval_z = None
        self.n_eval = 100

    # ---- inputs --------------------------------------------------------------

    def set_path(self, trajectory):
        """Load the path: (N, >=3) array, columns x, y, z [, qw, qx, qy, qz, u, v, w, p, q, r, ...]
        in the mocap frame (z down). Ignored once the controller is initialised
        (the ROS controller has always behaved this way)."""
        if self._initialized:
            return
        self.trajectory = np.array(trajectory, dtype=float)[:, :13]
        self.traj_len = self.trajectory.shape[0]
        if self.trajectory.shape[1] < 13:
            pad = np.zeros((self.traj_len, 13 - self.trajectory.shape[1]))
            self.trajectory = np.concatenate((self.trajectory, pad), axis=1)
        self._goal_pos = self.trajectory[-1, :3].copy()
        self._completion_debounce_count = 0
        self._compute_arc_lengths()
        # End of the spline (= last waypoint) and its unit tangent, for completion.
        self._end_point, self._end_tangent, _ = self._get_path_geometry(self.theta_total)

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
        """Solver state: physical(13), actuator commands(6), theta, v_theta,
        lagged actuator positions (see controller_base)."""
        x = np.zeros(self.nx)
        x[:13] = x13
        self.fill_actuators(x, vbs, lcg)
        x[self.nmpc.IDX_THETA] = self.theta
        x[self.nmpc.IDX_VTHETA] = self.v_theta
        return x

    # ---- one control tick ----------------------------------------------------

    def step(self, x13, vbs, lcg, trace_time=None, debug=False):
        """One control tick. x13: [x y z qw qx qy qz u v w p q r] (mocap, FRD);
        vbs, lcg: feedback in model convention.

        trace_time: callable returning (t, wall_time) for the trace row; the
        row is built after the solve and before the progress update. None = no
        trace row. debug: also return the reference-vs-state text."""
        t_loop_start = self._tick_t0 = self.now()
        self.tick += 1
        cfg = self.cfg
        x13 = np.asarray(x13, dtype=float)
        self._x13 = x13

        if not self._initialized:
            self.initialize_mpc(x13, vbs, lcg)

        x_current = self.get_state_array(x13, vbs, lcg)
        start_ref_time = self.now()
        self.get_current_ref_array()
        end_ref_time = self.now()
        np.set_printoptions(precision=3)

        if np.any(np.isnan(x_current)):
            nan_idx = np.where(np.isnan(x_current))[0]
            self._logwarn(f"NaN in x_current at indices {nan_idx} — publishing the emergency state")
            self.record_published(self.emergency)
            return StepResult(command=dict(self.emergency), emergency=True, x_current=x_current,
                              ctrl_state=self.ctrl_state)


        # Parameters and progress-speed targets per stage.
        self._set_stage_params_and_yref()
        p_terminal = self._terminal_params()
        self.ocp_solver.set(self.N_horizon, "p", p_terminal)
        yref_e = np.zeros(self.nmpc.n_terminal_cost)
        yref_e[4] = self._terminal_target()
        self.ocp_solver.cost_set(self.N_horizon, "yref", yref_e)

        def set_x0():
            self.ocp_solver.set(0, "lbx", x_current)
            self.ocp_solver.set(0, "ubx", x_current)
        set_x0()

        near_end = self.theta_total > 0 and self.theta >= self.theta_total - 1.0   # no kick in the last metre
        self.rpm_kick(needed=self.ref_is_traj and not near_end)
        start_time = self.now()
        status, ok = self.solve_with_failure_handling(x_current, set_x0)
        end_time = self.now()

        command, mpc_solution = self.command_from_solution(x_current)
        emergency = (not ok) or command is None
        published = dict(self.emergency) if emergency else self.publishable(command)
        simX = self.pred_mpc[0]

        dbg = None
        if debug and not emergency:
            dbg = self.debug_text(x_current, mpc_solution=mpc_solution, solver_status=status)
        row = None
        if trace_time is not None:
            t_rel, now = trace_time()
            row = self.trace_row(t_rel, now, x_current, mpc_solution, status, end_time - start_time,
                                 vbs, lcg) + self.common_trace(x_current, published, emergency, vbs, lcg,
                                                               None if emergency else command)

        self.record_published(published, None if emergency else command)
        self.delta_v_theta = self.simU[6]

        # Progress update (published solves only).
        start_theta_time = self.now()
        if not emergency and self.ref_is_traj and self.theta_total > 0:
            p_now = x_current[:3]
            pj = cfg["progress"]["projection"]
            search_window = max(pj["window_min"], self.v_theta * self._dt * pj["window_ticks"])
            theta_proj = self._project_onto_path(p_now, theta_hint=self.theta, window=search_window)
            theta_old = self.theta
            if cfg["addons"]["progress_ratchet"]["enabled"]:
                self.theta = np.clip(max(theta_proj, theta_old), 0.0, self.theta_total)
            else:
                self.theta = np.clip(theta_proj, 0.0, self.theta_total)
            v_theta_solver = float(mpc_solution[self.nmpc.IDX_VTHETA])
            if cfg["addons"]["progress_speed_floor"]["enabled"]:
                self.v_theta = max(v_theta_solver, cfg["addons"]["progress_speed_floor"]["value"])
            else:
                self.v_theta = v_theta_solver
        end_theta_time = self.now()
        theta_solver = float(self.ocp_solver.get(1, "x")[self.nmpc.IDX_THETA])

        # Completion (handoff 07): at the end of the path (progress at the
        # end, within completion.position of the end point along the end
        # tangent and completion.lateral across it), pointing along
        # the path's end tangent (within completion.heading_deg, 3-D angle of
        # the hull axis) and slow (|(u, v, w)| < completion.speed), for
        # `debounce` consecutive ticks. (Before: within 1 m of the last
        # waypoint and slow, which accepted a 90-degree turn 35 degrees done.)
        completed = False
        cc = cfg["completion"]
        traj_idx = self.traj_index
        if self.ref_is_traj and self.theta_total > 0:
            total_speed = float(np.linalg.norm(x_current[7:10]))
            rel = x_current[:3] - self._end_point
            d_to_final = float(np.linalg.norm(rel))
            # Along the end tangent (negative: short of the end) and across it.
            along = float(np.dot(rel, self._end_tangent))
            across = float(np.linalg.norm(rel - along * self._end_tangent))
            fwd = np.array(self.nmpc.forward_axis(x_current), dtype=float)
            ang = float(np.degrees(np.arccos(np.clip(np.dot(fwd, self._end_tangent), -1.0, 1.0))))
            self.end_errors = dict(dist=d_to_final, along=along, across=across, angle_deg=ang, speed=total_speed)
            at_end = (self.theta >= self.theta_total - 2.0 * cc["position"]
                      and abs(along) < cc["position"] and across < cc["lateral"])
            ok_end = (at_end and ang < cc["heading_deg"] and total_speed < cc["speed"]
                      and not emergency and self.ctrl_state == ACTIVE)
            self._completion_debounce_count = self._completion_debounce_count + 1 if ok_end else 0
            if at_end:
                traj_idx = max(0, self.traj_len - 1)
            if self._completion_debounce_count >= cc["debounce"]:
                self._loginfo_once("Trajectory complete — signalling COMPLETED")
                completed = True
                traj_idx = self.traj_len

        t_loop = self.now() - t_loop_start
        sol = mpc_solution if mpc_solution is not None else np.full(self.nx, np.nan)
        s = "\nNMPC INFO\n"
        s += f"NMPC solver status: {status} ({self.ctrl_state}{', EMERGENCY published' if emergency else ''})\n"
        s += f"MPC solve time: {end_time - start_time:.3f} s, \n"
        s += f"Ref loop time: {end_ref_time - start_ref_time:.3f} s\n"
        s += f"Theta loop time: {end_theta_time - start_theta_time:.3f} s\n"
        s += f"Loop time: {t_loop:.3f} s, dt: {self._dt:.3f} s\n"
        s += f"MPC pred: x: {simX[0]:.3f}, y: {simX[1]:.3f}, z: {simX[2]:.3f}\n"
        s += f"current state: x: {x_current[0]:.3f}, y: {x_current[1]:.3f}, z: {x_current[2]:.3f}\n"
        s += f"velocities: u: {x_current[7]:.3f}, v: {x_current[8]:.3f}, w: {x_current[9]:.3f}\n"
        s += f"refs: x: {self.ref[0, 0]:.3f}, y: {self.ref[0, 1]:.3f}, z: {self.ref[0, 2]:.3f}\n"
        s += (f"theta: {self.theta:.3f}/{self.theta_total:.3f} (solver: {theta_solver:.3f}), "
              f"v_theta: {self.v_theta:.3f} (solver: {sol[self.nmpc.IDX_VTHETA]:.3f}), "
              f"delta_v_theta: {self.delta_v_theta:.3f}\n")
        tr = self._terminal_ref[:3]
        s += f"traj idx: {self.traj_index}/{self.traj_len}, term_ref: ({tr[0]:.2f}, {tr[1]:.2f}, {tr[2]:.2f})\n"
        s += (f"published: vbs={published['vbs']:.2f} lcg={published['lcg']:.2f} "
              f"stern={published['stern']:.4f} rudder={published['rudder']:.4f} "
              f"rpm=({published['rpm1']:.0f}, {published['rpm2']:.0f}) "
              f"(feedback vbs={vbs:.1f}, lcg={lcg:.1f})\n")

        return StepResult(
            command=published, status=status, emergency=emergency, mpc_solution=mpc_solution,
            x_current=x_current, completed=completed, traj_idx=int(traj_idx),
            solve_time=end_time - start_time, info=s,
            timings=dict(ref=end_ref_time - start_ref_time, theta=end_theta_time - start_theta_time,
                         loop=t_loop),
            trace_row=row, debug=dbg, ctrl_state=self.ctrl_state,
        )

    # ---- solver inputs -------------------------------------------------------

    def _hull(self):
        return [self.nmpc.limits["hull_nose"], self.nmpc.limits["hull_tail"]]

    def _stage_params(self, stage):
        """Parameter vector of one stage (layout in control.NMPC)."""
        ref_row = self.ref[stage, :] if stage < self.ref.shape[0] else self.ref[-1, :]
        return np.r_[ref_row, self._goal_pos,
                     self.path_t_hat[stage], self.path_theta_hat[stage],
                     self.path_t_local[stage], self._hull()]

    def _terminal_params(self, terminal_ref=None):
        if terminal_ref is None:
            terminal_ref = getattr(self, '_terminal_ref', self.ref[-1, :])
        return np.r_[terminal_ref, self._goal_pos,
                     self.path_t_hat[-1], self.path_theta_hat[-1],
                     self._terminal_t_local, self._hull()]

    def _set_stage_params_and_yref(self):
        """Stage parameters, and the progress-speed target per stage: v_target,
        ramped down to the floor over the last `distance` of path when
        addons.end_speed_ramp is on."""
        for stage in range(self.N_horizon):
            self.ocp_solver.set(stage, "p", self._stage_params(stage))
            yref_k = np.zeros(self.nmpc.n_stage_cost)
            yref_k[4] = self._progress_target(self.path_theta_hat[stage])
            self.ocp_solver.cost_set(stage, "yref", yref_k)

    def _progress_target(self, theta_hat):
        """Progress-speed target at a stage whose reference sits at theta_hat.
        With addons.end_speed_ramp: v_target ramped down to its floor over the
        last `distance` of path. Without: v_target, and 0 once the reference
        has reached the end of the path (theta is bounded by the path length,
        so the vehicle is asked to stop there)."""
        if not (self.ref_is_traj and self.theta_total > 0):
            return self._v_target
        ramp = self.cfg["addons"]["end_speed_ramp"]
        remaining = max(self.theta_total - theta_hat, 0.0)
        if ramp["enabled"]:
            return max(ramp["floor"], self._v_target * (remaining / ramp["distance"]))
        return self._v_target if remaining > 1e-6 else 0.0

    def _terminal_target(self):
        if self.cfg["addons"]["end_speed_ramp"]["enabled"] or not self.ref_is_traj:
            return self.cfg["progress"]["terminal_v_theta"]
        th = getattr(self, "_terminal_theta", self.path_theta_hat[-1])
        return min(self.cfg["progress"]["terminal_v_theta"], self._progress_target(th))

    def _seed_stages(self, x0, target_pos):
        """Initial guess: positions interpolated toward target_pos, warm RPM,
        theta advancing at the initial progress speed."""
        cfg = self.cfg
        v_init = cfg["init"]["v_theta"]
        rpm_warm = self.to_solver(float(cfg["init"]["rpm_warm"]))
        for stage in range(self.N_horizon + 1):
            x_init = x0.copy()
            if target_pos is not None:
                t = stage / self.N_horizon
                x_init[:3] = x0[:3] + t * (target_pos - x0[:3])
            if stage > 0:
                x_init[17] = rpm_warm
                x_init[18] = rpm_warm
            x_init[self.nmpc.IDX_THETA] = min(self.theta + stage * self._dt * v_init, self.theta_total)
            x_init[self.nmpc.IDX_VTHETA] = v_init
            self.ocp_solver.set(stage, "x", x_init)
        u_init = np.zeros(self.nu)
        u_init[6] = cfg["init"]["delta_v_theta"]
        for stage in range(self.N_horizon):
            self.ocp_solver.set(stage, "u", u_init)

    def reseed(self, x_current):
        """Reset the solver and seed it from the measured state: theta
        re-projected near its last value, every stage at the measured state,
        parameters rewritten. Used by the heavy recovery and when resuming."""
        try:
            self.ocp_solver.reset()
        except Exception:
            pass
        if self.ref_is_traj and self.theta_total > 0:
            th = self._project_onto_path(x_current[:3], theta_hint=self.theta, window=2.0)
            if self.cfg["addons"]["progress_ratchet"]["enabled"]:
                th = max(th, self.theta)
            self.theta = float(np.clip(th, 0.0, self.theta_total))
            x_current[self.nmpc.IDX_THETA] = self.theta
        self.v_theta = self.cfg["init"]["v_theta"]
        x_current[self.nmpc.IDX_VTHETA] = self.v_theta
        self.get_current_ref_array()
        self._seed_stages(x_current, None)
        self._set_stage_params_and_yref()
        self.ocp_solver.set(self.N_horizon, "p", self._terminal_params())

    def initialize_mpc(self, x13, vbs, lcg):
        """Seed the solver: positions interpolated toward the first target,
        theta projected onto the path, a few warm-up solves."""
        cfg = self.cfg
        try:
            self.ocp_solver.reset()
        except Exception:
            pass
        self._x13 = np.asarray(x13, dtype=float)

        target_pos = None
        if self.ref_is_traj and self.trajectory is not None:
            target_pos = self.trajectory[0, :3]
        elif not self.ref_is_traj:
            target_pos = self.wp_array[:3]

        if self.ref_is_traj and self.theta_total > 0:
            self.theta = self._project_onto_path(self._x13[:3])
            self.theta = np.clip(self.theta, 0.0, self.theta_total)
            self._loginfo(f"Init theta projected to {self.theta:.3f}/{self.theta_total:.3f}")
        self.v_theta = cfg["init"]["v_theta"]
        x0 = self.get_state_array(x13, vbs, lcg)
        self._seed_stages(x0, target_pos)

        self.ocp_solver.set(0, "lbx", x0)
        self.ocp_solver.set(0, "ubx", x0)
        self.get_current_ref_array()
        self._set_stage_params_and_yref()
        # The warm-up uses the last stage's reference for the terminal stage.
        self.ocp_solver.set(self.N_horizon, "p", self._terminal_params(self.ref[-1, :]))
        yref_e = np.zeros(self.nmpc.n_terminal_cost)
        yref_e[4] = self._terminal_target()
        self.ocp_solver.cost_set(self.N_horizon, "yref", yref_e)
        if self.ref_is_traj and self.theta_total > 0:
            self.nmpc.set_theta_max(self.ocp_solver, self.theta_total)

        status = -1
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
            self._terminal_theta = theta_terminal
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

    def trace_row(self, t_rel, now, x_current, mpc_solution, solver_status, solve_time, vbs_fb, lcg_fb):
        """The path-mode trace columns (strings, TRACE_HEADER order up to the
        common columns)."""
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
            cmd_rpm1 = self.from_solver(mpc_solution[17])
            cmd_rpm2 = self.from_solver(mpc_solution[18])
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
        # stage is [sbx(N_SBX) | sh]; the track constraint's slack is N_SBX + IDX_TRACK.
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
                    i_tr = self.nmpc.N_SBX + self.nmpc.IDX_TRACK
                    if su_k is not None and len(su_k) > i_tr:
                        sk = float(su_k[i_tr])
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
            f"{vbs_fb:.3f}", f"{lcg_fb:.3f}",
            f"{x_current[15]:.4f}", f"{x_current[16]:.4f}",
            f"{self.from_solver(x_current[17]):.1f}", f"{self.from_solver(x_current[18]):.1f}",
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
            f"rpm=({self.from_solver(x_current[17]):.0f}, {self.from_solver(x_current[18]):.0f})",
            f"  t_hat=({t_hat0[0]:+.3f}, {t_hat0[1]:+.3f}, {t_hat0[2]:+.3f})  cos_align={cos_align:+.3f}",
            f"  MPCC  e_c={np.linalg.norm(e_c_vec):.4f}  e_l={e_l:+.4f}  "
            f"e_sync={e_sync:+.4f}  yaw_err={np.rad2deg(yaw_err):+.1f} deg",
        ]
        if mpc_solution is not None:
            cmd_stern, cmd_rudder = self.tv_map(mpc_solution[15], mpc_solution[16])
            lines.append(f"  cmd   stern={cmd_stern:+.4f}  rudder={cmd_rudder:+.4f}  "
                         f"rpm=({self.from_solver(mpc_solution[17]):+.0f}, {self.from_solver(mpc_solution[18]):+.0f})")
        return "\n".join(lines)

    def spline_points(self):
        if self.spl_eval_x is None:
            return None
        return np.column_stack((self.spl_eval_x, self.spl_eval_y, self.spl_eval_z))
