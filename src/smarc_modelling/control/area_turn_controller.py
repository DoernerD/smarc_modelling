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
import threading
import time

import numpy as np

from smarc_modelling.control.control import AreaTurnNMPC
from smarc_modelling.control.controller_base import ACTIVE, ControllerBase
from smarc_modelling.control.mpcc_config import load_config
from smarc_modelling.control.mpcc_controller import TRACE_HEADER, StepResult


class ShiftedPlanWorker:
    """Runs the stall watchdog's extra solves on a second solver instance in
    a background thread, so the control tick never waits for them (handoff
    07; before, they ran inside the tick and took 120-180 ms against a 100 ms
    period). One job at a time: submit() refuses while busy. A result is
    taken by the controller on a later tick."""

    def __init__(self, solver, N):
        self.S, self.N = solver, N
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._job = None
        self._result = None
        self._wake = threading.Event()
        self.busy = False
        self.jobs = 0
        self.wall = []                     # wall time per job (s)
        threading.Thread(target=self._loop, daemon=True, name="stall-watchdog").start()

    def submit(self, job):
        with self._lock:
            if self.busy:
                return False
            self.busy = True
            self._done.clear()
            self._job = job
        self._wake.set()
        return True

    def take(self, wait=False):
        """The finished result (or None); wait=True blocks until a running job ends."""
        if wait and self.busy:
            self._done.wait()
        with self._lock:
            r, self._result = self._result, None
        return r

    def _loop(self):
        while True:
            self._wake.wait()
            self._wake.clear()
            job = self._job
            t0 = time.perf_counter()
            try:
                res = self._solve(job)
            except Exception as exc:          # never take the controller down
                res = dict(job, status=-2, cost=float("inf"), error=str(exc))
            self.wall.append(time.perf_counter() - t0)
            with self._lock:
                self._result = res
                self.busy = False
                self.jobs += 1
            self._done.set()

    def _solve(self, job):
        S, N = self.S, self.N
        p, x0 = job["p"], job["x0"]
        for k in range(N):
            S.set(k, "p", p)
            S.cost_set(k, "yref", job["yref"][k])
        S.set(N, "p", p)
        S.cost_set(N, "yref", job["yref"][N])
        S.set(0, "lbx", x0)
        S.set(0, "ubx", x0)
        for k in range(N + 1):
            S.set(k, "x", job["X0"][k])
        for k in range(N):
            S.set(k, "u", job["U0"][k])
        S.set(0, "x", x0)
        status = -1
        for _ in range(job["solves"]):
            status = S.solve()
        ok = status == 0
        return dict(tick=job["tick"], gen=job["gen"], shift=job["shift"], cost_a=job["cost_a"], status=status,
                    cost=float(S.get_cost()) if ok else float("inf"),
                    X=[S.get(k, "x") for k in range(N + 1)] if ok else None,
                    U=[S.get(k, "u") for k in range(N)] if ok else None)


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
        self._theta_hist = []        # (tick, theta) for the stall watchdog
        self.stall_switches = 0
        self.stall_jobs = 0
        # Stall watchdog off the control tick: a second solver in a thread.
        # watchdog_blocking (set by the Python sim): take a job's result on the
        # next tick, waiting for it if needed, so runs are reproducible; the
        # ROS node takes it on the first tick after it is ready.
        self.watchdog_blocking = False
        self._wd = None
        if (cfg.get("stall") or {}).get("enabled", False):
            self._wd = ShiftedPlanWorker(self.nmpc.load_solver_copy(), self.N_horizon)
        self._gen = 0                # bumped on every re-seed: a pending watchdog result is then stale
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

    def _yrefs(self):
        targets = self._targets()
        out = []
        for k in range(self.N_horizon):
            y = np.zeros(self.nmpc.n_stage_cost)
            y[1] = targets[k]
            out.append(y)
        ye = np.zeros(self.nmpc.n_terminal_cost)
        ye[1] = targets[-1]
        return out + [ye]

    def _set_params_and_yref(self):
        p = self._params()
        yrefs = self._yrefs()
        self._cur_p, self._cur_yref = p, yrefs
        for k in range(self.N_horizon):
            self.ocp_solver.set(k, "p", p)
            self.ocp_solver.cost_set(k, "yref", yrefs[k])
        self.ocp_solver.set(self.N_horizon, "p", p)
        self.ocp_solver.cost_set(self.N_horizon, "yref", yrefs[self.N_horizon])

    def get_state_array(self, x13, vbs, lcg):
        x = np.zeros(self.nx)
        x[:13] = x13
        self.fill_actuators(x, vbs, lcg)
        x[self.nmpc.IDX_THETA] = self.theta
        x[self.nmpc.IDX_VTHETA] = min(max(self.v_theta, 0.0), self.nmpc.v_theta_max(self.cfg))
        return x

    def _seed(self, x0):
        rpm_warm = self.to_solver(float(self.cfg["init"]["rpm_warm"]))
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
        self._gen += 1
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
        t0 = self._tick_t0 = self.now()
        self._wd_event = 0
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
        self._wd_event = self._take_shifted()
        ts = self.now()
        X_prev = [self.ocp_solver.get(k, "x") for k in range(self.N_horizon + 1)]
        U_prev = [self.ocp_solver.get(k, "u") for k in range(self.N_horizon)]
        status, ok = self.solve_with_failure_handling(x_current, set_x0)
        te = self.now()
        if ok and status == 0 and self._stalled():
            if self._submit_shifted(X_prev, U_prev, x_current):
                self._wd_event = 1
        command, sol = self.command_from_solution(x_current)
        emergency = (not ok) or command is None
        published = dict(self.emergency) if emergency else self.publishable(command)
        row = None
        if trace_time is not None:
            t_rel, now = trace_time()
            row = self.trace_row(t_rel, now, x_current, sol, status, te - ts, vbs, lcg) \
                + self.common_trace(x_current, published, emergency, vbs, lcg, None if emergency else command)
        self.record_published(published, None if emergency else command)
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

    # ---- stall watchdog --------------------------------------------------------------

    def _stalled(self):
        """True every check_every_s while the turn has advanced less than
        min_progress_deg over the last window_s (and is not done)."""
        sc = self.cfg.get("stall") or {}
        if not sc.get("enabled", False):
            return False
        per_s = 1.0 / self._dt                         # ticks per second (control period)
        self._theta_hist.append((self.tick, self.theta))
        win = int(float(sc["window_s"]) * per_s)
        while self._theta_hist and self._theta_hist[0][0] < self.tick - win:
            self._theta_hist.pop(0)
        if self._theta_hist[0][0] > self.tick - win + 1:
            return False                                  # window not full yet
        if abs(self.turned - self.total) < math.radians(self.cfg["completion"]["heading_tol_deg"]):
            return False
        if self.tick % max(1, int(float(sc["check_every_s"]) * per_s)):
            return False
        return abs(self.theta - self._theta_hist[0][1]) < math.radians(float(sc["min_progress_deg"]))

    def _submit_shifted(self, X_prev, U_prev, x_current):
        """Hand the watchdog worker this tick's problem with the previous plan
        advanced by a number of stages (the next entry of shift_stages,
        cycling) as the warm start; it solves `solves` times. The stall this
        addresses: a local optimum in which the plan's next manoeuvre
        (typically a reversal) always starts a few stages ahead, so the first
        control never changes; starting it now is cheaper (cost ~1010 vs ~1074
        at the handoff-06 R1.5 stall) but in another basin that the
        warm-started RTI iteration does not reach. Returns False if the
        worker is still busy."""
        if self._wd is None or self._wd.busy:
            return False
        sc = self.cfg["stall"]
        N = self.N_horizon
        shifts = sc["shift_stages"]
        shifts = [int(v) for v in (shifts if isinstance(shifts, (list, tuple)) else [shifts])]
        self._shift_i = getattr(self, "_shift_i", -1) + 1
        sh = shifts[self._shift_i % len(shifts)]
        job = dict(tick=self.tick, gen=self._gen, shift=sh, cost_a=float(self.ocp_solver.get_cost()),
                   solves=int(sc["solves"]), x0=np.array(x_current, float), p=np.array(self._cur_p, float),
                   yref=[np.array(y) for y in self._cur_yref],
                   X0=[np.array(X_prev[min(k + sh, N)]) for k in range(N + 1)],
                   U0=[np.array(U_prev[min(k + sh, N - 1)]) for k in range(N)])
        if self._wd.submit(job):
            self.stall_jobs += 1
            return True
        return False

    def _take_shifted(self):
        """Before this tick's solve: if the worker has finished and its plan
        cost less than the normal solve of the same tick, make it the warm
        start. Returns the trace's watchdog event (0 nothing, 2 switched,
        3 not better or stale)."""
        if self._wd is None:
            return 0
        r = self._wd.take(wait=self.watchdog_blocking)
        if r is None:
            return 0
        if r["gen"] != self._gen or self.ctrl_state != ACTIVE or r["X"] is None or not r["cost"] < r["cost_a"]:
            return 3
        S, N = self.ocp_solver, self.N_horizon
        for k in range(N + 1):
            S.set(k, "x", r["X"][k])
        for k in range(N):
            S.set(k, "u", r["U"][k])
        self.stall_switches += 1
        self._theta_hist.clear()
        sc = self.cfg["stall"]
        self._loginfo(f"Stall watchdog: turn advanced < {sc['min_progress_deg']} deg in {sc['window_s']} s; "
                      f"plan shifted by {r['shift']} (tick {r['tick']}) cost {r['cost']:.1f} < {r['cost_a']:.1f}, "
                      f"switching at tick {self.tick}")
        return 2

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
            "stern": x[15], "rudder": x[16], "rpm1": self.from_solver(x[17]), "rpm2": self.from_solver(x[18]),
            "theta": self.theta, "v_theta": self.v_theta,
            "ref_x": self.centre[0], "ref_y": self.centre[1], "ref_z": self.z_ref,
            "ref_yaw_deg": math.degrees(psi_ref), "yaw_err_deg": math.degrees(err),
            "cmd_stern": cmd[15], "cmd_rudder": cmd[16], "cmd_rpm1": self.from_solver(cmd[17]),
            "cmd_rpm2": self.from_solver(cmd[18]),
            "solve_time_s": f"{solve_time:.5f}",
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

    # ---- diagnostics ---------------------------------------------------------------

    def diagnose(self):
        """Break the current solution down: cost of each residual summed over
        the horizon (0.5 * w * r^2, the acados NONLINEAR_LS convention), the
        slack of each soft constraint (summed over stages, with its cost
        z*s + 0.5*Z*s^2) and the constraint values at stages 1 and N. For
        explaining what the solver trades off (e.g. at a stall)."""
        fy, fye, fh = self.nmpc.diagnostic_functions()
        names, names_e = self.nmpc.residual_names()
        N = self.N_horizon
        p = self._params()
        w = np.r_[self.nmpc.stage_weights(self.cfg),
                  [float(self.cfg["rate_weights"][k]) for k in
                   ("vbs", "lcg", "stern", "rudder", "rpm1", "rpm2", "delta_v_theta")]]
        w_e = np.array(self.nmpc.terminal_weights(self.cfg))
        cost = dict.fromkeys(names + ["terminal_heave"], 0.0)
        xs = [np.asarray(self.ocp_solver.get(k, "x")) for k in range(N + 1)]
        us = [np.asarray(self.ocp_solver.get(k, "u")) for k in range(N)]
        for k in range(N):
            yref = np.asarray(self.ocp_solver.cost_get(k, "yref")) if hasattr(self.ocp_solver, "cost_get") else None
            y = np.asarray(fy(xs[k], us[k], p)).ravel()
            if yref is None:
                yref = np.zeros_like(y)
                yref[1] = self._targets()[k]
            r = y - yref
            for i, n in enumerate(names):
                cost[n] += 0.5 * w[i] * r[i] ** 2
        ye = np.asarray(fye(xs[N], p)).ravel()
        ye[1] -= self._targets()[-1]
        for i, n in enumerate(names_e):
            cost[n] += 0.5 * w_e[i] * ye[i] ** 2
        # Slacks: order = soft state bounds (pos x, y, z, surge), then h.
        order = ["box_x", "box_y", "box_z", "surge"] + list(self.nmpc.H_NAMES)
        Z, z = self.nmpc.slack_penalties(self.cfg)
        slack = {n: {"sum_l": 0.0, "sum_u": 0.0, "cost": 0.0, "stages": 0} for n in order}
        for k in range(1, N + 1):
            sl = np.asarray(self.ocp_solver.get(k, "sl")).ravel()
            su = np.asarray(self.ocp_solver.get(k, "su")).ravel()
            for i, n in enumerate(order):
                s = slack[n]
                s["sum_l"] += float(sl[i])
                s["sum_u"] += float(su[i])
                s["cost"] += float(z[i] * (sl[i] + su[i]) + 0.5 * Z[i] * (sl[i] ** 2 + su[i] ** 2))
                s["stages"] += int(max(sl[i], su[i]) > 1e-6)
        lh, uh = self.nmpc.h_bounds(self.cfg)
        h1 = np.asarray(fh(xs[1], p)).ravel()
        hN = np.asarray(fh(xs[N], p)).ravel()
        cons = {n: {"lh": float(lh[i]), "uh": float(uh[i]), "h1": float(h1[i]), "hN": float(hN[i]),
                    "active_stages": int(sum(1 for k in range(1, N + 1)
                                             if min(np.asarray(fh(xs[k], p)).ravel()[i] - lh[i],
                                                    uh[i] - np.asarray(fh(xs[k], p)).ravel()[i]) < 1e-3 * max(1.0, abs(uh[i]))))}
                for i, n in enumerate(self.nmpc.H_NAMES)}
        pred = {"theta_deg": [math.degrees(x[self.nmpc.IDX_THETA]) for x in xs[::10]],
                "yaw_deg": [math.degrees(yaw_of(x[3:7])) for x in xs[::10]],
                "u": [float(x[7]) for x in xs[::10]], "r": [float(x[12]) for x in xs[::10]],
                "rpm1": [self.from_solver(x[17]) for x in xs[::10]], "rudder": [float(x[16]) for x in xs[::10]]}
        return {"turned_deg": math.degrees(self.turned), "cost": cost,
                "cost_total_residual": float(sum(cost.values())),
                "cost_total_slack": float(sum(s["cost"] for s in slack.values())),
                "slack": {n: s for n, s in slack.items() if s["stages"]},
                "constraints": cons, "prediction_every_10": pred}
