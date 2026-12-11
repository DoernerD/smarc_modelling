"""What the path-following and area-turn controllers share: the model and the
solver, the actuator state handed to the solver, the published command (clipped
to the actuator limits), the failure and resume behaviour, and the common trace
columns.

Actuator state. For every actuator the controller remembers the command it
last published (model convention, clipped). The solver's x0 holds, per
actuator, the command state x[13 + i] and, if the actuator's lag is modelled
(sam_actuators, tau > 0), its position state. Positions come from feedback
(VBS, LCG) or from an estimate that runs the actuator law on the published
commands (thrust vector, RPM: no feedback). Without a lag, the command state
is the position itself.

Named actuator states (model convention). `neutral` (cfg.neutral, VBS 50):
idle before the mission starts, the vehicle holds its depth; the controller
never publishes it itself, the ROS wrapper sends it until the trigger.
`emergency` (cfg.failure.emergency, VBS 0): on solver failure, the vehicle
floats up.

Propellers. The solver's propeller commands are in n2 units (s = n|n| /
sam_actuators.N2_SCALE_RPM; thrust is linear in s). ThrusterMap turns the
request into the published RPM, per propeller with that propeller's deadband
(platform thruster_deadband_rpm): outside it the request itself, inside it
pulses at the deadband edge whose average equals the request. The solver's
stage-0 propeller state is the last request (what the vehicle gets on
average), not the pulse being published.

Failure and resume. A tick whose solve fails after the light and heavy
recovery publishes the emergency state. The controller is then RESUMING:
every tick it solves (re-seeded from the measured state after any failure),
keeps publishing the emergency state, and returns to ACTIVE only after
failure.resume_successes consecutive successful solves.
"""

import math
import time

import numpy as np

from smarc_modelling.vehicles import sam_actuators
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
ACT_KEYS = sam_actuators.ACT_KEYS
ACTIVE, RESUMING = "ACTIVE", "RESUMING"

# Trace columns written by both modes, after each mode's own columns.
COMMON_TRACE_COLS = (
    ["mode", "ctrl_state", "emergency", "resume_count", "fail_count"]
    + [f"pub_{k}" for k in ACT_KEYS]                  # published command, model convention
    + ["vbs_fb", "lcg_fb"]                            # actuator feedback, model convention
    + [f"x0_{k}" for k in ACT_KEYS]                   # solver's command state at stage 0
    + [f"x0_pos_{k}" for k in ACT_KEYS]               # solver's actuator position at stage 0
    + ["nose_x", "nose_y", "nose_z", "tail_x", "tail_y", "tail_z", "wall_clear"]
    + ["req_rpm1", "req_rpm2"]                       # propeller request before the deadband map
    + ["tick_s", "watchdog"]                         # step() time up to the trace row; stall watchdog event
)                                                    # (1 job submitted, 2 switched to its plan, 3 rejected)
RPM_KEYS = ("rpm1", "rpm2")
rpm_to_n2, n2_to_rpm = sam_actuators.rpm_to_n2, sam_actuators.n2_to_rpm


def controller_params(cfg, model_params=None):
    """The controller model's SAMParams: the parameter set, with the
    propeller input of the mode's ocp.thrust_input ("n2": n|n| / 500, or
    "rpm"; the plants keep rpm)."""
    p = load_params(model_params)
    p.numerics.thrust_input = str(cfg["ocp"].get("thrust_input", "n2"))
    return p


class ThrusterMap:
    """One propeller: solver request (n2 units) -> published RPM.

    deadband_rpm 0 (or mode "off"): the request as RPM. Otherwise a request at
    or above deadband + on_margin_rpm is published as is, and a smaller one by
    first-order sigma-delta modulation between 0 and +-(deadband +
    on_margin_rpm): the accumulated n|n| error decides each tick, so the
    average thrust equals the request; an output level (zero, forward,
    reverse) is held for at least min_dwell_ticks before it may change
    (chatter guard; the error keeps accumulating meanwhile, so the average is
    still met). The published value is never inside the deadband."""

    def __init__(self, deadband_rpm, mode="sigma_delta", on_margin_rpm=10.0, min_dwell_ticks=3):
        self.db = max(0.0, float(deadband_rpm or 0.0))
        if mode not in ("sigma_delta", "off"):
            raise ValueError(f"thrusters.deadband_mode {mode!r}: sigma_delta | off")
        self.active = self.db > 0.0 and mode == "sigma_delta"
        self.on_rpm = self.db + float(on_margin_rpm)
        self.s_on = rpm_to_n2(self.on_rpm)
        self.dwell = max(0, int(min_dwell_ticks))
        self.reset()

    def reset(self):
        self.err = 0.0
        self.out = 0.0
        self.since = 10 ** 9      # ticks since the output level last changed
        self.pulses = 0           # ticks published as a pulse
        self.prev_sgn = 0         # direction of the last request inside the deadband

    @staticmethod
    def _level(rpm):
        return 0 if abs(rpm) < 0.5 else (1 if rpm > 0 else -1)

    def __call__(self, s_req):
        s_req = float(s_req)
        rpm_req = n2_to_rpm(s_req)
        if not self.active or abs(rpm_req) >= self.on_rpm:
            out = rpm_req
            self.err = 0.0
        else:
            sgn = (s_req > 0) - (s_req < 0)
            if sgn != self.prev_sgn:
                self.err = 0.0                      # no request, or it changed direction: forget the old error
            self.prev_sgn = sgn
            v = s_req + self.err
            # Pulse only in the request's own direction (never reverse to pay back an overshoot).
            out = math.copysign(self.on_rpm, s_req) if sgn and sgn * v >= 0.5 * self.s_on else 0.0
            if self._level(out) != self._level(self.out) and self.since < self.dwell:
                out = math.copysign(self.on_rpm, self.out) if self._level(self.out) else 0.0
            lim = (self.dwell + 1) * self.s_on
            self.err = min(max(v - rpm_to_n2(out), -lim), lim)
            if out != 0.0:
                self.pulses += 1
        self.since = 0 if self._level(out) != self._level(self.out) else self.since + 1
        self.out = out
        return out


def _noop_log(level, msg):
    pass


class ControllerBase:
    nmpc_class = None  # set by the mode

    def __init__(self, cfg, walls=None, limits=None, build=False, rate=0.1, log=None, model_params=None):
        self.cfg = cfg
        self._dt = rate
        self._log = log or _noop_log
        self.walls = walls
        self.model_params = model_params or "default"
        self.params = controller_params(cfg, model_params)
        sam = SAM_casadi(dt=self._dt, params=self.params)
        self.N_horizon = int(cfg["ocp"]["horizon"])
        self.mpc_rate = float(cfg["ocp"]["step"])
        self.nmpc = self.nmpc_class(sam, self.mpc_rate, self.N_horizon, update_solver_settings=build,
                                    config=cfg, walls=walls, limits=limits, control_period=rate)
        self.nx = self.nmpc.nx
        self.nu = self.nmpc.nu
        self.simU = np.zeros(self.nu)
        self.pred_mpc = []
        self.ocp_solver, self.integrator = self.nmpc.setup()
        self.laws = self.nmpc.act_laws
        self.lag_keys = self.nmpc.lag_keys
        b = cfg["bounds"]
        tv = np.deg2rad(float(b["thrust_vector_deg"]))
        self.act_limits = {"vbs": tuple(b["vbs"]), "lcg": tuple(b["lcg"]), "stern": (-tv, tv),
                           "rudder": (-tv, tv), "rpm1": tuple(b["rpm"]), "rpm2": tuple(b["rpm"])}
        self.neutral = self.clip_command(dict(cfg["neutral"]))
        self.emergency = self.clip_command(dict(cfg["failure"]["emergency"]))
        # Propellers: per-propeller deadband from the platform, request -> RPM map.
        th = cfg["thrusters"]
        db = dict((limits or {}).get("thruster_deadband_rpm") or {})
        self.deadband_rpm = {k: float(db.get(k, 0.0) or 0.0) for k in RPM_KEYS}
        dwell = int(round(float(th["min_dwell_s"]) / self._dt))
        self.thruster_map = {k: ThrusterMap(self.deadband_rpm[k], th["deadband_mode"], th["on_margin_rpm"], dwell)
                             for k in RPM_KEYS}
        self.req_rpm = {k: 0.0 for k in RPM_KEYS}   # last propeller request (rpm, before the map)
        # Last published command and the actuator position estimates (no
        # feedback). Before the first tick the vehicle is idle in neutral.
        self.cmd_pub = dict(self.neutral)
        self.pos_hat = {k: self.neutral[k] for k in ACT_KEYS}
        self._have_cmd = False
        self.ctrl_state = ACTIVE
        self.resume_count = 0
        self.fail_count = 0
        self._need_reseed = False
        self._initialized = False
        self._once = set()
        # Test hook: callable(tick) -> True forces every solve of that tick to fail.
        self.fail_injector = None
        self.tick = 0

    # ---- logging ---------------------------------------------------------------

    def _loginfo(self, s):
        self._log("info", s)

    def _logwarn(self, s):
        self._log("warn", s)

    def _loginfo_once(self, s):
        self._log("info_once", s)

    @property
    def initialized(self):
        return self._initialized

    # Propeller units of the solver (ocp.thrust_input): "n2" (n|n| / 500) or "rpm".
    def to_solver(self, rpm):
        return rpm_to_n2(rpm) if self.params.numerics.thrust_input == "n2" else rpm

    def from_solver(self, v):
        return n2_to_rpm(v) if self.params.numerics.thrust_input == "n2" else v

    # ---- actuators -------------------------------------------------------------

    def clip_command(self, cmd):
        """Command (model convention) clipped to the actuator limits."""
        return {k: float(np.clip(float(cmd[k]), *self.act_limits[k])) for k in ACT_KEYS}

    def actuator_state(self, vbs_fb, lcg_fb):
        """(commands[6], positions{key: value}) for the solver's x0."""
        if not self._have_cmd:
            # Nothing published yet: take the VBS and LCG commands as their positions.
            self.cmd_pub.update(vbs=float(vbs_fb), lcg=float(lcg_fb))
            self._have_cmd = True
        pos = dict(self.pos_hat)
        pos["vbs"], pos["lcg"] = float(vbs_fb), float(lcg_fb)
        cmds = np.array([self.to_solver(self.req_rpm[k]) if k in RPM_KEYS
                         else (self.cmd_pub[k] if k in self.lag_keys else pos[k]) for k in ACT_KEYS])
        return cmds, pos

    def fill_actuators(self, x, vbs_fb, lcg_fb):
        cmds, pos = self.actuator_state(vbs_fb, lcg_fb)
        x[13:19] = cmds
        for k in self.lag_keys:
            x[self.nmpc.idx_lag[k]] = self.to_solver(pos[k]) if k in RPM_KEYS else pos[k]
        self._x0_pos = pos
        return x

    def publishable(self, request):
        """The command to publish for a request: the propellers through their maps."""
        out = dict(request)
        for k in RPM_KEYS:
            out[k] = self.thruster_map[k](rpm_to_n2(request[k]))  # the map works in n2 units
        return out

    def record_published(self, cmd, request=None):
        """Remember what was published (and the propeller request behind it;
        None = no request this tick, e.g. the emergency state: the maps are
        reset) and advance the estimates of the actuators without feedback by
        one control period."""
        if request is None:
            for k in RPM_KEYS:
                self.thruster_map[k].reset()
                self.req_rpm[k] = float(cmd[k])
        else:
            for k in RPM_KEYS:
                self.req_rpm[k] = float(request[k])
        for k in ACT_KEYS:
            self.cmd_pub[k] = float(cmd[k])
            if k in ("vbs", "lcg"):
                continue
            tau, rate = self.laws[k]
            self.pos_hat[k] = float(sam_actuators.step(self.pos_hat[k], cmd[k], tau, rate, self._dt))

    # ---- solve with failure handling ---------------------------------------------

    def _solve(self):
        status = self.ocp_solver.solve()
        if self.fail_injector is not None and self.fail_injector(self.tick):
            status = 4
        return status

    def reseed(self, x_current):
        """Mode-specific: reset the solver and seed every stage from the measured state."""
        raise NotImplementedError

    def rpm_kick(self, needed=True):
        """Thrust goes with rpm*|rpm| in the model, so a horizon whose RPM is
        zero everywhere has zero thrust gradient: a stationary point the SQP
        cannot leave (seen: vehicle at rest with rpm 0 for the rest of a run).
        When the previous solution's RPM is below init.rpm_kick_below on every
        stage and the task is not done, seed stages 1..N with init.rpm_warm."""
        kick = self.cfg["init"].get("rpm_kick_below", 0.0)
        if not needed or not kick or not self.pred_mpc:
            return False
        if max(max(abs(x[17]), abs(x[18])) for x in self.pred_mpc) >= self.to_solver(kick):
            return False
        rpm = self.to_solver(float(self.cfg["init"]["rpm_warm"]))
        for k in range(1, self.N_horizon + 1):
            xk = self.ocp_solver.get(k, "x")
            xk[17] = xk[18] = rpm
            self.ocp_solver.set(k, "x", xk)
        self.kicks = getattr(self, "kicks", 0) + 1
        return True

    def solve_with_failure_handling(self, x_current, set_x0):
        """Run this tick's solves. Returns (status, publish_ok)."""
        cfg = self.cfg
        if self.ctrl_state == RESUMING:
            if self._need_reseed:
                self.reseed(x_current)
                set_x0()
                self._need_reseed = False
            status = -1
            for _ in range(int(cfg["failure"]["resume_solves_per_tick"])):
                status = self._solve()
                if status == 0:
                    break
            if status == 0:
                self.resume_count += 1
                if self.resume_count >= int(cfg["failure"]["resume_successes"]):
                    self.ctrl_state = ACTIVE
                    self._loginfo(f"Resumed after {self.resume_count} consecutive successful solves")
                    return status, True
            else:
                self.fail_count += 1
                self.resume_count = 0
                self._need_reseed = True
            return status, False

        status = self._solve()
        if status != 0:
            self._logwarn(f"Solver failed: {ACADOS_STATUS.get(status, status)} | {self.fail_context(x_current)}")
            for attempt in range(cfg["recovery"]["light_solves"]):
                status = self._solve()
                if status == 0:
                    self._loginfo(f"Light recovery after {attempt + 1} extra iterations")
                    break
            if status != 0:
                self._logwarn("Light recovery failed, performing full reset")
                self.reseed(x_current)
                set_x0()
                for attempt in range(cfg["recovery"]["heavy_solves"]):
                    status = self._solve()
                    if status == 0:
                        self._loginfo(f"Heavy recovery after {attempt + 1} re-solves")
                        break
                # A reseeded solve is the first RTI iterate from a cold guess:
                # it does not hand control back. Emergency on this tick; resume
                # after resume_successes consecutive good solves (this one
                # counts as the first).
                self.fail_count += 1
                self.ctrl_state = RESUMING
                self.resume_count = 1 if status == 0 else 0
                self._need_reseed = status != 0
                return status, False
        if status != 0:
            self.fail_count += 1
            self.ctrl_state = RESUMING
            self.resume_count = 0
            self._need_reseed = True
            self._logwarn("Recovery failed — publishing the emergency state until the solver recovers")
            return status, False
        return status, True

    def fail_context(self, x):
        qn = np.linalg.norm(x[3:7])
        return (f"pos=({x[0]:.2f},{x[1]:.2f},{x[2]:.2f}) vel=({x[7]:.3f},{x[8]:.3f},{x[9]:.3f}) "
                f"qnorm={qn:.4f} cmd vbs/lcg=({x[13]:.1f},{x[14]:.1f}) "
                f"rpm=({self.from_solver(x[17]):.0f},{self.from_solver(x[18]):.0f}) "
                f"tv=({x[15]:.4f},{x[16]:.4f})")

    def command_from_solution(self, x_current):
        """Next command state from the integrator (propellers as RPM, before
        the deadband map), clipped; also stores simU, pred. Publish
        publishable() of it."""
        self.simU = self.ocp_solver.get(0, "u")
        self.pred_mpc = [self.ocp_solver.get(j, "x") for j in range(self.N_horizon + 1)]
        nxt = self.integrator.simulate(x=x_current, u=self.simU)
        if nxt is None or np.any(~np.isfinite(nxt)):
            return None, nxt
        req = {k: (self.from_solver(nxt[13 + i]) if k in RPM_KEYS else nxt[13 + i]) for i, k in enumerate(ACT_KEYS)}
        return self.clip_command(req), nxt

    # ---- trace -------------------------------------------------------------------

    def common_trace(self, x_current, published, emergency, vbs_fb, lcg_fb, request=None):
        f = self.nmpc.forward_axis(x_current)
        ln, lt = self.nmpc.limits["hull_nose"], self.nmpc.limits["hull_tail"]
        nose = [x_current[i] + ln * f[i] for i in range(3)]
        tail = [x_current[i] - lt * f[i] for i in range(3)]
        W = self.walls
        if W:
            clear = min(min(p[0] - W["x"][0], W["x"][1] - p[0], p[1] - W["y"][0], W["y"][1] - p[1],
                            W["z"][1] - p[2]) for p in (nose, tail))
        else:
            clear = float("nan")
        pos = getattr(self, "_x0_pos", {k: float("nan") for k in ACT_KEYS})
        pub = published or {k: float("nan") for k in ACT_KEYS}
        return ([self.cfg.get("mode", "path"), self.ctrl_state, int(bool(emergency)), self.resume_count,
                 self.fail_count]
                + [f"{pub[k]:.4f}" for k in ACT_KEYS]
                + [f"{vbs_fb:.3f}", f"{lcg_fb:.3f}"]
                + [f"{(self.from_solver(x_current[13 + i]) if k in RPM_KEYS else x_current[13 + i]):.4f}"
                   for i, k in enumerate(ACT_KEYS)]
                + [f"{pos[k]:.4f}" for k in ACT_KEYS]
                + [f"{v:.4f}" for v in nose + tail] + [f"{clear:.4f}"]
                + [f"{(request[k] if request else float('nan')):.2f}" for k in RPM_KEYS]
                + [f"{self.now() - getattr(self, '_tick_t0', self.now()):.5f}", int(getattr(self, "_wd_event", 0))])

    def idle_trace_row(self, header, t_rel, now, x13, published, vbs_fb, lcg_fb, state):
        """A trace row (columns `header`) for a tick without a solve, e.g.
        after the mission ended: time, the measured state, the actuator
        feedback and what was published; the rest NaN."""
        w, qx, qy, qz = x13[3:7]
        yaw = math.degrees(math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))
        vals = {"t": f"{t_rel:.4f}", "wall_time": f"{now:.4f}", "status": state, "ctrl_state": state,
                "mode": self.cfg.get("mode", "path"), "yaw_deg": f"{yaw:.3f}",
                "vbs": f"{vbs_fb:.3f}", "lcg": f"{lcg_fb:.3f}", "vbs_fb": f"{vbs_fb:.3f}", "lcg_fb": f"{lcg_fb:.3f}",
                "emergency": int(published == self.emergency)}
        for k, v in zip(["x", "y", "z", "qw", "qx", "qy", "qz", "u", "v", "w", "p_ang", "q_ang", "r_ang"], x13):
            vals[k] = f"{float(v):.5f}"
        for k in ACT_KEYS:
            vals[f"pub_{k}"] = f"{float(published[k]):.4f}"
        return [vals.get(k, "nan") for k in header]

    @staticmethod
    def status_name(status):
        return ACADOS_STATUS.get(status, f"UNKNOWN({status})") if status is not None else "n/a"

    @staticmethod
    def now():
        return time.time()
