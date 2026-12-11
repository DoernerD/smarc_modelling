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

Failure and resume. A tick whose solve fails after the light and heavy
recovery publishes the emergency state. The controller is then RESUMING:
every tick it solves (re-seeded from the measured state after any failure),
keeps publishing the emergency state, and returns to ACTIVE only after
failure.resume_successes consecutive successful solves.
"""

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
)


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
        self.params = load_params(model_params)
        # Controller-model regularisation of the thrust law near n = 0 (the
        # plant is not affected); see ocp.thrust_n0_rpm in the config.
        self.params.numerics.thrust_n0_rpm = float(cfg["ocp"].get("thrust_n0_rpm", 0.0) or 0.0)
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
        cmds = np.array([self.cmd_pub[k] if k in self.lag_keys else pos[k] for k in ACT_KEYS])
        return cmds, pos

    def fill_actuators(self, x, vbs_fb, lcg_fb):
        cmds, pos = self.actuator_state(vbs_fb, lcg_fb)
        x[13:19] = cmds
        for k in self.lag_keys:
            x[self.nmpc.idx_lag[k]] = pos[k]
        self._x0_pos = pos
        return x

    def record_published(self, cmd):
        """Remember what was published and advance the estimates of the
        actuators without feedback by one control period."""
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
        if max(max(abs(x[17]), abs(x[18])) for x in self.pred_mpc) >= kick:
            return False
        rpm = float(self.cfg["init"]["rpm_warm"])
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
                f"qnorm={qn:.4f} cmd vbs/lcg=({x[13]:.1f},{x[14]:.1f}) rpm=({x[17]:.0f},{x[18]:.0f}) "
                f"tv=({x[15]:.4f},{x[16]:.4f})")

    def command_from_solution(self, x_current):
        """Next command state from the integrator, clipped; also stores simU, pred."""
        self.simU = self.ocp_solver.get(0, "u")
        self.pred_mpc = [self.ocp_solver.get(j, "x") for j in range(self.N_horizon + 1)]
        nxt = self.integrator.simulate(x=x_current, u=self.simU)
        if nxt is None or np.any(~np.isfinite(nxt)):
            return None, nxt
        return self.clip_command({k: nxt[13 + i] for i, k in enumerate(ACT_KEYS)}), nxt

    # ---- trace -------------------------------------------------------------------

    def common_trace(self, x_current, published, emergency, vbs_fb, lcg_fb):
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
                + [f"{x_current[13 + i]:.4f}" for i in range(6)]
                + [f"{pos[k]:.4f}" for k in ACT_KEYS]
                + [f"{v:.4f}" for v in nose + tail] + [f"{clear:.4f}"])

    @staticmethod
    def status_name(status):
        return ACADOS_STATUS.get(status, f"UNKNOWN({status})") if status is not None else "n/a"

    @staticmethod
    def now():
        return time.time()
