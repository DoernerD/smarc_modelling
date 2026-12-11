"""A mission: a sequence of segments, each a path (MPCCController) or an
area turn (AreaTurnController), run by one ROS-free controller. The Python
closed-loop sim and the ROS node run the same missions; no behaviour tree.

Mission file (YAML):

    mission:
      hold_s: 6.0              # neutral hold between segments (s), see below
      warm_successes: 3        # the next segment's consecutive good solves before it takes over
      segments:
        - {type: path, path: mission_out.csv}                        # control/paths/ or a file
        - {type: area_turn, overrides: [area.radius=1.5, area.heading_change_deg=180,
                                        area.centre=[4.5, 0.0], area.depth=1.5]}
        - {type: path, path: mission_back.csv, overrides: [...], config: FILE}

Each segment may give `config` (a file merged over its mode's default) and
`overrides` (dotted). A path segment may give `interp` (x y z interpolators).

Handover. When a segment completes, the mission publishes the neutral state
(cfg.neutral, VBS/LCG from the platform's trim) for at least hold_s seconds.
During the hold the next segment's controller already runs every tick from
the measured state (its own seeding and warm-up first), but what it commands
is discarded and its actuator memory is reset to what was really published.
It takes over once the hold is over and its last warm_successes solves
succeeded; so its first published command comes from a warmed-up iterate, not
from the first RTI step of a cold guess. The actuator state (published
commands, propeller requests, deadband pulse state) carries over from segment
to segment. A segment's own failures behave as in that mode (emergency state,
resume). hold_s = 0 hands over on the next tick (still after the warm-up
solves).
"""

import copy
import os

import numpy as np

from smarc_modelling.control.controller_base import ACT_KEYS, RPM_KEYS
from smarc_modelling.control.mpcc_config import load_config

PATH_DIR = os.path.join(os.path.dirname(__file__), "paths")
MISSION_DIR = os.path.join(os.path.dirname(__file__), "missions")
TRACE_EXTRA = ["segment", "mission_state"]      # columns appended to TRACE_HEADER


def resolve_mission(name):
    """A mission file: a path, or a name in control/missions/ (with or without .yaml)."""
    for cand in (os.path.expanduser(name), os.path.join(MISSION_DIR, name), os.path.join(MISSION_DIR, name + ".yaml")):
        if os.path.isfile(cand):
            return cand
    raise FileNotFoundError(f"mission {name!r} (control/missions: {sorted(os.listdir(MISSION_DIR))})")
RUNNING, HOLD, DONE = "RUNNING", "HOLD", "DONE"


def load_mission(path_or_dict):
    if isinstance(path_or_dict, dict):
        m = path_or_dict
        base = os.getcwd()
    else:
        import yaml
        p = resolve_mission(path_or_dict)
        with open(p) as f:
            m = yaml.safe_load(f)
        base = os.path.dirname(os.path.abspath(p))
    m = copy.deepcopy(m.get("mission", m))
    m.setdefault("hold_s", 3.0)
    m.setdefault("warm_successes", 3)
    for seg in m["segments"]:
        if seg["type"] not in ("path", "area_turn"):
            raise ValueError(f"mission segment type {seg['type']!r}: path | area_turn")
        if seg["type"] == "path":
            seg["path_file"] = resolve_path(seg["path"], base)
    return m


def resolve_path(name, base="."):
    for cand in (os.path.join(PATH_DIR, name), os.path.join(PATH_DIR, name + ".csv"),
                 os.path.join(base, os.path.expanduser(name)), os.path.expanduser(name)):
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(f"mission path {name!r}")


def load_path_csv(f):
    rows = np.loadtxt(f, delimiter=",", skiprows=1)
    out = np.zeros((rows.shape[0], 19))
    out[:, : min(13, rows.shape[1])] = rows[:, :13]
    out[:, 13] = out[:, 14] = 50.0
    return out


class MissionController:
    """step(x13, vbs, lcg) like the single-mode controllers; .command,
    .completed, .segment, .state."""

    def __init__(self, mission, walls=None, limits=None, build=False, rate=0.1, log=None, model_params=None):
        from smarc_modelling.control.area_turn_controller import AreaTurnController
        from smarc_modelling.control.mpcc_controller import MPCCController
        self.mission = load_mission(mission)
        self._log = log or (lambda lvl, msg: None)
        self.rate = rate
        self.ctrls = []
        for i, seg in enumerate(self.mission["segments"]):
            cfg = load_config(seg.get("config"), seg.get("overrides") or [], kind=seg["type"])
            if seg["type"] == "path":
                c = MPCCController(cfg, walls=walls, limits=limits, build=build, rate=rate, log=log,
                                   model_params=model_params,
                                   interpolators=tuple(seg.get("interp") or ("cubic", "cubic", "cubic")))
                c.set_path(load_path_csv(seg["path_file"]))
            else:
                c = AreaTurnController(cfg, walls=walls, limits=limits, build=build, rate=rate, log=log,
                                       model_params=model_params)
            self.ctrls.append(c)
        self.segment = 0
        self.state = RUNNING
        self.completed = False
        self._hold_ticks = 0
        self._warm_ok = 0
        self.neutral = dict(self.ctrls[0].neutral)
        if limits and limits.get("neutral_actuators"):
            self.neutral.update({k: float(v) for k, v in limits["neutral_actuators"].items()})
        self.events = []          # (tick, text)
        self.tick = 0
        self._started = False

    # Controller-like attributes for the wrappers.
    @property
    def ctrl(self):
        return self.ctrls[min(self.segment, len(self.ctrls) - 1)]

    def __getattr__(self, name):
        # theta, v_theta, ref, pred_mpc, simU, N_horizon, nmpc, ... of the active segment
        if name in ("ctrls", "segment", "_started", "mission"):
            raise AttributeError(name)
        return getattr(self.ctrl, name)

    def __setattr__(self, name, value):
        # Settings the wrappers put on "the controller" go to every segment.
        if name in ("tv_map", "fail_injector", "watchdog_blocking") and "ctrls" in self.__dict__:
            for c in self.ctrls:
                setattr(c, name, value)
        object.__setattr__(self, name, value)

    @property
    def initialized(self):
        """Started: the ROS wrapper's trigger (set_path) or the first step."""
        return self._started

    def set_path(self, trajectory):
        """The ROS wrapper's trigger. The trajectory itself is not used: the
        paths come from the mission file."""
        self._started = True

    def set_waypoint(self, pos, quat_wxyz):
        pass

    @staticmethod
    def _carry(src, dst):
        """Actuator memory of src into dst: what was published, the propeller
        requests and the deadband pulse state."""
        dst.cmd_pub = dict(src.cmd_pub)
        dst.pos_hat = dict(src.pos_hat)
        dst.req_rpm = dict(src.req_rpm)
        dst._have_cmd = src._have_cmd
        for k in RPM_KEYS:
            dst.thruster_map[k].__dict__.update(copy.deepcopy(src.thruster_map[k].__dict__))

    def _event(self, text):
        self.events.append((self.tick, text))
        self._log("info", f"Mission: {text}")

    def step(self, x13, vbs, lcg, trace_time=None, debug=False):
        self._started = True
        self.tick += 1
        cur = self.ctrls[self.segment]
        if self.state == RUNNING:
            res = cur.step(x13, vbs, lcg, trace_time=trace_time, debug=debug)
            if res.completed:
                self._event(f"segment {self.segment} ({self.mission['segments'][self.segment]['type']}) complete")
                if self.segment + 1 >= len(self.ctrls):
                    self.state = DONE
                    self.completed = True
                    self._event("mission complete")
                    res.completed = True
                else:
                    self.state = HOLD
                    self.segment += 1
                    self._hold_ticks = 0
                    self._warm_ok = 0
                    self._carry(cur, self.ctrls[self.segment])
                    res.completed = False
            return self._tag(res)
        if self.state == HOLD:
            # The next segment solves from the measured state; the neutral state is published.
            nxt = cur
            snap = self._snapshot(nxt)
            res = nxt.step(x13, vbs, lcg, trace_time=trace_time, debug=debug)
            self._restore(nxt, snap)
            nxt.record_published(self.neutral)
            self._warm_ok = self._warm_ok + 1 if (res.status == 0 and not res.emergency) else 0
            self._hold_ticks += 1
            ready = (self._hold_ticks * self.rate >= float(self.mission["hold_s"]) - 1e-9
                     and self._warm_ok >= int(self.mission["warm_successes"]))
            res.command = dict(self.neutral)
            res.emergency = False
            res.completed = False
            if res.trace_row is not None:
                self._patch_trace(res, nxt)
            if ready:
                self.state = RUNNING
                self._event(f"segment {self.segment} ({self.mission['segments'][self.segment]['type']}) takes over "
                            f"after {self._hold_ticks * self.rate:.1f} s hold")
            return self._tag(res, hold=True)
        res = cur.step(x13, vbs, lcg, trace_time=trace_time, debug=debug)
        res.completed = True
        return self._tag(res)

    @staticmethod
    def _snapshot(c):
        return copy.deepcopy(dict(cmd_pub=c.cmd_pub, pos_hat=c.pos_hat, req_rpm=c.req_rpm,
                                  maps={k: c.thruster_map[k].__dict__ for k in RPM_KEYS}))

    @staticmethod
    def _restore(c, snap):
        c.cmd_pub, c.pos_hat, c.req_rpm = snap["cmd_pub"], snap["pos_hat"], snap["req_rpm"]
        for k in RPM_KEYS:
            c.thruster_map[k].__dict__.update(snap["maps"][k])

    def _patch_trace(self, res, c):
        """The trace row of a hold tick shows the neutral state as published."""
        from smarc_modelling.control.mpcc_controller import TRACE_HEADER
        row = list(res.trace_row)
        for k in ACT_KEYS:
            i = TRACE_HEADER.index(f"pub_{k}")
            row[i] = f"{self.neutral[k]:.4f}"
        row[TRACE_HEADER.index("emergency")] = 0
        res.trace_row = row

    def _tag(self, res, hold=False):
        if res.trace_row is not None:
            res.trace_row = list(res.trace_row) + [self.segment, HOLD if hold else self.state]
        res.segment = self.segment
        res.mission_state = HOLD if hold else self.state
        return res
