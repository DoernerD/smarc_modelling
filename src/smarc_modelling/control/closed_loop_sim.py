#!/usr/bin/env python3
"""Closed-loop simulation of the MPCC controller against SAM_casadi, no ROS.

Plant: the SAM_casadi rigid-body and hydrodynamic equations (the same
calculate_* chain as SAM_casadi.dynamics()), integrated with RK4 at
`--plant-dt` (default 0.01 s). Actuators follow the command with the
actuator law of the plant's parameter set (vehicles/sam_actuators.py: VBS and
LCG lag and rate limit; stern, rudder and RPM at once unless their lag is
set). The plant's parameter set is separate from the controller's
(`--plant-set`, `--plant-param`, `--thrust-scale`), so model mismatch can be
studied. `--plant unity` uses the Unity-like plant instead (unity_plant.py).

Controller: smarc_modelling.control.mpcc_controller.MPCCController, the same
code the ROS node runs, called every `ocp.step` seconds with the plant state
(exact, no noise, no delay). VBS and LCG feedback are the plant's actuator
positions; stern, rudder and RPM come from the controller's own estimators,
as on the vehicle.

Output per run, in --out (default ~/dev/traces/pysim/<name>_<time>/):
  trace.csv     the ROS controller's per-tick trace columns, t = sim time
  plant.csv     plant state and actuator positions per tick
  summary.json  completion, time, errors, ranges, failures, limits
  plot.png      top view, side view, actuators over time

Usage:
  python3 -m smarc_modelling.control.closed_loop_sim --path 360
  python3 -m smarc_modelling.control.closed_loop_sim --path straight_dive -o addons.brake_funnel.enabled=false
  python3 -m smarc_modelling.control.closed_loop_sim --path 360 --thrust-scale 1.9
  python3 -m smarc_modelling.control.closed_loop_sim --path 360 --model-set sim --plant-set sim
  python3 -m smarc_modelling.control.closed_loop_sim --batch runs.yaml --jobs 6

Batch file (YAML):
  defaults: {path: 360, timeout: 370}
  runs:
    - {name: default}
    - {name: no_brake, overrides: [addons.brake_funnel.enabled=false]}
    - {name: strong_thrust, thrust_scale: 1.9}
"""

import argparse
import copy
import csv
import datetime
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PATH_DIR = os.path.join(HERE, "paths")
PATHS = {
    "straight_dive": "straight_dive.csv",
    "turn90_dive": "turn90_dive.csv",
    "360": "gentle_dive_test_wide_2_pchip_y_360_turn.csv",
}
# Per-axis interpolators the paths were made for (the 360 path needs pchip on y).
PATH_INTERP = {"360": ("cubic", "pchip", "cubic")}
DEFAULT_PLATFORM = os.path.expanduser(
    "~/dev/ros2_ws/src/smarc2/behaviours/sam/sam_diving_controller/config/platform_sim.yaml")
TANK_WALLS = {"x": [0.0, 9.0], "y": [-2.5, 2.5], "z": [0.0, 3.0]}
# Unity spawn in the KTH tank (both 2026-12-10 runs started at x = 1.24, y = 0).
DEFAULT_START = [1.24, 0.0, 0.36, 0.0]  # x, y, z, yaw_deg
# Per-path start where the path does not begin at y = 0 (turn90_dive starts at
# y = -1.8 so that its 2.9 m-radius turn fits in the tank, handoff 07).
PATH_START = {"turn90_dive": [1.24, -1.8, 0.36, 0.0]}
# Area-turn default start: mid-tank at 1.5 m, heading along the tank.
AREA_START = [4.5, 0.0, 1.5, 0.0]
# Unity start (run_unity_mpcc.sh): after the reset the vehicle is at trim
# (VBS/LCG ~50); from "Dive Controller created" to the first controller tick
# the ROS wrapper publishes its idle state for ~8.5 s (8.6 s in the handoff-05
# area runs, 8.6-8.9 s in the straight dives). Until handoff 06 that idle
# state was VBS 0 (the vehicle rose 0.4 m, to the surface from the spawn);
# now it is the neutral state. pre_trigger_s = 0 gives the old Python start.
PRE_TRIGGER_S = 8.5
ACT_KEYS = ["vbs", "lcg", "stern", "rudder", "rpm1", "rpm2"]


# ---------------------------------------------------------------- plant

DAMPING_KEYS = ["Xu", "Yv", "Zw", "Kp", "Mq", "Nr", "Xuu", "Yvv", "Zww", "Kpp", "Mqq", "Nrr"]


def make_plant_params(thrust_scale=1.0, param_overrides=(), param_set=None, damping_scale=1.0):
    """SAMParams for the plant: the parameter set `param_set` (default | sim |
    file, see sam_params.load_params), then thrust_scale multiplies propeller
    thrust and torque (divides fwd_prop_scaling and rev_prop_scaling),
    damping_scale multiplies every linear and quadratic damping coefficient,
    then param_overrides, "group.name=value" strings (e.g. identified.Xuu=60)."""
    from smarc_modelling.vehicles.sam_params import load_params
    p = load_params(param_set)
    p.identified.fwd_prop_scaling = p.identified.fwd_prop_scaling / thrust_scale
    p.identified.rev_prop_scaling = p.identified.rev_prop_scaling / thrust_scale
    for k in DAMPING_KEYS:
        setattr(p.identified, k, float(getattr(p.identified, k)) * damping_scale)
    for item in param_overrides:
        key, val = item.split("=", 1)
        group, name = key.split(".")
        obj = getattr(p, group)
        if not hasattr(obj, name):
            raise KeyError(f"no plant parameter {key}")
        setattr(obj, name, float(val))
    return p


class Plant:
    """SAM_casadi plant. `laws` overrides the actuator law per key: {key: (tau, rate)}."""

    def __init__(self, params, dt=0.01, laws=None):
        import casadi as ca
        from smarc_modelling.vehicles.SAM_casadi import SAM_casadi
        self.params = params
        self.dt = dt
        model = SAM_casadi(dt=dt, params=params)
        f = model.dynamics(export=True)  # x13, actuator positions(6) -> x13_dot
        x = ca.MX.sym("x", 13)
        u = ca.MX.sym("u", 6)
        k1 = f(x, u)
        k2 = f(x + dt / 2 * k1, u)
        k3 = f(x + dt / 2 * k2, u)
        k4 = f(x + dt * k3, u)
        self._rk4 = ca.Function("rk4", [x, u], [x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)])
        from smarc_modelling.vehicles import sam_actuators
        g = params.geometry
        self.laws = sam_actuators.laws(params)
        self.laws.update({k: tuple(v) for k, v in (laws or {}).items()})
        self.limits = {"vbs": (0.0, 100.0), "lcg": (0.0, 100.0),
                       "stern": (-np.deg2rad(7), np.deg2rad(7)), "rudder": (-np.deg2rad(7), np.deg2rad(7)),
                       "rpm1": (-g.rpm_max, g.rpm_max), "rpm2": (-g.rpm_max, g.rpm_max)}
        self.x = np.zeros(13)
        self.act = dict(vbs=50.0, lcg=50.0, stern=0.0, rudder=0.0, rpm1=0.0, rpm2=0.0)

    def feedback(self, key):
        """VBS / LCG feedback: the actuator position."""
        return self.act[key]

    def reset(self, x, y, z, yaw_deg=0.0, vbs=50.0, lcg=50.0):
        h = math.radians(yaw_deg) / 2
        self.x = np.array([x, y, z, math.cos(h), 0, 0, math.sin(h), 0, 0, 0, 0, 0, 0], dtype=float)
        self.act.update(vbs=vbs, lcg=lcg, stern=0.0, rudder=0.0, rpm1=0.0, rpm2=0.0)

    def advance(self, cmd, duration):
        from smarc_modelling.vehicles import sam_actuators
        n = max(1, int(round(duration / self.dt)))
        for _ in range(n):
            for k in ACT_KEYS:
                lo, hi = self.limits[k]
                target = min(max(float(cmd[k]), lo), hi)
                tau, rate = self.laws[k]
                self.act[k] = float(sam_actuators.step(self.act[k], target, tau, rate, self.dt))
            u = np.array([self.act[k] for k in ACT_KEYS])
            self.x = np.array(self._rk4(self.x, u)).ravel()
            q = self.x[3:7]
            self.x[3:7] = q / np.linalg.norm(q)


# ---------------------------------------------------------------- run

def load_path(name_or_file):
    f = os.path.join(PATH_DIR, PATHS[name_or_file]) if name_or_file in PATHS else os.path.expanduser(name_or_file)
    rows = np.loadtxt(f, delimiter=",", skiprows=1)
    out = np.zeros((rows.shape[0], 19))
    out[:, : min(13, rows.shape[1])] = rows[:, :13]
    out[:, 13] = 50.0   # as the action server fills them
    out[:, 14] = 50.0
    return out


def load_platform(platform_file):
    """Platform dict (walls, limits); the tank walls alone if there is no file."""
    if platform_file and os.path.exists(os.path.expanduser(platform_file)):
        import yaml
        with open(os.path.expanduser(platform_file)) as f:
            p = yaml.safe_load(f)
        p.setdefault("walls", TANK_WALLS)
        return p
    return {"walls": TANK_WALLS, "limits": {"hull_nose": 0.66, "hull_tail": 0.77, "pitch_max_deg": 45.0}}


def platform_for(spec):
    """The run's platform dict, with spec deadband_rpm ([rpm1, rpm2]) as the
    propeller deadbands the controller knows (the Unity-like plant gets the
    same unless unity_options sets its own)."""
    platform = load_platform(spec.get("platform", DEFAULT_PLATFORM))
    db = spec.get("deadband_rpm")
    if db is not None:
        platform["thruster_deadband_rpm"] = {"rpm1": float(db[0]), "rpm2": float(db[1])}
    return platform


def load_walls(platform_file):
    return load_platform(platform_file)["walls"]


def make_plant(spec):
    """The plant of a run: "physical" (SAM_casadi, default) or "unity"."""
    kind = spec.get("plant", "physical")
    dt = float(spec.get("plant_dt", 0.01))
    if kind == "unity":
        from smarc_modelling.control.unity_plant import UnityPlant
        opts = dict(spec.get("unity_options") or {})
        if spec.get("deadband_rpm") is not None:
            opts.setdefault("deadband_rpm", list(spec["deadband_rpm"]))
        # Model mismatch tests: thrust and damping relative to the Unity values.
        opts.setdefault("thrust_scale", float(spec.get("thrust_scale", 1.0)))
        opts.setdefault("damping_scale", float(spec.get("damping_scale", 1.0)))
        return UnityPlant(dt=dt, options=opts)
    if kind != "physical":
        raise ValueError(f"plant {kind!r}: physical | unity")
    return Plant(make_plant_params(float(spec.get("thrust_scale", 1.0)), spec.get("plant_params") or [],
                                   spec.get("plant_set"), float(spec.get("damping_scale", 1.0))),
                 dt=dt, laws=spec.get("plant_laws"))


def pre_trigger(plant, cfg, spec):
    """Advance the plant through the wait before the trigger with the idle
    command, as in Unity. spec: pre_trigger_s (default PRE_TRIGGER_S),
    pre_trigger_state ("neutral", default, or "emergency": the pre-handoff-06
    wrapper). Returns a dict for the summary."""
    dur = float(spec.get("pre_trigger_s", PRE_TRIGGER_S))
    state = spec.get("pre_trigger_state", "neutral")
    if state not in ("neutral", "emergency"):
        raise ValueError(f"pre_trigger_state {state!r}: neutral | emergency")
    cmd = dict(cfg["neutral"] if state == "neutral" else cfg["failure"]["emergency"])
    z0 = float(plant.x[2])
    if dur > 0:
        plant.advance(cmd, dur)
    return dict(pre_trigger_s=dur, pre_trigger_state=state, pre_trigger_dz=round(float(plant.x[2]) - z0, 3),
                act_at_trigger={k: round(float(plant.act[k]), 2) for k in ("vbs", "lcg")})


def end_state(cfg, platform):
    """The command after the mission (platform end_of_mission: neutral |
    emergency; default emergency, the old behaviour)."""
    eom = platform.get("end_of_mission", "emergency")
    if eom not in ("neutral", "emergency"):
        raise ValueError(f"end_of_mission {eom!r}: neutral | emergency")
    cmd = dict(cfg["neutral"] if eom == "neutral" else cfg["failure"]["emergency"])
    if eom == "neutral":
        cmd.update({k: float(v) for k, v in (platform.get("neutral_actuators") or {}).items()})
    return eom, cmd


def post_phase(plant, cmd, dt, duration, row_of):
    """After completion: hold the end-of-mission command for `duration`
    seconds; row_of(t_post, x13) gives the plant.csv row. Returns the rows."""
    rows, t = [], 0.0
    while t < duration - 1e-9:
        plant.advance(cmd, dt)
        t += dt
        rows.append(row_of(t, plant.x.copy()))
    return rows


def post_summary(rows, c, z_end):
    """Depth hold after completion: change of z from the completion value."""
    if not rows:
        return None
    P = np.array(rows)
    dz = P[:, c["z"]] - z_end
    return dict(duration_s=round(float(P[-1, c["t"]] - P[0, c["t"]]) + 0.1, 1),
                dz_max_m=round(float(np.abs(dz).max()), 3), dz_end_m=round(float(dz[-1]), 3),
                pitch_range_deg=[round(float(P[:, c["pitch_deg"]].min()), 1),
                                 round(float(P[:, c["pitch_deg"]].max()), 1)])


def parse_windows(text):
    """'10:13,20:20.5' -> [(10, 13), (20, 20.5)] (sim seconds)."""
    out = []
    for part in (text or "").split(","):
        if part.strip():
            a, b = part.split(":")
            out.append((float(a), float(b)))
    return out


def euler_deg(q):
    w, x, y, z = q
    roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
    yaw = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    return roll, pitch, yaw


def run(spec):
    """Run one closed-loop simulation. spec keys: name, path, overrides,
    config, thrust_scale, plant_params, plant_laws, start, timeout,
    plant_dt, out, platform, interp, plot, model_set (controller's parameter
    set), plant_set (plant's parameter set), plant (physical | unity),
    unity_options, fail_windows (list of (t0, t1): every solve fails in
    them; tests the failure handling), diag_times (area mode: sim times at
    which AreaTurnController.diagnose() is written to diagnose.json).
    Returns the summary dict."""
    from smarc_modelling.control.mpcc_config import load_config
    from smarc_modelling.control.mpcc_controller import TRACE_HEADER, MPCCController

    if spec.get("mission"):
        return run_mission(spec)
    name = spec.get("name", "run")
    path_name = str(spec.get("path", "360"))
    cfg = load_config(spec.get("config"), spec.get("overrides") or [], kind=spec.get("mode"))
    if cfg.get("mode") == "area_turn":
        return run_area(spec, cfg)
    platform = platform_for(spec)
    walls = platform["walls"]
    interp = tuple(spec.get("interp") or PATH_INTERP.get(path_name, ("cubic", "cubic", "cubic")))
    step = float(cfg["ocp"]["step"])
    timeout = float(spec.get("timeout", 370.0))
    out = spec.get("out") or os.path.join(
        os.path.expanduser("~/dev/traces/pysim"),
        f"{name}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(out, exist_ok=True)

    t_wall0 = time.time()
    logs = []
    ctrl = MPCCController(cfg, walls=walls, limits=platform, rate=step, interpolators=interp,
                          model_params=spec.get("model_set"),
                          log=lambda lvl, msg: logs.append((lvl, msg)) if lvl == "warn" else None)
    fail_windows = [tuple(w) for w in (spec.get("fail_windows") or [])]
    if fail_windows:
        ctrl.fail_injector = lambda tick: any(a <= (tick - 1) * step < b for a, b in fail_windows)
    t_setup = time.time() - t_wall0
    path = load_path(path_name)
    ctrl.set_path(path)

    plant = make_plant(spec)
    sx, sy, sz, syaw = spec.get("start") or PATH_START.get(path_name, DEFAULT_START)
    plant.reset(sx, sy, sz, syaw)
    start_info = pre_trigger(plant, cfg, spec)

    trace_f = open(os.path.join(out, "trace.csv"), "w", newline="")
    tw = csv.writer(trace_f)
    tw.writerow(TRACE_HEADER)
    plant_rows = []
    statuses, solve_times, completed, t = [], [], False, 0.0
    t_loop0 = time.time()
    while t < timeout:
        x13 = plant.x.copy()
        res = ctrl.step(x13, plant.feedback("vbs"), plant.feedback("lcg"), trace_time=lambda: (t, t_wall0 + t))
        cmd = res.command
        statuses.append(res.status)
        solve_times.append(res.solve_time)
        if res.trace_row is not None:
            tw.writerow(res.trace_row)
        roll, pitch, yaw = euler_deg(x13[3:7])
        plant_rows.append([t] + list(x13) + [roll, pitch, yaw] + [plant.act[k] for k in ACT_KEYS]
                          + [float(cmd[k]) for k in ACT_KEYS] + [ctrl.theta, res.status, int(res.emergency)])
        if res.completed:
            completed = True
            break
        plant.advance(cmd, step)
        t += step
    trace_f.close()
    t_run = time.time() - t_loop0
    eom, end_cmd = end_state(cfg, platform)
    n_run = len(plant_rows)
    if completed and float(spec.get("post_s", 0.0)) > 0:
        t_end = t

        def row_of(tp, x):
            r, pch, yw = euler_deg(x[3:7])
            return ([t_end + tp] + list(x) + [r, pch, yw] + [plant.act[k] for k in ACT_KEYS]
                    + [float(end_cmd[k]) for k in ACT_KEYS] + [ctrl.theta, 99, 0])
        plant_rows += post_phase(plant, end_cmd, step, float(spec["post_s"]), row_of)

    P = np.array(plant_rows)
    cols = (["t", "x", "y", "z", "qw", "qx", "qy", "qz", "u", "v", "w", "p", "q", "r",
             "roll_deg", "pitch_deg", "yaw_deg"] + [f"act_{k}" for k in ACT_KEYS]
            + [f"cmd_{k}" for k in ACT_KEYS] + ["theta", "status", "emergency"])
    with open(os.path.join(out, "plant.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(P.tolist())

    summary = summarize(P[:n_run], cols, ctrl, completed, statuses, solve_times, step)
    c_ = {k: i for i, k in enumerate(cols)}
    summary.update(end_of_mission=eom, post=post_summary(plant_rows[n_run:], c_, P[n_run - 1, c_["z"]]))
    summary.update(name=name, path=path_name, walls=walls, thrust_scale=float(spec.get("thrust_scale", 1.0)),
                   overrides=list(spec.get("overrides") or []), plant_params=list(spec.get("plant_params") or []),
                   model_set=spec.get("model_set") or "default", plant_set=spec.get("plant_set") or "default",
                   plant=spec.get("plant", "physical"), config=spec.get("config"),
                   deadband_rpm=platform.get("thruster_deadband_rpm"),
                   fail_windows=[list(w) for w in fail_windows], warnings=len(logs),
                   wall_time_s=round(t_run, 1), setup_time_s=round(t_setup, 1), out=out, **start_info)
    with open(os.path.join(out, "warnings.txt"), "w") as f:
        f.writelines(f"{m}\n" for _, m in logs)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    if spec.get("plot", True):
        plot(P, cols, ctrl, summary, os.path.join(out, "plot.png"))
    return summary


def run_area(spec, cfg):
    """Area-turn run (mode area_turn): same plant and output files as run()."""
    from smarc_modelling.control.area_turn_controller import AreaTurnController
    from smarc_modelling.control.mpcc_controller import TRACE_HEADER
    name = spec.get("name", "area_turn")
    platform = platform_for(spec)
    walls = platform["walls"]
    rate = float(spec.get("rate", 0.1))
    timeout = float(spec.get("timeout", 300.0))
    out = spec.get("out") or os.path.join(os.path.expanduser("~/dev/traces/pysim"),
                                          f"{name}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(out, exist_ok=True)
    t_wall0 = time.time()
    logs = []
    ctrl = AreaTurnController(cfg, walls=walls, limits=platform, rate=rate, model_params=spec.get("model_set"),
                              log=lambda lvl, msg: logs.append((lvl, msg)) if lvl == "warn" else None)
    ctrl.watchdog_blocking = True    # reproducible: the watchdog's result is taken on the next tick
    t_setup = time.time() - t_wall0
    fail_windows = [tuple(w) for w in (spec.get("fail_windows") or [])]
    if fail_windows:
        ctrl.fail_injector = lambda tick: any(a <= (tick - 1) * rate < b for a, b in fail_windows)
    plant = make_plant(spec)
    sx, sy, sz, syaw = spec.get("start") or AREA_START
    plant.reset(sx, sy, sz, syaw)
    if spec.get("settle_actuators", True):
        # Start from trim: VBS and LCG at the neutral holds, not at a step.
        plant.act.update(vbs=50.0, lcg=50.0)
    start_info = pre_trigger(plant, cfg, spec)
    rows, statuses, solve_times, completed, t = [], [], [], False, 0.0
    diag_times = sorted(float(v) for v in (spec.get("diag_times") or []))
    diags = []
    trace_f = open(os.path.join(out, "trace.csv"), "w", newline="")
    tw = csv.writer(trace_f)
    tw.writerow(TRACE_HEADER)
    t_loop0 = time.time()
    while t < timeout:
        x13 = plant.x.copy()
        res = ctrl.step(x13, plant.feedback("vbs"), plant.feedback("lcg"), trace_time=lambda: (t, t_wall0 + t))
        cmd = res.command
        statuses.append(res.status)
        solve_times.append(res.solve_time)
        if res.trace_row is not None:
            tw.writerow(res.trace_row)
        if diag_times and t >= diag_times[0] - 1e-9:
            diag_times.pop(0)
            d = ctrl.diagnose()
            d["t"] = t
            diags.append(d)
        roll, pitch, yaw = euler_deg(x13[3:7])
        rows.append([t] + list(x13) + [roll, pitch, yaw] + [plant.act[k] for k in ACT_KEYS]
                    + [float(cmd[k]) for k in ACT_KEYS] + [math.degrees(ctrl.turned), res.status, int(res.emergency)])
        if res.completed:
            completed = True
            break
        plant.advance(cmd, rate)
        t += rate
    trace_f.close()
    t_run = time.time() - t_loop0
    cols = (["t", "x", "y", "z", "qw", "qx", "qy", "qz", "u", "v", "w", "p", "q", "r",
             "roll_deg", "pitch_deg", "yaw_deg"] + [f"act_{k}" for k in ACT_KEYS]
            + [f"cmd_{k}" for k in ACT_KEYS] + ["turned_deg", "status", "emergency"])
    eom, end_cmd = end_state(cfg, platform)
    n_run = len(rows)
    if completed and float(spec.get("post_s", 0.0)) > 0:
        t_end = t

        def row_of(tp, x):
            r, pch, yw = euler_deg(x[3:7])
            return ([t_end + tp] + list(x) + [r, pch, yw] + [plant.act[k] for k in ACT_KEYS]
                    + [float(end_cmd[k]) for k in ACT_KEYS] + [math.degrees(ctrl.turned), 99, 0])
        rows += post_phase(plant, end_cmd, rate, float(spec["post_s"]), row_of)
    P = np.array(rows)
    with open(os.path.join(out, "plant.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(P.tolist())
    summary = summarize_area(P[:n_run], cols, ctrl, completed, statuses, solve_times, rate, walls)
    c_ = {k: i for i, k in enumerate(cols)}
    summary.update(end_of_mission=eom, post=post_summary(rows[n_run:], c_, P[n_run - 1, c_["z"]]))
    summary.update(name=name, mode="area_turn", plant=spec.get("plant", "physical"),
                   thrust_scale=float(spec.get("thrust_scale", 1.0)), damping_scale=float(spec.get("damping_scale", 1.0)),
                   unity_options=spec.get("unity_options") or {},
                   deadband_rpm=platform.get("thruster_deadband_rpm"),
                   model_set=spec.get("model_set") or "default", plant_set=spec.get("plant_set") or "default",
                   config=spec.get("config"), overrides=list(spec.get("overrides") or []),
                   start=list(spec.get("start") or AREA_START), walls=walls,
                   fail_windows=[list(w) for w in fail_windows], warnings=len(logs),
                   wall_time_s=round(t_run, 1), setup_time_s=round(t_setup, 1), out=out, **start_info)
    with open(os.path.join(out, "warnings.txt"), "w") as f:
        f.writelines(f"{m}\n" for _, m in logs)
    if diags:
        with open(os.path.join(out, "diagnose.json"), "w") as f:
            json.dump(diags, f, indent=1)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    if spec.get("plot", True):
        plot_area(P, cols, ctrl, summary, os.path.join(out, "plot.png"))
    return summary


def deadband_stats(rpm, dt, deadband=200.0):
    """How often and how long a published RPM command sat inside the deadband
    (0 < |rpm| < deadband): fraction of ticks, number of episodes, longest and
    mean episode (s)."""
    inside = (np.abs(rpm) > 0.5) & (np.abs(rpm) < deadband)
    runs, n = [], 0
    for v in inside:
        if v:
            n += 1
        elif n:
            runs.append(n)
            n = 0
    if n:
        runs.append(n)
    return dict(frac=round(float(inside.mean()), 4) if len(inside) else 0.0, episodes=len(runs),
                longest_s=round(max(runs) * dt, 1) if runs else 0.0,
                mean_s=round(float(np.mean(runs)) * dt, 2) if runs else 0.0)


def deadband_summary(P, c, dt, deadband=200.0):
    """deadband_stats per propeller (published commands), and the number of
    switches between zero and non-zero thrust."""
    out = {}
    for k in ("rpm1", "rpm2"):
        r = P[:, c[f"cmd_{k}"]]
        st = deadband_stats(r, dt, deadband)
        on = np.abs(r) > 0.5
        st["on_off_switches"] = int(np.sum(on[1:] != on[:-1]))
        out[k] = st
    return out


def body_points_xy(P, c, L):
    """Nose and tail positions per row; L = (nose length, tail length)."""
    q = P[:, [c["qw"], c["qx"], c["qy"], c["qz"]]]
    fx = 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2)
    fy = 2 * (q[:, 1] * q[:, 2] + q[:, 0] * q[:, 3])
    fz = 2 * (q[:, 1] * q[:, 3] - q[:, 0] * q[:, 2])
    f = np.column_stack((fx, fy, fz))
    pos = P[:, [c["x"], c["y"], c["z"]]]
    return pos + L[0] * f, pos - L[1] * f


def summarize_area(P, cols, ctrl, completed, statuses, solve_times, rate, walls):
    c = {k: i for i, k in enumerate(cols)}
    L = (ctrl.nmpc.limits["hull_nose"], ctrl.nmpc.limits["hull_tail"])
    nose, tail = body_points_xy(P, c, L)
    cen = ctrl.centre
    r_n = np.linalg.norm(nose[:, :2] - cen, axis=1)
    r_t = np.linalg.norm(tail[:, :2] - cen, axis=1)
    R = float(ctrl.cfg["area"]["radius"])
    wall = np.minimum.reduce([np.minimum(p[:, 0] - walls["x"][0], walls["x"][1] - p[:, 0]) for p in (nose, tail)]
                             + [np.minimum(p[:, 1] - walls["y"][0], walls["y"][1] - p[:, 1]) for p in (nose, tail)]
                             + [walls["z"][1] - p[:, 2] for p in (nose, tail)])
    speed = np.linalg.norm(P[:, [c["u"], c["v"], c["w"]]], axis=1)
    rpm = P[:, c["cmd_rpm1"]]
    sgn = np.sign(rpm[np.abs(rpm) > 20.0])
    reversals = int(np.sum(sgn[1:] != sgn[:-1])) if sgn.size else 0
    dz = P[:, c["z"]] - ctrl.z_ref
    st = np.array(statuses)
    stime = np.array(solve_times)
    t_done = float(P[-1, c["t"]]) if completed else None
    return dict(
        completed=bool(completed), time_s=round(float(P[-1, c["t"]]), 1),
        time_to_complete_s=t_done and round(t_done, 1),
        turned_deg=round(float(P[-1, c["turned_deg"]]), 1),
        area_radius_m=R, clearance_m=float(ctrl.cfg["area"]["clearance"]),
        swept_radius_m=round(float(max(r_n.max(), r_t.max())), 3),
        min_clear_area_m=round(float(R - max(r_n.max(), r_t.max())), 3),
        min_clear_walls_m=round(float(wall.min()), 3),
        max_speed_ms=round(float(speed.max()), 3),
        depth_dev_max_m=round(float(np.abs(dz).max()), 3),
        depth_dev_rms_m=round(float(np.sqrt(np.mean(dz ** 2))), 3),
        pitch_range_deg=[round(float(P[:, c["pitch_deg"]].min()), 1), round(float(P[:, c["pitch_deg"]].max()), 1)],
        thrust_reversals=reversals,
        frac_reverse=round(float(np.mean(P[:, c["u"]] < -0.02)), 3),
        solver_fail_frac=round(float(np.mean(st != 0)), 4),
        emergency_frac=round(float(np.mean(P[:, c["emergency"]])), 4),
        solve_time_p95_ms=round(1000 * float(np.percentile(stime, 95)), 1),
        solve_time_max_ms=round(1000 * float(stime.max()), 1),
        frac_solve_over_period=round(float(np.mean(stime > rate)), 4),
        ocp=dict(horizon=int(ctrl.cfg["ocp"]["horizon"]), step=float(ctrl.cfg["ocp"]["step"])),
        stall_switches=int(getattr(ctrl, "stall_switches", 0)),
        stall_jobs=int(getattr(ctrl, "stall_jobs", 0)),
        watchdog_job_ms_p95=(round(1000 * float(np.percentile(ctrl._wd.wall, 95)), 1)
                             if getattr(ctrl, "_wd", None) is not None and ctrl._wd.wall else None),
        in_deadband=deadband_summary(P, c, rate),
        ticks=len(P),
    )


def plot_area(P, cols, ctrl, summary, fname):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = {k: i for i, k in enumerate(cols)}
    t = P[:, c["t"]]
    L = (ctrl.nmpc.limits["hull_nose"], ctrl.nmpc.limits["hull_tail"])
    nose, tail = body_points_xy(P, c, L)
    cen, R = ctrl.centre, float(ctrl.cfg["area"]["radius"])
    fig = plt.figure(figsize=(14, 10), layout="constrained")
    gs = fig.add_gridspec(3, 2)
    ax = fig.add_subplot(gs[0:2, 0])
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(cen[1] + R * np.sin(th), cen[0] + R * np.cos(th), "k", lw=1, label=f"area r={R}")
    rin = R - float(ctrl.cfg["area"]["clearance"])
    ax.plot(cen[1] + rin * np.sin(th), cen[0] + rin * np.cos(th), "k:", lw=0.8, label="area - clearance")
    for i in range(0, len(P), max(1, len(P) // 60)):
        ax.plot([tail[i, 1], nose[i, 1]], [tail[i, 0], nose[i, 0]], color=plt.cm.viridis(i / len(P)), lw=1)
        ax.plot(nose[i, 1], nose[i, 0], ".", color=plt.cm.viridis(i / len(P)), ms=3)
    ax.plot(P[:, c["y"]], P[:, c["x"]], color="C3", lw=0.8, label="centre")
    W = summary["walls"]
    ax.plot([W["y"][0], W["y"][1], W["y"][1], W["y"][0], W["y"][0]],
            [W["x"][0], W["x"][0], W["x"][1], W["x"][1], W["x"][0]], color="0.5", lw=0.8, label="walls")
    ax.set_xlim(cen[1] - R - 0.5, cen[1] + R + 0.5)
    ax.set_ylim(cen[0] - R - 0.5, cen[0] + R + 0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("y (m)")
    ax.set_ylabel("x (m)")
    ax.set_title("Top view: hull (tail-nose, dot = nose), colour = time")
    ax.legend(loc="upper right", fontsize=7, frameon=False)
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(t, P[:, c["turned_deg"]], label="heading change done")
    ax.axhline(summary["turned_deg"] * 0 + float(ctrl.cfg["area"]["heading_change_deg"]), color="k", lw=0.5)
    ax.set_ylabel("deg")
    ax.legend(frameon=False, fontsize=8)
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(t, P[:, c["z"]], label="z")
    ax.plot(t, P[:, c["pitch_deg"]] / 100, label="pitch/100 (deg)")
    ax.plot(t, P[:, c["u"]], label="u (m/s)")
    ax.axhline(ctrl.z_ref, color="k", lw=0.5)
    ax.legend(frameon=False, fontsize=8)
    ax = fig.add_subplot(gs[2, 0])
    ax.plot(t, P[:, c["cmd_rpm1"]], label="rpm1 cmd")
    ax.plot(t, P[:, c["act_rudder"]] * 1000, label="rudder x1000 (rad)")
    ax.plot(t, P[:, c["act_stern"]] * 1000, label="stern x1000 (rad)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_xlabel("t (s)")
    ax = fig.add_subplot(gs[2, 1])
    ax.plot(t, P[:, c["act_vbs"]], label="VBS")
    ax.plot(t, P[:, c["act_lcg"]], label="LCG")
    ax.legend(frameon=False, fontsize=8)
    ax.set_xlabel("t (s)")
    fig.suptitle(f"{summary['name']}: R={R} m, completed={summary['completed']}, t={summary['time_s']} s, "
                 f"swept r={summary['swept_radius_m']} m, turned={summary['turned_deg']} deg, "
                 f"fails={summary['solver_fail_frac']:.1%}")
    fig.savefig(fname, dpi=85)
    plt.close(fig)


def summarize(P, cols, ctrl, completed, statuses, solve_times, step):
    c = {k: i for i, k in enumerate(cols)}
    pos = P[:, [c["x"], c["y"], c["z"]]]
    # Distance to the spline, densely sampled.
    s = np.linspace(0.0, ctrl.theta_total, 4000)
    sp = np.column_stack((ctrl._spl_x(s), ctrl._spl_y(s), ctrl._spl_z(s)))
    d = np.array([np.sqrt(((sp - p) ** 2).sum(1)).min() for p in pos])
    st = np.array(statuses)
    lim = {}
    tv = np.deg2rad(7)
    for k, (lo, hi) in {"vbs": (0, 100), "lcg": (0, 100), "stern": (-tv, tv), "rudder": (-tv, tv),
                        "rpm1": tuple(ctrl.cfg["bounds"]["rpm"]), "rpm2": tuple(ctrl.cfg["bounds"]["rpm"])}.items():
        a = P[:, c[f"act_{k}"]]
        tol = 0.01 * (hi - lo)
        lim[k] = round(float(np.mean((a <= lo + tol) | (a >= hi - tol))), 3)
    theta = P[:, c["theta"]]
    # Longest interval over which theta advanced less than 0.1 m.
    n10 = int(round(10.0 / step))
    stall = 0.0
    j = 0
    for i in range(len(theta)):
        while theta[i] - theta[j] > 0.1:
            j += 1
        stall = max(stall, (i - j) * step)
    pitch = P[:, c["pitch_deg"]]
    joined = np.flatnonzero(d < 0.1)
    d_joined = d[joined[0]:] if joined.size else d
    return dict(
        completed=bool(completed),
        time_s=round(float(P[-1, c["t"]]), 1),
        progress=f"{ctrl.theta:.2f}/{ctrl.theta_total:.2f}",
        end_dist_m=round(float(np.linalg.norm(pos[-1] - sp[-1])), 3),
        end_angle_deg=round(float((getattr(ctrl, "end_errors", None) or {}).get("angle_deg", float("nan"))), 1),
        cross_track_rms_m=round(float(np.sqrt(np.mean(d ** 2))), 3),
        max_cross_track_m=round(float(d.max()), 3),
        max_cross_track_joined_m=round(float(d_joined.max()), 3),
        mean_cross_track_m=round(float(d.mean()), 3),
        depth_range_m=[round(float(pos[:, 2].min()), 2), round(float(pos[:, 2].max()), 2)],
        pitch_range_deg=[round(float(pitch.min()), 1), round(float(pitch.max()), 1)],
        mean_pitch_deg=round(float(pitch.mean()), 1),
        frac_reverse=round(float(np.mean(P[:, c["u"]] < -0.02)), 3),
        solver_fail_frac=round(float(np.mean(st != 0)), 4),
        emergency_frac=round(float(np.mean(P[:, c["emergency"]])), 4),
        solve_time_p95_ms=round(1000 * float(np.percentile(solve_times, 95)), 1),
        frac_solve_over_100ms=round(float(np.mean(np.array(solve_times) > 0.1)), 4),
        frac_at_limit=lim,
        lcg_mean=round(float(P[:, c["act_lcg"]].mean()), 1),
        longest_stall_s=round(stall, 1),
        in_deadband=deadband_summary(P, c, step),
        ticks=len(P),
    )


def plot(P, cols, ctrl, summary, fname):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = {k: i for i, k in enumerate(cols)}
    t = P[:, c["t"]]
    s = np.linspace(0.0, ctrl.theta_total, 600)
    fig = plt.figure(figsize=(14, 11), layout="constrained")
    gs = fig.add_gridspec(4, 2)
    ax = fig.add_subplot(gs[0:2, 0])
    ax.plot(ctrl._spl_y(s), ctrl._spl_x(s), color="0.6", lw=2, label="path")
    ax.plot(P[:, c["y"]], P[:, c["x"]], color="C0", lw=1.2, label="vehicle")
    ax.plot(P[0, c["y"]], P[0, c["x"]], "o", color="C0")
    ax.set_xlabel("y (m, starboard)")
    ax.set_ylabel("x (m)")
    ax.set_title("Top view")
    W = summary.get("walls", TANK_WALLS)
    ax.plot([W["y"][0], W["y"][1], W["y"][1], W["y"][0], W["y"][0]],
            [W["x"][0], W["x"][0], W["x"][1], W["x"][1], W["x"][0]], color="k", lw=0.8, label="tank walls")
    ax.set_xlim(W["y"][0] - 0.2, W["y"][1] + 0.2)
    ax.set_ylim(W["x"][0] - 0.2, W["x"][1] + 0.2)
    ax.set_aspect("equal")
    ax.legend(loc="best", frameon=False)
    ax = fig.add_subplot(gs[0:2, 1])
    ax.plot(s, ctrl._spl_z(s), color="0.6", lw=2, label="path (vs arc length)")
    ax.plot(P[:, c["theta"]], P[:, c["z"]], color="C0", lw=1.2, label="vehicle (vs its progress)")
    ax.invert_yaxis()
    ax.set_xlabel("arc length / progress theta (m)")
    ax.set_ylabel("depth z (m)")
    ax.set_title("Side view")
    ax.legend(loc="best", frameon=False)
    panels = [
        (gs[2, 0], [("act_vbs", "VBS"), ("act_lcg", "LCG")], "%"),
        (gs[2, 1], [("pitch_deg", "pitch"), ("yaw_deg", "yaw")], "deg"),
        (gs[3, 0], [("act_stern", "stern"), ("act_rudder", "rudder")], "rad"),
        (gs[3, 1], [("act_rpm1", "rpm1"), ("act_rpm2", "rpm2"), ("u", "u x1000")], "rpm"),
    ]
    for g, series, unit in panels:
        ax = fig.add_subplot(g)
        for k, lab in series:
            y = P[:, c[k]] * (1000 if k == "u" else 1)
            ax.plot(t, y, lw=1, label=lab)
        ax.set_ylabel(unit)
        ax.set_xlabel("t (s)")
        ax.legend(loc="best", frameon=False, fontsize=8)
    fig.suptitle(f"{summary['name']}: path {summary['path']}, completed={summary['completed']}, "
                 f"t={summary['time_s']} s, max xtrack={summary['max_cross_track_m']} m, "
                 f"fails={summary['solver_fail_frac']:.1%}")
    fig.savefig(fname, dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------- missions

MISSION_START = [1.24, 0.0, 0.36, 0.0]


def run_mission(spec):
    """Mission run (control/mission.py): spec mission (file or dict), plant
    options as run(), start, timeout, post_s. Output as run(); plant.csv has
    the segment and the mission state per tick."""
    from smarc_modelling.control.mission import MissionController
    from smarc_modelling.control.mpcc_controller import TRACE_HEADER
    name = spec.get("name", "mission")
    platform = platform_for(spec)
    walls = platform["walls"]
    rate = float(spec.get("rate", 0.1))
    timeout = float(spec.get("timeout", 900.0))
    out = spec.get("out") or os.path.join(os.path.expanduser("~/dev/traces/pysim"),
                                          f"{name}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(out, exist_ok=True)
    logs = []
    t_wall0 = time.time()
    mc = MissionController(spec["mission"], walls=walls, limits=platform, rate=rate,
                           model_params=spec.get("model_set"),
                           log=lambda lvl, msg: logs.append((lvl, msg)) if lvl in ("warn",) or msg.startswith("Mission")
                           else None)
    for c in mc.ctrls:
        if hasattr(c, "watchdog_blocking"):
            c.watchdog_blocking = True
    t_setup = time.time() - t_wall0
    plant = make_plant(spec)
    sx, sy, sz, syaw = spec.get("start") or MISSION_START
    plant.reset(sx, sy, sz, syaw)
    start_info = pre_trigger(plant, mc.ctrls[0].cfg, spec)
    trace_f = open(os.path.join(out, "trace.csv"), "w", newline="")
    tw = csv.writer(trace_f)
    tw.writerow(TRACE_HEADER + ["segment", "mission_state"])
    rows, statuses, solve_times, completed, t = [], [], [], False, 0.0
    states = {"RUNNING": 0, "HOLD": 1, "DONE": 2}
    t_loop0 = time.time()
    while t < timeout:
        x13 = plant.x.copy()
        res = mc.step(x13, plant.feedback("vbs"), plant.feedback("lcg"), trace_time=lambda: (t, t_wall0 + t))
        cmd = res.command
        statuses.append(res.status)
        solve_times.append(res.solve_time)
        if res.trace_row is not None:
            tw.writerow(res.trace_row)
        roll, pitch, yaw = euler_deg(x13[3:7])
        rows.append([t] + list(x13) + [roll, pitch, yaw] + [plant.act[k] for k in ACT_KEYS]
                    + [float(cmd[k]) for k in ACT_KEYS]
                    + [res.segment, states[res.mission_state], res.status, int(res.emergency)])
        if mc.completed:
            completed = True
            break
        plant.advance(cmd, rate)
        t += rate
    trace_f.close()
    t_run = time.time() - t_loop0
    cols = (["t", "x", "y", "z", "qw", "qx", "qy", "qz", "u", "v", "w", "p", "q", "r",
             "roll_deg", "pitch_deg", "yaw_deg"] + [f"act_{k}" for k in ACT_KEYS]
            + [f"cmd_{k}" for k in ACT_KEYS] + ["segment", "mission_state", "status", "emergency"])
    eom, end_cmd = end_state(mc.ctrls[0].cfg, platform)
    n_run = len(rows)
    if completed and float(spec.get("post_s", 0.0)) > 0:
        t_end, seg = t, mc.segment

        def row_of(tp, x):
            r, pch, yw = euler_deg(x[3:7])
            return ([t_end + tp] + list(x) + [r, pch, yw] + [plant.act[k] for k in ACT_KEYS]
                    + [float(end_cmd[k]) for k in ACT_KEYS] + [seg, 3, 99, 0])
        rows += post_phase(plant, end_cmd, rate, float(spec["post_s"]), row_of)
    P = np.array(rows)
    with open(os.path.join(out, "plant.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(P.tolist())
    c = {k: i for i, k in enumerate(cols)}
    summary = summarize_mission(P[:n_run], c, mc, completed, statuses, solve_times, rate, walls)
    summary.update(name=name, mode="mission", mission=spec["mission"] if isinstance(spec["mission"], str) else "dict",
                   plant=spec.get("plant", "physical"), thrust_scale=float(spec.get("thrust_scale", 1.0)),
                   damping_scale=float(spec.get("damping_scale", 1.0)), deadband_rpm=platform.get("thruster_deadband_rpm"),
                   start=[sx, sy, sz, syaw], warnings=len([1 for l, _ in logs if l == "warn"]),
                   events=[f"{tk * rate:.1f} s: {e}" for tk, e in mc.events],
                   end_of_mission=eom, post=post_summary(rows[n_run:], c, P[n_run - 1, c["z"]]),
                   wall_time_s=round(t_run, 1), setup_time_s=round(t_setup, 1), out=out, **start_info)
    with open(os.path.join(out, "warnings.txt"), "w") as f:
        f.writelines(f"{m}\n" for _, m in logs)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    if spec.get("plot", True):
        plot_mission(P, c, mc, summary, os.path.join(out, "plot.png"))
    return summary


def summarize_mission(P, c, mc, completed, statuses, solve_times, rate, walls):
    """Per segment: path metrics (cross-track to the segment's path while it
    runs, end distance and angle when it completes) or area-turn metrics
    (swept radius of nose and tail about the centre, clearance to the area
    and to the walls, heading change done); whole mission: depth and pitch,
    failures, emergency time."""
    seg_col, st_col = P[:, c["segment"]].astype(int), P[:, c["mission_state"]].astype(int)
    t = P[:, c["t"]]
    st = np.array(statuses)
    L = (mc.ctrls[0].nmpc.limits["hull_nose"], mc.ctrls[0].nmpc.limits["hull_tail"])
    nose, tail = body_points_xy(P, c, L)
    wall = np.minimum.reduce([np.minimum(p[:, 0] - walls["x"][0], walls["x"][1] - p[:, 0]) for p in (nose, tail)]
                             + [np.minimum(p[:, 1] - walls["y"][0], walls["y"][1] - p[:, 1]) for p in (nose, tail)]
                             + [walls["z"][1] - p[:, 2] for p in (nose, tail)])
    segs = []
    for i, ctl in enumerate(mc.ctrls):
        m = (seg_col == i) & (st_col != 1)
        hold = (seg_col == i) & (st_col == 1)
        d = dict(index=i, type=mc.mission["segments"][i]["type"], ticks=int(m.sum()),
                 hold_s=round(float(hold.sum()) * rate, 1))
        if not m.any():
            segs.append(d)
            continue
        d.update(t_start=round(float(t[m][0]), 1), t_end=round(float(t[m][-1]), 1),
                 time_s=round(float(t[m][-1] - t[m][0]) + rate, 1),
                 done=bool(i < mc.segment or completed),
                 fail_frac=round(float(np.mean(st[:len(P)][m] != 0)), 4),
                 emergency_s=round(float(P[m, c["emergency"]].sum()) * rate, 1),
                 min_clear_walls_m=round(float(wall[m].min()), 3),
                 depth_range_m=[round(float(P[m, c["z"]].min()), 2), round(float(P[m, c["z"]].max()), 2)],
                 pitch_range_deg=[round(float(P[m, c["pitch_deg"]].min()), 1), round(float(P[m, c["pitch_deg"]].max()), 1)])
        if d["type"] == "path":
            s_ = np.linspace(0.0, ctl.theta_total, 3000)
            sp = np.column_stack((ctl._spl_x(s_), ctl._spl_y(s_), ctl._spl_z(s_)))
            pos = P[m][:, [c["x"], c["y"], c["z"]]]
            dist = np.array([np.sqrt(((sp - p) ** 2).sum(1)).min() for p in pos])
            joined = np.flatnonzero(dist < 0.1)
            dj = dist[joined[0]:] if joined.size else dist
            ee = getattr(ctl, "end_errors", None) or {}
            d.update(cross_track_max_m=round(float(dj.max()), 3), cross_track_rms_m=round(float(np.sqrt(np.mean(dj ** 2))), 3),
                     start_offset_m=round(float(dist[0]), 3),
                     end_dist_m=round(float(ee.get("dist", float("nan"))), 3),
                     end_angle_deg=round(float(ee.get("angle_deg", float("nan"))), 1))
        else:
            cen = ctl.centre
            r_n = np.linalg.norm(nose[m][:, :2] - cen, axis=1)
            r_t = np.linalg.norm(tail[m][:, :2] - cen, axis=1)
            R = float(ctl.cfg["area"]["radius"])
            sw = float(max(r_n.max(), r_t.max()))
            d.update(radius_m=R, heading_change_deg=float(ctl.cfg["area"]["heading_change_deg"]),
                     turned_deg=round(float(np.degrees(ctl.turned)), 1), swept_radius_m=round(sw, 3),
                     min_clear_area_m=round(R - sw, 3), stall_switches=int(ctl.stall_switches),
                     depth_dev_max_m=round(float(np.abs(P[m, c["z"]] - ctl.z_ref).max()), 3))
        segs.append(d)
    stime = np.array(solve_times)
    return dict(completed=bool(completed), time_s=round(float(t[-1]), 1), segments_done=int(mc.segment + completed),
                segments=segs,
                depth_range_m=[round(float(P[:, c["z"]].min()), 2), round(float(P[:, c["z"]].max()), 2)],
                pitch_range_deg=[round(float(P[:, c["pitch_deg"]].min()), 1), round(float(P[:, c["pitch_deg"]].max()), 1)],
                min_clear_walls_m=round(float(wall.min()), 3),
                solver_fail_frac=round(float(np.mean(st != 0)), 4),
                solver_fails=int(np.sum(st != 0)),
                emergency_s=round(float(P[:, c["emergency"]].sum()) * rate, 1),
                hold_s=round(float(np.sum(st_col == 1)) * rate, 1),
                solve_time_p95_ms=round(1000 * float(np.percentile(stime, 95)), 1),
                in_deadband=deadband_summary(P, c, rate), ticks=len(P))


def plot_mission(P, c, mc, summary, fname):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = P[:, c["t"]]
    seg = P[:, c["segment"]].astype(int)
    hold = P[:, c["mission_state"]] == 1
    fig = plt.figure(figsize=(15, 11), layout="constrained")
    gs = fig.add_gridspec(4, 2)
    ax = fig.add_subplot(gs[0:2, 0])
    W = summary.get("walls") or TANK_WALLS
    ax.plot([W["y"][0], W["y"][1], W["y"][1], W["y"][0], W["y"][0]],
            [W["x"][0], W["x"][0], W["x"][1], W["x"][1], W["x"][0]], color="k", lw=0.8)
    L = (mc.ctrls[0].nmpc.limits["hull_nose"], mc.ctrls[0].nmpc.limits["hull_tail"])
    nose, tail = body_points_xy(P, c, L)
    for i, ctl in enumerate(mc.ctrls):
        if mc.mission["segments"][i]["type"] == "path":
            s_ = np.linspace(0, ctl.theta_total, 400)
            ax.plot(ctl._spl_y(s_), ctl._spl_x(s_), color="0.6", lw=2.5, alpha=0.7)
        else:
            th = np.linspace(0, 2 * np.pi, 200)
            R = float(ctl.cfg["area"]["radius"])
            if ctl.centre is not None:
                ax.plot(ctl.centre[1] + R * np.sin(th), ctl.centre[0] + R * np.cos(th), "k--", lw=0.8)
    for i in range(0, len(P), max(1, len(P) // 150)):
        col = plt.cm.tab10(seg[i] % 10)
        ax.plot([tail[i, 1], nose[i, 1]], [tail[i, 0], nose[i, 0]], color=col, lw=0.6, alpha=0.6)
    for i in range(len(mc.ctrls)):
        m = seg == i
        ax.plot(P[m, c["y"]], P[m, c["x"]], color=plt.cm.tab10(i % 10), lw=1.2, label=f"segment {i}")
    ax.set_aspect("equal")
    ax.set_xlabel("y (m)")
    ax.set_ylabel("x (m)")
    ax.legend(fontsize=7, frameon=False)
    ax.set_title("Top view (hull every few ticks)")

    def shade(ax):
        for i in np.flatnonzero(np.diff(np.r_[0, hold.astype(int), 0]) == 1):
            j = i + np.flatnonzero(~hold[i:])[0] if (~hold[i:]).any() else len(hold) - 1
            ax.axvspan(t[i], t[min(j, len(t) - 1)], color="0.85")
        e = P[:, c["emergency"]] > 0
        if e.any():
            ax.plot(t[e], np.full(e.sum(), ax.get_ylim()[0]), "r|", ms=8)
    panels = [(gs[0, 1], [("z", "z (m)")], True), (gs[1, 1], [("pitch_deg", "pitch"), ("yaw_deg", "yaw")], False),
              (gs[2, 0], [("act_vbs", "VBS"), ("act_lcg", "LCG")], False),
              (gs[2, 1], [("cmd_rpm1", "rpm1 pub"), ("cmd_rpm2", "rpm2 pub")], False),
              (gs[3, 0], [("act_stern", "stern"), ("act_rudder", "rudder")], False),
              (gs[3, 1], [("u", "u")], False)]
    for g, series, inv in panels:
        ax = fig.add_subplot(g)
        for k, lab in series:
            ax.plot(t, P[:, c[k]], lw=0.9, label=lab)
        if inv:
            ax.invert_yaxis()
        shade(ax)
        ax.legend(fontsize=7, frameon=False)
        ax.set_xlabel("t (s)")
    fig.suptitle(f"{summary['name']}: completed={summary['completed']}, t={summary['time_s']} s, "
                 f"fails={summary['solver_fails']}, emergency {summary['emergency_s']} s (grey: hold between segments)")
    fig.savefig(fname, dpi=85)
    plt.close(fig)


# ---------------------------------------------------------------- batch

def _run_safe(spec):
    try:
        return run(spec)
    except Exception as exc:  # keep the batch going
        import traceback
        return dict(name=spec.get("name"), error=f"{exc}", traceback=traceback.format_exc())


def prebuild(specs):
    """Build each distinct solver once, serially, before workers load them."""
    from smarc_modelling.control.control import NMPC
    from smarc_modelling.control.mpcc_config import load_config
    from smarc_modelling.vehicles.SAM_casadi import SAM_casadi
    from smarc_modelling.control.controller_base import controller_params
    seen = set()
    from smarc_modelling.control.control import AreaTurnNMPC
    for sp in specs:
        cfg = load_config(sp.get("config"), sp.get("overrides") or [], kind=sp.get("mode"))
        plat = platform_for(sp)
        cls = AreaTurnNMPC if cfg.get("mode") == "area_turn" else NMPC
        mp = controller_params(cfg, sp.get("model_set"))
        n = cls(SAM_casadi(dt=cfg["ocp"]["step"], params=mp), cfg["ocp"]["step"],
                 cfg["ocp"]["horizon"], False, config=cfg, walls=plat["walls"], limits=plat,
                 control_period=float(sp.get("rate", 0.1)))
        d = n.export_dir()
        if d not in seen:
            seen.add(d)
            libs = ("libacados_ocp_solver_SAM_equation_system.so", "libacados_sim_solver_SAM_equation_system.so")
            if not all(os.path.exists(os.path.join(d, f)) for f in libs):
                n.setup()


SUMMARY_COLS = ["name", "completed", "time_s", "progress", "end_dist_m", "end_angle_deg", "max_cross_track_joined_m",
                "cross_track_rms_m",
                "depth_range_m", "pitch_range_deg", "mean_pitch_deg", "lcg_mean", "frac_reverse",
                "solver_fail_frac", "emergency_frac", "longest_stall_s", "wall_time_s"]


AREA_COLS = ["name", "plant", "area_radius_m", "completed", "time_to_complete_s", "turned_deg", "swept_radius_m",
             "min_clear_area_m", "min_clear_walls_m", "max_speed_ms", "depth_dev_max_m", "pitch_range_deg",
             "thrust_reversals", "solver_fail_frac", "solve_time_p95_ms", "solve_time_max_ms", "wall_time_s"]


def area_table(summaries):
    lines = ["| " + " | ".join(AREA_COLS) + " |", "|" + "---|" * len(AREA_COLS)]
    for s in summaries:
        if "error" in s:
            lines.append(f"| {s['name']} | ERROR: {s['error']} |")
            continue
        lines.append("| " + " | ".join(str(s.get(k)) for k in AREA_COLS) + " |")
    return "\n".join(lines)


MISSION_COLS = ["name", "plant", "completed", "time_s", "segments_done", "depth_range_m", "pitch_range_deg",
                "min_clear_walls_m", "solver_fails", "emergency_s", "hold_s", "solve_time_p95_ms"]


def mission_table(summaries):
    """One row per mission, then one per segment."""
    lines = ["| " + " | ".join(MISSION_COLS) + " |", "|" + "---|" * len(MISSION_COLS)]
    seg_lines = ["| mission | seg | type | done | time (s) | cross-track max/rms (m) | end dist (m) | end angle (deg) "
                 "| turned (deg) | swept r (m) | clear area (m) | clear walls (m) | depth (m) | pitch (deg) | fails | emergency (s) |",
                 "|" + "---|" * 16]
    for s in summaries:
        if "error" in s:
            lines.append(f"| {s['name']} | ERROR: {s['error']} |")
            continue
        lines.append("| " + " | ".join(str(s.get(k)) for k in MISSION_COLS) + " |")
        for g in s["segments"]:
            g = dict(g)
            ct = f"{g.get('cross_track_max_m', '')}/{g.get('cross_track_rms_m', '')}" if g["type"] == "path" else ""
            seg_lines.append(f"| {s['name']} | {g['index']} | {g['type']} | {g.get('done', False)} | {g.get('time_s', '')} | {ct} "
                             f"| {g.get('end_dist_m', '')} | {g.get('end_angle_deg', '')} | {g.get('turned_deg', '')} "
                             f"| {g.get('swept_radius_m', '')} | {g.get('min_clear_area_m', '')} | {g.get('min_clear_walls_m', '')} "
                             f"| {g.get('depth_range_m', '')} | {g.get('pitch_range_deg', '')} | {g.get('fail_frac', '')} | {g.get('emergency_s', '')} |")
    return "\n".join(lines + [""] + seg_lines)


def table(summaries):
    miss = [x for x in summaries if x.get("mode") == "mission"]
    if miss:
        rest = [x for x in summaries if x.get("mode") != "mission"]
        return mission_table(miss) + ("\n\n" + table(rest) if rest else "")
    lines = ["| " + " | ".join(SUMMARY_COLS + ["at limit (vbs/lcg/stern/rudder/rpm1/rpm2)"]) + " |",
             "|" + "---|" * (len(SUMMARY_COLS) + 1)]
    area = [x for x in summaries if x.get("mode") == "area_turn"]
    if area:
        rest = [x for x in summaries if x.get("mode") != "area_turn"]
        return area_table(area) + ("\n\n" + table(rest) if rest else "")
    for s in summaries:
        if "error" in s:
            lines.append(f"| {s['name']} | ERROR: {s['error']} |")
            continue
        lim = "/".join(f"{s['frac_at_limit'][k]:.2f}" for k in ACT_KEYS)
        lines.append("| " + " | ".join(str(s[k]) for k in SUMMARY_COLS) + f" | {lim} |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--path", default="360", help=f"{', '.join(PATHS)} or a CSV file (x,y,z,q0..q3,...)")
    ap.add_argument("--mission", default=None, help="mission file (control/mission.py); runs the mission")
    ap.add_argument("--mode", default=None, help="path (default) | area_turn (or a config file with mode:)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--config", default=None, help="MPCC config file merged over the default")
    ap.add_argument("-o", "--override", action="append", default=[], help="config override a.b.c=value")
    ap.add_argument("--thrust-scale", type=float, default=1.0, help="plant thrust multiplier")
    ap.add_argument("--plant-param", action="append", default=[], help="plant SAMParams group.name=value")
    ap.add_argument("--plant-dt", type=float, default=0.01)
    ap.add_argument("--model-set", default=None, help="controller model parameter set: default | sim | FILE")
    ap.add_argument("--plant-set", default=None, help="plant parameter set: default | sim | FILE")
    ap.add_argument("--plant", default="physical", help="physical (SAM_casadi) | unity (unity_plant.py)")
    ap.add_argument("--fail", default="", help="force solver failures in sim-time windows, e.g. 10:13,20:20.5")
    ap.add_argument("--start", type=float, nargs=4, default=None, metavar=("X", "Y", "Z", "YAW_DEG"))
    ap.add_argument("--pre-trigger-s", type=float, default=PRE_TRIGGER_S,
                    help="s of idle command before the first tick, as in Unity (0 = old start)")
    ap.add_argument("--pre-trigger-state", default="neutral", help="neutral | emergency (pre-handoff-06 wrapper)")
    ap.add_argument("--timeout", type=float, default=370.0, help="sim seconds")
    ap.add_argument("--post-s", type=float, default=0.0, help="after completion, hold the end-of-mission state this long")
    ap.add_argument("--deadband", type=float, nargs=2, default=None, metavar=("RPM1", "RPM2"),
                    help="propeller deadbands (controller and Unity-like plant); default: the platform's")
    ap.add_argument("--interp", nargs=3, default=None, metavar=("X", "Y", "Z"))
    ap.add_argument("--platform", default=DEFAULT_PLATFORM, help="platform file (for the tank walls)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--batch", default=None, help="YAML batch file")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args(argv)

    if a.batch:
        import yaml
        from multiprocessing import get_context
        with open(a.batch) as f:
            b = yaml.safe_load(f)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        root = a.out or os.path.expanduser(f"~/dev/traces/pysim/batch_{stamp}")
        specs = []
        for r in b["runs"]:
            sp = copy.deepcopy(b.get("defaults", {}))
            sp.update(r)
            sp["out"] = os.path.join(root, sp["name"])
            specs.append(sp)
        prebuild(specs)
        with get_context("spawn").Pool(a.jobs) as pool:
            sums = pool.map(_run_safe, specs)
        os.makedirs(root, exist_ok=True)
        tab = table(sums)
        with open(os.path.join(root, "summary.md"), "w") as f:
            f.write(tab + "\n")
        with open(os.path.join(root, "summaries.json"), "w") as f:
            json.dump(sums, f, indent=1)
        print(tab)
        print(f"\n{root}")
        return 0

    spec = dict(name=a.name or (a.mode or f"{a.path}"), path=a.path, mode=a.mode, config=a.config,
                overrides=a.override,
                thrust_scale=a.thrust_scale, plant_params=a.plant_param, plant_dt=a.plant_dt,
                model_set=a.model_set, plant_set=a.plant_set, plant=a.plant,
                fail_windows=parse_windows(a.fail),
                start=a.start, pre_trigger_s=a.pre_trigger_s, pre_trigger_state=a.pre_trigger_state,
                timeout=a.timeout, interp=a.interp, platform=a.platform, out=a.out, deadband_rpm=a.deadband, post_s=a.post_s, mission=a.mission,
                plot=not a.no_plot)
    s = run(spec)
    print(table([s]))
    print(json.dumps(s, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
