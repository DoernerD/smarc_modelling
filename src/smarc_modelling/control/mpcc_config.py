"""Load and check the MPCC controller configuration (config/mpcc_default.yaml).

A configuration is a nested dict with the same keys as the default file. A
user file or a list of dotted overrides ("addons.track_tube.enabled=false")
is merged over the default; unknown keys are an error, so a typo cannot
silently leave the default in place.
"""

import copy
import hashlib
import json
import os

import yaml

DEFAULT_PATH = os.path.join(os.path.dirname(__file__), "config", "mpcc_default.yaml")
DEFAULT_PATHS = {
    "path": DEFAULT_PATH,
    "area_turn": os.path.join(os.path.dirname(__file__), "config", "area_turn_default.yaml"),
}

# Order of the stage residuals in control.NMPC.compute_stage_cost.
STAGE_WEIGHT_KEYS = [
    "contour_x", "contour_y", "contour_z", "lag", "progress_speed", "heading",
    "pitch", "speed_sync", "rudder_angle", "stern_angle", "yaw_rate",
]
RATE_WEIGHT_KEYS = ["vbs", "lcg", "stern", "rudder", "rpm1", "rpm2", "delta_v_theta"]
# Add-on switches that act by zeroing stage weights.
WEIGHT_SWITCHES = {
    "angle_penalties": ["rudder_angle", "stern_angle"],
    "yaw_rate_penalty": ["yaw_rate"],
    "speed_sync": ["speed_sync"],
    "heading_term": ["heading"],
    "pitch_term": ["pitch"],
}
SLACK_KEYS = ["pos_x", "pos_y", "pos_z", "surge", "brake", "rpm_deadzone", "track", "pitch", "body"]


def _merge(base, over, path=""):
    for k, v in over.items():
        where = f"{path}.{k}" if path else k
        if k not in base:
            raise KeyError(f"unknown MPCC config key '{where}'")
        if isinstance(base[k], dict) and isinstance(v, dict):
            _merge(base[k], v, where)
        else:
            base[k] = v


def _dotted(cfg, item):
    key, _, raw = item.partition("=")
    if not _:
        raise ValueError(f"override '{item}' is not key=value")
    value = yaml.safe_load(raw)
    parts = key.strip().split(".")
    node = cfg
    for p in parts[:-1]:
        if not isinstance(node, dict) or p not in node:
            raise KeyError(f"unknown MPCC config key '{key}'")
        node = node[p]
    if not isinstance(node, dict) or parts[-1] not in node:
        raise KeyError(f"unknown MPCC config key '{key}'")
    node[parts[-1]] = value


def load_config(path=None, overrides=None, kind=None):
    """Default config of the mode, merged with the file at `path` (if any),
    then with `overrides`: a dict of the same shape, or a list of "a.b.c=value"
    strings. The mode is `kind` ("path" or "area_turn"), else the file's
    top-level `mode:` key, else "path"."""
    user = {}
    if path:
        with open(os.path.expanduser(path)) as f:
            user = yaml.safe_load(f) or {}
    kind = kind or user.get("mode") or "path"
    if kind not in DEFAULT_PATHS:
        raise ValueError(f"unknown controller mode {kind!r}: {', '.join(DEFAULT_PATHS)}")
    with open(DEFAULT_PATHS[kind]) as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("mode", kind)
    if user:
        _merge(cfg, user)
    if isinstance(overrides, dict):
        _merge(cfg, copy.deepcopy(overrides))
    elif overrides:
        for item in overrides:
            _dotted(cfg, item)
    return cfg


def stage_weights(cfg, apply_switches=True):
    """Stage-cost weight vector (11) with the add-on switches applied."""
    w = dict(cfg["weights"])
    if apply_switches:
        for addon, keys in WEIGHT_SWITCHES.items():
            if not cfg["addons"][addon]["enabled"]:
                for k in keys:
                    w[k] = 0.0
    return [float(w[k]) for k in STAGE_WEIGHT_KEYS]


def rate_weights(cfg):
    return [float(cfg["rate_weights"][k]) for k in RATE_WEIGHT_KEYS]


def position_box(cfg, walls=None):
    """(lower[3], upper[3]) for the vehicle centre in the mocap frame (z down).

    `walls` is the platform's {"x": [min, max], "y": [...], "z": [...]}.
    Without walls, or while bounds.position_box.override is set, the override
    is used.
    """
    pb = cfg["bounds"]["position_box"]
    if pb.get("override") or walls is None:
        o = pb["override"]
        if not o:
            raise ValueError("position box: override is null and the platform gives no walls")
        return [o["x"][0], o["y"][0], o["z"][0]], [o["x"][1], o["y"][1], o["z"][1]]
    m = float(pb["margin"])
    lo = [float(walls["x"][0]), float(walls["y"][0]) + m, float(pb["surface_z"])]
    hi = [float(walls["x"][1]) - m, float(walls["y"][1]) - m, float(walls["z"][1]) - m]
    return lo, hi


def build_settings(cfg):
    """The settings that are compiled into the solver."""
    a = cfg["addons"]
    out = {"mode": cfg.get("mode", "path"), "ocp": cfg["ocp"],
           "rpm_deadzone": {"rpm": a["rpm_deadzone"]["rpm"]}}
    if "brake_funnel" in a:
        out["brake_funnel"] = {k: a["brake_funnel"][k] for k in ("a_brake", "d_eps")}
    return out


def build_key(cfg, model_params_repr=""):
    """Short hash of everything that goes into the generated code: the [R]
    settings, the formulation and model source files, the controller model's
    parameters and the acados_template version."""
    here = os.path.dirname(__file__)
    vehicles = os.path.join(os.path.dirname(here), "vehicles")
    h = hashlib.sha256()
    h.update(json.dumps(build_settings(cfg), sort_keys=True).encode())
    for f in (os.path.join(here, "control.py"),
              os.path.join(vehicles, "SAM_casadi.py"),
              os.path.join(vehicles, "sam_params.py"),
              os.path.join(vehicles, "sam_actuators.py")):
        with open(f, "rb") as fh:
            h.update(fh.read())
    h.update(model_params_repr.encode())
    try:
        import acados_template
        h.update(str(getattr(acados_template, "__version__", "")).encode())
    except Exception:
        pass
    return h.hexdigest()[:12]
