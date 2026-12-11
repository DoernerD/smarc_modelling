#!/usr/bin/env python3
"""
sam_params.py: every numeric parameter of the SAM_casadi model, in one place.

Three groups:

- Geometry:   positions, lengths, masses, actuator limits. Measured or taken
              from drawings/reports. Never tuned.
- Derived:    added-mass and inertia factors. Computed from geometry or taken
              from standard formulas.
- Identified: quantities to be fitted to data. Values here are placeholders
              or hand-fits.

A fourth, small group (Numerics) holds smoothing and regularisation constants
that keep the model differentiable for acados. They are not physical.

Frames (Mirzaeedodangeh, "SAM Modeling Report", Jan 2025, referred to below as
[MR]): body frame origin CO mid-vehicle on the symmetry axis, x forward,
y starboard, z down; the centre of buoyancy is at CO. Frame C sits at the end
of the thruster shaft (stern) on the symmetry axis, axes parallel to the body
frame. Vectors are named p_<from><to>_<expressed in> (Tedrake's monogram).

Every field carries a one-line source note in its metadata; print them with
`describe(SAMParams())`.
"""

import os
from dataclasses import dataclass, field, fields, is_dataclass

import numpy as np


def _p(value, note):
    """Field with a source note. Arrays get a default_factory."""
    if isinstance(value, (list, tuple, np.ndarray)):
        arr = np.array(value, float)
        return field(default_factory=lambda: arr.copy(), metadata={"note": note})
    return field(default=value, metadata={"note": note})


@dataclass
class Geometry:
    # Physical constants
    rho_w: float = _p(1026.0, "sea-water density (kg/m^3), standard value")
    g: float = _p(9.81, "gravity (m/s^2)")

    # Frames
    p_OC_O: np.ndarray = _p([-0.75, 0.0, 0.0], "CO -> frame C (m), [MR]: C at stern end of shaft, on the symmetry axis")
    p_OB_O: np.ndarray = _p([0.0, 0.0, 0.0], "CO -> centre of buoyancy (m); CB at CO by frame definition [MR]")

    # Solid structure (hull and everything that does not move)
    l_ss: float = _p(1.5, "hull length (m) used for added mass; UNVERIFIED, param table says 1.336")
    d_ss: float = _p(0.19, "hull diameter (m) used for added mass; UNVERIFIED, param table says 0.125")
    m_ss: float = _p(14.9, "mass of the solid structure (kg), legacy code value")

    # VBS
    r_vbs: float = _p(0.0425, "VBS chamber radius (m), [MR]")
    l_vbs: float = _p(0.045, "VBS piston stroke (m), [MR]")
    p_CVbs_O: np.ndarray = _p([0.404, 0.0, 0.0125], "C -> VBS water (m), [MR]; h_vbs = 0.0125")

    # LCG
    l_lcg_l: float = _p(0.223, "length of the LCG battery pack (m), [MR]")
    l_lcg_r: float = _p(0.05, "LCG travel (m), [MR] table; UNVERIFIED (code has used 0.06, 0.10, 0.15), measure on the vehicle")
    m_lcg: float = _p(2.6, "LCG moving mass (kg); UNVERIFIED, param table says 3.5")
    h_lcg_dim: float = _p(0.08, "LCG pack height/diameter (m), used for its own inertia")
    x_CLcg0: float = _p(0.608, "C -> rear end of LCG travel, x (m); pack centre is l_lcg_l/2 further forward")
    h_lcg: float = _p(0.025, "LCG vertical offset below midline (m), [MR] h_lcg")

    # Propellers
    n_p: int = _p(2, "number of propellers")
    p_CTp_T: np.ndarray = _p([[-0.056, 0.0, 0.0], [-0.077, 0.0, 0.0]], "C -> propeller i in thruster frame (m), [MR] l_tp = 0.056, 0.077 behind C")
    D_prop: float = _p(0.14, "propeller diameter (m)")
    rpm_max: float = _p(1525.0, "propeller rpm limit (+/-)")
    rpm_dot_max: float = _p(100.0, "propeller rpm rate limit (rpm/s)")


@dataclass
class Derived:
    r44: float = _p(0.3, "added roll inertia A44 = r44 * Ix (Fossen 2021, sec. 8.4.2)")
    inertia_factor: float = _p(1.0, "roll-inertia multiplier; 1 = no compensation (was 10, hand-tuned)")


@dataclass
class Identified:
    vbs_neutral: float = _p(50.0, "VBS input (%) at which W = B; sets B. Assumption, to be checked in the tank")
    # PLACEHOLDER until the static tank test. Chosen so that at VBS 50 / LCG 50 the
    # total CG is 7 mm below CB (z) and the vehicle is in level pitch trim (x_G = 0):
    # p_OSsg = (m * [0, 0, 0.007] - m_vbs p_OVbs - m_lcg p_OLcg) / m_ss, then minus p_OC_O.
    p_CSsg_O: np.ndarray = _p([0.75400165, 0.0, 0.00381071], "C -> CG of solid structure (m); PLACEHOLDER for z_G = 7 mm, level trim at VBS/LCG 50")
    fwd_prop_scaling: float = _p(5.0, "thrust/torque divisor forward; hand-fitted to old model, STALE")
    rev_prop_scaling: float = _p(10.0, "thrust/torque divisor reverse; hand-fitted to old model, STALE")
    # Quadratic damping D = diag(c_i |nu_i|). Hand-fitted to the old model ('turbo turning'); STALE.
    Xuu: float = _p(50.0, "surge quadratic damping (N s^2/m^2); hand-fitted to old model, STALE")
    Yvv: float = _p(2000.0, "sway quadratic damping; hand-fitted to old model, STALE")
    Zww: float = _p(1500.0, "heave quadratic damping; hand-fitted to old model, STALE")
    Kpp: float = _p(40.0, "roll quadratic damping; hand-fitted to old model, STALE")
    Mqq: float = _p(150.0, "pitch quadratic damping; hand-fitted to old model, STALE")
    Nrr: float = _p(150.0, "yaw quadratic damping; hand-fitted to old model, STALE")
    # Linear damping, added to the quadratic terms: D_ii = c_i + c_ii |nu_i|.
    # Default 0: the model is then exactly the quadratic-only model.
    Xu: float = _p(0.0, "surge linear damping (N s/m); 0 = off")
    Yv: float = _p(0.0, "sway linear damping (N s/m); 0 = off")
    Zw: float = _p(0.0, "heave linear damping (N s/m); 0 = off")
    Kp: float = _p(0.0, "roll linear damping (N m s); 0 = off")
    Mq: float = _p(0.0, "pitch linear damping (N m s); 0 = off")
    Nr: float = _p(0.0, "yaw linear damping (N m s); 0 = off")
    # Propeller open-water coefficients (smooth cubic law, see calculate_propeller_force)
    KT_0: float = _p(0.4566, "thrust coeff at J=0; source unknown, STALE")
    KQ_0: float = _p(0.0700, "torque coeff at J=0; source unknown, STALE")
    KT_max: float = _p(0.1798, "thrust coeff at J=Ja_max; source unknown, STALE")
    KQ_max: float = _p(0.0312, "torque coeff at J=Ja_max; source unknown, STALE")
    Ja_max: float = _p(0.6632, "advance ratio at zero-ish thrust; source unknown, STALE")
    # Actuator dynamics: position a follows the command c as
    #   a_dot = rate * tanh((c - a) / (tau * rate))   (tau > 0: first-order lag, rate-limited)
    #   a = c, |c_dot| <= rate                          (tau = 0: no lag; rate bounds the command)
    # rate = 0 with tau > 0 means a lag without a rate limit. The controller's
    # OCP and the Python plant both use these values.
    # Real vehicle: ALL PLACEHOLDERS until the tank actuator steps
    # (sam_diving_controller/doc/tank_excitation_notes.md) are identified.
    vbs_tau: float = _p(2.0, "VBS lag time constant (s); PLACEHOLDER, to identify on the vehicle")
    vbs_rate: float = _p(7.0, "VBS rate limit (%/s); PLACEHOLDER (old estimate, FIXME in code), to identify")
    lcg_tau: float = _p(0.5, "LCG lag time constant (s); PLACEHOLDER, to identify on the vehicle")
    lcg_rate: float = _p(15.0, "LCG rate limit (%/s); PLACEHOLDER (old estimate, FIXME in code), to identify")
    tv_tau: float = _p(0.0, "thrust-vector lag (s); 0 = immediate (sim applies it at once); real value unknown")
    tv_rate: float = _p(0.0, "thrust-vector rate limit in the lag (rad/s); 0 = none; used only with tv_tau > 0")
    rpm_tau: float = _p(0.0, "propeller rpm lag (s); 0 = immediate (sim applies it at once); real value unknown")
    rpm_rate: float = _p(0.0, "propeller rpm rate limit in the lag (rpm/s); 0 = none; used only with rpm_tau > 0")


@dataclass
class Numerics:
    gamma: float = _p(100.0, "quaternion normalisation gain in eta_dynamics")
    eps_M: float = _p(1e-10, "Tikhonov ridge on M for the linear solve")
    eps_abs: float = _p(1e-9, "smoothing in abs_smooth(x) = sqrt(x^2 + eps)")
    k_switch: float = _p(100.0, "tanh sharpness of the forward/reverse thrust switch (per rps)")
    n_ref: float = _p(5.0, "rps at which the advance-ratio term fades in")
    sharp: float = _p(8.0, "sharpness of the advance-ratio fade-in")
    thrust_n0_rpm: float = _p(0.0, "thrust law n*sqrt(n^2 + n0^2) instead of n*|n| (0 = n*|n|); "
                                   "gives the thrust a nonzero gradient at n = 0 (controller model only, "
                                   "see control config ocp.thrust_n0_rpm)")


@dataclass
class SAMParams:
    geometry: Geometry = field(default_factory=Geometry)
    derived: Derived = field(default_factory=Derived)
    identified: Identified = field(default_factory=Identified)
    numerics: Numerics = field(default_factory=Numerics)


def describe(obj, prefix=""):
    """Return 'name = value  # note' lines for a params object."""
    lines = []
    for f in fields(obj):
        v = getattr(obj, f.name)
        if is_dataclass(v):
            lines.append(f"[{f.name}]")
            lines += describe(v, prefix + "  ")
        else:
            val = np.array2string(np.asarray(v), separator=", ") if isinstance(v, np.ndarray) else repr(v)
            lines.append(f"{prefix}{f.name} = {val}  # {f.metadata.get('note', '')}")
    return lines


PARAMS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "params")


def params_path(name):
    """Path of a named parameter set (vehicles/params/sam_<name>.yaml), or
    `name` itself if it is a file."""
    if os.path.isfile(os.path.expanduser(name)):
        return os.path.expanduser(name)
    path = os.path.join(PARAMS_DIR, f"sam_{name}.yaml")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no parameter set '{name}' ({path})")
    return path


def apply_overrides(params, overrides):
    """Set fields from a nested dict {group: {name: value}}. Unknown groups or
    names raise; arrays keep their shape."""
    for group, values in (overrides or {}).items():
        obj = getattr(params, group, None)
        if obj is None or not is_dataclass(obj):
            raise KeyError(f"no parameter group '{group}'")
        for name, value in values.items():
            if not hasattr(obj, name):
                raise KeyError(f"no parameter {group}.{name}")
            old = getattr(obj, name)
            if isinstance(old, np.ndarray):
                value = np.array(value, float).reshape(old.shape)
            elif isinstance(old, int) and not isinstance(old, bool):
                value = int(value)
            else:
                value = float(value)
            setattr(obj, name, value)
    return params


def load_params(name=None):
    """SAMParams for a parameter set: None or "default" = the defaults in this
    file; "sim" = vehicles/params/sam_sim.yaml; or a YAML file path. A set
    file holds only the values that differ from the defaults, under their
    group names (identified:, geometry:, ...)."""
    p = SAMParams()
    if name in (None, "", "default"):
        return p
    import yaml
    with open(params_path(name)) as f:
        data = yaml.safe_load(f) or {}
    data = {k: v for k, v in data.items() if k in ("geometry", "derived", "identified", "numerics")}
    return apply_overrides(p, data)


if __name__ == "__main__":
    print("\n".join(describe(SAMParams())))
