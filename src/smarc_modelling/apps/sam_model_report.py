#!/usr/bin/env python3
"""
sam_model_report.py

Prints a fixed set of responses of the SAM_casadi model. It is the
before/after instrument for model changes: run it on two commits and diff the
output.

    python3 -m smarc_modelling.apps.sam_model_report            # text
    python3 -m smarc_modelling.apps.sam_model_report --json f   # also write JSON

All cases use the controller's export model, SAM_casadi().dynamics(export=True),
with state x = [eta(7), nu(6)] and input u = [vbs, lcg, delta_s, delta_r, rpm1, rpm2].
Units: SI, angles in rad unless the label says deg.
"""

import argparse
import json
import math

import casadi as ca
import numpy as np

from smarc_modelling.vehicles.SAM_casadi import SAM_casadi

D2R = math.pi / 180.0
DELTA_MAX = 7 * D2R  # actuator bound used by the MPCC (control.py)
RPM = 400.0
U0 = 0.3  # surge speed for the force/acceleration cases (m/s)


def quat_pitch(theta):
    return np.array([math.cos(theta / 2), 0.0, math.sin(theta / 2), 0.0])


def state(nu=None, quat=None):
    x = np.zeros(13)
    x[3:7] = quat if quat is not None else [1, 0, 0, 0]
    if nu is not None:
        x[7:13] = nu
    return x


def build():
    """Return casadi functions for the model's internal quantities and x_dot."""
    sam = SAM_casadi()
    f_xdot = sam.dynamics(export=True)

    x = ca.MX.sym("x", 13)
    u = ca.MX.sym("u", 6)
    sam.calculate_system_state(x[7:13], x[0:7], u)
    sam.calculate_cg()
    sam.update_inertias()
    sam.calculate_M()
    sam.calculate_C()
    sam.calculate_D()
    sam.calculate_g()
    sam.calculate_tau(u)
    f_parts = ca.Function(
        "parts",
        [x, u],
        [sam.m, sam.p_OG_O, sam.g_vec, sam.tau, sam.M, sam.C, sam.D],
        ["x", "u"],
        ["m", "p_OG_O", "g", "tau", "M", "C", "D"],
    )
    return sam, f_xdot, f_parts


def np_(v):
    return np.array(ca.DM(v)).astype(float).squeeze()


def rk4_sim(f_xdot, x0, u, T, dt=0.01):
    x = x0.copy()
    for _ in range(int(round(T / dt))):
        k1 = np_(f_xdot(x, u))
        k2 = np_(f_xdot(x + dt / 2 * k1, u))
        k3 = np_(f_xdot(x + dt / 2 * k2, u))
        k4 = np_(f_xdot(x + dt * k3, u))
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        x[3:7] /= np.linalg.norm(x[3:7])
    return x


def quat_to_euler(q):
    q0, q1, q2, q3 = q
    phi = math.atan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1**2 + q2**2))
    theta = math.asin(max(-1.0, min(1.0, 2 * (q0 * q2 - q3 * q1))))
    psi = math.atan2(2 * (q0 * q3 + q1 * q2), 1 - 2 * (q2**2 + q3**2))
    return phi, theta, psi


def static_pitch(f_parts, vbs, lcg):
    """Pitch angle where the restoring pitch moment vanishes (bisection on
    the model's own g vector), searched over (-89, 89) deg."""
    u = np.array([vbs, lcg, 0, 0, 0, 0], float)

    def m_pitch(th):
        return float(np_(f_parts(state(quat=quat_pitch(th)), u)[2])[4])

    grid = np.linspace(-89, 89, 357) * D2R
    vals = [m_pitch(t) for t in grid]
    # Stable equilibrium: restoring term g_theta goes from - to + with theta
    # (moment on the vehicle is -g).
    for a, b, fa, fb in zip(grid[:-1], grid[1:], vals[:-1], vals[1:]):
        if fa <= 0 < fb or fa < 0 <= fb:
            for _ in range(60):
                c = 0.5 * (a + b)
                if m_pitch(c) <= 0:
                    a = c
                else:
                    b = c
            return 0.5 * (a + b)
    return float("nan")


def fmt(v, p=4):
    v = np.atleast_1d(np.asarray(v, float))
    return "[" + ", ".join(f"{e: .{p}g}" for e in v) + "]"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--json", help="also write all numbers to this JSON file")
    args = ap.parse_args()

    sam, f_xdot, f_parts = build()
    out = {}
    lines = []

    def emit(key, val, p=4):
        out[key] = np.atleast_1d(np.asarray(val, float)).tolist()
        lines.append(f"{key:<44s} {fmt(val, p)}")

    lines.append("# SAM_casadi model report")
    lines.append(f"# rpm={RPM:g}, u0={U0:g} m/s, delta_max={DELTA_MAX / D2R:g} deg")

    lines.append("\n## Mass, CG (from CO, m) and restoring vector g (at rest, level)")
    for vbs in (0, 50, 100):
        for lcg in (0, 50, 100):
            u = np.array([vbs, lcg, 0, 0, 0, 0], float)
            m, pg, g, *_ = f_parts(state(), u)
            tag = f"vbs{vbs:03d}_lcg{lcg:03d}"
            emit(f"mass[{tag}]", np_(m), 6)
            emit(f"cg[{tag}]", np_(pg) * 1, 5)
            emit(f"g[{tag}]", np_(g), 4)

    lines.append(f"\n## Propeller tau at u={U0} m/s, vbs=50, lcg=50")
    cases = {
        "straight": [0, 0, RPM, RPM],
        "rudder+7": [0, DELTA_MAX, RPM, RPM],
        "stern+7": [DELTA_MAX, 0, RPM, RPM],
        "reverse": [0, 0, -RPM, -RPM],
        "prop1_only": [0, 0, RPM, 0],
        "prop2_only": [0, 0, 0, RPM],
    }
    x_u0 = state(nu=[U0, 0, 0, 0, 0, 0])
    for name, (ds, dr, n1, n2) in cases.items():
        u = np.array([50, 50, ds, dr, n1, n2], float)
        tau = np_(f_parts(x_u0, u)[3])
        emit(f"tau[{name}]", tau, 4)

    lines.append(f"\n## Initial nu_dot at u={U0} m/s, level, vbs=50, lcg=50")
    for name in ("straight", "rudder+7", "stern+7"):
        ds, dr, n1, n2 = cases[name]
        u = np.array([50, 50, ds, dr, n1, n2], float)
        emit(f"nu_dot[{name}]", np_(f_xdot(x_u0, u))[7:13], 4)
    emit("nu_dot[rest, no input]", np_(f_xdot(state(), np.array([50, 50, 0, 0, 0, 0.0])))[7:13], 4)

    lines.append("\n## Steady surge speed (60 s from rest, vbs=50, lcg=50)")
    for rpm in (100, 200, 400, -400):
        u = np.array([50, 50, 0, 0, rpm, rpm], float)
        xf = rk4_sim(f_xdot, state(), u, 60.0)
        emit(f"u_ss[rpm={rpm}]", xf[7], 4)

    lines.append(f"\n## 40 s full rudder (+7 deg), rpm={RPM:g}, from rest, vbs=50, lcg=50")
    u = np.array([50, 50, 0, DELTA_MAX, RPM, RPM], float)
    xf = rk4_sim(f_xdot, state(), u, 40.0)
    phi, theta, psi = quat_to_euler(xf[3:7])
    nu = xf[7:13]
    U = float(np.linalg.norm(nu[:3]))
    emit("rudder40.nu_final", nu, 4)
    emit("rudder40.euler_deg_final[phi,theta,psi]", np.array([phi, theta, psi]) / D2R, 4)
    emit("rudder40.yaw_rate", nu[5], 4)
    emit("rudder40.turn_radius_m(U/r)", U / nu[5] if abs(nu[5]) > 1e-9 else float("inf"), 4)

    lines.append("\n## Static pitch (vbs=50), deg; negative = nose down")
    for lcg in (0, 50, 100):
        emit(f"static_pitch_deg[lcg={lcg}]", static_pitch(f_parts, 50, lcg) / D2R, 4)

    print("\n".join(lines))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
