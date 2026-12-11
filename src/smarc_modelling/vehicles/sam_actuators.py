"""SAM actuator dynamics: one law shared by the controller's OCP, the Python
plant and the controller's actuator estimators.

Each actuator has a command c (what is sent) and a position a (what acts on
the vehicle). With the identified time constant tau and rate limit `rate`
(sam_params.Identified, <name>_tau and <name>_rate):

    tau > 0:  a_dot = rate * sat((c - a) / (tau * rate))       lag, rate-limited
              a_dot = (c - a) / tau                            if rate == 0
    tau = 0:  a = c, and the command itself is rate-limited by `rate`
              (0 = unlimited)

with sat(s) = s / (1 + s^6)^(1/6), a smooth version of clip(s, -1, 1). The
law is then a smooth version of clip((c - a) / tau, -rate, rate), the law
fitted in sysid stage 5 (identify.lag_sim), and differentiable for the
solver. On the recorded sim VBS step run (act_vbs) the RMS error against the
feedback is 0.60 % with sat, 0.54 % with the clip law and 1.10 % with tanh;
LCG 4.49 / 4.48 / 4.66 % (sysid/actuator_check.py).
"""

import math

import numpy as np

# Propeller input of the controller's model (SAM_casadi thrust_input "n2"):
# s = n*|n| / N2_SCALE_RPM, "rpm-equivalent" units (s = 500 at 500 rpm, 80 at
# 200 rpm). The model's thrust is linear in s, so it is smooth through zero
# with a nonzero gradient there.
N2_SCALE_RPM = 500.0


def rpm_to_n2(rpm):
    return rpm * abs(rpm) / N2_SCALE_RPM


def n2_to_rpm(s):
    return math.copysign(math.sqrt(abs(s) * N2_SCALE_RPM), s)

ACT_KEYS = ["vbs", "lcg", "stern", "rudder", "rpm1", "rpm2"]
# Parameter prefix per actuator in sam_params.Identified.
_PREFIX = {"vbs": "vbs", "lcg": "lcg", "stern": "tv", "rudder": "tv", "rpm1": "rpm", "rpm2": "rpm"}


def laws(params):
    """{key: (tau, rate)} for the six actuators, from a SAMParams."""
    idn = params.identified
    return {k: (float(getattr(idn, f"{_PREFIX[k]}_tau")), float(getattr(idn, f"{_PREFIX[k]}_rate")))
            for k in ACT_KEYS}


def lagged(params):
    """Keys of the actuators with a lag (tau > 0), in ACT_KEYS order."""
    lw = laws(params)
    return [k for k in ACT_KEYS if lw[k][0] > 0.0]


def sat(s):
    """Smooth unit saturation s / (1 + s^6)^(1/6) (numpy or casadi)."""
    return s / (1.0 + s**6) ** (1.0 / 6.0)


def rate(a, c, tau, rate_max):
    """a_dot for tau > 0 (numpy or casadi expressions)."""
    if rate_max and rate_max > 0.0:
        return rate_max * sat((c - a) / (tau * rate_max))
    return (c - a) / tau


def step(a, c, tau, rate_max, dt, max_substep=0.01):
    """Advance a position over dt toward a constant command c (RK4 substeps).
    tau = 0: a = c moved at most rate_max * dt (rate_max 0 = at once)."""
    if tau <= 0.0:
        if rate_max and rate_max > 0.0:
            d = rate_max * dt
            return a + min(max(c - a, -d), d)
        return c
    n = max(1, int(math.ceil(dt / max_substep)))
    h = dt / n
    for _ in range(n):
        k1 = rate(a, c, tau, rate_max)
        k2 = rate(a + h / 2 * k1, c, tau, rate_max)
        k3 = rate(a + h / 2 * k2, c, tau, rate_max)
        k4 = rate(a + h * k3, c, tau, rate_max)
        a = a + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return a
