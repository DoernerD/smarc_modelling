"""Propeller input in n2 units and the RPM deadband map (handoff 07)."""

import casadi as ca
import numpy as np
import pytest

from smarc_modelling.control.controller_base import ThrusterMap
from smarc_modelling.vehicles import sam_actuators
from smarc_modelling.vehicles.SAM_casadi import SAM_casadi
from smarc_modelling.vehicles.sam_params import load_params


def _tau_fn(thrust_input):
    p = load_params("sim")
    p.numerics.thrust_input = thrust_input
    sam = SAM_casadi(dt=0.1, params=p)
    f = sam.dynamics(export=True)
    x = ca.MX.sym("x", 13)
    u = ca.MX.sym("u", 6)
    return ca.Function("f", [x, u], [f(x, u)])


@pytest.mark.parametrize("rpm", [-500.0, -230.0, -40.0, 0.0, 35.0, 150.0, 260.0, 450.0])
def test_n2_input_matches_rpm_law(rpm):
    """Same dynamics whether the propellers are given as rpm or as n|n|/scale."""
    f_rpm, f_n2 = _tau_fn("rpm"), _tau_fn("n2")
    rng = np.random.default_rng(int(abs(rpm)) + 1)
    for _ in range(5):
        x = np.r_[rng.normal(size=3), [1, 0, 0, 0], rng.normal(scale=0.2, size=6)]
        x[3:7] /= np.linalg.norm(x[3:7])
        u = np.r_[50, 50, 0.05, -0.03, rpm, rpm]
        un = u.copy()
        un[4:] = sam_actuators.rpm_to_n2(rpm)
        a, b = np.array(f_rpm(x, u)).ravel(), np.array(f_n2(x, un)).ravel()
        # The n2 form smooths |n| only under ~2 rpm and the fwd/rev switch over ~20 rpm.
        tol = 2e-3 if abs(rpm) > 30 else 5e-2
        assert np.allclose(a, b, atol=tol * max(1.0, np.abs(a).max())), (rpm, a - b)


def test_n2_thrust_gradient_nonzero_at_zero():
    f = _tau_fn("n2")
    x = ca.DM([4, 0, 1.5, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    u = ca.MX.sym("u", 6)
    J = ca.Function("J", [u], [ca.jacobian(f(x, u)[7], u)])
    g = np.array(J(ca.DM([50, 50, 0, 0, 0, 0]))).ravel()
    assert abs(g[4]) > 1e-6 and abs(g[5]) > 1e-6


def test_conversions_roundtrip():
    for r in (-500, -201, -3, 0, 7, 199.5, 450):
        assert sam_actuators.n2_to_rpm(sam_actuators.rpm_to_n2(r)) == pytest.approx(r, abs=1e-9)


@pytest.mark.parametrize("req_rpm", [-190.0, -120.0, -30.0, 0.0, 25.0, 100.0, 141.0, 180.0, 205.0])
def test_map_never_inside_deadband_and_average(req_rpm):
    m = ThrusterMap(200.0, "sigma_delta", on_margin_rpm=10.0, min_dwell_ticks=3)
    s_req = sam_actuators.rpm_to_n2(req_rpm)
    outs = np.array([m(s_req) for _ in range(600)])
    inside = (np.abs(outs) > 0.5) & (np.abs(outs) < 200.0)
    assert not inside.any()
    avg = np.mean([sam_actuators.rpm_to_n2(o) for o in outs])
    if abs(req_rpm) >= 210.0:
        assert np.all(outs == pytest.approx(req_rpm))
    else:
        assert avg == pytest.approx(s_req, abs=0.03 * sam_actuators.rpm_to_n2(210.0))


def test_map_dwell():
    m = ThrusterMap(200.0, "sigma_delta", on_margin_rpm=10.0, min_dwell_ticks=3)
    outs = [m(sam_actuators.rpm_to_n2(148.0)) for _ in range(300)]   # half thrust
    levels = [0 if abs(o) < 0.5 else 1 for o in outs]
    runs, n = [], 1
    for a, b in zip(levels, levels[1:]):
        if a == b:
            n += 1
        else:
            runs.append(n)
            n = 1
    assert min(runs[1:]) >= 3            # the first run continues the idle state


def test_map_without_deadband_passes_through():
    m = ThrusterMap(0.0)
    for r in (-300.0, -50.0, 0.0, 12.0, 199.0):
        assert m(sam_actuators.rpm_to_n2(r)) == pytest.approx(r)
    m = ThrusterMap(200.0, "off")
    assert m(sam_actuators.rpm_to_n2(120.0)) == pytest.approx(120.0)
