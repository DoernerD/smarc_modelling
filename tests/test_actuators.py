"""Actuator dynamics (vehicles/sam_actuators.py) and their use in the OCP model."""

import casadi as ca
import numpy as np
import pytest

from smarc_modelling.vehicles import sam_actuators as act
from smarc_modelling.vehicles.sam_params import SAMParams, load_params


def test_sat_is_smooth_unit_saturation():
    s = np.linspace(-5, 5, 1001)
    y = act.sat(s)
    assert np.all(np.abs(y) < 1.0)
    assert np.allclose(act.sat(np.array([1e-4])), 1e-4, rtol=1e-6)   # slope 1 at 0
    assert act.sat(np.array([5.0]))[0] > 0.999
    assert np.all(np.diff(y) > 0)                                    # monotone


def test_small_step_is_first_order_lag():
    tau, rate = 2.0, 1000.0  # rate far away: pure lag
    a = act.step(0.0, 1.0, tau, rate, dt=tau)
    assert a == pytest.approx(1 - np.exp(-1), abs=1e-3)


def test_large_step_is_rate_limited():
    tau, rate = 2.86, 22.8
    a = act.step(0.0, 100.0, tau, rate, dt=1.0)
    assert a == pytest.approx(rate, rel=0.05)  # smooth knee: 22.2 after 1 s


def test_tau_zero_is_command_or_rate_limited_command():
    assert act.step(10.0, 50.0, 0.0, 0.0, dt=0.1) == 50.0
    assert act.step(10.0, 50.0, 0.0, 7.0, dt=0.1) == pytest.approx(10.7)


def test_parameter_sets():
    d = act.laws(SAMParams())
    assert act.lagged(SAMParams()) == ["vbs", "lcg"]          # TV and RPM immediate by default
    assert d["stern"] == (0.0, 0.0) and d["rpm1"] == (0.0, 0.0)
    s = act.laws(load_params("sim"))
    assert s["vbs"] == pytest.approx((2.8635, 22.791))
    assert s["lcg"] == pytest.approx((0.87059, 143.52))


def test_tv_rpm_lag_option():
    p = SAMParams()
    p.identified.tv_tau = 0.2
    p.identified.rpm_tau = 0.5
    assert act.lagged(p) == ["vbs", "lcg", "stern", "rudder", "rpm1", "rpm2"]


def test_ocp_model_uses_lagged_positions():
    """The OCP drives the vehicle model with the lag states, and the lag states
    follow sam_actuators.rate of the command states."""
    pytest.importorskip("acados_template")
    from smarc_modelling.control.control import NMPC
    from smarc_modelling.vehicles.SAM_casadi import SAM_casadi
    p = load_params("sim")
    walls = {"x": [0, 9], "y": [-2.5, 2.5], "z": [0, 3]}
    n = NMPC(SAM_casadi(dt=0.1, params=p), 0.1, 10, False, walls=walls,
             limits={"limits": {"pitch_max_deg": 45, "hull_half_length": 0.75}})
    assert n.nx == 23 and n.lag_keys == ["vbs", "lcg"]
    f = ca.Function("f", [n.model.x, n.model.u], [n.model.f_expl_expr])
    x = np.zeros(n.nx)
    x[3] = 1.0
    x[13], x[14] = 90.0, 20.0          # commands
    x[n.idx_lag["vbs"]], x[n.idx_lag["lcg"]] = 50.0, 50.0  # positions
    xd = np.array(f(x, np.zeros(n.nu))).ravel()
    assert xd[n.idx_lag["vbs"]] == pytest.approx(act.rate(50.0, 90.0, 2.8635, 22.791))
    assert xd[n.idx_lag["lcg"]] == pytest.approx(act.rate(50.0, 20.0, 0.87059, 143.52))
    # The physics sees the positions, not the commands: at positions 50/50 and
    # zero velocity, the sim set is near trim whatever the commands are.
    x2 = x.copy()
    x2[13], x2[14] = 50.0, 50.0
    xd2 = np.array(f(x2, np.zeros(n.nu))).ravel()
    assert np.allclose(xd[:13], xd2[:13])
