"""Identification plumbing: the parameterised model is SAM_casadi, parameter
sets load and round-trip, linear damping acts only when set."""

import numpy as np
import pytest

from smarc_modelling.sysid.model import (IDX, Simulator, THETA, params_from_theta, symbolic_dynamics,
                                         theta_from_params)
from smarc_modelling.vehicles.SAM_casadi import SAM_casadi
from smarc_modelling.vehicles.sam_params import SAMParams, apply_overrides, load_params


def _samples(n=30, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        x = rng.normal(size=13)
        x[3:7] /= np.linalg.norm(x[3:7])
        x[7:] *= 0.3
        u = np.array([rng.uniform(0, 100), rng.uniform(0, 100), rng.uniform(-0.12, 0.12),
                      rng.uniform(-0.12, 0.12), rng.uniform(-800, 800), rng.uniform(-800, 800)])
        yield x, u


@pytest.mark.parametrize("expand", [False, True])
def test_parameterised_model_equals_sam_casadi(expand):
    p = SAMParams()
    f0 = SAM_casadi(dt=0.1).dynamics(export=True)
    f1 = symbolic_dynamics(p, expand=expand)
    th = theta_from_params(p)
    for x, u in _samples():
        a, b = np.array(f0(x, u)).ravel(), np.array(f1(x, u, th)).ravel()
        assert np.allclose(a, b, rtol=1e-9, atol=1e-10)


def test_parameterised_model_follows_theta():
    """A changed theta gives the same dynamics as SAM_casadi built with the
    corresponding SAMParams."""
    th = theta_from_params(SAMParams())
    th[IDX["vbs_neutral"]] = 62.0
    th[IDX["cg_x"]] += 0.01
    th[IDX["cg_z"]] += 0.004
    th[IDX["fwd_prop_scaling"]] = 3.0
    th[IDX["Xu"]] = 12.0
    th[IDX["Nrr"]] = 40.0
    th[IDX["Mq"]] = 1.5
    p = params_from_theta(th)
    f0 = SAM_casadi(dt=0.1, params=p).dynamics(export=True)
    f1 = symbolic_dynamics(SAMParams(), expand=True)
    for x, u in _samples(seed=1):
        assert np.allclose(np.array(f0(x, u)).ravel(), np.array(f1(x, u, th)).ravel(), rtol=1e-9, atol=1e-10)


def test_theta_round_trip():
    th = theta_from_params(SAMParams())
    th2 = theta_from_params(params_from_theta(th))
    assert np.array_equal(th, th2)
    assert len(THETA) == len(th)


def test_linear_damping_acts_when_set():
    x = np.r_[0, 0, 1, 1, 0, 0, 0, 0.3, 0, 0, 0, 0, 0]
    u = np.array([50, 50, 0, 0, 0, 0])
    a = np.array(SAM_casadi(dt=0.1).dynamics(export=True)(x, u)).ravel()
    p = apply_overrides(SAMParams(), {"identified": {"Xu": 10.0}})
    b = np.array(SAM_casadi(dt=0.1, params=p).dynamics(export=True)(x, u)).ravel()
    assert b[7] < a[7] < 0  # more surge deceleration


def test_load_params_default_and_file(tmp_path):
    assert repr(load_params("default")) == repr(SAMParams())
    assert repr(load_params(None)) == repr(SAMParams())
    f = tmp_path / "set.yaml"
    f.write_text("identified:\n  Xu: 12.5\n  p_CSsg_O: [0.7, 0.0, 0.01]\ngeometry:\n  vbs_dot_max: 9.0\n")
    p = load_params(str(f))
    assert p.identified.Xu == 12.5
    assert np.allclose(p.identified.p_CSsg_O, [0.7, 0.0, 0.01])
    assert p.geometry.vbs_dot_max == 9.0
    assert p.identified.Xuu == SAMParams().identified.Xuu
    with pytest.raises(KeyError):
        apply_overrides(SAMParams(), {"identified": {"nope": 1.0}})


def test_simulator_jacobian_matches_finite_difference():
    sim = Simulator()
    th = theta_from_params(SAMParams())
    N = 50
    U = np.tile(np.array([[50, 50, 0.0, 0.1, 450, 450]]).T, (1, N))
    x0 = np.r_[1, 0, 1.2, 1, 0, 0, 0, 0.2, 0, 0, 0, 0, 0]
    free = [IDX["Xuu"], IDX["Nrr"]]
    Y, J = sim.simulate_jac(x0, U, th, free)
    for k, i in enumerate(free):
        e = 1e-3 * th[i]
        t2 = th.copy(); t2[i] += e
        fd = (sim.simulate(x0, U, t2) - Y).ravel(order="F") / e
        assert np.allclose(fd, J[:, k], atol=1e-6 * max(1, np.abs(J[:, k]).max()) + 1e-8, rtol=1e-3)
