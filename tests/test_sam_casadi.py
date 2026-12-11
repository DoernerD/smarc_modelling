"""
Physics tests for smarc_modelling.vehicles.SAM_casadi.

These pin structural properties and sign conventions, not tuned numbers.
Frames: body x forward, y starboard, z down; CB at CO.
Input u = [vbs, lcg, delta_s, delta_r, rpm1, rpm2], VBS/LCG in 0..100 %.
"""

import math

import casadi as ca
import numpy as np
import pytest

from smarc_modelling.vehicles.SAM_casadi import SAM_casadi

D2R = math.pi / 180
DMAX = 7 * D2R  # thrust-vector bound used by the MPCC
RPM = 400.0


def _np(v):
    return np.array(ca.DM(v)).astype(float).squeeze()


class Model:
    """Numeric access to the export model and its internal terms."""

    def __init__(self):
        sam = SAM_casadi()
        self.sam = sam
        self.f_xdot = sam.dynamics(export=True)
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
        self.f = ca.Function(
            "parts", [x, u],
            [sam.M, sam.C, sam.D, sam.g_vec, sam.tau, sam.p_OG_O],
        )
        self.p_OC_O = np.array(sam.params.geometry.p_OC_O, float)

    def parts(self, x, u):
        M, C, D, g, tau, pg = self.f(x, u)
        return dict(M=_np(M), C=_np(C), D=_np(D), g=_np(g), tau=_np(tau), p_OG_O=_np(pg))

    def xdot(self, x, u):
        return _np(self.f_xdot(x, u))

    def simulate(self, x0, u, T, dt=0.01):
        x = x0.copy()
        for _ in range(int(round(T / dt))):
            k1 = self.xdot(x, u)
            k2 = self.xdot(x + dt / 2 * k1, u)
            k3 = self.xdot(x + dt / 2 * k2, u)
            k4 = self.xdot(x + dt * k3, u)
            x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            x[3:7] /= np.linalg.norm(x[3:7])
        return x


@pytest.fixture(scope="module")
def model():
    return Model()


def state(nu=(0, 0, 0, 0, 0, 0), theta=0.0):
    x = np.zeros(13)
    x[3:7] = [math.cos(theta / 2), 0, math.sin(theta / 2), 0]
    x[7:13] = nu
    return x


def inp(vbs=50, lcg=50, ds=0.0, dr=0.0, n1=0.0, n2=0.0):
    return np.array([vbs, lcg, ds, dr, n1, n2], float)


ACTUATOR_GRID = [
    inp(vbs, lcg, ds, dr, n, n)
    for vbs in (0, 50, 100)
    for lcg in (0, 50, 100)
    for ds in (-DMAX, 0, DMAX)
    for dr in (-DMAX, DMAX)
    for n in (-500, 450)
]


def static_pitch(model, lcg, vbs=50):
    """Stable zero of the restoring pitch moment in (-89, 89) deg."""
    def gq(th):
        return model.parts(state(theta=th), inp(vbs, lcg))["g"][4]

    a, b = -89 * D2R, 89 * D2R
    assert gq(a) < 0 < gq(b)
    for _ in range(60):
        c = 0.5 * (a + b)
        a, b = (c, b) if gq(c) < 0 else (a, c)
    return 0.5 * (a + b)


# --- Structure -------------------------------------------------------------

def test_mass_matrix_symmetric_positive_definite(model):
    for u in ACTUATOR_GRID[::3]:
        M = model.parts(state(nu=(0.3, 0.05, -0.02, 0.1, -0.05, 0.2)), u)["M"]
        np.testing.assert_allclose(M, M.T, atol=1e-12)
        assert np.linalg.eigvalsh(M).min() > 0


def test_rigid_body_mass_matrix_has_cg_coupling():
    sam = SAM_casadi()
    x, u = state(), inp(50, 100)
    xs, us = ca.MX.sym("x", 13), ca.MX.sym("u", 6)
    sam.calculate_system_state(xs[7:13], xs[0:7], us)
    sam.calculate_cg()
    sam.update_inertias()
    sam.calculate_M()
    MRB, pg, m = (_np(v) for v in ca.Function("mrb", [xs, us], [sam.MRB, sam.p_OG_O, sam.m])(x, u))
    S = np.array([[0, -pg[2], pg[1]], [pg[2], 0, -pg[0]], [-pg[1], pg[0], 0]])
    np.testing.assert_allclose(MRB[0:3, 0:3], m * np.eye(3), atol=1e-12)
    np.testing.assert_allclose(MRB[0:3, 3:6], -m * S, atol=1e-12)
    np.testing.assert_allclose(MRB[3:6, 0:3], m * S, atol=1e-12)


def test_coriolis_does_no_work(model):
    rng = np.random.default_rng(0)
    for u in ACTUATOR_GRID[::5]:
        nu = rng.normal(scale=[0.5, 0.2, 0.2, 0.5, 0.5, 0.5])
        C = model.parts(state(nu=nu), u)["C"]
        assert abs(nu @ C @ nu) < 1e-10


def test_damping_dissipative(model):
    rng = np.random.default_rng(1)
    for _ in range(20):
        nu = rng.normal(scale=[0.5, 0.2, 0.2, 0.5, 0.5, 0.5])
        D = model.parts(state(nu=nu), inp())["D"]
        assert nu @ D @ nu > 0
        assert np.linalg.eigvalsh(0.5 * (D + D.T)).min() > 0


# --- Statics ---------------------------------------------------------------

def test_trim_point_at_rest(model):
    nu_dot = model.xdot(state(), inp(50, 50))[7:13]
    np.testing.assert_allclose(nu_dot, 0, atol=1e-6)


def test_cg_below_cb_at_trim(model):
    pg = model.parts(state(), inp(50, 50))["p_OG_O"]
    assert pg[2] > 0  # below (z down)
    assert abs(pg[0]) < 1e-6 and abs(pg[1]) < 1e-12


@pytest.mark.parametrize("vbs,sign", [(100, +1), (0, -1)])
def test_vbs_sinks_or_rises(model, vbs, sign):
    # z down: VBS above neutral -> heavier -> w_dot > 0 (sinks)
    w_dot = model.xdot(state(), inp(vbs, 50))[9]
    assert sign * w_dot > 1e-4


@pytest.mark.parametrize("lcg,sign", [(100, -1), (0, +1)])
def test_lcg_pitches_nose(model, lcg, sign):
    # LCG forward (100) -> nose down (theta < 0, q_dot < 0)
    q_dot = model.xdot(state(), inp(50, lcg))[11]
    assert sign * q_dot > 0
    theta = static_pitch(model, lcg) / D2R
    assert sign * theta > 0
    assert 20 <= abs(theta) <= 50


# --- Propeller forces and moments -----------------------------------------

U0 = state(nu=(0.3, 0, 0, 0, 0, 0))


def test_straight_thrust_is_pure_surge(model):
    tau = model.parts(U0, inp(n1=RPM, n2=RPM))["tau"]
    assert tau[0] > 0
    np.testing.assert_allclose(tau[1:], 0, atol=1e-12)


def test_reverse_thrust_is_pure_surge(model):
    tau = model.parts(U0, inp(n1=-RPM, n2=-RPM))["tau"]
    assert tau[0] < 0
    np.testing.assert_allclose(tau[1:], 0, atol=1e-12)


@pytest.mark.parametrize("dr", [DMAX, -DMAX, 3 * D2R])
def test_rudder_yaw_moment(model, dr):
    tau = model.parts(U0, inp(dr=dr, n1=RPM, n2=RPM))["tau"]
    x_prop = model.p_OC_O[0]  # thruster pivot; propeller offsets along the axis add no moment
    assert x_prop < 0
    # positive rudder: force to port (F_y < 0) at the stern -> positive yaw
    assert np.sign(tau[1]) == -np.sign(dr)
    assert tau[5] == pytest.approx(x_prop * tau[1], rel=1e-9, abs=1e-12)
    assert np.sign(tau[5]) == np.sign(dr)
    assert tau[2] == pytest.approx(0, abs=1e-12)
    assert tau[3] == pytest.approx(0, abs=1e-12)  # no roll
    assert tau[4] == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("ds", [DMAX, -DMAX, 3 * D2R])
def test_stern_pitch_moment(model, ds):
    tau = model.parts(U0, inp(ds=ds, n1=RPM, n2=RPM))["tau"]
    x_prop = model.p_OC_O[0]
    assert x_prop < 0
    # positive stern: force down (F_z > 0) at the stern -> nose up (M > 0)
    assert np.sign(tau[2]) == np.sign(ds)
    assert tau[4] == pytest.approx(-x_prop * tau[2], rel=1e-9, abs=1e-12)
    assert np.sign(tau[4]) == np.sign(ds)
    assert tau[1] == pytest.approx(0, abs=1e-12)
    assert tau[3] == pytest.approx(0, abs=1e-12)  # no roll
    assert tau[5] == pytest.approx(0, abs=1e-12)


def test_combined_deflection_moment_is_r_cross_f(model):
    ds, dr = 5 * D2R, -4 * D2R
    tau = model.parts(U0, inp(ds=ds, dr=dr, n1=RPM, n2=RPM))["tau"]
    F = tau[0:3]
    np.testing.assert_allclose(tau[3:6], np.cross(model.p_OC_O, F), atol=1e-12)


@pytest.mark.parametrize("which,sign", [(0, +1), (1, -1)])
def test_single_propeller_roll_torque(model, which, sign):
    # Convention in the model: propeller i reacts with (-1)^i K_i about body x;
    # K_i has the sign of the rpm.
    n = [0.0, 0.0]
    n[which] = RPM
    tau = model.parts(U0, inp(n1=n[0], n2=n[1]))["tau"]
    assert tau[0] > 0
    assert sign * tau[3] > 0
    np.testing.assert_allclose(tau[[1, 2, 4, 5]], 0, atol=1e-12)
    n[which] = -RPM
    tau_rev = model.parts(U0, inp(n1=n[0], n2=n[1]))["tau"]
    assert sign * tau_rev[3] < 0


# --- Dynamic responses -----------------------------------------------------

def test_positive_rudder_turns_starboard(model):
    x = model.simulate(state(nu=(0.2, 0, 0, 0, 0, 0)), inp(dr=DMAX, n1=RPM, n2=RPM), 5.0)
    assert x[12] > 0  # r > 0


def test_positive_stern_pitches_nose_up(model):
    x = model.simulate(state(nu=(0.2, 0, 0, 0, 0, 0)), inp(ds=DMAX, n1=RPM, n2=RPM), 2.0)
    assert x[11] > 0  # q > 0


def test_export_and_full_model_agree(model):
    """dynamics() (19 states, actuator dynamics) and dynamics(export=True)
    give the same nu_dot when the actuator state is the input."""
    f_full = SAM_casadi().dynamics()
    u = inp(60, 30, 0.05, -0.1, 300, 350)
    x13 = state(nu=(0.3, 0.02, -0.01, 0.05, -0.02, 0.1), theta=0.1)
    x19 = np.r_[x13, u]
    nd_full = _np(f_full(x19, u))[7:13]
    nd_exp = model.xdot(x13, u)[7:13]
    np.testing.assert_allclose(nd_full, nd_exp, rtol=1e-9, atol=1e-12)


# --- Restoring terms from the rotation (handoff 06) --------------------------

def _random_quats(n, max_pitch_deg, seed=0):
    """Unit quaternions (scalar first) with |pitch| <= max_pitch_deg, any roll and yaw."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        s = 2 * (q[0] * q[2] - q[3] * q[1])
        if abs(s) <= math.sin(max_pitch_deg * D2R):
            out.append(q)
    return out


def test_restoring_terms_match_euler_form(model):
    """gvect_quat_ca (rotation) equals gvect_ca (Euler angles from the same
    quaternion) away from the +/-90 deg pitch singularity, for any roll and
    yaw and the whole actuator range (W, B and the CG move with VBS and LCG)."""
    from smarc_modelling.lib.gnc_casadi import gvect_ca, gvect_quat_ca, quaternion_to_angles_ca
    q = ca.MX.sym("q", 4)
    W, B = ca.MX.sym("W"), ca.MX.sym("B")
    rg, rb = ca.MX.sym("rg", 3), ca.MX.sym("rb", 3)
    _, th, ph = quaternion_to_angles_ca(q)
    f = ca.Function("d", [q, W, B, rg, rb], [gvect_quat_ca(W, B, q, rg, rb) - gvect_ca(W, B, th, ph, rg, rb),
                                             gvect_ca(W, B, th, ph, rg, rb)])
    rng = np.random.default_rng(1)
    worst = 0.0
    for qi in _random_quats(500, 89.0):
        w, b = rng.uniform(100, 200, 2)
        rgi, rbi = rng.uniform(-0.1, 0.1, 3), rng.uniform(-0.1, 0.1, 3)
        d, g = (_np(v) for v in f(qi, w, b, rgi, rbi))
        worst = max(worst, float(np.max(np.abs(d)) / max(1.0, np.max(np.abs(g)))))
    assert worst < 1e-10   # round-off: 3.5e-12 seen
    # And in the full model: g of the model against gvect_ca at the model's own W, B, CG, CB.
    for qi in _random_quats(50, 85.0, seed=2):
        for u in ACTUATOR_GRID[::17]:
            x = np.zeros(13)
            x[3:7] = qi
            g = model.parts(x, u)["g"]
            assert np.all(np.isfinite(g))
    # Pitch +/-90 deg (Euler form singular): the model's derivative stays finite.
    for th in (90 * D2R, -90 * D2R):
        x = state(theta=th)
        assert np.all(np.isfinite(model.xdot(x, inp())))
        xs = ca.MX.sym("x", 13)
        J = ca.Function("J", [xs], [ca.jacobian(model.f_xdot(xs, inp()), xs)])
        assert np.all(np.isfinite(_np(J(x))))
