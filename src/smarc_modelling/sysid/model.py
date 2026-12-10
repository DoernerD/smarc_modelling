"""Parameterised SAM_casadi for identification.

The model's structure is SAM_casadi as it is. The identified quantities are
made CasADi symbols by setting the model attributes that dynamics() reads
(damping coefficients, thrust divisors, buoyancy, solid-structure CG) before
the expression graph is built. With the default values the expression equals
SAM_casadi.dynamics(export=True) (checked in tests/test_sysid.py).

Parameter vector THETA (names below) <-> SAMParams fields:
  vbs_neutral         identified.vbs_neutral   (sets B = W at that VBS)
  cg_x, cg_z          identified.p_CSsg_O[0], [2] (solid-structure CG from frame C)
  fwd_prop_scaling    identified.fwd_prop_scaling (thrust divisor, forward)
  rev_prop_scaling    identified.rev_prop_scaling (thrust divisor, reverse)
  Xu ... Nr           identified linear damping
  Xuu ... Nrr         identified quadratic damping
"""

import math

import casadi as ca
import numpy as np

from smarc_modelling.vehicles.SAM_casadi import SAM_casadi
from smarc_modelling.vehicles.sam_params import SAMParams

THETA = [
    "vbs_neutral", "cg_x", "cg_z",
    "fwd_prop_scaling", "rev_prop_scaling",
    "Xu", "Yv", "Zw", "Kp", "Mq", "Nr",
    "Xuu", "Yvv", "Zww", "Kpp", "Mqq", "Nrr",
]
IDX = {n: i for i, n in enumerate(THETA)}


def theta_from_params(p: SAMParams):
    idn = p.identified
    vals = dict(vbs_neutral=idn.vbs_neutral, cg_x=idn.p_CSsg_O[0], cg_z=idn.p_CSsg_O[2],
                fwd_prop_scaling=idn.fwd_prop_scaling, rev_prop_scaling=idn.rev_prop_scaling)
    for n in THETA[5:]:
        vals[n] = getattr(idn, n)
    return np.array([float(vals[n]) for n in THETA])


def params_from_theta(theta, base: SAMParams = None):
    import copy
    p = copy.deepcopy(base) if base is not None else SAMParams()
    idn = p.identified
    t = dict(zip(THETA, np.asarray(theta, float)))
    idn.vbs_neutral = t["vbs_neutral"]
    cg = np.array(idn.p_CSsg_O, float)
    cg[0], cg[2] = t["cg_x"], t["cg_z"]
    idn.p_CSsg_O = cg
    idn.fwd_prop_scaling = t["fwd_prop_scaling"]
    idn.rev_prop_scaling = t["rev_prop_scaling"]
    for n in THETA[5:]:
        setattr(idn, n, t[n])
    return p


def symbolic_dynamics(base: SAMParams = None, expand=False):
    """CasADi Function f(x13, u6, theta) -> x13_dot, the SAM_casadi export
    dynamics with THETA symbolic. u = actuator positions [vbs %, lcg %,
    stern rad, rudder rad, rpm1, rpm2]."""
    base = base if base is not None else SAMParams()
    m = SAM_casadi(dt=0.1, params=base)
    th = ca.MX.sym("theta", len(THETA))
    T = {n: th[i] for i, n in enumerate(THETA)}
    for n in ("Xuu", "Yvv", "Zww", "Kpp", "Mqq", "Nrr"):
        setattr(m, n, T[n])
    m.lin_damping = [T["Xu"], T["Yv"], T["Zw"], T["Kp"], T["Mq"], T["Nr"]]
    m.fwd_prop_scaling = T["fwd_prop_scaling"]
    m.rev_prop_scaling = T["rev_prop_scaling"]
    geo = base.geometry
    m_vbs_neutral = geo.rho_w * math.pi * geo.r_vbs ** 2 * (T["vbs_neutral"] / 100.0) * geo.l_vbs
    m.B = (geo.m_ss + m_vbs_neutral + geo.m_lcg) * geo.g
    p_CSsg = ca.vertcat(T["cg_x"], float(base.identified.p_CSsg_O[1]), T["cg_z"])
    m.ss.p_CSsg_O = p_CSsg
    m.ss.p_OSsg_O = m.p_OC_O + p_CSsg
    # The calculate_* chain of SAM_casadi.dynamics(export=True); that method
    # wraps the result in a Function of (x, u) only, which theta cannot pass.
    x = ca.MX.sym("x", 13)
    u = ca.MX.sym("u", 6)
    eta, nu = x[0:7], x[7:13]
    m.calculate_system_state(nu, eta, u)
    m.calculate_cg()
    m.update_inertias()
    m.calculate_M()
    m.calculate_C()
    m.calculate_D()
    m.calculate_g()
    m.calculate_tau(u)
    rhs = m.tau - ca.mtimes(m.C, m.nu_r) - ca.mtimes(m.D, m.nu_r) - m.g_vec
    Meps = m.M + m.eps_M * ca.DM.eye(6)
    if not expand:
        nu_dot = ca.solve(Meps, rhs)
        xdot = ca.vertcat(m.eta_dynamics(eta, nu), nu_dot)
        return ca.Function("f_theta", [x, u, th], [xdot], ["x", "u", "theta"], ["xdot"])
    # SX version: expand M, rhs and eta_dot (no linear solver node), then solve
    # the 6x6 system symbolically (QR in SX). Agrees with the MX solve to
    # rounding (tests/test_sysid.py).
    parts = ca.Function("parts", [x, u, th], [Meps, rhs, m.eta_dynamics(eta, nu)]).expand()
    xs, us, ths = ca.SX.sym("x", 13), ca.SX.sym("u", 6), ca.SX.sym("theta", len(THETA))
    Ms, rs, es = parts(xs, us, ths)
    xdot = ca.vertcat(es, ca.solve(Ms, rs))
    return ca.Function("f_theta", [xs, us, ths], [xdot], ["x", "u", "theta"], ["xdot"])


def rk4_step(f, dt, substeps):
    x = ca.MX.sym("x", 13)
    u = ca.MX.sym("u", 6)
    th = ca.MX.sym("theta", len(THETA))
    h = dt / substeps
    xk = x
    for _ in range(substeps):
        k1 = f(xk, u, th)
        k2 = f(xk + h / 2 * k1, u, th)
        k3 = f(xk + h / 2 * k2, u, th)
        k4 = f(xk + h * k3, u, th)
        xk = xk + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        q = xk[3:7]
        xk = ca.vertcat(xk[0:3], q / ca.sqrt(ca.sumsqr(q)), xk[7:13])
    return ca.Function("step", [x, u, th], [xk])


def outputs(x):
    """Measured quantities from a 13-state column: x y z, roll pitch yaw
    (rad), u v w p q r."""
    q0, q1, q2, q3 = x[3], x[4], x[5], x[6]
    roll = ca.atan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1 ** 2 + q2 ** 2))
    pitch = ca.asin(ca.fmin(ca.fmax(2 * (q0 * q2 - q3 * q1), -1), 1))
    yaw = ca.atan2(2 * (q0 * q3 + q1 * q2), 1 - 2 * (q2 ** 2 + q3 ** 2))
    return ca.vertcat(x[0], x[1], x[2], roll, pitch, yaw, x[7:13])


OUTPUTS = ["x", "y", "z", "roll", "pitch", "yaw", "u", "v", "w", "p", "q", "r"]


class Simulator:
    """Open-loop simulation of recorded runs, with Jacobians in theta.

    sim(N) gives F(x0, U[6xN], theta) -> Y[12 x (N+1)] (outputs at the N+1
    samples, the first one being x0)."""

    def __init__(self, base: SAMParams = None, dt=0.1, substeps=4, expand=True):
        self.base = base if base is not None else SAMParams()
        f = symbolic_dynamics(self.base, expand=expand)  # SX: much faster to evaluate
        self.step = rk4_step(f, dt, substeps)
        if expand:
            self.step = self.step.expand()
        xs = ca.SX.sym("x", 13) if expand else ca.MX.sym("x", 13)
        self.out = ca.Function("out", [xs], [outputs(xs)])
        self.dt = dt
        self._cache = {}
        self._acc = {}

    def sim(self, N, free=None):
        """(F, Jf) for N steps. F(x0, U, theta) -> Y; Jf(x0, U, theta) ->
        (Y, dvec(Y)/dtheta[free]) with free a tuple of THETA indices (all if None)."""
        free = tuple(range(len(THETA))) if free is None else tuple(free)
        key = (N, free)
        if key not in self._cache:
            acc = self._acc.get(N)
            if acc is None:
                acc = self._acc[N] = self.step.mapaccum("acc", N)
            x0 = ca.MX.sym("x0", 13)
            U = ca.MX.sym("U", 6, N)
            th = ca.MX.sym("theta", len(THETA))
            thf = ca.MX.sym("theta_free", len(free))
            parts = [thf[free.index(i)] if i in free else th[i] for i in range(len(THETA))]
            th_all = ca.vertcat(*parts)
            X = acc(x0, U, ca.repmat(th_all, 1, N))
            Y = self.out.map(N + 1)(ca.horzcat(x0, X))
            F = ca.Function(f"sim{N}", [x0, U, th, thf], [Y])
            Jf = ca.Function(f"simjac{N}", [x0, U, th, thf], [Y, ca.jacobian(ca.vec(Y), thf)])
            self._cache[key] = (F, Jf, free)
        return self._cache[key]

    def simulate(self, x0, U, theta):
        F, _, free = self.sim(U.shape[1], ())
        return np.array(F(x0, U, theta, np.zeros(0)))

    def simulate_jac(self, x0, U, theta, free=None):
        """Y and the Jacobian of vec(Y) (column-major: sample by sample) with
        respect to theta[free]."""
        _, Jf, free = self.sim(U.shape[1], free)
        th = np.asarray(theta, float)
        Y, J = Jf(x0, U, th, th[list(free)])
        return np.array(Y), np.array(J)
