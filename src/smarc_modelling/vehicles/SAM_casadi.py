#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SAM.py:

   Class for the SAM (Small and Affordable Maritime) cylinder-shaped autonomous
   underwater vehicle (AUV), designed for agile hydrobatic maneuvers, including
   obstacle avoidance, inspections, docking, and under-ice operations. The SAM
   AUV is controlled using counter-rotating propellers, a thrust vectoring
   system, a variable buoyancy system (VBS), and adjustable battery packs for
   center of gravity (c.g.) control. It is equipped with sensors such as IMU,
   DVL, GPS, and sonar.

   The length of the AUV is 1.5 m, the cylinder diameter is 19 cm, and the mass
   of the vehicle is 17 kg. SAM was developed by the Swedish Maritime Robotics
   Center and is underactuated, meaning it has fewer control inputs than
   degrees of freedom. The control system uses both static and dynamic
   actuation for different maneuvers.

   Actuator systems:
   1. **Counter-Rotating Propellers**: Two propellers used for propulsion,
   rotating in opposite directions to balance the roll and provide forward
   thrust.
   2. **Thrust Vectoring System**: Propellers can be deflected horizontally
   (rudder-like) and vertically (stern-plane-like) with angles up to ±7°,
   enabling agile maneuvers.
   3. **Variable Buoyancy System (VBS)**: Allows for depth control by altering
   buoyancy through water intake and release.
   4. **Adjustable Center of Gravity (c.g.) Control**: Movable battery packs
   adjust the longitudinal and transversal c.g. positions, allowing for pitch
   and roll control.

   Sensor systems:
   - **IMU**: Inertial Measurement Unit for attitude and acceleration.
   - **DVL**: Doppler Velocity Logger for measuring underwater velocity.
   - **GPS**: For surface position tracking.
   - **Sonar**: For environment sensing during navigation and inspections.

   SAM()
       Step input for tail rudder, stern plane, and propeller revolutions.

Methods:

    [xdot] = dynamics(x, u_ref) returns for integration

    u_ref: control inputs as [x_vbs, x_lcg, delta_s, delta_r, rpm1, rpm2]

        - **vbs**: Variable buoyancy system control, which adjusts buoyancy to
          control depth.
        - **lcg**: Longitudinal center of gravity adjustment by moving the
          battery pack to control pitch.
        - **delta_s**: Stern plane angle for vertical thrust vectoring, used to
          control pitch (nose up/down).
        - **delta_r**: Rudder angle for horizontal thrust vectoring, used to
          control yaw (turning left/right).
    Frame and sign convention (NED/FRD): positive delta_r (rudder) gives
    positive yaw rate and thus a starboard (right) turn.
        - **rpm_1**: Propeller RPM for the first (counter-rotating) propeller,
          controlling forward thrust.
        - **rpm_2**: Propeller RPM for the second (counter-rotating) propeller,
          also controlling forward thrust and balancing roll.

References:

    Bhat, S., Panteli, C., Stenius, I., & Dimarogonas, D. V. (2023). Nonlinear
    model predictive control for hydrobatic AUVs: Experiments with the SAM
    vehicle. Journal of Field Robotics, 40(7), 1840-1859.
    doi:10.1002/rob.22218.

    T. I. Fossen (2021). Handbook of Marine Craft Hydrodynamics and Motion
    Control. 2nd Edition, Wiley. URL: www.fossen.biz/wiley

Author:     Omid Mirzaeedodangeh

Refactored: David Doerner
"""

import casadi as ca
import numpy as np

from smarc_modelling.lib.gnc import *
from smarc_modelling.lib.gnc_casadi import *
from smarc_modelling.vehicles.sam_actuators import N2_SCALE_RPM
from smarc_modelling.vehicles.sam_params import SAMParams


class SolidStructure:
    """
    Solid Structure (SS) of the SAM AUV: hull and everything that does not move.

    Attributes:
        l_ss, d_ss: length and diameter used for the added-mass ellipsoid (m)
        m_ss: mass (kg)
        p_CSsg_O: frame C -> CG of SS, in O (m)
        p_OSsg_O: CO -> CG of SS, in O (m)
    """

    def __init__(self, l_ss, d_ss, m_ss, p_CSsg_O, p_OC_O):
        self.l_ss = l_ss
        self.d_ss = d_ss
        self.m_ss = m_ss
        self.p_CSsg_O = p_CSsg_O
        self.p_OSsg_O = p_OC_O + self.p_CSsg_O


class VariableBuoyancySystem:
    """
    Variable Buoyancy System (VBS).

    Parameters:
        r_vbs: radius of the VBS chamber (m)
        l_vbs_l: piston stroke (m)
        p_CVbs_O: frame C -> VBS water CG, in O (m)
        p_OC_O: CO -> frame C, in O (m)
        x_vbs_dot_max: rate limit (%/s)

    Vectors follow Tedrake's monogram:
    https://manipulation.csail.mit.edu/pick.html#monogram
    """

    def __init__(self, r_vbs, l_vbs_l, p_CVbs_O, p_OC_O, rho_w, x_vbs_dot_max):
        self.r_vbs = r_vbs
        self.l_vbs_l = l_vbs_l
        self.p_CVbs_O = p_CVbs_O
        # NOTE: the water CG is taken as fixed; it moves a little with x_vbs.
        self.p_OVbs_O = p_OC_O + p_CVbs_O
        self.m_vbs = rho_w * np.pi * self.r_vbs**2 * self.l_vbs_l / 2  # 50 % fill
        self.x_vbs_min = 0
        self.x_vbs_max = l_vbs_l
        self.x_vbs_dot_max = x_vbs_dot_max


class LongitudinalCenterOfGravityControl:
    """
    Longitudinal Center of Gravity Control (LCG): a battery pack that slides
    along x.

    Attributes:
        l_lcg_l: length of the battery pack (m)
        l_lcg_r: travel (m)
        m_lcg: moving mass (kg)
        h_lcg_dim: pack height (m), for its own inertia
        p_OLcgPos_O: CO -> pack CG at input 0, in O (m)
    """

    def __init__(self, l_lcg_l, l_lcg_r, m_lcg, h_lcg_dim, p_CLcg0_O, p_OC_O, x_lcg_dot_max):
        self.l_lcg_l = l_lcg_l
        self.l_lcg_r = l_lcg_r
        self.m_lcg = m_lcg
        self.h_lcg_dim = h_lcg_dim
        self.p_OLcgPos_O = ca.MX(p_OC_O) + ca.MX(p_CLcg0_O)
        self.x_lcg_min = 0
        self.x_lcg_max = l_lcg_r
        self.x_lcg_dot_max = x_lcg_dot_max


class Propellers:
    """
    Propellers (TP).

    Attributes:
        n_p: number of propellers
        r_t_p_sh: frame C -> propeller i, in the thruster frame T (m)
    """

    def __init__(self, n_p, r_t_p_sh, rpm_max, rpm_dot_max):
        self.n_p = n_p
        self.r_t_p_sh = r_t_p_sh
        self.rpm_min = np.zeros(n_p) - rpm_max
        self.rpm_max = np.zeros(n_p) + rpm_max
        self.rpm_dot_min = np.zeros(n_p) - rpm_dot_max
        self.rpm_dot_max = np.zeros(n_p) + rpm_dot_max


# Class Vehicle
class SAM_casadi:
    """
    SAM_casadi()
        Integrates all subsystems of the Small and Affordable Maritime AUV.

    Attributes:
        eta: [x, y, z, q0, q1, q2, q3] - Position and quaternion orientation
        nu: [u, v, w, p, q, r] - Body-fixed linear and angular velocities
        params: SAMParams, every numeric parameter (see sam_params.py)

    Vectors follow Tedrake's monogram:
    https://manipulation.csail.mit.edu/pick.html#monogram
    """

    def __init__(
        self,
        dt=0.02,
        V_current=0,
        beta_current=0,
        params=None,
    ):
        self.dt = dt  # Sim time step, used by the actuator dynamics
        self.params = params if params is not None else SAMParams()
        geo = self.params.geometry
        der = self.params.derived
        idn = self.params.identified
        num = self.params.numerics

        self.inertia_factor = der.inertia_factor

        # Constants
        self.p_OC_O = ca.MX(np.array(geo.p_OC_O, float))  # Frame C in CO (O)
        self.D2R = math.pi / 180  # Degrees to radians
        self.rho_w = self.rho = geo.rho_w
        self.g = geo.g

        # Initialize Subsystems:
        self.init_vehicle()
        self.create_model = True
        # Reference values and current
        self.V_c = V_current  # Current water speed
        self.beta_c = beta_current * self.D2R  # Current water direction (rad)

        # Initialize state vectors
        self.nu = np.zeros(6)  # [u, v, w, p, q, r]
        self.eta = np.zeros(7)  # [x, y, z, q0, q1, q2, q3]
        self.eta[3] = 1.0

        # Initialize the AUV model
        self.name = "SAM"
        self.L = self.ss.l_ss  # length (m)
        self.diam = self.ss.d_ss  # cylinder diameter (m)

        # Hydrodynamics (Fossen 2021, Section 8.4.2)
        self.a = self.L / 2  # semi-axes
        self.b = self.diam / 2

        self.p_OB_O = np.array(geo.p_OB_O, float)  # CB w.r.t. CO

        # Buoyancy is fixed; it equals the weight at the neutral VBS setting.
        u_init = np.zeros(6)
        u_init[0] = idn.vbs_neutral
        u_init[1] = 50

        self.x_vbs_init = self.calculate_vbs_position(u_init)
        self.x_vbs = self.calculate_vbs_position(u_init)
        self.p_OLcg_O = self.calculate_lcg_position(u_init)
        self.vbs.m_vbs = self.rho_w * np.pi * self.vbs.r_vbs**2 * self.x_vbs_init
        self.m = self.ss.m_ss + self.vbs.m_vbs + self.lcg.m_lcg
        self.J_total = np.zeros((3, 3))
        self.MRB = np.zeros((6, 6))
        self.MA = np.zeros((6, 6))
        self.M = np.zeros((6, 6))
        self.Minv = np.zeros((6, 6))

        # Added moment of inertia in roll: A44 = r44 * Ix
        self.r44 = der.r44

        # Lamb's k-factors
        e = math.sqrt(1 - (self.b / self.a) ** 2)
        alpha_0 = (2 * (1 - e**2) / pow(e, 3)) * (0.5 * math.log((1 + e) / (1 - e)) - e)
        beta_0 = 1 / (e**2) - (1 - e**2) / (2 * pow(e, 3)) * math.log((1 + e) / (1 - e))

        self.k1 = alpha_0 / (2 - alpha_0)
        self.k2 = beta_0 / (2 - beta_0)
        self.k_prime = (
            pow(e, 4)
            * (beta_0 - alpha_0)
            / ((2 - e**2) * (2 * e**2 - (2 - e**2) * (beta_0 - alpha_0)))
        )

        # Weight and buoyancy
        self.W = self.m * self.g
        self.B = self.W

        self.D = np.zeros((6, 6))

        # Quadratic damping coefficients (identified group)
        self.Xuu = idn.Xuu
        self.Yvv = idn.Yvv
        self.Zww = idn.Zww
        self.Kpp = idn.Kpp
        self.Mqq = idn.Mqq
        self.Nrr = idn.Nrr
        # Linear damping (identified group, default 0 = off)
        self.lin_damping = [idn.Xu, idn.Yv, idn.Zw, idn.Kp, idn.Mq, idn.Nr]

        # Propeller coefficients (identified group)
        self.D_prop = geo.D_prop
        self.KT_0 = idn.KT_0
        self.KQ_0 = idn.KQ_0
        self.KT_max = idn.KT_max
        self.KQ_max = idn.KQ_max
        self.Ja_max = idn.Ja_max
        self.fwd_prop_scaling = idn.fwd_prop_scaling
        self.rev_prop_scaling = idn.rev_prop_scaling

        # Numerics
        self.gamma = num.gamma  # quaternion normalisation gain
        self.eps_M = num.eps_M
        self.eps_abs = num.eps_abs
        self.k_switch = num.k_switch
        self.n_ref = num.n_ref
        self.sharp = num.sharp
        self.thrust_input = getattr(num, "thrust_input", "rpm")
        if self.thrust_input not in ("rpm", "n2"):
            raise ValueError(f"numerics.thrust_input {self.thrust_input!r}: rpm | n2")

    def init_vehicle(self):
        """
        Initialize all subsystems from self.params.
        """
        geo = self.params.geometry
        idn = self.params.identified

        self.ss = SolidStructure(
            l_ss=geo.l_ss,
            d_ss=geo.d_ss,
            m_ss=geo.m_ss,
            p_CSsg_O=np.array(idn.p_CSsg_O, float),
            p_OC_O=self.p_OC_O,
        )

        self.vbs = VariableBuoyancySystem(
            r_vbs=geo.r_vbs,
            l_vbs_l=geo.l_vbs,
            p_CVbs_O=np.array(geo.p_CVbs_O, float),
            p_OC_O=self.p_OC_O,
            rho_w=self.rho_w,
            x_vbs_dot_max=self.params.identified.vbs_rate,
        )

        self.lcg = LongitudinalCenterOfGravityControl(
            l_lcg_l=geo.l_lcg_l,
            l_lcg_r=geo.l_lcg_r,
            m_lcg=geo.m_lcg,
            h_lcg_dim=geo.h_lcg_dim,
            p_CLcg0_O=np.array([geo.x_CLcg0 + geo.l_lcg_l / 2, 0, geo.h_lcg]),
            p_OC_O=self.p_OC_O,
            x_lcg_dot_max=self.params.identified.lcg_rate,
        )

        self.propellers = Propellers(
            n_p=geo.n_p,
            r_t_p_sh=[np.array(r, float) for r in geo.p_CTp_T],
            rpm_max=geo.rpm_max,
            rpm_dot_max=geo.rpm_dot_max,
        )

    def dynamics(self, export=False):
        """
        Main dynamics function for integrating the complete AUV state.

        Args:
            t: Current time
            x: state space vector with [eta, nu, u]
            u_ref: control inputs as [x_vbs, x_lcg, delta_s, delta_r, rpm1, rpm2]
            export: export the model to acados [bool]. Standard is False

        Returns:
            state_vector_dot: Time derivative of complete state vector
        """

        # Create the dynamical model the first time this method is executed
        if self.create_model == True and export == False:
            # NOTE: Not sure why we need this model...
            x_sym = ca.MX.sym("x", 19, 1)
            u_ref_sym = ca.MX.sym("u_ref", 6, 1)
            eta = x_sym[0:7]
            nu = x_sym[7:13]
            u = x_sym[13:19]

            # Bound_actuators is removed -see SAM for reference

            self.calculate_system_state(nu, eta, u)
            self.calculate_cg()
            self.update_inertias()
            self.calculate_M()
            self.calculate_C()
            self.calculate_D()
            self.calculate_g()
            self.calculate_tau(u)

            rhs = self.tau - self.C @ self.nu_r - self.D @ self.nu_r - self.g_vec
            epsM = self.eps_M
            nu_dot = ca.solve(self.M + epsM * ca.DM.eye(6), rhs)

            u_dot = self.actuator_dynamics(u, u_ref_sym)
            eta_dot = self.eta_dynamics(eta, nu)

            # tuple: Euler angles (psi, theta, phi) in radians, that is phi=roll, theta=pitch, psi=yaw)
            # euler_orientation = ca.vertcat(self.phi, self.theta, self.psi)
            # forces = ca.vertcat(self.W, self.B)

            x_dot = ca.vertcat(eta_dot, nu_dot, u_dot)
            self.x_dot_sym = ca.Function(
                "x_dot", [x_sym, u_ref_sym], [x_dot]
            )  # self.g_vec
            self.create_model = False

        elif export == True:
            # This model is for use in the MPC with acados. Acados takes care
            # of the actuator bounds (as state constraints) and the rate of
            # change of the VBS and LCG as control constraints. This is
            # necessary because acados can't solve the OCP for a system with
            # hardware constraints otherwise.
            x_sym = ca.MX.sym("x", 13, 1)
            u_sym = ca.MX.sym("u_sym", 6, 1)
            eta = x_sym[0:7]
            nu = x_sym[7:13]

            self.calculate_system_state(nu, eta, u_sym)
            self.calculate_cg()
            self.update_inertias()
            self.calculate_M()
            self.calculate_C()
            self.calculate_D()
            self.calculate_g()
            self.calculate_tau(u_sym)

            # Note, the actuator dynamics are done by acados here.
            rhs = (
                self.tau
                - ca.mtimes(self.C, self.nu_r)
                - ca.mtimes(self.D, self.nu_r)
                - self.g_vec
            )
            epsM = self.eps_M  # tiny Tikhonov ridge for IRK robustness
            nu_dot = ca.solve(self.M + epsM * ca.DM.eye(6), rhs)
            eta_dot = self.eta_dynamics(eta, nu)
            x_dot = ca.vertcat(eta_dot, nu_dot)

            self.x_dot_sym = ca.Function("x_dot", [x_sym, u_sym], [x_dot])

        return self.x_dot_sym  # returns a casadi MX.function

    def calculate_system_state(self, nu, eta, u_control):
        """
        Extract speeds etc. based on state and control inputs
        """
        # Extract Euler angles
        quat = eta[3:7]
        quat = self.normalize_safe(quat)  # quat/ca.norm_2(quat)
        self.quat = quat
        # Yaw only for the water current below; the restoring terms use the
        # rotation itself (calculate_g), not Euler angles.
        self.psi, self.theta, self.phi = quaternion_to_angles_ca(quat)
        # Relative velocities due to current
        u_c = self.V_c * ca.cos(self.beta_c - self.psi)
        v_c = self.V_c * ca.sin(self.beta_c - self.psi)
        self.nu_c = ca.vertcat(u_c, v_c, 0, 0, 0, 0)
        self.nu_r = nu - self.nu_c

        self.U = ca.norm_2(nu[:3])
        self.U_r = ca.norm_2(self.nu_r[:3])

        # NOTE: Why is the angle of attack only computed for the x-z plane and
        # not y as well?
        # NOTE: Why is alpha not used at all anyway? It used to be used in the
        # liftdrag calculation for tau, but we replaced this with the damping
        # directly.
        # self.alpha = 0.0
        # condition = ca.fabs(self.nu_r[0]) > 1e-6
        # self.alpha = ca.if_else(condition, ca.atan2(self.nu_r[2], self.nu_r[0]), self.alpha)
        self.alpha = self.atan2_safe(self.nu_r[2], self.nu_r[0])

        # Update actuators - u_control is the optimization variable
        self.x_vbs = self.calculate_vbs_position(u_control)
        self.p_OLcg_O = self.calculate_lcg_position(u_control)

        # Update mass
        self.vbs.m_vbs = self.rho_w * np.pi * self.vbs.r_vbs**2 * self.x_vbs
        self.m = self.ss.m_ss + self.vbs.m_vbs + self.lcg.m_lcg

    def normalize_safe(self, x, eps=1e-12):
        return x / ca.sqrt(ca.sumsqr(x) + eps)

    def atan2_safe(self, y, x, eps=1e-12):
        # avoid undefined atan2(0,0) without branching
        return ca.atan2(y, x + eps)

    def calculate_cg(self):
        """
        Compute the center of gravity based on VBS and LCG position
        """
        self.p_OG_O = (
            ca.mtimes(self.ss.m_ss / self.m, self.ss.p_OSsg_O)
            + ca.mtimes(self.vbs.m_vbs / self.m, self.vbs.p_OVbs_O)
            + ca.mtimes(self.lcg.m_lcg / self.m, self.p_OLcg_O)
        )

    def update_inertias(self):
        """
        Update inertias based on VBS and LCG
        Note: The propellers add more torque rather than momentum by moving.
            The exception would be steering, but that's complex and will change
            in the next iteration of SAM.
        """
        # Solid structure
        # Moment of inertia of a solid elipsoid
        # https://en.wikipedia.org/wiki/List_of_moments_of_inertia
        # with b = c.
        Ix = (2 / 5) * self.ss.m_ss * self.b**2  # moment of inertia
        Iy = (1 / 5) * self.ss.m_ss * (self.a**2 + self.b**2)
        Iz = Iy

        ss_inertias = ca.vertcat(Ix, Iy, Iz)
        J_ss_cg = ca.diag(ss_inertias)  # In center of gravity
        S2_p_OSsg_O = skew_symmetric_ca(self.ss.p_OSsg_O) @ skew_symmetric_ca(
            self.ss.p_OSsg_O
        )
        J_ss_co = J_ss_cg - self.ss.m_ss * S2_p_OSsg_O

        # VBS
        # Moment of inertia of a solid cylinder
        Ix_vbs = (1 / 2) * self.vbs.m_vbs * self.vbs.r_vbs**2
        Iy_vbs = (1 / 12) * self.vbs.m_vbs * (3 * self.vbs.r_vbs**2 + self.x_vbs**2)
        Iz_vbs = Iy_vbs

        vbs_inertias = ca.vertcat(Ix_vbs, Iy_vbs, Iz_vbs)
        J_vbs_cg = ca.diag(vbs_inertias)
        S2_r_vbs_cg = skew_symmetric_ca(self.vbs.p_OVbs_O) @ skew_symmetric_ca(
            self.vbs.p_OVbs_O
        )
        J_vbs_co = J_vbs_cg - self.vbs.m_vbs * S2_r_vbs_cg

        # LCG
        # Moment of inertia of a solid cylinder
        Ix_lcg = (1 / 2) * self.lcg.m_lcg * (self.lcg.h_lcg_dim / 2) ** 2
        Iy_lcg = (
            (1 / 12)
            * self.lcg.m_lcg
            * (3 * (self.lcg.h_lcg_dim / 2) ** 2 + self.lcg.l_lcg_l**2)
        )
        Iz_lcg = Iy_lcg

        lcg_inertias = ca.vertcat(Ix_lcg, Iy_lcg, Iz_lcg)
        J_lcg_cg = ca.diag(lcg_inertias)
        S2_r_lcg_cg = skew_symmetric_ca(self.p_OLcg_O) @ skew_symmetric_ca(
            self.p_OLcg_O
        )
        J_lcg_co = J_lcg_cg - self.lcg.m_lcg * S2_r_lcg_cg

        self.J_total = J_ss_co + J_vbs_co + J_lcg_co

        # NOTE: We make some approximations with the inertias, namely that
        # everythign is more or less symmetric etc. That's not true. Hence, we
        # adjust the inertias to match the tank experiments until we actually
        # measured them.
        self.J_total[0, 0] *= self.inertia_factor
        # self.J_total[1,1] *= 100

    def calculate_M(self):
        """
        Calculated the mass matrix M
        """

        # Rigid-body mass matrix about CO with CG coupling
        # (Fossen 2021, eq. 3.44):
        #   MRB = [[m I3, -m S(r_g)], [m S(r_g), I_CO]]
        # J_total is already about CO: each component's inertia is shifted
        # from its own CG with the parallel-axis term (update_inertias), so
        # no further -m S(r_g)^2 is added here.
        S_rg = skew_symmetric_ca(self.p_OG_O)
        m_I3 = self.m * ca.DM.eye(3)
        self.MRB = ca.vertcat(
            ca.horzcat(m_I3, -self.m * S_rg),
            ca.horzcat(self.m * S_rg, self.J_total),
        )

        # Added moment of inertia in roll: A44 = r44 * Ix
        MA_44 = self.r44 * self.J_total[0, 0]

        # Added mass system matrix expressed in the CO
        diagonal_added_mass = ca.vertcat(
            self.m * self.k1,
            self.m * self.k2,
            self.m * self.k2,
            MA_44,
            self.k_prime * self.J_total[1, 1],
            self.k_prime * self.J_total[2, 2],
        )
        self.MA = ca.diag(diagonal_added_mass)

        # Mass matrix including added mass
        self.M = self.MRB + self.MA

    def calculate_C(self):
        """
        Calculate Corriolis Matrix
        """
        CRB = m2c_ca(self.MRB, self.nu_r)
        CA = m2c_ca(self.MA, self.nu_r)

        self.C = CRB + CA

    def calculate_D(self):
        """
        Calculate damping
        """
        #        self.D = ca.MX.zeros(6, 6)
        #
        #        # Smooth (C1) damping magnitudes
        #        ax = self.abs_smooth(self.nu_r[0])
        #        ay = self.abs_smooth(self.nu_r[1])
        #        az = self.abs_smooth(self.nu_r[2])
        #        ap = self.abs_smooth(self.nu_r[3])
        #        aq = self.abs_smooth(self.nu_r[4])
        #        ar = self.abs_smooth(self.nu_r[5])
        #
        #        # Nonlinear damping (smooth)
        #        self.D[0,0] = self.Xuu * ax
        #        self.D[1,1] = self.Yvv * ay
        #        self.D[2,2] = self.Zww * az
        #        self.D[3,3] = self.Kpp * ap
        #        self.D[4,4] = self.Mqq * aq
        #        self.D[5,5] = self.Nrr * ar
        #
        #        # Cross couplings (smooth)
        #        self.D[4,0] =  self.z_cp * self.Xuu * ax
        #        self.D[5,0] = -self.y_cp * self.Xuu * ax
        #        self.D[3,1] = -self.z_cp * self.Yvv * ay
        #        self.D[5,1] =  self.x_cp * self.Yvv * ay
        #        self.D[3,2] =  self.y_cp * self.Zww * az
        #        self.D[4,2] = -self.x_cp * self.Zww * az
        #
        #        # Overwrite diagonals
        #        self.D = ca.diagcat(self.damping_factor, self.damping_factor, self.damping_factor,
        #                            self.damping_rot, self.damping_rot, self.damping_rot)

        ax, ay, az = [self.abs_smooth(self.nu_r[i]) for i in range(3)]
        ap, aq, ar = [self.abs_smooth(self.nu_r[i]) for i in range(3, 6)]
        quad = [
            self.Xuu * ax,
            self.Yvv * ay,
            self.Zww * az,
            self.Kpp * ap,
            self.Mqq * aq,
            self.Nrr * ar,
        ]
        # Linear terms only where set, so that the default (all 0) builds the
        # exact same expression as the quadratic-only model.
        diag = [
            q if (isinstance(c, (int, float)) and c == 0) else c + q
            for c, q in zip(self.lin_damping, quad)
        ]
        self.D = ca.diagcat(*diag)

    def abs_smooth(self, x, eps=None):
        eps = self.eps_abs if eps is None else eps
        return ca.sqrt(x * x + eps)

    def calculate_g(self):
        """
        Calculate gravity vector
        """
        self.W = self.m * self.g
        # From the rotation, not Euler angles: valid at +/-90 deg pitch.
        self.g_vec = gvect_quat_ca(self.W, self.B, self.quat, self.p_OG_O, self.p_OB_O)

    def calculate_tau(self, u):
        """
        All external forces

        Note: We use a non-diagonal damping matrix, that takes forceLiftDrag
            and the crossFlowDrag, i.e. the cross-couplings in the damping already
            into account. If you use a diagonal matrix, you have to add these
            forces here, as shown in the commented code below:

            tau_liftdrag = forceLiftDrag(self.diam, self.S, self.CD_0, self.alpha, self.nu)
            tau_crossflow = crossFlowDrag(self.L, self.diam, self.diam, self.nu_r)
        """
        tau_prop = self.calculate_propeller_force(u)
        self.tau = tau_prop

    def calculate_propeller_force(self, u):
        """
        Ultra-stable smooth thrust/torque model for IRK.
        No Va/J advance ratio, no forward/reverse switch — just cubic laws.
        u: [x_vbs, x_lcg, delta_s, delta_r, rpm1, rpm2]
        """
        delta_s = u[2]
        delta_r = u[3]
        n_rpm = u[4:]
        C_T2C = calculate_dcm_ca(order=[2, 3], angles=[delta_s, delta_r])

        # constants
        n_rps = n_rpm / 60.0
        rho = self.rho
        D = self.D_prop
        rev_prop_scaling = self.rev_prop_scaling  # identified, see sam_params
        fwd_prop_scaling = self.fwd_prop_scaling  # identified, see sam_params

        tau_prop = ca.MX.zeros(6)

        # Relative body velocity & axial inflow
        v_rel_b = self.nu_r[0:3]
        t_b = C_T2C @ ca.vertcat(1, 0, 0)  # thruster axis in body
        Va_ax = ca.dot(t_b, v_rel_b)  # signed axial inflow
        Va_abs = self.abs_smooth(Va_ax)  # smooth |Va|
        n_ref = self.n_ref
        sharp = self.sharp

        use_Va = True

        for i in range(n_rpm.size1()):
            if self.thrust_input == "n2":
                # Input s = n|n| / N2_SCALE_RPM: n*|n| (rps^2) is linear in s,
                # so thrust is exactly the n*|n| law and smooth through 0. |n|
                # (advance ratio, its fade-in) from a smoothed 4th root; the
                # forward/reverse switch on s (width ~1 unit, ~20 rpm).
                n2 = n_rpm[i] * N2_SCALE_RPM / 3600.0                  # n*|n|, rps^2
                nabs = (n2**2 + 1e-6) ** 0.25
                nn = n2                                               # n * |n|
                s = 0.5 * (1 + ca.tanh(3.0 * n_rpm[i]))
                gn = self.gate_n(nabs, n_ref, sharp)
            else:
                n = n_rps[i]
                # cubic-in-n (n*|n| ≈ n*abs_smooth(n) keeps sign, is C^1)
                nabs = self.abs_smooth(n_rps[i])
                nn = n * nabs
                s = self.smooth_switch(n_rps[i])  # smooth selector forward↔reverse
                gn = self.gate_n(n, n_ref, sharp)  # fade-in Va by |n|

            # Advance ratio (bounded, smooth)
            if use_Va:
                Jb = Va_abs / D * nabs
                KT_fwd = (
                    self.KT_0 * nn
                    + gn * (self.KT_max - self.KT_0) / self.Ja_max * Jb
                )
                KQ_fwd = (
                    self.KQ_0 * nn
                    + gn * (self.KQ_max - self.KQ_0) / self.Ja_max * Jb
                )
            else:
                KT_fwd, KQ_fwd = self.KT_0, self.KQ_0  # no Va dependence

            cT = rho * (D**4) * KT_fwd
            cQ = rho * (D**5) * KQ_fwd

            X_fwd = cT / fwd_prop_scaling  # thrust ~ n|n|
            K_fwd = cQ / fwd_prop_scaling  # torque ~ n|n|
            X_rev = cT / rev_prop_scaling  # thrust ~ n|n|
            K_rev = cQ / rev_prop_scaling  # torque ~ n|n|

            X_i = s * X_fwd + (1 - s) * X_rev
            K_i = s * K_fwd + (1 - s) * K_rev

            # Force along the deflected thruster axis, applied at the
            # propeller: p_OP = p_OC + C_T2C @ p_CP_T (propellers are behind C).
            F_prop_b = C_T2C @ ca.vertcat(X_i, 0, 0)
            r_prop_i = self.p_OC_O + C_T2C @ self.propellers.r_t_p_sh[i]

            # Moment about CO = r x F, plus the counter-rotation reaction
            # torque (-1)^i K_i about the body x axis.
            M_prop_i = ca.cross(r_prop_i, F_prop_b) + ca.vertcat(
                ((-1) ** i) * K_i, 0, 0
            )

            tau_prop += ca.vertcat(F_prop_b, M_prop_i)

        return tau_prop

    def smooth_switch(self, z, k=None):
        # ~0 for z<0 (reverse), ~1 for z>0 (forward), smooth at 0
        # keep k around 50–200; larger = sharper switch
        k = self.k_switch if k is None else k
        return 0.5 * (1 + ca.tanh(k * z))

    def gate_n(self, n, n_ref=5.0, sharp=8.0):
        z = ca.fabs(n) / (n_ref + 1e-9)
        return 0.5 * (1 + ca.tanh(sharp * (z - 1.0)))

    def calculate_vbs_position(self, u):
        """
        Control input is scaled between 0 and 100. This converts it into the actual position
        s.t. we can calculate the amount of water in the VBS.
        u: control inputs as [x_vbs, x_lcg, delta_s, delta_r, rpm1, rpm2]
        """
        x_vbs = (u[0] / 100) * self.vbs.l_vbs_l
        return x_vbs

    def calculate_lcg_position(self, u):
        """
        Calculate the position of the LCG based on control input. The control
        input is scaled between 0 and 100. This function converts it to the
        actual physical location.
        """
        index0 = ca.mtimes(u[1] / 100, self.lcg.l_lcg_r)
        index1 = 0
        index2 = 0

        p_LcgPos_LcgO = ca.vertcat(
            index0, index1, index2
        )  # Position of the LCG w.r.t fixed LCG point
        p_OLcg_O = self.lcg.p_OLcgPos_O + p_LcgPos_LcgO

        return ca.MX(p_OLcg_O)

    def eta_dynamics(self, eta, nu):
        """
        Computes the time derivative of position and quaternion orientation.

        Args:
            eta: [x, y, z, q0, q1, q2, q3] - Position and quaternion
            nu: [u, v, w, p, q, r] - Body-fixed velocities

        Returns:
            eta_dot: [ẋ, ẏ, ż, q̇0, q̇1, q̇2, q̇3]
        """
        # Extract position and quaternion
        q = eta[3:7]  # [q0, q1, q2, q3] where q0 is scalar part
        q = self.normalize_safe(q)  # q/ca.norm_2(q)

        # Convert quaternion to DCM for position kinematics
        C = quaternion_to_dcm_ca(q)

        # Position dynamics: ṗ = C * v
        pos_dot = C @ nu[0:3]

        ## From Fossen 2021, eq. 2.78:
        om = nu[3:6]  # Angular velocity
        q0 = q[0]
        q1 = q[1]
        q2 = q[2]
        q3 = q[3]

        T_q_n_b = 0.5 * ca.vertcat(
            ca.horzcat(-q1, -q2, -q3),
            ca.horzcat(q0, -q3, q2),
            ca.horzcat(q3, q0, -q1),
            ca.horzcat(-q2, q1, q0),
        )

        q_dot = ca.mtimes(T_q_n_b, om) + self.gamma / 2 * (1 - ca.mtimes(q.T, q)) * q
        return ca.vertcat(pos_dot, q_dot)

    def actuator_dynamics(self, u_cur, u_ref):
        """
        Compute the actuator dynamics.
        delta_X and rpmX are assumed to be instantaneous

        u: control inputs as [x_vbs, x_lcg, delta_s, delta_r, rpm1, rpm2]
        """

        # FIXME: Isn't that supposed to be handled by the MPC? That's the input constraints.

        u_dot = ca.MX.zeros(6)

        u_dot = (u_ref - u_cur) / self.dt

        u_dot[0] = ca.if_else(
            ca.fabs(u_dot[0]) > self.vbs.x_vbs_dot_max,
            self.vbs.x_vbs_dot_max * ca.sign(u_dot[0]),
            u_dot[0],
        )
        u_dot[1] = ca.if_else(
            ca.fabs(u_dot[1]) > self.lcg.x_lcg_dot_max,
            self.lcg.x_lcg_dot_max * ca.sign(u_dot[1]),
            u_dot[1],
        )
        return u_dot

    def update_dt(self, dt):
        """
        Updates dt for when doing simulations
        """
        self.dt = dt
