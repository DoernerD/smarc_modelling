"""Unity-like SAM plant for the Python closed loop (plant only: nothing here
enters the controller's model).

Rebuilds the physics of the Unity sim (SMaRCSim_SAM, KTH tank) from its source
(SMARCAssets/Runtime; numbers verified 2026-12-10, see
~/dev/traces/sysid/unity_force_model.md and the handoff 05 report). Body FRD,
origin at the centre of buoyancy (Unity base_link origin); world = mocap frame,
z down, water surface at z = -0.30.

- Rigid body, no added mass, no hydrodynamic Coriolis. Bodies: base_link
  12.012 kg, CoM (-0.0075, 0, 0.015), inertia (roll, pitch, yaw) (0.0293,
  1.6202, 1.6202); battery (LCG) 2.7 kg at x = 0.04115 + 0.00057 * lcg%,
  inertia (1, 1, 1); VBS link 0.30 + 0.0024925 * vbs% kg at
  (-0.267 + 0.00044 * vbs%, 0, 0.0125), inertia (0.0293, 1.6202, 1.6202).
- Damping (PhysX, base_link only): force -1.02 * 12.012 * v at the base CoM,
  torque -1.5 * I_base * omega.
- Buoyancy: 10 points at x in {+-0.55, +-0.275, 0}, y = +-0.055, each B/10,
  scaled by clamp((depth below the surface)/0.03, 0, 1).
  B: Unity computes it from the hull mesh (0.0152475 m^3 -> 149.13 N, neutral at
  VBS 76 %); the recorded holds say neutral at VBS 50 (49.97). Option
  buoyancy: "data" (default, neutral at vbs_neutral) or "mesh".
- Thrust: 0.005 N/rpm per propeller, x0.6 in reverse, linear in rpm, along the
  deflected thruster axis at the propeller. thruster1 = front prop (x -0.7313,
  |rpm| <= 1000, no deadband), thruster2 = back prop (x -0.754, |rpm| <= 2000,
  |rpm| < 200 -> 0; SAMActuators.prefab RPMMin). Option deadband_rpm = [front,
  back] replaces the deadbands, e.g. [200, 200] for the vehicle-like case (the
  real thrusters need about 150-200 rpm to start).
  Thruster pivot x = -0.677. No propeller torque. Thrust-vector convention as
  the model (the sim's platform signs are all +1).
- Actuators, per actuator (options vbs_law, lcg_law, or the preset
  actuators = mixed | source | fit | direct):
  "source": the joint drive, overdamped (battery: k 1000 N/m, c 500 N s/m,
  force limit 40 N, travel 0.057 m, plus gravity along the rail, which offsets
  the battery under pitch; VBS: k 2000, c 6000, limit 20 N, travel 0.044 m);
  "fit": the identified lag (sam_sim.yaml), no pitch offset;
  "direct": position = command (validation with recorded feedback).
  Default "mixed" = VBS fit, LCG source: best against the recorded runs
  (VBS source drive 4.8 % RMS vs lag 1.2 % on act_vbs; LCG source 0.8 % vs
  lag 4.5 % on act_lcg). Thrust vector and RPM immediate.
- Blowers (option blowers, default False): 10 capsules (radius 0.151 m,
  length 1.41 m, axis across the tank at z 0.964) near the long walls; each
  applies 0.1 N per buoyancy point inside it, toward the tank centre (world y).
"""

import math

import casadi as ca
import numpy as np

from smarc_modelling.lib.gnc_casadi import calculate_dcm_ca, m2c_ca, quaternion_to_dcm_ca, skew_symmetric_ca

ACT_KEYS = ["vbs", "lcg", "stern", "rudder", "rpm1", "rpm2"]
G = 9.81
SURFACE_Z = -0.30
M_BASE, R_BASE, I_BASE = 12.012, np.array([-0.0075, 0.0, 0.015]), np.array([0.0293, 1.6202, 1.6202])
M_BAT, I_BAT = 2.7, np.array([1.0, 1.0, 1.0])
I_VBS = np.array([0.0293, 1.6202, 1.6202])
LIN_DAMP, ANG_DAMP = 1.02, 1.5
B_MESH = 0.0152475 * 997.0 * 9.81
PTS = np.array([[x, y, 0.0] for x in (0.55, 0.275, 0.0, -0.275, -0.55) for y in (0.055, -0.055)])
PIVOT_X = -0.677
PROPS = [dict(x=-0.7313, rpm_max=1000.0, deadband=0.0), dict(x=-0.754, rpm_max=2000.0, deadband=200.0)]
LCG_TRAVEL, LCG_K, LCG_C, LCG_FMAX = 0.057, 1000.0, 500.0, 40.0
VBS_TRAVEL, VBS_K, VBS_C, VBS_FMAX = 0.044, 2000.0, 6000.0, 20.0
BLOWER_X = {-1: [0.988, 2.794, 4.477, 6.314, 8.097], +1: [0.988, 2.899, 4.839, 6.618, 8.219]}
BLOWER_Y = {-1: (-2.664, -1.254), +1: (1.240, 2.650)}   # wall side -> y extent
BLOWER_Z, BLOWER_R, BLOWER_F = 0.964, 0.1513, 0.1


def bat_x(lcg):
    return 0.04115 + 0.00057 * lcg


def vbs_mass(vbs):
    return 0.30 + 0.0024925 * vbs


def vbs_pos(vbs):
    return np.array([-0.267 + 0.00044 * vbs, 0.0, 0.0125])


class UnityPlant:
    def __init__(self, dt=0.01, options=None):
        o = dict(buoyancy="data", vbs_neutral=49.97, actuators="mixed", vbs_law=None, lcg_law=None, blowers=False,
                 deadband_rpm=None, thrust_scale=1.0, damping_scale=1.0)
        o.update(options or {})
        self.opt = o
        self.dt = dt
        if o["buoyancy"] == "mesh":
            self.B = B_MESH
        else:
            self.B = (M_BASE + M_BAT + vbs_mass(float(o["vbs_neutral"]))) * G
        self.props = [dict(p) for p in PROPS]
        if o["deadband_rpm"] is not None:
            for p, d in zip(self.props, o["deadband_rpm"]):
                p["deadband"] = float(d)
        self._f = self._build()
        self.x = np.zeros(13)
        self.act = dict(vbs=50.0, lcg=50.0, stern=0.0, rudder=0.0, rpm1=0.0, rpm2=0.0)
        self.limits = {"vbs": (0.0, 100.0), "lcg": (0.0, 100.0),
                       "stern": (-math.radians(7), math.radians(7)), "rudder": (-math.radians(7), math.radians(7)),
                       "rpm1": (-1000.0, 1000.0), "rpm2": (-2000.0, 2000.0)}
        # Law per actuator: "source" (joint drive) or "fit" (identified lag).
        preset = {"mixed": ("fit", "source"), "source": ("source", "source"), "fit": ("fit", "fit"),
                  "direct": ("direct", "direct")}[o["actuators"]]
        self.law = {"vbs": o["vbs_law"] or preset[0], "lcg": o["lcg_law"] or preset[1]}
        from smarc_modelling.vehicles import sam_actuators
        from smarc_modelling.vehicles.sam_params import load_params
        self._laws = sam_actuators.laws(load_params("sim"))

    # ---- dynamics (casadi, compiled once) ------------------------------------

    def _build(self):
        x = ca.MX.sym("x", 13)
        a = ca.MX.sym("a", 6)       # vbs %, lcg %, stern, rudder, rpm1, rpm2 (applied)
        bl = ca.MX.sym("bl", 3)     # blower force (world) and its point of action count, see below
        pos, q, nu = x[0:3], x[3:7], x[7:13]
        qn = q / ca.norm_2(q)
        Rwb = quaternion_to_dcm_ca(qn)         # body -> world
        m_v = 0.30 + 0.0024925 * a[0]
        r_bat = ca.vertcat(0.04115 + 0.00057 * a[1], 0, 0)
        r_vbs = ca.vertcat(-0.267 + 0.00044 * a[0], 0, 0.0125)
        bodies = [(M_BASE, ca.DM(R_BASE), I_BASE), (M_BAT, r_bat, I_BAT), (m_v, r_vbs, I_VBS)]
        m = sum(b[0] for b in bodies)
        rg = sum(b[0] * b[1] for b in bodies) / m
        I_O = ca.MX.zeros(3, 3)
        for mi, ri, Ii in bodies:
            S = skew_symmetric_ca(ri)
            I_O += ca.diag(ca.DM(Ii)) - mi * (S @ S)
        Srg = skew_symmetric_ca(rg)
        MRB = ca.vertcat(ca.horzcat(m * ca.MX.eye(3), -m * Srg), ca.horzcat(m * Srg, I_O))
        C = m2c_ca(MRB, nu)
        v, w = nu[0:3], nu[3:6]
        tau = ca.MX.zeros(6)
        # Weight at the CG.
        Wb = Rwb.T @ ca.vertcat(0, 0, m * G)
        tau += ca.vertcat(Wb, ca.cross(rg, Wb))
        # Buoyancy per point, faded out over the last 3 cm below the surface.
        for p in PTS:
            pw = pos + Rwb @ ca.DM(p)
            frac = ca.fmin(ca.fmax((pw[2] - SURFACE_Z) / 0.03, 0), 1)
            Fb = Rwb.T @ ca.vertcat(0, 0, -self.B / 10.0 * frac)
            tau += ca.vertcat(Fb, ca.cross(ca.DM(p), Fb))
        # Linear and angular damping on base_link.
        vb = v + ca.cross(w, ca.DM(R_BASE))
        ds = float(self.opt["damping_scale"])
        Fd = -ds * LIN_DAMP * M_BASE * vb
        tau += ca.vertcat(Fd, ca.cross(ca.DM(R_BASE), Fd))
        tau[3:6] += -ds * ANG_DAMP * ca.DM(I_BASE) * w
        # Propellers.
        C_T2C = calculate_dcm_ca(order=[2, 3], angles=[a[2], a[3]])
        t_b = C_T2C @ ca.vertcat(1, 0, 0)
        for i, pr in enumerate(self.props):
            n = a[4 + i]
            n = ca.fmin(ca.fmax(n, -pr["rpm_max"]), pr["rpm_max"])
            if pr["deadband"] > 0:
                n = ca.if_else(ca.fabs(n) < pr["deadband"], 0, n)
            F = float(self.opt["thrust_scale"]) * 0.005 * n * ca.if_else(n < 0, 0.6, 1.0)
            r = ca.vertcat(PIVOT_X, 0, 0) + C_T2C @ ca.vertcat(pr["x"] - PIVOT_X, 0, 0)
            Fv = F * t_b
            tau += ca.vertcat(Fv, ca.cross(r, Fv))
        # Blower: world force bl[0:2] applied at the CB (summed over points by the caller).
        Fbl = Rwb.T @ ca.vertcat(bl[0], bl[1], 0)
        tau += ca.vertcat(Fbl, ca.MX.zeros(3))
        nu_dot = ca.solve(MRB, tau - C @ nu)
        T = 0.5 * ca.vertcat(ca.horzcat(-qn[1], -qn[2], -qn[3]), ca.horzcat(qn[0], -qn[3], qn[2]),
                             ca.horzcat(qn[3], qn[0], -qn[1]), ca.horzcat(-qn[2], qn[1], qn[0]))
        xdot = ca.vertcat(Rwb @ v, T @ w, nu_dot)
        f = ca.Function("f", [x, a, bl], [xdot])
        h = self.dt
        k1 = f(x, a, bl)
        k2 = f(x + h / 2 * k1, a, bl)
        k3 = f(x + h / 2 * k2, a, bl)
        k4 = f(x + h * k3, a, bl)
        return ca.Function("rk4", [x, a, bl], [x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)])

    # ---- interface (same as closed_loop_sim.Plant) ---------------------------

    def feedback(self, key):
        """Actuator feedback in model convention: the actual joint position."""
        return self.act[key]

    def reset(self, x, y, z, yaw_deg=0.0, vbs=50.0, lcg=50.0):
        h = math.radians(yaw_deg) / 2
        self.x = np.array([x, y, z, math.cos(h), 0, 0, math.sin(h), 0, 0, 0, 0, 0, 0], dtype=float)
        self.act.update(vbs=vbs, lcg=lcg, stern=0.0, rudder=0.0, rpm1=0.0, rpm2=0.0)

    def pitch(self):
        w, x, y, z = self.x[3:7]
        return math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))

    def _actuators(self, cmd, dt):
        c = {k: float(cmd[k]) for k in ACT_KEYS}
        for k in ("vbs", "lcg", "stern", "rudder"):
            c[k] = min(max(c[k], self.limits[k][0]), self.limits[k][1])
        self.act.update(stern=c["stern"], rudder=c["rudder"], rpm1=c["rpm1"], rpm2=c["rpm2"])
        from smarc_modelling.vehicles import sam_actuators
        for k in ("vbs", "lcg"):
            law = self.law[k]
            if law == "direct":       # validation: positions given as the command
                self.act[k] = c[k]
            elif law == "fit":
                self.act[k] = float(sam_actuators.step(self.act[k], c[k], *self._laws[k], dt))
            elif k == "lcg":
                # Battery: overdamped drive plus gravity along the rail (body x).
                s = self.act["lcg"] / 100.0 * LCG_TRAVEL
                st = c["lcg"] / 100.0 * LCG_TRAVEL
                g_bx = -G * math.sin(self.pitch())
                F = min(max(LCG_K * (st - s), -LCG_FMAX), LCG_FMAX) + M_BAT * g_bx
                s = min(max(s + dt * F / LCG_C, 0.0), LCG_TRAVEL)
                self.act["lcg"] = s / LCG_TRAVEL * 100.0
            else:
                sv = self.act["vbs"] / 100.0 * VBS_TRAVEL
                svt = c["vbs"] / 100.0 * VBS_TRAVEL
                Fv = min(max(VBS_K * (svt - sv), -VBS_FMAX), VBS_FMAX)
                sv = min(max(sv + dt * Fv / VBS_C, 0.0), VBS_TRAVEL)
                self.act["vbs"] = sv / VBS_TRAVEL * 100.0

    def _blower_force(self):
        if not self.opt["blowers"]:
            return np.zeros(3)
        w, qx, qy, qz = self.x[3:7] / np.linalg.norm(self.x[3:7])
        Rm = np.array([[1 - 2 * (qy**2 + qz**2), 2 * (qx * qy - w * qz), 2 * (qx * qz + w * qy)],
                       [2 * (qx * qy + w * qz), 1 - 2 * (qx**2 + qz**2), 2 * (qy * qz - w * qx)],
                       [2 * (qx * qz - w * qy), 2 * (qy * qz + w * qx), 1 - 2 * (qx**2 + qy**2)]])
        fy = 0.0
        for p in PTS:
            pw = self.x[:3] + Rm @ p
            if pw[2] < SURFACE_Z:
                continue
            for side, xs in BLOWER_X.items():
                y0, y1 = BLOWER_Y[side]
                if not (y0 - BLOWER_R <= pw[1] <= y1 + BLOWER_R):
                    continue
                yc = min(max(pw[1], y0 + BLOWER_R), y1 - BLOWER_R)
                for xb in xs:
                    if (pw[0] - xb) ** 2 + (pw[2] - BLOWER_Z) ** 2 + (pw[1] - yc) ** 2 <= BLOWER_R**2:
                        fy += -side * BLOWER_F
        return np.array([0.0, fy, 0.0])

    def advance(self, cmd, duration):
        n = max(1, int(round(duration / self.dt)))
        for _ in range(n):
            self._actuators(cmd, self.dt)
            u = np.array([self.act[k] for k in ACT_KEYS])
            self.x = np.array(self._f(self.x, u, self._blower_force())).ravel()
            self.x[3:7] /= np.linalg.norm(self.x[3:7])
