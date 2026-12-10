"""Recorded excitation runs (excitation_runner.py output) on a uniform grid.

A run directory holds data.csv (time, segment, commands, feedback, state in
the mocap frame and FRD body axes) and meta.json (group, validation flag,
outcome). The model input per sample is

  u = [vbs, lcg, stern, rudder, rpm1, rpm2]

with VBS and LCG taken from the actuator FEEDBACK (the actual positions; both
platforms have it) and the thrust vector and RPM from the COMMANDS (the real
vehicle has no feedback for them; on the sim the RPM feedback only echoes the
command). Commands are held (zero-order) between samples, feedback and state
are linearly interpolated onto the grid.
"""

import csv
import glob
import json
import os

import numpy as np

STATE_COLS = ["x", "y", "z", "qw", "qx", "qy", "qz", "u", "v", "w", "p", "q", "r"]


class Run:
    def __init__(self, path, dt=0.1):
        self.path = path
        self.name = os.path.basename(path.rstrip("/"))
        with open(os.path.join(path, "meta.json")) as f:
            self.meta = json.load(f)
        self.group = self.meta["group"]
        self.validation = bool(self.meta.get("validation", False))
        self.outcome = self.meta.get("outcome", "")
        rows = list(csv.DictReader(open(os.path.join(path, "data.csv"))))
        if len(rows) < 10:
            raise ValueError(f"{path}: only {len(rows)} samples")
        col = lambda k: np.array([float(r[k]) for r in rows])
        t = col("t")
        keep = np.r_[True, np.diff(t) > 1e-6]  # drop repeated stamps
        rows = [r for r, k in zip(rows, keep) if k]
        t = t[keep]
        self.raw = {k: col(k) for k in rows[0].keys() if k not in ("seg", "guard")}
        self.raw_seg = [r["seg"] for r in rows]
        self.dt = dt
        self.t = np.arange(t[0], t[-1] + 1e-9, dt)
        tg = self.t
        lin = lambda k: np.interp(tg, t, self.raw[k])
        idx = np.clip(np.searchsorted(t, tg, side="right") - 1, 0, len(t) - 1)
        zoh = lambda k: self.raw[k][idx]
        self.seg = [self.raw_seg[i] for i in idx]

        # State on the grid. Quaternions: keep one hemisphere, interpolate, normalise.
        Q = np.stack([self.raw[k] for k in ("qw", "qx", "qy", "qz")], 1)
        for i in range(1, len(Q)):
            if Q[i] @ Q[i - 1] < 0:
                Q[i] = -Q[i]
        Qg = np.stack([np.interp(tg, t, Q[:, j]) for j in range(4)], 1)
        Qg /= np.linalg.norm(Qg, axis=1, keepdims=True)
        X = np.zeros((13, len(tg)))
        for j, k in enumerate(("x", "y", "z")):
            X[j] = lin(k)
        X[3:7] = Qg.T
        for j, k in enumerate(("u", "v", "w", "p", "q", "r")):
            X[7 + j] = lin(k)
        self.X = X
        # Inputs for the N steps between the N+1 samples (held over each step).
        self.U = np.stack([lin("fb_vbs"), lin("fb_lcg"), zoh("cmd_stern"), zoh("cmd_rudder"),
                           zoh("cmd_rpm1"), zoh("cmd_rpm2")])[:, :-1]
        self.cmd = {k: zoh(f"cmd_{k}") for k in ("vbs", "lcg", "stern", "rudder", "rpm1", "rpm2")}
        self.fb = {k: lin(f"fb_{k}") for k in ("vbs", "lcg")}
        self.Y = measured_outputs(X)

    @property
    def x0(self):
        return self.X[:, 0]

    @property
    def N(self):
        """Number of steps (samples - 1)."""
        return self.X.shape[1] - 1


def measured_outputs(X):
    """Same outputs as model.outputs(): x y z roll pitch yaw u v w p q r."""
    q0, q1, q2, q3 = X[3:7]
    roll = np.arctan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1 ** 2 + q2 ** 2))
    pitch = np.arcsin(np.clip(2 * (q0 * q2 - q3 * q1), -1, 1))
    yaw = np.arctan2(2 * (q0 * q3 + q1 * q2), 1 - 2 * (q2 ** 2 + q3 ** 2))
    return np.vstack([X[0:3], roll, pitch, yaw, X[7:13]])


def load_runs(root, dt=0.1):
    runs = []
    for d in sorted(glob.glob(os.path.join(root, "*", "meta.json"))):
        path = os.path.dirname(d)
        try:
            runs.append(Run(path, dt))
        except (ValueError, FileNotFoundError, KeyError) as e:
            print(f"skipping {path}: {e}")
    return runs
