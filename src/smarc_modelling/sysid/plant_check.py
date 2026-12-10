#!/usr/bin/env python3
"""Open-loop check of the Python plants against the recorded Unity excitation
runs: every run is simulated from its first sample over its whole length with
the recorded commands, and the outputs are compared per identification stage
(RMS over the stage's fitting and validation runs).

Plants:
  physical_cmd   SAM_casadi with the sim set, actuators from the commands (lag law)
  physical_fb    the same, VBS/LCG positions = recorded feedback (the identification's input)
  unity_cmd      unity_plant, actuators from the commands (VBS lag, LCG joint drive with pitch offset)
  unity_fb       unity_plant, VBS/LCG positions = recorded feedback
  unity_fit      unity_plant, both actuators by the identified lag (no pitch offset)

    python3 -m smarc_modelling.sysid.plant_check ~/dev/traces/sysid/sim_full_20261210 [--out DIR] [--plots]
"""

import argparse
import json
import math
import os

import numpy as np

from smarc_modelling.sysid.data import load_runs, measured_outputs
from smarc_modelling.sysid.identify import STAGES

OUT_NAMES = ["x", "y", "z", "roll", "pitch", "yaw", "u", "v", "w", "p", "q", "r"]
DEG = {"roll", "pitch", "yaw", "p", "q", "r"}
ACT = ["vbs", "lcg", "stern", "rudder", "rpm1", "rpm2"]


def make(kind):
    from smarc_modelling.control.closed_loop_sim import Plant, make_plant_params
    from smarc_modelling.control.unity_plant import UnityPlant
    if kind == "physical_cmd":
        return Plant(make_plant_params(param_set="sim"), dt=0.01), False
    if kind == "physical_fb":
        return Plant(make_plant_params(param_set="sim"), dt=0.01, laws={"vbs": (0, 0), "lcg": (0, 0)}), True
    if kind == "unity_cmd":
        return UnityPlant(dt=0.01), False
    if kind == "unity_fb":
        return UnityPlant(dt=0.01, options={"actuators": "direct"}), True
    if kind == "unity_fit":
        return UnityPlant(dt=0.01, options={"actuators": "fit"}), False
    raise ValueError(kind)


def simulate(kind, run):
    plant, use_fb = make(kind)
    plant.x = run.X[:, 0].copy()
    plant.act.update(vbs=float(run.fb["vbs"][0]), lcg=float(run.fb["lcg"][0]))
    X = [plant.x.copy()]
    A = [[plant.act["vbs"], plant.act["lcg"]]]
    for k in range(run.N):
        cmd = {a: float(run.cmd[a][k]) for a in ACT}
        if use_fb:
            cmd["vbs"], cmd["lcg"] = float(run.fb["vbs"][k]), float(run.fb["lcg"][k])
        plant.advance(cmd, run.dt)
        if not np.all(np.isfinite(plant.x)):
            break
        X.append(plant.x.copy())
        A.append([plant.act["vbs"], plant.act["lcg"]])
    X = np.array(X).T
    return X, np.array(A).T


def rms(run, X, names):
    n = X.shape[1]
    Ym, Ys = run.Y[:, :n], measured_outputs(X)
    out = {}
    for o in names:
        i = OUT_NAMES.index(o)
        d = Ys[i] - Ym[i]
        if o == "yaw":
            d = (d + math.pi) % (2 * math.pi) - math.pi
        if o in DEG:
            d = np.degrees(d)
        out[o] = d
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--kinds", default="physical_cmd,physical_fb,unity_cmd,unity_fb,unity_fit")
    ap.add_argument("--plots", action="store_true")
    a = ap.parse_args(argv)
    root = os.path.expanduser(a.run_dir)
    out = a.out or os.path.join(root, "plant_check")
    os.makedirs(out, exist_ok=True)
    runs = load_runs(root)
    kinds = a.kinds.split(",")
    sims = {k: {} for k in kinds}
    for r in runs:
        for k in kinds:
            sims[k][r.name] = simulate(k, r)
    table = {}
    lines = ["| Stage | Output | set | " + " | ".join(kinds) + " |", "|---|---|---|" + "---|" * len(kinds)]
    for st in STAGES:
        for split in ("fit", "val"):
            sel = [r for r in runs if r.group in st["groups"] and (r.validation == (split == "val"))]
            if not sel:
                continue
            for o in st["outputs"]:
                vals = []
                for k in kinds:
                    d = np.concatenate([rms(r, sims[k][r.name][0], [o])[o] for r in sel])
                    vals.append(float(np.sqrt(np.mean(d ** 2))))
                table[f"{st['name']}/{split}/{o}"] = dict(zip(kinds, vals))
                lines.append(f"| {st['name']} | {o} | {split} ({len(sel)}) | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
    # LCG / VBS position error (actuator-from-command plants only).
    for key, j in (("vbs", 0), ("lcg", 1)):
        vals = []
        for k in kinds:
            d = np.concatenate([sims[k][r.name][1][j] - r.fb[key][:sims[k][r.name][1].shape[1]] for r in runs])
            vals.append(float(np.sqrt(np.mean(d ** 2))))
        table[f"actuator/all/{key}"] = dict(zip(kinds, vals))
        lines.append(f"| actuators | {key} position (%) | all ({len(runs)}) | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
    md = "\n".join(lines)
    print(md)
    with open(os.path.join(out, "plant_check.md"), "w") as f:
        f.write(md + "\n")
    with open(os.path.join(out, "plant_check.json"), "w") as f:
        json.dump(table, f, indent=1)
    if a.plots:
        plot_runs(runs, sims, kinds, out)
    return table


def plot_runs(runs, sims, kinds, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pick = {}
    for r in runs:
        pick.setdefault(r.group, r)
    for g, r in pick.items():
        fig, axs = plt.subplots(3, 2, figsize=(13, 9), layout="constrained")
        for ax, o in zip(axs.flat, ["z", "pitch", "u", "yaw", "r", "q"]):
            i = OUT_NAMES.index(o)
            sc = 180 / math.pi if o in DEG else 1
            ax.plot(r.t - r.t[0], r.Y[i] * sc, "k", lw=2, label="Unity (recorded)")
            for k in kinds:
                X = sims[k][r.name][0]
                ax.plot(r.t[:X.shape[1]] - r.t[0], measured_outputs(X)[i] * sc, lw=1, label=k)
            ax.set_title(o)
        axs.flat[0].legend(fontsize=7, frameon=False)
        fig.suptitle(f"{r.name} ({g})")
        fig.savefig(os.path.join(out, f"{g}_{r.name}.png"), dpi=80)
        plt.close(fig)


if __name__ == "__main__":
    main()
