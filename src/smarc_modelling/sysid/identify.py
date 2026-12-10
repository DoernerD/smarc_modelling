#!/usr/bin/env python3
"""Staged output-error identification of SAM_casadi from excitation runs.

  python3 -m smarc_modelling.sysid.identify RUN_DIR [--out DIR] [--no-loo]

RUN_DIR is an excitation_runner.py output (one sub-directory per manoeuvre).
Method: simulate the model open loop from each run's first sample with the
recorded inputs (VBS/LCG feedback, thrust-vector and RPM commands; see
data.py) over the whole run, and minimise the weighted error between simulated
and recorded outputs (scipy least_squares, exact Jacobians from CasADi).
Stages, each freezing what the earlier ones identified:

  1 statics        static VBS + LCG holds: vbs_neutral, cg_x, cg_z
                   (heave and pitch damping free as nuisance; owned by stage 4)
  2 surge          surge runs: fwd/rev thrust divisors, Xu, Xuu
  3 yaw            rudder steps at speed and pivots from rest: Yv, Yvv, Nr, Nrr
  4 pitch/heave    stern steps + static runs: Zw, Zww, Mq, Mqq
  5 actuators      VBS and LCG feedback vs command: rate limit (the model's
                   actuator law), and a first-order lag for comparison

Validation runs (meta validation: true) are never used in a fit; they are
simulated with the result and reported separately.

Output in --out (default RUN_DIR/identification/):
  sam_identified.yaml   parameter set (identified values only) for vehicles/params/
  results.json          everything below in numbers
  report.md             per stage: parameters, uncertainty, fit/validation errors
  plots/stage*_*.png    recorded vs simulated (default and identified)
"""

import argparse
import copy
import datetime
import json
import math
import os

import numpy as np
from scipy.optimize import least_squares

from smarc_modelling.sysid.data import load_runs
from smarc_modelling.sysid.model import IDX, OUTPUTS, THETA, Simulator, params_from_theta, theta_from_params
from smarc_modelling.vehicles.sam_params import SAMParams

D2R = math.pi / 180
# Residual scales: one unit of each counts the same in the cost.
SCALES = dict(x=0.10, y=0.10, z=0.05, roll=2 * D2R, pitch=1 * D2R, yaw=3 * D2R,
              u=0.01, v=0.01, w=0.005, p=0.01, q=0.01, r=0.01)
UNITS = dict(x="m", y="m", z="m", roll="deg", pitch="deg", yaw="deg",
             u="m/s", v="m/s", w="m/s", p="deg/s", q="deg/s", r="deg/s")
ANGLES = {"roll", "pitch", "yaw", "p", "q", "r"}

BOUNDS = dict(vbs_neutral=(0, 100), cg_x=(0.55, 0.95), cg_z=(-0.05, 0.08),
              fwd_prop_scaling=(0.2, 200), rev_prop_scaling=(0.2, 200))
DAMP_BOUNDS = (0.0, 1e4)

STAGES = [
    dict(name="1_statics", title="Statics: neutral VBS, CG",
         groups=["static_vbs", "static_lcg"],
         free=["vbs_neutral", "cg_x", "cg_z", "Zw", "Zww", "Mq", "Mqq"],
         owns=["vbs_neutral", "cg_x", "cg_z"],
         outputs=["z", "w", "pitch", "q"]),
    dict(name="2_surge", title="Surge: thrust divisors, surge damping",
         groups=["surge"],
         free=["fwd_prop_scaling", "rev_prop_scaling", "Xu", "Xuu"],
         owns=["fwd_prop_scaling", "rev_prop_scaling", "Xu", "Xuu"],
         outputs=["u", "x"], scales=dict(x=0.2)),
    dict(name="3_yaw", title="Yaw and sway damping",
         groups=["yaw", "yaw_low_speed"],
         free=["Yv", "Yvv", "Nr", "Nrr"],
         owns=["Yv", "Yvv", "Nr", "Nrr"],
         outputs=["r", "yaw", "v", "x", "y"], scales=dict(x=0.3, y=0.3)),
    dict(name="4_pitch_heave", title="Pitch and heave damping",
         groups=["pitch", "static_vbs", "static_lcg"],
         free=["Zw", "Zww", "Mq", "Mqq"],
         owns=["Zw", "Zww", "Mq", "Mqq"],
         outputs=["pitch", "q", "z", "w"]),
]


def bounds_of(names):
    lo = [BOUNDS.get(n, DAMP_BOUNDS)[0] for n in names]
    hi = [BOUNDS.get(n, DAMP_BOUNDS)[1] for n in names]
    return np.array(lo, float), np.array(hi, float)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class StageProblem:
    def __init__(self, sim, runs, stage):
        self.sim, self.runs, self.stage = sim, runs, stage
        self.free = [IDX[n] for n in stage["free"]]
        sc = dict(SCALES, **stage.get("scales", {}))
        self.out_idx = [OUTPUTS.index(o) for o in stage["outputs"]]
        self.scale = np.array([sc[o] for o in stage["outputs"]])
        self.yaw_rows = [k for k, o in enumerate(stage["outputs"]) if o == "yaw"]

    def run_residual(self, run, theta, jac=True):
        if jac:
            Y, J = self.sim.simulate_jac(run.x0, run.U, theta, self.free)
        else:
            Y, J = self.sim.simulate(run.x0, run.U, theta), None
        E = Y[self.out_idx] - run.Y[self.out_idx]
        for k in self.yaw_rows:
            E[k] = wrap(E[k])
        w = 1.0 / (self.scale[:, None] * math.sqrt(Y.shape[1]))
        r = (E * w).ravel(order="F")
        if J is not None:
            # rows of J: vec(Y) column-major over all 12 outputs -> pick and weight
            n_out = Y.shape[0]
            J = J.reshape(Y.shape[1], n_out, -1)[:, self.out_idx, :]
            J = (J * w.T[:, :, None]).reshape(-1, J.shape[2])
        bad = ~np.isfinite(r)
        if bad.any():  # diverged simulation: large, flat residual
            r[bad] = 1e3
            if J is not None:
                J[bad] = 0.0
        return r, J

    def residual(self, theta, runs=None, jac=True):
        rs, Js = [], []
        for run in (self.runs if runs is None else runs):
            r, J = self.run_residual(run, theta, jac)
            rs.append(r); Js.append(J)
        return np.concatenate(rs), (np.vstack(Js) if jac else None)

    def fit(self, theta0, runs=None, max_nfev=60):
        th = np.array(theta0, float)
        lo, hi = bounds_of(self.stage["free"])
        cache = {}

        def both(z):
            key = z.tobytes()
            if key not in cache:
                cache.clear()
                t = th.copy(); t[self.free] = z
                cache[key] = self.residual(t, runs)
            return cache[key]

        z0 = np.clip(th[self.free], lo, hi)
        res = least_squares(lambda z: both(z)[0], z0, jac=lambda z: both(z)[1], bounds=(lo, hi),
                            x_scale="jac", max_nfev=max_nfev, method="trf")
        out = th.copy(); out[self.free] = res.x
        return out, res


def uncertainty(prob, theta, res):
    """Standard errors and correlations from the Jacobian at the optimum,
    inflated for residual autocorrelation (lag-1, per run)."""
    r, J = prob.residual(theta)
    m, p = J.shape
    s2 = float(r @ r) / max(m - p, 1)
    JTJ = J.T @ J
    cov = np.linalg.pinv(JTJ) * s2
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    # autocorrelation of the residual sequence (per output stream)
    rho = []
    k = len(prob.out_idx)
    for run in prob.runs:
        rr, _ = prob.run_residual(run, theta, jac=False)
        R = rr.reshape(-1, k)
        for j in range(k):
            a = R[:, j] - R[:, j].mean()
            if a.std() > 0 and len(a) > 3:
                rho.append(float(np.corrcoef(a[:-1], a[1:])[0, 1]))
    rho1 = float(np.clip(np.nanmean(rho), 0, 0.999)) if rho else 0.0
    infl = math.sqrt((1 + rho1) / (1 - rho1))
    d = np.sqrt(np.clip(np.diag(cov), 1e-300, None))
    corr = cov / np.outer(d, d)
    sv = np.linalg.svd(J, compute_uv=False)
    return dict(se=se.tolist(), se_inflated=(se * infl).tolist(), rho1=rho1, inflation=infl,
                corr=corr.tolist(), cond=float(sv[0] / max(sv[-1], 1e-300)))


def sensitivity(prob, theta, rel=0.1):
    """Relative cost increase when each free parameter moves by +-rel (or
    +-rel*scale for parameters near zero)."""
    r0, _ = prob.residual(theta, jac=False)
    c0 = float(r0 @ r0)
    out = {}
    for n, i in zip(prob.stage["free"], prob.free):
        step = rel * max(abs(theta[i]), {"cg_x": 0.05, "cg_z": 0.01, "vbs_neutral": 10}.get(n, 1.0))
        incs = []
        for sgn in (1, -1):
            t = theta.copy(); t[i] = theta[i] + sgn * step
            lo, hi = bounds_of([n])
            t[i] = min(max(t[i], lo[0]), hi[0])
            r, _ = prob.residual(t, jac=False)
            incs.append(float(r @ r) / c0 - 1)
        out[n] = dict(step=step, cost_increase=max(incs))
    return out


def rms_table(prob, runs, theta):
    """Per run: RMS error per output in physical units (deg for angles)."""
    rows = {}
    for run in runs:
        Y = prob.sim.simulate(run.x0, run.U, theta)
        d = {}
        for o in prob.stage["outputs"]:
            j = OUTPUTS.index(o)
            e = Y[j] - run.Y[j]
            if o == "yaw":
                e = wrap(e)
            if o in ANGLES:
                e = e / D2R
            d[o] = float(np.sqrt(np.nanmean(e ** 2))) if np.all(np.isfinite(e)) else float("inf")
        rows[run.name] = d
    return rows


def mean_rms(table, outputs):
    if not table:
        return {}
    return {o: float(np.mean([t[o] for t in table.values()])) for o in outputs}


# ---------------------------------------------------------------- actuators

def rate_limit_sim(cmd, y0, rate, dt):
    y = np.empty_like(cmd); v = y0
    for k, c in enumerate(cmd):
        y[k] = v
        v = v + np.clip(c - v, -rate * dt, rate * dt)
    return y


def lag_sim(cmd, y0, tau, rate, dt):
    """First-order lag toward the command with a rate limit."""
    y = np.empty_like(cmd); v = y0
    a = 1 - math.exp(-dt / tau)
    for k, c in enumerate(cmd):
        y[k] = v
        v = v + np.clip(a * (c - v), -rate * dt, rate * dt)
    return y


def fit_actuators(runs):
    out = {}
    for key, act_run in (("vbs", "act_vbs"), ("lcg", "act_lcg")):
        fit_runs = [r for r in runs if r.name.startswith(act_run)]
        val_runs = [r for r in runs if not r.validation and r.group in ("static_vbs", "static_lcg")
                    and not r.name.startswith(act_run)][:8]
        if not fit_runs:
            continue

        def err(model, runs_):
            es = []
            for r in runs_:
                y = model(r.cmd[key], r.fb[key][0], r.dt)
                es.append(y - r.fb[key])
            e = np.concatenate(es)
            return float(np.sqrt(np.mean(e ** 2)))

        rl = least_squares(lambda z: np.concatenate(
            [rate_limit_sim(r.cmd[key], r.fb[key][0], z[0], r.dt) - r.fb[key] for r in fit_runs]),
            [10.0], bounds=([0.1], [500.0]))
        lg = least_squares(lambda z: np.concatenate(
            [lag_sim(r.cmd[key], r.fb[key][0], z[0], z[1], r.dt) - r.fb[key] for r in fit_runs]),
            [1.0, 10.0], bounds=([0.01, 0.1], [60.0, 500.0]))
        rate = float(rl.x[0]); tau, rate2 = map(float, lg.x)
        # steady offset (feedback - command) at the end of each held level
        offs = []
        for r in fit_runs + val_runs:
            ch = np.r_[True, np.diff(r.cmd[key]) != 0]
            starts = np.nonzero(ch)[0]
            ends = np.r_[starts[1:] - 1, len(ch) - 1]
            # only levels held long enough to settle (>= 8 s)
            offs += [float(r.fb[key][e] - r.cmd[key][e]) for s0, e in zip(starts, ends) if (e - s0) * r.dt >= 8]
        out[key] = dict(
            rate_limit=rate, rms_rate_limit_fit=err(lambda c, y0, dt: rate_limit_sim(c, y0, rate, dt), fit_runs),
            rms_rate_limit_val=err(lambda c, y0, dt: rate_limit_sim(c, y0, rate, dt), val_runs),
            lag_tau=tau, lag_rate=rate2,
            rms_lag_fit=err(lambda c, y0, dt: lag_sim(c, y0, tau, rate2, dt), fit_runs),
            rms_lag_val=err(lambda c, y0, dt: lag_sim(c, y0, tau, rate2, dt), val_runs),
            steady_offset_range=[min(offs), max(offs)] if offs else None,
            fit_runs=[r.name for r in fit_runs], val_runs=[r.name for r in val_runs])
    # RPM: on the sim the feedback echoes the command; find the sample delay
    # that makes them equal and report how often they then differ.
    res = {}
    for lag in range(0, 4):
        n_diff = n_all = 0
        for r in runs:
            c, f = r.raw["cmd_rpm1"], r.raw["fb_rpm1"]
            if lag:
                c, f = c[:-lag], f[lag:]
            n_diff += int(np.sum(np.abs(f - c) > 1)); n_all += len(c)
        res[lag] = n_diff / max(n_all, 1)
    best = min(res, key=res.get)
    out["rpm"] = dict(echo_delay_samples=best, fraction_differing_at_that_delay=res[best],
                      fraction_differing_by_delay=res)
    return out


# ---------------------------------------------------------------- characteristics

def characteristics(params, label):
    """Steady turn at full rudder and 450 rpm, steady speed at 450 rpm,
    static pitch at LCG 0 / 100 (VBS neutral), from model simulation."""
    sim = Simulator(params)
    th = theta_from_params(params)
    x0 = np.r_[0, 0, 1.2, 1, 0, 0, 0, np.zeros(6)]
    vbs_n = params.identified.vbs_neutral
    out = {}
    N = 1200  # 120 s
    U = np.tile(np.array([[vbs_n, 50, 0, 0, 450, 450]]).T, (1, N))
    Y = sim.simulate(x0, U, th)
    out["speed_450"] = float(Y[OUTPUTS.index("u"), -1])
    U = np.tile(np.array([[vbs_n, 50, 0, 7 * D2R, 450, 450]]).T, (1, N))
    Y = sim.simulate(x0, U, th)
    u, v, r = (Y[OUTPUTS.index(k), -1] for k in ("u", "v", "r"))
    out["turn_rate_deg_s"] = float(r / D2R)
    out["turn_speed"] = float(math.hypot(u, v))
    out["turn_radius"] = float(math.hypot(u, v) / abs(r)) if abs(r) > 1e-6 else float("inf")
    for lcg in (0, 100):
        U = np.tile(np.array([[vbs_n, lcg, 0, 0, 0, 0]]).T, (1, 1500))
        Y = sim.simulate(x0, U, th)
        out[f"pitch_lcg{lcg}_deg"] = float(Y[OUTPUTS.index("pitch"), -1] / D2R)
    out["label"] = label
    return out


def measured_characteristics(runs):
    out = {}
    for r in runs:
        u, rr, pitch = r.Y[OUTPUTS.index("u")], r.Y[OUTPUTS.index("r")], r.Y[OUTPUTS.index("pitch")]
        seg = np.array(r.seg)
        if r.name == "surge_fwd_450":
            m = seg == "thrust"
            out["speed_450"] = float(np.max(u[m]))
        if r.name in ("yaw_step_stbd_7p0", "yaw_step_port_7p0"):
            m = seg == "rudder"
            if m.sum() > 20:
                tail = np.nonzero(m)[0][-20:]
                out[f"turn_rate_deg_s_{r.name}"] = float(np.mean(rr[tail]) / D2R)
                spd = np.hypot(u[tail], r.Y[OUTPUTS.index("v")][tail])
                out[f"turn_radius_{r.name}"] = float(np.mean(spd) / abs(np.mean(rr[tail])))
                out[f"rudder_time_s_{r.name}"] = float(m.sum() * r.dt)
        if r.name in ("lcg_hold_000", "lcg_hold_100"):
            out[f"pitch_{r.name}_deg"] = float(np.mean(pitch[-20:]) / D2R)
    return out


# ---------------------------------------------------------------- plots

def plot_stage(prob, runs, thetas, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, c_def, c_id = "#191919", "#f47230", "#257de0"
    outs = prob.stage["outputs"]
    n = len(runs)
    fig, axes = plt.subplots(n, len(outs), figsize=(3.4 * len(outs), 1.75 * n + 0.6), squeeze=False)
    for i, run in enumerate(runs):
        t = run.t - run.t[0]
        sims = {k: prob.sim.simulate(run.x0, run.U, th) for k, th in thetas.items()}
        for j, o in enumerate(outs):
            ax = axes[i, j]
            k = OUTPUTS.index(o)
            f = (1 / D2R) if o in ANGLES else 1.0
            ax.plot(t, run.Y[k] * f, color=ink, lw=2.8, label="recorded")
            if "default" in sims:
                yd = sims["default"][k]
                if o == "yaw":
                    yd = run.Y[k] + wrap(yd - run.Y[k])
                ax.plot(t, yd * f, color=c_def, lw=1.5, ls="--", label="default model")
            yi = sims["identified"][k]
            if o == "yaw":
                yi = run.Y[k] + wrap(yi - run.Y[k])
            ax.plot(t, yi * f, color=c_id, lw=1.4, label="identified model")
            lo, hi = np.nanmin(run.Y[k] * f), np.nanmax(run.Y[k] * f)
            pad = max(hi - lo, SCALES[o] * f * 2) * 0.6
            ax.set_ylim(lo - pad, hi + pad)
            ax.tick_params(labelsize=7, colors="#666666")
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.grid(color="#e6e6e6", lw=0.6)
            if i == 0:
                ax.set_title(f"{o} ({UNITS[o]})", fontsize=9, color=ink)
            if j == 0:
                ax.set_ylabel(run.name + ("\n[VALIDATION]" if run.validation else ""), fontsize=7, color=ink)
            if i == n - 1:
                ax.set_xlabel("t (s)", fontsize=7, color="#666666")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=3, fontsize=8, frameon=False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=ink)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_figheight()))
    fig.savefig(path, dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--out")
    ap.add_argument("--no-loo", action="store_true", help="skip leave-one-run-out refits")
    ap.add_argument("--max-nfev", type=int, default=60)
    ap.add_argument("--stages", default="1,2,3,4", help="comma list of stages to fit (others keep values)")
    a = ap.parse_args()
    out = os.path.expanduser(a.out or os.path.join(a.run_dir, "identification"))
    os.makedirs(os.path.join(out, "plots"), exist_ok=True)

    runs = load_runs(os.path.expanduser(a.run_dir))
    print(f"{len(runs)} runs ({sum(r.validation for r in runs)} validation)")
    base = SAMParams()
    sim = Simulator(base)
    th_default = theta_from_params(base)
    theta = th_default.copy()
    results = dict(run_dir=os.path.abspath(a.run_dir), date=datetime.datetime.now().isoformat(timespec="seconds"),
                   runs={r.name: dict(group=r.group, validation=r.validation, outcome=r.outcome,
                                      duration=float(r.t[-1] - r.t[0])) for r in runs},
                   stages=[])
    todo = {int(s) for s in a.stages.split(",") if s}
    for si, st in enumerate(STAGES, 1):
        fit_runs = [r for r in runs if r.group in st["groups"] and not r.validation]
        val_runs = [r for r in runs if r.group in st["groups"] and r.validation]
        prob = StageProblem(sim, fit_runs, st)
        print(f"stage {st['name']}: {len(fit_runs)} fitting runs, {len(val_runs)} validation runs", flush=True)
        if si not in todo or not fit_runs:
            continue
        # Two starts: the current values, and linear-damping dominated.
        starts = [theta.copy()]
        alt = theta.copy()
        for n in st["free"]:
            if n in ("Xu", "Yv", "Zw", "Kp", "Mq", "Nr"):
                alt[IDX[n]] = 10.0
            elif n in ("Xuu", "Yvv", "Zww", "Kpp", "Mqq", "Nrr"):
                alt[IDX[n]] = theta[IDX[n]] * 0.1
        starts.append(alt)
        best = None
        for s0 in starts:
            th, res = prob.fit(s0, max_nfev=a.max_nfev)
            print(f"  start -> cost {res.cost:.4g} ({res.nfev} evals, {res.message})", flush=True)
            if best is None or res.cost < best[1].cost:
                best = (th, res)
        th_fit, res = best
        unc = uncertainty(prob, th_fit, res)
        sens = sensitivity(prob, th_fit)
        loo = {}
        if not a.no_loo and len(fit_runs) > 2:
            for drop in fit_runs:
                rest = [r for r in fit_runs if r is not drop]
                p2 = StageProblem(sim, rest, st)
                th2, _ = p2.fit(th_fit, max_nfev=20)
                loo[drop.name] = {n: float(th2[IDX[n]]) for n in st["free"]}
        # owned parameters are frozen from here on; nuisance ones return
        new_theta = theta.copy()
        for n in st["owns"]:
            new_theta[IDX[n]] = th_fit[IDX[n]]
        rec = dict(name=st["name"], title=st["title"], free=st["free"], owns=st["owns"],
                   outputs=st["outputs"], fit_runs=[r.name for r in fit_runs], val_runs=[r.name for r in val_runs],
                   start_values={n: float(theta[IDX[n]]) for n in st["free"]},
                   default_values={n: float(th_default[IDX[n]]) for n in st["free"]},
                   values={n: float(th_fit[IDX[n]]) for n in st["free"]},
                   se={n: unc["se"][k] for k, n in enumerate(st["free"])},
                   se_inflated={n: unc["se_inflated"][k] for k, n in enumerate(st["free"])},
                   residual_rho1=unc["rho1"], inflation=unc["inflation"], jac_cond=unc["cond"],
                   corr=unc["corr"], sensitivity=sens, loo=loo,
                   cost=float(res.cost), nfev=int(res.nfev), status=res.message,
                   rms_fit_default=rms_table(prob, fit_runs, th_default),
                   rms_fit=rms_table(prob, fit_runs, th_fit),
                   rms_val_default=rms_table(prob, val_runs, th_default),
                   rms_val=rms_table(prob, val_runs, th_fit))
        results["stages"].append(rec)
        plot_runs = fit_runs + val_runs
        plot_stage(prob, plot_runs, {"default": th_default, "identified": th_fit},
                   os.path.join(out, "plots", f"stage{st['name']}.png"),
                   f"Stage {st['name']}: recorded vs simulated")
        print(f"  values {rec['values']}", flush=True)
        theta = new_theta

    results["actuators"] = fit_actuators(runs)
    p_id = params_from_theta(theta, base)
    # Actuator dynamics: the first-order lag fit (the model's actuator law, see
    # sam_params.Identified vbs_tau / vbs_rate).
    for key in ("vbs", "lcg"):
        if key in results["actuators"]:
            setattr(p_id.identified, f"{key}_tau", results["actuators"][key]["lag_tau"])
            setattr(p_id.identified, f"{key}_rate", results["actuators"][key]["lag_rate"])
    results["theta_identified"] = dict(zip(THETA, map(float, theta)))
    results["theta_default"] = dict(zip(THETA, map(float, th_default)))
    results["characteristics"] = dict(default=characteristics(base, "default"),
                                      identified=characteristics(p_id, "identified"),
                                      measured=measured_characteristics(runs))
    write_param_file(p_id, base, theta, results, os.path.join(out, "sam_identified.yaml"))
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    print(f"written {out}")


def write_param_file(p_id, base, theta, results, path):
    th_d = theta_from_params(base)
    idn = {}
    for n in THETA:
        if theta[IDX[n]] == th_d[IDX[n]]:
            continue
        if n in ("cg_x", "cg_z"):
            idn["p_CSsg_O"] = [float(v) for v in p_id.identified.p_CSsg_O]
        else:
            idn[n] = float(theta[IDX[n]])
    for k in ("vbs_tau", "vbs_rate", "lcg_tau", "lcg_rate"):
        if getattr(p_id.identified, k) != getattr(base.identified, k):
            idn[k] = float(getattr(p_id.identified, k))
    geo = {}
    lines = [f"# Identified SAM_casadi parameters. Generated {results['date']} by",
             "# smarc_modelling.sysid.identify from", f"#   {results['run_dir']}",
             "# Only values that differ from sam_params.py defaults. Fit quality and",
             "# uncertainty: identification report next to the runs.", ""]
    import yaml
    body = {}
    if idn:
        body["identified"] = idn
    if geo:
        body["geometry"] = geo
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n" + yaml.safe_dump(body, sort_keys=False))


if __name__ == "__main__":
    main()
