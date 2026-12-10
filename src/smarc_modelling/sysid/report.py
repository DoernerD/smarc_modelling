#!/usr/bin/env python3
"""Markdown report from identify.py's results.json.

  python3 -m smarc_modelling.sysid.report IDENT_DIR
"""

import json
import os
import sys

import numpy as np

UNITS = dict(x="m", y="m", z="m", roll="deg", pitch="deg", yaw="deg",
             u="m/s", v="m/s", w="m/s", p="deg/s", q="deg/s", r="deg/s")


def fmt(v, n=4):
    if v is None:
        return "-"
    if isinstance(v, str):
        return v
    if not np.isfinite(v):
        return "inf"
    if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e4):
        return f"{v:.2e}"
    return f"{v:.{n}g}"


def determination(st, n):
    """Plain verdict for one parameter of a stage."""
    v, se = st["values"][n], st["se_inflated"][n]
    sens = st["sensitivity"][n]["cost_increase"]
    loo = [d[n] for d in st["loo"].values()] if st["loo"] else []
    spread = (max(loo) - min(loo)) if loo else None
    corr = np.array(st["corr"])
    k = st["free"].index(n)
    flat = {m for m in st["free"] if st["sensitivity"][m]["cost_increase"] < 1e-3}
    partners = [st["free"][j] for j in range(len(st["free"]))
                if j != k and abs(corr[k, j]) > 0.95 and st["free"][j] not in flat]
    ref = max(abs(v), 1e-9)
    if sens < 1e-3:
        return "not determined (cost flat)"
    if partners and (se / ref > 0.3 or (spread is not None and spread / ref > 0.3)):
        return f"poorly determined; trades off with {', '.join(partners)}"
    if se / ref > 0.3 or (spread is not None and spread / ref > 0.3):
        return "poorly determined"
    if partners:
        return f"determined; correlated with {', '.join(partners)}"
    return "determined"


def stage_md(st, plots_rel):
    L = [f"## Stage {st['name']}: {st['title']}", ""]
    L.append(f"Fitting runs ({len(st['fit_runs'])}): {', '.join(st['fit_runs'])}  ")
    L.append(f"Validation runs ({len(st['val_runs'])}): {', '.join(st['val_runs']) or 'none'}  ")
    L.append(f"Outputs fitted: {', '.join(st['outputs'])}. Free: {', '.join(st['free'])}; "
             f"kept from this stage: {', '.join(st['owns'])}.  ")
    L.append(f"Optimiser: {st['nfev']} evaluations, {st['status']}. Residual lag-1 autocorrelation "
             f"{st['residual_rho1']:.2f} (standard errors inflated x{st['inflation']:.1f}); Jacobian condition "
             f"number {st['jac_cond']:.3g}.")
    L += ["", "| Parameter | Default | Identified | Std. error (inflated) | Leave-one-run-out range | "
              "Cost rise for +-10 % | Verdict |", "|---|---|---|---|---|---|---|"]
    for n in st["free"]:
        loo = [d[n] for d in st["loo"].values()] if st["loo"] else []
        rng = f"{fmt(min(loo))} .. {fmt(max(loo))}" if loo else "-"
        own = "" if n in st["owns"] else " (nuisance here)"
        L.append(f"| {n}{own} | {fmt(st['default_values'][n])} | {fmt(st['values'][n])} | "
                 f"{fmt(st['se_inflated'][n])} | {rng} | {st['sensitivity'][n]['cost_increase'] * 100:.2f} % | "
                 f"{determination(st, n)} |")
    corr = np.array(st["corr"])
    flat = {m for m in st["free"] if st["sensitivity"][m]["cost_increase"] < 1e-3}
    high = [(st["free"][i], st["free"][j], corr[i, j]) for i in range(len(st["free"]))
            for j in range(i + 1, len(st["free"])) if abs(corr[i, j]) > 0.8
            and st["free"][i] not in flat and st["free"][j] not in flat]
    if high:
        L += ["", "Correlations above 0.8: " + "; ".join(f"{a}/{b} {c:+.2f}" for a, b, c in high) + "."]
    L += ["", "RMS error, mean over runs (default model -> identified model):", ""]
    outs = st["outputs"]
    L.append("| Runs | " + " | ".join(f"{o} ({UNITS[o]})" for o in outs) + " |")
    L.append("|---|" + "---|" * len(outs))
    for label, dkey, ikey in (("fitting", "rms_fit_default", "rms_fit"), ("validation", "rms_val_default", "rms_val")):
        if not st[ikey]:
            L.append(f"| {label} | " + " | ".join("-" for _ in outs) + " |")
            continue
        cells = []
        for o in outs:
            d = np.mean([v[o] for v in st[dkey].values()])
            i = np.mean([v[o] for v in st[ikey].values()])
            cells.append(f"{fmt(d, 3)} -> {fmt(i, 3)}")
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    L += ["", "<details><summary>Per run</summary>", "",
          "| Run | " + " | ".join(outs) + " |", "|---|" + "---|" * len(outs)]
    for key, tag in (("rms_fit", ""), ("rms_val", " (validation)")):
        for run, v in st[key].items():
            L.append(f"| {run}{tag} | " + " | ".join(fmt(v[o], 3) for o in outs) + " |")
    L += ["", "</details>", "", f"![stage {st['name']}]({plots_rel}/stage{st['name']}.png)", ""]
    return "\n".join(L)


def main(d):
    R = json.load(open(os.path.join(d, "results.json")))
    L = ["# SAM identification report", "",
         f"Runs: `{R['run_dir']}`; generated {R['date']}.", ""]
    for st in R["stages"]:
        L.append(stage_md(st, "plots"))
    A = R.get("actuators", {})
    L += ["## Stage 5_actuators", "",
          "| Actuator | Rate limit (%/s) | RMS fit / val (%) | First-order lag tau (s) + rate (%/s) | "
          "RMS fit / val (%) | Steady feedback - command (%) |", "|---|---|---|---|---|---|"]
    for k in ("vbs", "lcg"):
        if k in A:
            a = A[k]
            off = a["steady_offset_range"]
            L.append(f"| {k} | {fmt(a['rate_limit'])} | {fmt(a['rms_rate_limit_fit'], 3)} / "
                     f"{fmt(a['rms_rate_limit_val'], 3)} | {fmt(a['lag_tau'])} + {fmt(a['lag_rate'])} | "
                     f"{fmt(a['rms_lag_fit'], 3)} / {fmt(a['rms_lag_val'], 3)} | "
                     f"{fmt(off[0], 3)} .. {fmt(off[1], 3)} |")
    if "rpm" in A:
        L += ["", f"RPM feedback equals the command delayed by {A['rpm']['echo_delay_samples']} sample(s) "
                  f"(differs in {A['rpm']['fraction_differing_at_that_delay'] * 100:.2f} % of samples at that delay)."]
    C = R["characteristics"]
    L += ["", "## Characteristics", "",
          "| Quantity | Default set | Identified set | Unity, measured |", "|---|---|---|---|"]
    m = C["measured"]
    tr = [v for k, v in m.items() if k.startswith("turn_rate")]
    rad = [v for k, v in m.items() if k.startswith("turn_radius")]
    rows = [("Speed at 450 rpm (m/s)", "speed_450", m.get("speed_450")),
            ("Turn rate, full rudder, 450 rpm (deg/s)", "turn_rate_deg_s",
             f"{', '.join(fmt(abs(v), 3) for v in tr)} (end of rudder segment, may not be steady)" if tr else None),
            ("Turn radius (m)", "turn_radius", ", ".join(fmt(v, 3) for v in rad) if rad else None),
            ("Static pitch, LCG 0 (deg)", "pitch_lcg0_deg", m.get("pitch_lcg_hold_000_deg")),
            ("Static pitch, LCG 100 (deg)", "pitch_lcg100_deg", m.get("pitch_lcg_hold_100_deg"))]
    for label, key, meas in rows:
        L.append(f"| {label} | {fmt(C['default'][key], 3)} | {fmt(C['identified'][key], 3)} | {fmt(meas, 3)} |")
    with open(os.path.join(d, "report.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print(os.path.join(d, "report.md"))


if __name__ == "__main__":
    main(sys.argv[1])
