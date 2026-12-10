#!/usr/bin/env python3
"""Check the controller's actuator model against recorded actuator runs.

For each recorded run, the solver's own prediction of the VBS and LCG position
is computed from the commanded sequence: the acados integrator of the
controller's OCP (one ERK step per control period, command held), started at
the recorded first feedback, open loop over the whole run. The RMS against the
recorded feedback is compared with the stage-5 lag fit (identify.lag_sim).

    python3 -m smarc_modelling.sysid.actuator_check ~/dev/traces/sysid/sim_full_20261210 [--params sim]
"""

import argparse
import json
import os

import numpy as np

from smarc_modelling.sysid.data import load_runs
from smarc_modelling.sysid.identify import lag_sim


def ocp_integrator(params_name):
    from smarc_modelling.control.mpcc_controller import MPCCController
    from smarc_modelling.control.closed_loop_sim import DEFAULT_PLATFORM, load_platform
    plat = load_platform(DEFAULT_PLATFORM)
    ctrl = MPCCController(walls=plat["walls"], limits=plat, model_params=params_name)
    return ctrl


def predict(ctrl, key, cmd, a0):
    """Open-loop OCP-integrator prediction of one lagged actuator."""
    i = ["vbs", "lcg"].index(key)
    idx_lag = ctrl.nmpc.idx_lag[key]
    x = np.zeros(ctrl.nx)
    x[3] = 1.0
    x[13:15] = 50.0
    for k in ctrl.lag_keys:
        x[ctrl.nmpc.idx_lag[k]] = 50.0
    x[idx_lag] = a0
    out = [a0]
    u = np.zeros(ctrl.nu)
    for c in cmd[:-1]:
        x[13 + i] = c
        nxt = ctrl.integrator.simulate(x=x, u=u)
        x[idx_lag] = nxt[idx_lag]
        out.append(nxt[idx_lag])
    return np.array(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--params", default="sim")
    a = ap.parse_args(argv)
    runs = load_runs(os.path.expanduser(a.run_dir))
    res_file = os.path.join(os.path.expanduser(a.run_dir), "identification", "results.json")
    fit = json.load(open(res_file))["actuators"]
    ctrl = ocp_integrator(a.params)
    print(f"controller model set '{a.params}', lagged actuators {ctrl.lag_keys}, "
          f"laws { {k: ctrl.laws[k] for k in ('vbs', 'lcg')} }")
    report = {}
    for key in ("vbs", "lcg"):
        tau, rate = fit[key]["lag_tau"], fit[key]["lag_rate"]
        rows = []
        for r in runs:
            if r.name not in fit[key]["fit_runs"] + fit[key]["val_runs"]:
                continue
            p = predict(ctrl, key, r.cmd[key], r.fb[key][0])
            q = lag_sim(r.cmd[key], r.fb[key][0], tau, rate, r.dt)
            rows.append((r.name, "fit" if r.name in fit[key]["fit_runs"] else "val",
                         float(np.sqrt(np.mean((p - r.fb[key]) ** 2))),
                         float(np.sqrt(np.mean((q - r.fb[key]) ** 2))),
                         float(np.max(np.abs(p - q)))))
        report[key] = rows
        print(f"\n{key.upper()}: run, set, RMS solver prediction (%), RMS stage-5 fit (%), max |solver - fit| (%)")
        for row in rows:
            print(f"  {row[0]:22s} {row[1]}  {row[2]:6.2f}  {row[3]:6.2f}  {row[4]:6.2f}")
    return report


if __name__ == "__main__":
    main()
