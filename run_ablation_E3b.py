"""E3b control: how much of each strategy's value comes from the capacity REPORTS?
reports-attributable value = V(p_miss=0) - V(p_miss=1). p_miss=1 means no report ever arrives, so a
forecaster that still scores well is using a static prior (capacity, hour of day), not information.
Usage: python run_ablation_E3b.py   (about 4 min on one core)"""
import sys; sys.path.insert(0, '.')
import numpy as np, pandas as pd
from dataclasses import replace
from referral_sim_core import *
from referral_sim_simpy import SimPySim
from predictors_io import load_predictors

rows = []
SEEDS, N = range(1, 31), 6
for ref_share in REF_SHARES:
    pred = load_predictors(ref_share=ref_share)
    s0 = np.array([SimPySim(replace(Config(), ref_share=ref_share), s, "S0").run()["rerefer"] for s in SEEDS])
    for S in ("S2", "S3", "S3-soft", "S4a", "S4g", "S4h"):
        V = {}
        for p in (0.0, 1.0):
            cfg = replace(Config(), N=N, p_miss=p, ref_share=ref_share)
            r = np.array([SimPySim(cfg, s, S, pred=pred).run()["rerefer"] for s in SEEDS])
            V[p] = s0 - r
        d = V[0.0] - V[1.0]
        rows.append(dict(ref_share=ref_share, S=S, N=N, V_reports=V[0.0].mean(), V_no_reports=V[1.0].mean(),
                         attributable=d.mean(), attr_ci=1.96 * d.std(ddof=1) / np.sqrt(len(d))))
out = pd.DataFrame(rows); out.to_csv("./results/E3b_report_attribution.csv", index=False)
print(out.round(3).to_string(index=False))
