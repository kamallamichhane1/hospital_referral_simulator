"""Herding test (plan s3.4 / Mitzenmacher 2000): does top-k randomisation (S5) reduce herding and re-referrals
relative to deterministic capacity-aware routing (S2) as reports get staler?  Paired over seeds, 95% CI.
Usage: python run_herding_test.py    (about 3 min on one core)"""
import sys; sys.path.insert(0, '.')
import numpy as np, pandas as pd
from dataclasses import replace
from referral_sim_core import *
from herding import HerdSim

SEEDS = range(1, 21)
rows = []
for ref_share in REF_SHARES:
    for N in (1, 6, 24, 72, 168):
        cfg = replace(Config(), N=N, ref_share=ref_share)
        res = {S: [HerdSim(cfg, s, S).run() for s in SEEDS] for S in ("S2", "S5")}
        for k in ("herd", "rerefer", "occ_cv"):
            a = np.array([r[k] for r in res["S2"]]); b = np.array([r[k] for r in res["S5"]]); d = b - a
            rows.append(dict(ref_share=ref_share, N=N, metric=k, S2=a.mean(), S5=b.mean(),
                             diff_S5_minus_S2=d.mean(), ci95=1.96 * d.std(ddof=1) / np.sqrt(len(d))))
ref = {share: np.mean([HerdSim(replace(Config(), ref_share=share), s, "S0").run()["herd"] for s in SEEDS])
       for share in REF_SHARES}
out = pd.DataFrame(rows); out.to_csv("./results/herding_test.csv", index=False)
print("S0 (nearest) herd index:", {share: round(value, 3) for share, value in ref.items()})
print(out.round(3).to_string(index=False))
