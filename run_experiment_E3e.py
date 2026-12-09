"""E3e control: forecasting under S3's own hard-threshold rule (S4h-hard) vs S3, so the forecast effect is not mixed with the
soft-scoring rule. N in (1,6,24,72,168), p_miss=0, load 0.7, 30 seeds. Resumable per N. Output ./results/E3e/N*.csv"""
import sys, os, csv
sys.path.insert(0, '.')
from dataclasses import replace
from referral_sim_core import *
from strategies_extra import PriorSim
from predictors_io import load_predictors
import pandas as pd
os.makedirs('./results/E3e', exist_ok=True)


def current_file(path):
    if not os.path.exists(path):
        return False
    try:
        shares = set(pd.read_csv(path, usecols=["ref_share"])["ref_share"].unique())
    except (ValueError, pd.errors.EmptyDataError):
        return False
    return set(REF_SHARES) <= shares


for N in [int(a) for a in sys.argv[1:]] or [1, 6, 24, 72, 168]:
    path = f'./results/E3e/N{N}.csv'
    if current_file(path): continue
    rows = []
    for ref_share in REF_SHARES:
        pred = load_predictors(ref_share=ref_share)
        cfg = replace(Config(), N=N, ref_share=ref_share)
        rows.extend(
            dict(S="S4h-hard", N=N, ref_share=ref_share, seed=sd,
                 **PriorSim(cfg, sd, "S4h-hard", pred=pred).run())
            for sd in range(1, 31)
        )
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, sorted(rows[0])); w.writeheader(); w.writerows(rows)
    print('wrote', path)
