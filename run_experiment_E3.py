"""E3: does forecasting recover the benefit lost to stale capacity reports? (H2)

Strategies per (N, p): S2 stale reports | S3 stale + in-flight adjustment (no forecast) |
S4a analytic decay forecast | S4g logistic forecast | S4h LightGBM forecast.
References: S0 nearest, S3 with N=0 (live oracle, upper bound).
Resumable: one CSV per reporting interval in ./results/E3/. Usage: python run_experiment_E3.py [N ...]
"""
import sys, os, csv
sys.path.insert(0, '.')
from dataclasses import replace
from referral_sim_core import *
from referral_sim_simpy import SimPySim
from predictors_io import load_predictors
import pandas as pd

OUT = './results/E3'; os.makedirs(OUT, exist_ok=True)
SEEDS = range(1, 31)
N_GRID, P_GRID = (1, 3, 6, 12, 24, 72, 168), (0.0, 0.3)
STRATS = ("S2", "S3", "S3-soft", "S4a", "S4g", "S4h")


def current_file(path):
    if not os.path.exists(path):
        return False
    try:
        shares = set(pd.read_csv(path, usecols=["ref_share"])["ref_share"].unique())
    except (ValueError, pd.errors.EmptyDataError):
        return False
    return set(REF_SHARES) <= shares


def run_block(N, predictors):
    path = f"{OUT}/N{N}.csv"
    if current_file(path):
        print("skip", path); return
    rows = []
    for ref_share in REF_SHARES:
        pred = predictors[ref_share]
        for p in P_GRID:
            for S in STRATS:
                for sd in SEEDS:
                    cfg = replace(Config(), N=N, p_miss=p, ref_share=ref_share)
                    r = SimPySim(cfg, sd, S, pred=pred).run()
                    rows.append(dict(S=S, N=N, p=p, ref_share=ref_share, seed=sd, **r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, sorted(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", path, len(rows))


def run_refs(predictors):
    path = f"{OUT}/refs.csv"
    if current_file(path):
        return
    rows = []
    for ref_share in REF_SHARES:
        for sd in SEEDS:
            cfg = replace(Config(), ref_share=ref_share)
            rows.append(dict(S="S0", N=0, p=0.0, ref_share=ref_share, seed=sd, **SimPySim(cfg, sd, "S0").run()))
            live_cfg = replace(cfg, N=0)
            rows.append(dict(S="S3live", N=0, p=0.0, ref_share=ref_share, seed=sd,
                             **SimPySim(live_cfg, sd, "S3", pred=predictors[ref_share]).run()))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, sorted(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    predictors = {share: load_predictors(ref_share=share) for share in REF_SHARES}
    run_refs(predictors)
    todo = [int(a) for a in sys.argv[1:]] or list(N_GRID)
    for N in todo:
        run_block(N, predictors)
