"""Tune the S4h hard-rule probability cutoff on seeds 101-130, then report on seeds 1-30.

The cutoff is selected at the register referral share (0.10) and then held fixed
for both the register case and the 0.40 sensitivity case.
"""
import numpy as np
import pandas as pd
from dataclasses import replace

from referral_sim_core import Config, REF_SHARES, REGISTER_REF_SHARE
from strategies_extra import PriorSim
from predictors_io import load_predictors

TAUS = (0.5, 0.8, 0.9, 0.95, 0.98)
TUNE_SEEDS = range(101, 131)
EVAL_SEEDS = range(1, 31)
N = 6


def values(strategy, cfg, seeds, pred=None, tau=0.5):
    return np.array([
        PriorSim(cfg, seed, strategy, pred=pred, tau=tau).run()["rerefer"]
        for seed in seeds
    ])


def ci(values):
    return 1.96 * values.std(ddof=1) / np.sqrt(len(values))


def main():
    base_cfg = replace(Config(), N=N, ref_share=REGISTER_REF_SHARE)
    base_pred = load_predictors(ref_share=REGISTER_REF_SHARE)
    tune_s0 = values("S0", base_cfg, TUNE_SEEDS)
    tuned = []
    for tau in TAUS:
        rereref = values("S4h-hard", base_cfg, TUNE_SEEDS, base_pred, tau)
        gain = tune_s0 - rereref
        tuned.append((gain.mean(), tau, rereref.mean(), ci(gain)))
    best_v, best_tau, _, _ = max(tuned, key=lambda row: (row[0], -row[1]))
    print(f"selected tau={best_tau:g} on seeds 101-130 at ref_share={REGISTER_REF_SHARE:g}; V={best_v:.4f}")

    rows = []
    for ref_share in REF_SHARES:
        cfg = replace(Config(), N=N, ref_share=ref_share)
        pred = load_predictors(ref_share=ref_share)
        s0 = values("S0", cfg, EVAL_SEEDS)
        s3 = values("S3", cfg, EVAL_SEEDS)
        strategies = [
            ("S3 hard", "S3", None, 0.5),
            ("S3 soft-score control", "S3-soft", None, 0.5),
            (f"S4h hard, tuned tau={best_tau:g}", "S4h-hard", pred, best_tau),
            ("S4h soft probability score", "S4h", pred, 0.5),
        ]
        for label, strategy, model, tau in strategies:
            rereref = values(strategy, cfg, EVAL_SEEDS, model, tau)
            gain = s0 - rereref
            row = dict(
                ref_share=ref_share,
                rule=label,
                selected_tau=best_tau,
                tune_ref_share=REGISTER_REF_SHARE,
                tune_seeds="101-130",
                eval_seeds="1-30",
                V=gain.mean(),
                ci=ci(gain),
                rerefer=rereref.mean(),
                vs_S3=(s3 - rereref).mean(),
                vs_S3_ci=ci(s3 - rereref),
            )
            if strategy == "S4h-hard" and ref_share == REGISTER_REF_SHARE:
                row["tune_V"] = best_v
            rows.append(row)

    result = pd.DataFrame(rows)
    result.to_csv("./results/E3f_threshold_sweep.csv", index=False)
    print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
