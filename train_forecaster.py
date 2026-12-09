"""Train the occupancy forecasters used by S4g (logistic) and S4h (LightGBM).

Training data = probe rows logged by the simulator (features at decision time,
label = was >=1 bed free h hours later). Training seeds (101-130) are disjoint from
evaluation seeds (1-30), so E3 is not scored on its own training data.
Usage: python train_forecaster.py [offered_load] [referral_share] (defaults: 0.7, register base).
Outputs share/load-specific model files and ./results/forecaster_eval_loadX_refY.csv.
"""
import sys, os, pickle, time, glob
sys.path.insert(0, '.')
from multiprocessing import Pool
from dataclasses import replace
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from referral_sim_core import *
from referral_sim_simpy import SimPySim

OUT, MOD = './results', './models'
os.makedirs(OUT, exist_ok=True); os.makedirs(MOD, exist_ok=True)
TRAIN_SEEDS, TEST_SEEDS = range(101, 121), range(121, 131)
N_GRID, P_GRID = (1, 3, 6, 12, 24, 72, 168), (0.0, 0.3)
FEATS = ["rep", "age", "delta", "adj", "cap", "frac", "sin_h", "cos_h", "is_G", "is_I", "is_O"]


LOAD = float(sys.argv[1]) if len(sys.argv) > 1 else Config().offered_load
REF_SHARE = float(sys.argv[2]) if len(sys.argv) > 2 else Config().ref_share
SUF = f'_load{LOAD:g}_ref{REF_SHARE:g}'


def gen(a):
    seed, N, p = a
    cfg = replace(Config(), N=N, p_miss=p, offered_load=LOAD, ref_share=REF_SHARE)
    s = SimPySim(cfg, seed, "S2", log=True); s.run()
    rows = [r for r in s.logrows if r[1] is not None]
    return [r[0] + [r[1], seed, N, p] for r in rows]


def build(seeds):
    jobs = [(s, N, p) for s in seeds for N in N_GRID for p in P_GRID]
    with Pool(min(4, os.cpu_count() or 1)) as pl:
        data = [r for chunk in pl.map(gen, jobs, chunksize=4) for r in chunk]
    return pd.DataFrame(data, columns=FEATS + ["y", "seed", "N", "p"])


def main():
    t = time.time()
    tr, te = build(TRAIN_SEEDS), build(TEST_SEEDS)
    print("train rows", len(tr), "test rows", len(te), "pos rate", round(tr.y.mean(), 3), round(time.time() - t), "s")
    X, y = tr[FEATS].values, tr.y.values

    # S4h: LightGBM
    gbm = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.9, n_jobs=1, random_state=0, verbose=-1)
    gbm.fit(X, y)
    # S4g: logistic regression on standardised features (format expected by Sim.est_free)
    mu, sc = X.mean(0), X.std(0); sc[sc == 0] = 1.0
    lr = LogisticRegression(max_iter=1000).fit((X - mu) / sc, y)

    p = Predictors()
    p.fbar = [[CAP[d][ti] * (1 - LOAD) for ti in range(3)] for d in range(ND)]
    p.lr = (mu.tolist(), sc.tolist(), lr.coef_[0].tolist(), float(lr.intercept_[0]))
    p.hgb = gbm
    with open(f"{MOD}/predictors{SUF}.pkl", "wb") as f:
        pickle.dump(p, f)
    gbm.booster_.save_model(f"{MOD}/lightgbm_occupancy{SUF}.txt")

    # held-out evaluation vs simple baselines (plan s2.3: compare LightGBM against baselines)
    Xt, yt = te[FEATS].values, te.y.values
    pred = {"LightGBM": gbm.predict_proba(Xt)[:, 1],
            "Logistic": lr.predict_proba((Xt - mu) / sc)[:, 1]}
    free_now = np.clip(te.rep.values - te.adj.values, 0, None)
    pred["Persistence"] = np.clip(free_now, 0, 1) * 0.98 + 0.01
    fb = te.cap.values * (1 - LOAD)
    L = np.where(te.is_G == 1, LOS_DAYS["G"], np.where(te.is_I == 1, LOS_DAYS["I"], LOS_DAYS["O"])) * 24
    e = fb + (te.rep.values - te.adj.values - fb) * np.exp(-(te.age.values + te.delta.values) / L)
    pred["Decay (S4a)"] = np.clip(np.clip(e, 0, te.cap.values), 0, 1) * 0.98 + 0.01
    rows = []
    for k, v in pred.items():
        rows.append(dict(model=k, offered_load=LOAD, ref_share=REF_SHARE,
                         auc=roc_auc_score(yt, v), brier=brier_score_loss(yt, v), logloss=log_loss(yt, v)))
        for N in N_GRID:
            m = (te.N == N).values
            rows.append(dict(model=k, offered_load=LOAD, ref_share=REF_SHARE, N=N,
                             auc=roc_auc_score(yt[m], v[m]), brier=brier_score_loss(yt[m], v[m]),
                             logloss=log_loss(yt[m], v[m])))
    ev = pd.DataFrame(rows)
    ev.to_csv(f"{OUT}/forecaster_eval{SUF}.csv", index=False)
    eval_files = sorted(glob.glob(f"{OUT}/forecaster_eval_load*_ref*.csv"))
    if eval_files:
        pd.concat([pd.read_csv(path) for path in eval_files], ignore_index=True).to_csv(
            f"{OUT}/forecaster_eval.csv", index=False
        )
    print(ev[ev.N.isna()].round(4).to_string(index=False))
    imp = pd.Series(gbm.feature_importances_, FEATS).sort_values(ascending=False)
    print("importance:", imp.to_dict())


if __name__ == "__main__":
    main()
