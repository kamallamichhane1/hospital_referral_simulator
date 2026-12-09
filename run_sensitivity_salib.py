"""E4: which assumptions matter? Morris screening, then Sobol indices (SALib), with bed scale included.
Y = rerefer(S0) - rerefer(S) for S2 (stale capacity-aware) and S3 (stale + in-flight), averaged over
SEEDS_PER_POINT common-random-number seeds. Bed scale holds absolute demand constant (see sensitivity_common).
Usage: python run_sensitivity_salib.py morris
       python run_sensitivity_salib.py sobol [base_sample=128]     (resumable: re-run until it prints the table)
Each call works for at most BUDGET seconds, checkpoints to ./results/E4/, and exits; run it again to continue."""
import sys, os, time, glob
sys.path.insert(0, '.')
import numpy as np, pandas as pd
from dataclasses import replace
from SALib.sample import morris as m_s, sobol as sob_s
from SALib.analyze import morris as m_a, sobol as s_a
from referral_sim_core import *
from referral_sim_simpy import SimPySim
from sensitivity_common import bed_scale, make_cfg

OUT = './results/E4'; os.makedirs(OUT, exist_ok=True)
BUDGET = 240.0
SEEDS_PER_POINT = (1, 2)
PROBLEM = dict(num_vars=8,
               names=['bed_scale', 'load', 'los_scale', 'k_inflate', 'compliance', 'N', 'p_miss', 'cv_los'],
               bounds=[[0.7, 1.3], [0.5, 0.9], [0.8, 1.5], [1.0, 2.0], [0.5, 1.0], [1.0, 72.0], [0.0, 0.5], [0.5, 1.5]])
CFG0 = replace(Config(), horizon_days=30.0, warmup_days=6.0)


def point(x, ref_share):
    kw = dict(zip(PROBLEM['names'], x.tolist()))
    cfg = make_cfg(CFG0, kw['bed_scale'], kw['load'], los_scale=kw['los_scale'], k_inflate=kw['k_inflate'],
                   compliance=kw['compliance'], N=kw['N'], p_miss=kw['p_miss'], cv_los=kw['cv_los'],
                   ref_share=ref_share)
    v2, v3 = [], []
    with bed_scale(kw['bed_scale']):
        for sd in SEEDS_PER_POINT:
            base = SimPySim(cfg, sd, "S0").run()["rerefer"]
            v2.append(base - SimPySim(cfg, sd, "S2").run()["rerefer"])
            v3.append(base - SimPySim(cfg, sd, "S3").run()["rerefer"])
    return np.mean(v2), np.mean(v3)


def evaluate(X, tag, ref_share):
    path = f'{OUT}/{tag}_partial.npy'
    Y = np.load(path) if os.path.exists(path) else np.full((len(X), 2), np.nan)
    t0 = time.time()
    for i in range(len(X)):
        if np.isnan(Y[i, 0]):
            Y[i] = point(X[i], ref_share)
            if (i % 20 == 0) or time.time() - t0 > BUDGET:
                np.save(path, Y)
            if time.time() - t0 > BUDGET:
                np.save(path, Y); print(f'{np.isfinite(Y[:, 0]).sum()}/{len(X)} points done; run again to continue'); return None
    np.save(path, Y); return Y


def run(method, base=128, ref_share=REGISTER_REF_SHARE):
    tag = f'{method}_ref{ref_share:g}' + (f'{base}' if method == 'sobol' else '')
    if method == 'morris':
        X = m_s.sample(PROBLEM, 10, num_levels=4, seed=1)
    else:
        X = sob_s.sample(PROBLEM, base, calc_second_order=False, seed=1)
    Y = evaluate(X, tag, ref_share)
    if Y is None:
        return
    rows = []
    for j, name in enumerate(('S2', 'S3')):
        if method == 'morris':
            r = m_a.analyze(PROBLEM, X, Y[:, j], num_levels=4)
            rows += [dict(S=name, param=p, mu_star=a, mu_star_conf=c, sigma=s)
                     for p, a, c, s in zip(r['names'], r['mu_star'], r['mu_star_conf'], r['sigma'])]
        else:
            r = s_a.analyze(PROBLEM, Y[:, j], calc_second_order=False)
            rows += [dict(S=name, param=p, S1=a, S1_conf=c, ST=t, ST_conf=tc)
                     for p, a, c, t, tc in zip(PROBLEM['names'], r['S1'], r['S1_conf'], r['ST'], r['ST_conf'])]
    df = pd.DataFrame(rows)
    df['ref_share'] = ref_share
    df.to_csv(f'./results/E4_{method}_ref{ref_share:g}.csv', index=False)
    share_files = sorted(glob.glob(f'./results/E4_{method}_ref*.csv'))
    pd.concat([pd.read_csv(path) for path in share_files], ignore_index=True).to_csv(
        f'./results/E4_{method}.csv', index=False
    )
    print(df.round(3).to_string(index=False))


if __name__ == '__main__':
    method = sys.argv[1] if len(sys.argv) > 1 else 'morris'
    if method == 'morris':
        run(method, ref_share=float(sys.argv[2]) if len(sys.argv) > 2 else REGISTER_REF_SHARE)
    else:
        run(method, int(sys.argv[2]) if len(sys.argv) > 2 else 128,
            float(sys.argv[3]) if len(sys.argv) > 3 else REGISTER_REF_SHARE)
