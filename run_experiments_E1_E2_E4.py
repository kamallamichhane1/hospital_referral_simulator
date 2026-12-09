import sys, os, itertools, csv, time
sys.path.insert(0, '.')
from multiprocessing import Pool
from dataclasses import replace
from referral_sim_core import *
OUT = './results'; os.makedirs(OUT, exist_ok=True)
SEEDS = range(1, 31)
def pred_for(cfg):
    p = Predictors(); p.fbar = [[CAP[d][ti] * (1 - cfg.offered_load) for ti in range(3)] for d in range(ND)]; return p
def job(a):
    exp, S, kw, seed = a
    cfg = replace(Config(), **kw)
    r = Sim(cfg, seed, S, pred=pred_for(cfg)).run()
    return dict(exp=exp, S=S, seed=seed, **{k: kw.get(k) for k in sorted(kw)}, **r)
def main():
    jobs = []
    for ref_share in REF_SHARES:
        for load in (0.5, 0.7, 0.9):                   # E1
            for S, kw in [("S0", {}), ("S1", {"N": 0}), ("S3", {"N": 0, "reserve": 3.0}), ("S2", {"N": 6}), ("S3", {"N": 6}), ("S4a", {"N": 6}), ("S5", {"N": 6})]:
                for sd in SEEDS: jobs.append(("E1", S, dict(kw, offered_load=load, ref_share=ref_share), sd))
        for S in ("S2", "S3", "S4a", "S5"):            # E2
            for N in (1, 3, 6, 12, 24, 48, 72, 168, 720):
                for p in (0.0, 0.1, 0.3, 0.5, 0.8):
                    for sd in SEEDS: jobs.append(("E2", S, dict(N=N, p_miss=p, ref_share=ref_share), sd))
        for sd in SEEDS: jobs.append(("E2", "S0", dict(ref_share=ref_share), sd))
        for cl in (0.0, 0.02, 0.1):                    # E4 monsoon
            for S, kw in [("S0", {}), ("S2", {"N": 6}), ("S3", {"N": 6})]:
                for sd in SEEDS: jobs.append(("E4", S, dict(kw, closure_prob=cl, ref_share=ref_share), sd))
    t = time.time()
    with Pool(2) as pl: rows = pl.map(job, jobs, chunksize=20)
    keys = sorted({k for r in rows for k in r})
    with open(f'{OUT}/raw.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    print(len(rows), 'runs', round(time.time() - t), 's')
if __name__ == "__main__":
    main()
