"""E4b: monsoon road-closure scenarios for every strategy that needs no packages beyond the core engine.
Closure probability is per road link per day; a closed link triples the travel time (CLOSURE_FACTOR in the core).
Strategies: S0 nearest | S2 stale reports | S3 stale + in-flight | S5 randomised top-3 with reports |
            S5-noinfo = S5 with every report lost (the information-free load spreader, as in E3c).
All at N = 6 h, offered load 0.7, 30 paired seeds. Resumable: re-running skips a finished file.
Usage: python run_closure_E4b.py        (about 2 min; --workers 1 for a single core)"""
import sys, os, csv, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
from dataclasses import replace
from referral_sim_core import *

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
PATH = os.path.join(OUT, "E4b_closure.csv")
SEEDS = range(1, 31)
CLOSURES = (0.0, 0.02, 0.10, 0.25)
SPECS = [("S0", "S0", {}), ("S2", "S2", dict(N=6)), ("S3", "S3", dict(N=6)),
         ("S5", "S5", dict(N=6)), ("S5-noinfo", "S5", dict(N=6, p_miss=1.0))]


def job(a):
    label, S, kw, cl, ref_share, sd = a
    r = Sim(replace(Config(), closure_prob=cl, ref_share=ref_share, **kw), sd, S).run()
    return dict(label=label, closure=cl, ref_share=ref_share, seed=sd, **r)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=2); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if os.path.exists(PATH) and not a.force:
        print("exists:", PATH, "(use --force to rerun)"); return
    os.makedirs(OUT, exist_ok=True)
    jobs = [(l, S, kw, cl, ref_share, sd) for ref_share in REF_SHARES for cl in CLOSURES
            for (l, S, kw) in SPECS for sd in SEEDS]
    with Pool(a.workers) as pl:
        rows = pl.map(job, jobs, chunksize=15)
    with open(PATH, "w", newline="") as f:
        w = csv.DictWriter(f, sorted(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", PATH, len(rows), "runs")


if __name__ == "__main__":
    main()
