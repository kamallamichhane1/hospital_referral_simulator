"""E4 plan design: vary beds, occupancy (load), length of stay, travel time, compliance ONE AT A TIME, then JOINTLY.
OAT: low / base / high of each (ranges from the parameter register), 30 seeds, strategies S0 S2 S3 S5 S5-noinfo (N=6).
Joint: 60 Latin-hypercube draws over the same five ranges, 5 seeds each; reports how often each conclusion holds.
Usage: python run_oat_joint.py oat | joint     (about 3 min each)"""
import sys, os
sys.path.insert(0, '.')
import numpy as np, pandas as pd
from dataclasses import replace
from scipy.stats import qmc
from referral_sim_core import *
from referral_sim_simpy import SimPySim
from sensitivity_common import bed_scale, make_cfg

os.makedirs('./results', exist_ok=True)
RANGES = dict(beds=(0.7, 1.0, 1.3), load=(0.5, 0.7, 0.9), los_scale=(0.83, 1.0, 1.53),
              k_inflate=(1.0, 1.3, 2.0), compliance=(0.5, 0.8, 1.0),
              ref_share=(REGISTER_REF_SHARE, REGISTER_REF_SHARE, SENSITIVITY_REF_SHARE))
SPECS = [("S0", "S0", {}), ("S2", "S2", dict(N=6)), ("S3", "S3", dict(N=6)), ("S5", "S5", dict(N=6)),
         ("S5-noinfo", "S5", dict(N=6, p_miss=1.0))]


def evaluate(par, seeds, base_cfg):
    cfg0 = make_cfg(base_cfg, par['beds'], par['load'], los_scale=par['los_scale'], k_inflate=par['k_inflate'],
                    compliance=par['compliance'], ref_share=par['ref_share'])
    rr = {}
    with bed_scale(par['beds']):
        for label, S, kw in SPECS:
            rr[label] = np.array([SimPySim(replace(cfg0, **kw), sd, S).run()['rerefer'] for sd in seeds])
    return rr


def summarise(rr):
    out = {}
    for lab in rr:
        if lab != 'S0':
            v = rr['S0'] - rr[lab]; out[f'V_{lab}'] = v.mean()
    return out


def oat(budget=230.0):
    import json, time
    t0 = time.time(); cache = './results/E4/oat_cache_refshares.json'; os.makedirs('./results/E4', exist_ok=True)
    done = json.load(open(cache)) if os.path.exists(cache) else {}
    base = {k: v[1] for k, v in RANGES.items()}; rows = []
    for name in ['base'] + list(RANGES):
        for lvl in (['base'] if name == 'base' else ['low', 'high']):
            key = f'{name}/{lvl}'
            if key in done:
                rows.append(done[key]); continue
            if time.time() - t0 > budget:
                print(f'{len(done)}/11 configs done; run again to continue'); return
            par = dict(base)
            if name != 'base':
                par[name] = RANGES[name][0 if lvl == 'low' else 2]
            rr = evaluate(par, range(1, 31), Config())
            row = dict(ref_share=par['ref_share'], param=name, level=lvl, value=par.get(name, ''), **summarise(rr))
            for lab in ('S2', 'S3', 'S5'):
                d = rr['S5-noinfo'] - rr[lab]; row[f'{lab}_vs_noinfo'] = d.mean(); row[f'{lab}_vs_noinfo_ci'] = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
            rows.append(row); done[key] = row; json.dump(done, open(cache, 'w'))
    df = pd.DataFrame(rows); df.to_csv('./results/E4_oat.csv', index=False)
    pd.set_option('display.width', 220); print(df.round(3).drop(columns=['value']).to_string(index=False))


def joint(n=60):
    u = qmc.LatinHypercube(d=len(RANGES), seed=7).random(n)
    lo = np.array([RANGES[k][0] for k in RANGES]); hi = np.array([RANGES[k][2] for k in RANGES])
    X = qmc.scale(u, lo, hi); rows = []
    base = replace(Config(), horizon_days=30.0, warmup_days=6.0)
    for x in X:
        par = dict(zip(RANGES, x.tolist()))
        rr = evaluate(par, range(1, 6), base); s = summarise(rr)
        rows.append(dict(**par, **s))
    df = pd.DataFrame(rows); df.to_csv('./results/E4_joint_draws.csv', index=False)
    claims = {'H1: S2 beats nearest': df.V_S2 > 0, 'S3 beats nearest': df.V_S3 > 0,
              'S2 worse than info-free spreader': df.V_S2 < df['V_S5-noinfo'], 'S3 better than info-free spreader': df.V_S3 > df['V_S5-noinfo'],
              'S5 (randomised) better than S2': df.V_S5 > df.V_S2}
    out = pd.DataFrame([dict(claim=k, share_of_draws=float(v.mean())) for k, v in claims.items()])
    out.to_csv('./results/E4_joint_robustness.csv', index=False); print(out.to_string(index=False))


if __name__ == '__main__':
    {'oat': oat, 'joint': joint}[sys.argv[1]]()
