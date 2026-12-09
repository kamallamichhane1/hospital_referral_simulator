"""Verification / validation against the parameter register and what is known.
  python validate_simulator.py checks       parameter concordance, structural checks, referral volume, travel table (~1 min)
  python validate_simulator.py calibrated   headline strategy comparison at register base values and a referral-share sweep (~3 min)
What this is NOT: validation against hospital discharge data or practitioner review (neither exists yet); the
travel table has an empty column for measured road times (fill from OSRM/Google Maps or run prototype/routing.py build)."""
import sys, os
sys.path.insert(0, '.')
import numpy as np, pandas as pd, openpyxl
from dataclasses import replace
from referral_sim_core import *
from referral_sim_simpy import SimPySim

XLSX = os.environ.get('REGISTER_XLSX', '/mnt/user-data/uploads/Gandaki_Hospital_Table_and_Parameter_Register.xlsx')
MAP = {'P01': 'N', 'P02': 'p_miss', 'P03': 'bias', 'P04': 'compliance', 'P06': 'offered_load', 'P09': 'k_inflate',
       'P10': 'comm_delay_min', 'P11': 'closure_prob', 'P12': 'ref_share', 'P14': 'top_k'}


def concordance():
    wb = openpyxl.load_workbook(XLSX, data_only=True); cfg = Config(); rows = []
    for r in wb['Parameters'].iter_rows(values_only=True):
        if r[0] in MAP or r[0] == 'P05':
            base, lo, hi = (float(x) if x not in (None, '') else np.nan for x in r[4:7])
            if r[0] == 'P05':
                sim, name = LOS_DAYS['G'], 'LOS_DAYS[G]'
            else:
                name = MAP[r[0]]; sim = getattr(cfg, name)
            flag = 'matches' if abs(sim - base) < 1e-9 else ('differs, inside register range' if lo <= sim <= hi else 'OUTSIDE register range')
            rows.append(dict(register_id=r[0], parameter=r[1], register_base=base, register_low=lo, register_high=hi, sim_field=name, sim_default=sim, flag=flag))
    return pd.DataFrame(rows)


def structural():
    rows = []; occ, n_ref, losm = [], [], []
    for sd in range(1, 11):
        sim = SimPySim(replace(Config(), offered_load=0.7), sd, "S0"); r = sim.run()
        st = sim.st; occ.append(r['mean_occ']); n_ref.append(r['n'])
        g = [l for l, t in zip(st['los'], st['ptype']) if t == 0]; losm.append(np.mean(g) / 24.0)
    cfg = Config(); days = cfg.horizon_days - cfg.warmup_days
    per_yr = np.mean(n_ref) / days * 365
    rows += [dict(check='mean general-ward LOS recovered (days)', simulated=np.mean(losm), reference=LOS_DAYS['G'], note='P05 anchor; structural check'),
             dict(check='mean occupancy at offered_load=0.7 (S0)', simulated=np.mean(occ), reference=0.7, note='above 0.7: referral blocking returns patients to queues; compare register P06 base 0.8'),
             dict(check='referral episodes per year in simulated network', simulated=per_yr, reference=np.nan, note='network = 7 origins, 8 hospitals'),
             dict(check='per 1,000 province population per year (2,466,427)', simulated=per_yr / 2466.427, reference=1.0,
                  note='reference: 1.0 per 1,000/yr measured in ONE rural district (plan s1.1); order-of-magnitude only, simulated network is not the whole province')]
    return pd.DataFrame(rows)


def travel_table():
    rows = []
    for i, o in enumerate(ORIGINS):
        for d, dd in enumerate(DESTS):
            rows.append(dict(origin=o[0], hospital=dd[0], sim_hours_no_comms=round(BASE_TT[i][NO + d] * Config().k_inflate, 2),
                             measured_road_hours=''))
    return pd.DataFrame(rows)


def calibrated():
    specs = [("S0", "S0", {}), ("S2", "S2", dict(N=6)), ("S3", "S3", dict(N=6)), ("S5", "S5", dict(N=6)), ("S5-noinfo", "S5", dict(N=6, p_miss=1.0))]
    rows = []
    scen = [("register ref_share base (load 0.7)", {}), ("register base (load 0.8, ref_share 0.10)", dict(offered_load=0.8, ref_share=0.10)),
            ("ref_share 0.05", dict(ref_share=0.05)), ("ref_share 0.25", dict(ref_share=0.25)),
            ("ref_share 0.40 (sensitivity)", dict(ref_share=0.40))]
    for name, kw in scen:
        rr = {lab: np.array([SimPySim(replace(Config(), **kw, **sk), sd, S).run()['rerefer'] for sd in range(1, 31)]) for lab, S, sk in specs}
        row = dict(scenario=name, rerefer_nearest=rr['S0'].mean())
        for lab in ('S2', 'S3', 'S5', 'S5-noinfo'):
            row[f'V_{lab}'] = (rr['S0'] - rr[lab]).mean()
        d = rr['S5-noinfo'] - rr['S2']; row['S2_vs_noinfo'] = d.mean(); row['S2_vs_noinfo_ci'] = 1.96 * d.std(ddof=1) / np.sqrt(30)
        d = rr['S5-noinfo'] - rr['S3']; row['S3_vs_noinfo'] = d.mean(); row['S3_vs_noinfo_ci'] = 1.96 * d.std(ddof=1) / np.sqrt(30)
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
    if sys.argv[1:] == ['calibrated']:
        d = calibrated(); d.to_csv('./results/validation_calibrated.csv', index=False); print(d.round(3).to_string(index=False))
    else:
        c = concordance(); c.to_csv('./results/validation_parameter_concordance.csv', index=False); print(c.drop(columns=['register_low', 'register_high']).round(3).to_string(index=False))
        s = structural(); s.to_csv('./results/validation_structural.csv', index=False); print(); print(s.round(3).to_string(index=False))
        travel_table().to_csv('./results/validation_travel_times.csv', index=False)
