"""Compile thesis tables, figures and hypothesis verdicts from ./results (run after the experiments).
Outputs: ./results/tables/*.csv, ./results/tables.md, ./results/figures/*.png.
Statistics: paired differences over common-random-number seeds; 95% CI = 1.96 * sd / sqrt(n); effect size = Cohen's d_z."""
import os, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from referral_sim_core import REGISTER_REF_SHARE, SENSITIVITY_REF_SHARE

R = './results'; T = f'{R}/tables'; F = f'{R}/figures'
os.makedirs(T, exist_ok=True); os.makedirs(F, exist_ok=True)
md = []


def paired(a, b):
    """a, b: Series indexed by seed. Returns mean(a-b), 95% CI half-width, d_z."""
    d = (a - b).dropna(); n = len(d)
    sd = d.std(ddof=1)
    return d.mean(), 1.96 * sd / np.sqrt(n), (d.mean() / sd if sd > 0 else np.nan)


def emit(name, df, title, note=''):
    df.to_csv(f'{T}/{name}.csv', index=False)
    md.append(f'\n### {title}\n' + (f'{note}\n' if note else '') + '\n' + df.round(3).to_markdown(index=False) + '\n')


raw = pd.read_csv(f'{R}/raw.csv')
# ---------------- Table 1: E1 / H1 -----------------
lab = {('S1', 0.0, np.nan): 'Live capacity-aware (S1, upper-bound style)', ('S3', 0.0, 3.0): 'Live + in-flight oracle (S3, reserve 3)',
       ('S2', 6.0, np.nan): 'Stale capacity-aware (S2, N=6)', ('S3', 6.0, np.nan): 'Stale + in-flight (S3, N=6)',
       ('S4a', 6.0, np.nan): 'Analytic forecast (S4a, N=6)', ('S5', 6.0, np.nan): 'Randomised top-3 (S5, N=6)'}
e1 = raw[raw.exp == 'E1']; rows = []
for (ref_share, load), g in e1.groupby(['ref_share', 'offered_load']):
    s0 = g[g.S == 'S0'].set_index('seed').rerefer
    for (S, N, res), name in lab.items():
        h = g[(g.S == S) & (g.N == N) & ((g.reserve == res) | (pd.isna(g.reserve) & pd.isna(res)))].set_index('seed').rerefer
        m, ci, dz = paired(s0, h)
        rows.append(dict(ref_share=ref_share, load=load, strategy=name, rerefer_nearest=s0.mean(),
                         rerefer_strategy=h.mean(), reduction=m, ci95=ci, d_z=dz,
                         ci_excludes_0=bool(abs(m) > ci)))
t1 = pd.DataFrame(rows)
emit('T1_H1_strategies_vs_nearest', t1, 'Table 1. Re-referral rate: strategies vs nearest-facility (E1, 30 paired seeds)',
     'Register-base referral share is 0.10; 0.40 is reported as a sensitivity case.')
h1 = t1[t1.strategy.str.startswith('Live capacity-aware') & (t1.ref_share == REGISTER_REF_SHARE)]
H1 = bool(h1.ci_excludes_0.all() and (h1.reduction > 0).all() and h1[h1.load == 0.7].ci_excludes_0.iloc[0])

# ---------------- Table 2: E2 decay / H2a -----------------
e2 = raw[raw.exp == 'E2']; rows = []
for (ref_share, N, p), g in e2[e2.S == 'S2'].groupby(['ref_share', 'N', 'p_miss']):
    s0 = e2[(e2.S == 'S0') & (e2.ref_share == ref_share)].set_index('seed').rerefer
    m, ci, _ = paired(s0, g.set_index('seed').rerefer)
    rows.append(dict(ref_share=ref_share, N=N, p_miss=p, value_vs_nearest=m, ci95=ci))
t2 = pd.DataFrame(rows)
emit('T2_E2_value_decay_S2', t2.pivot(index=['ref_share', 'N'], columns='p_miss', values='value_vs_nearest').reset_index(),
                              'Table 2. Value of stale capacity-aware routing (S2): reduction in re-referral rate vs nearest',
                              'Rows: referral share and reporting interval N (hours). Columns: missed-update probability.')
lo = t2[t2.ref_share == REGISTER_REF_SHARE].sort_values('value_vs_nearest').iloc[0]
e3 = pd.concat([pd.read_csv(f) for f in glob.glob(f'{R}/E3/N*.csv')]); e3 = e3[e3.p == 0]
e3_summary = pd.read_csv(f'{R}/E3_summary.csv')
ref = pd.read_csv(f'{R}/E3/refs.csv')
base_ref = ref[ref.ref_share == REGISTER_REF_SHARE]
s0e3 = base_ref[base_ref.S == 'S0'].set_index('seed').rerefer
base_e3 = e3[e3.ref_share == REGISTER_REF_SHARE]
v = lambda N: s0e3 - base_e3[(base_e3.S == 'S2') & (base_e3.N == N)].set_index('seed').rerefer
m, ci, dz = paired(v(1), v(168))
H2a_difference, H2a_ci = m, ci
H2a = bool(m > ci)
fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
cmap = {'S2': 'C3', 'S3': 'C0', 'S3-soft': 'C4', 'S4a': 'C1', 'S4h': 'C2'}
e3c_summary = pd.read_csv(f'{R}/E3c_summary.csv')
Ns = sorted(e3.N.unique())
for ax, ref_share in zip(axs, (REGISTER_REF_SHARE, SENSITIVITY_REF_SHARE)):
    share_rows = e3_summary[e3_summary.ref_share == ref_share]
    for S in cmap:
        rows = share_rows[share_rows.S == S].set_index('N')
        ax.plot(Ns, rows.loc[Ns, 'V'], marker='o', label=S, color=cmap[S])
    noinfo = e3c_summary[
        (e3c_summary.ref_share == ref_share) & (e3c_summary.load == 0.7) &
        (e3c_summary.strategy == 'S5-noinfo')
    ].V.iloc[0]
    ax.axhline(noinfo, color='k', ls='--', label='S5-noinfo')
    ax.axhline(0, color='grey', lw=.8)
    ax.set_xscale('log')
    ax.set_xlabel('Reporting interval N (hours)')
    ax.set_title(f'referral share {ref_share:.2f}')
axs[0].set_ylabel('Reduction in re-referral rate vs nearest')
axs[1].legend(fontsize=8)
fig.suptitle('Value of information vs staleness (offered load 0.7)')
fig.tight_layout(); fig.savefig(f'{F}/fig2_value_vs_staleness.png', dpi=160); plt.close(fig)

# ---------------- Table 3: information-free baselines (E3c) -----------------
e3c = e3c_summary
emit('T3_E3c_baselines', e3c[['ref_share', 'load', 'strategy', 'V', 'V_ci', 'rerefer', 'tta_h', 'gain_vs_S5-noinfo', 'ci_vs_S5-noinfo']].rename(columns={'V': 'reduction_vs_nearest', 'V_ci': 'ci95'}),
     'Table 3. Strategies vs information-free baselines (N=6, p_miss=0, 30 seeds)',
     'S6 static Erlang prior; S7 dead reckoning; S3-soft applies a continuous free-capacity score without forecasting; S5-noinfo is the information-free spreader. gain_vs_S5-noinfo > 0 means better than the spreader.')
fig, axs = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
order = ['S6', 'S7', 'S5-noinfo', 'S2', 'S3', 'S3-soft', 'S5', 'S4h']; w = .25
for ax, ref_share in zip(axs, (REGISTER_REF_SHARE, SENSITIVITY_REF_SHARE)):
    for i, ld in enumerate((0.5, 0.7, 0.9)):
        d = e3c[(e3c.ref_share == ref_share) & (e3c.load == ld)].set_index('strategy').loc[order]
        ax.bar(np.arange(len(order)) + (i - 1) * w, d.V, w, yerr=d.V_ci, label=f'load {ld}')
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=35, ha='right')
    ax.set_title(f'referral share {ref_share:.2f}'); ax.legend(fontsize=8)
axs[0].set_ylabel('Reduction in re-referral rate vs nearest')
fig.suptitle('Strategies by demand level')
fig.tight_layout(); fig.savefig(f'{F}/fig1_strategies_by_load.png', dpi=160); plt.close(fig)

# ---------------- Table 4: forecasting / H2b -----------------
rec = e3_summary[e3_summary.p == 0][['ref_share', 'N', 'S', 'V', 'V_stale', 'V_live', 'gain', 'gain_ci', 'vs_S3']]
emit('T4a_E3_forecast_vs_stale', rec, 'Table 4a. Forecast strategies vs stale S2 (E3, p_miss=0)',
     'gain = V(strategy) - V(S2). S3-soft controls for continuous scoring without forecasts; S4h uses the soft probability score.')
emit('T4b_E3b_report_attribution', pd.read_csv(f'{R}/E3b_report_attribution.csv'), 'Table 4b. Value attributable to reports (p_miss 0 vs 1, N=6)',
     'WARNING: with p_miss=1 the recommender own-referral counter (inflt) never resets and acts as a load spreader; S4h and S3 values at p_miss=1 are therefore not "no information". See Table 3.')
sw = pd.read_csv(f'{R}/E3f_threshold_sweep.csv'); emit('T4c_E3f_threshold_sweep', sw, 'Table 4c. Forecaster under a hard-threshold rule (N=6, load 0.7)',
     'The cutoff is selected at ref_share=0.10 on seeds 101-130, then evaluated on held-out seeds 1-30. The same cutoff is used for the 0.40 sensitivity case.')
emit('T4d_forecaster_accuracy', pd.read_csv(f'{R}/forecaster_eval.csv').query('N != N'), 'Table 4d. Held-out forecast accuracy by load and referral share')
base_threshold = sw[sw.ref_share == REGISTER_REF_SHARE]
best_hard = base_threshold[base_threshold.rule.str.startswith('S4h hard')].iloc[0]
H2b = bool(best_hard.vs_S3 > best_hard.vs_S3_ci)

# ---------------- Table 5: herding -----------------
hd = pd.read_csv(f'{R}/herding_test.csv'); emit('T5_herding', hd, 'Table 5. Herding index and re-referral, S5 (randomised top-3) vs S2 (deterministic), paired over 20 seeds')
fig, axs = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
for ax, ref_share in zip(axs, (REGISTER_REF_SHARE, SENSITIVITY_REF_SHARE)):
    q = hd[(hd.metric == 'herd') & (hd.ref_share == ref_share)]
    ax.plot(q.N, q.S2, 'o-', color='C3', label='S2 deterministic')
    ax.plot(q.N, q.S5, 'o-', color='C0', label='S5 randomised top-3')
    ax.set_xscale('log'); ax.set_xlabel('Reporting interval N (hours)')
    ax.set_title(f'referral share {ref_share:.2f}'); ax.legend(fontsize=8)
axs[0].set_ylabel('Herding index (max destination share per 6 h)')
fig.tight_layout(); fig.savefig(f'{F}/fig3_herding.png', dpi=160); plt.close(fig)

# ---------------- Table 6: sensitivity -----------------
mo = pd.read_csv(f'{R}/E4_morris.csv'); so = pd.read_csv(f'{R}/E4_sobol.csv'); oat = pd.read_csv(f'{R}/E4_oat.csv'); jr = pd.read_csv(f'{R}/E4_joint_robustness.csv')
emit('T6a_morris', mo, 'Table 6a. Morris screening (mu* = mean absolute effect on value vs nearest)'); emit('T6b_sobol', so, 'Table 6b. Sobol indices, base sample 128 (S1 first order, ST total)')
emit('T6c_oat', oat.drop(columns=['value']), 'Table 6c. One-at-a-time variation (30 seeds)', 'The base is ref_share=0.10; the high ref_share case is 0.40. Columns *_vs_noinfo: gain over the information-free spreader (negative = worse).')
emit('T6d_joint_robustness', jr, 'Table 6d. Joint variation: share of 60 Latin-hypercube draws in which each conclusion holds',
     'Joint draws include referral share over [0.10, 0.40].')
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
m3 = mo[mo.S == 'S3']
params = list(m3.param.drop_duplicates())
y = np.arange(len(params)); bar_h = .36
for offset, ref_share, color in ((-bar_h / 2, REGISTER_REF_SHARE, 'C0'), (bar_h / 2, SENSITIVITY_REF_SHARE, 'C3')):
    subset = m3[m3.ref_share == ref_share].set_index('param').loc[params]
    axs[0].barh(y + offset, subset.mu_star, height=bar_h, xerr=subset.mu_star_conf,
                label=f'ref_share {ref_share:.2f}', color=color)
axs[0].set_yticks(y); axs[0].set_yticklabels(params); axs[0].set_title('Morris mu*: S3 value vs nearest')
axs[0].legend(fontsize=8)
base = oat[(oat.param == 'base') & (oat.ref_share == REGISTER_REF_SHARE)].V_S3.iloc[0]; tor = []
base_oat = oat[oat.ref_share == REGISTER_REF_SHARE]
for p in base_oat.param.unique():
    if p != 'base':
        if p == 'ref_share':
            x = oat[oat.param == p]
        else:
            x = base_oat[base_oat.param == p]
        tor.append((p, x[x.level == 'low'].V_S3.iloc[0] - base, x[x.level == 'high'].V_S3.iloc[0] - base))
tor.sort(key=lambda r: abs(r[1]) + abs(r[2]))
axs[1].barh([t[0] for t in tor], [t[1] for t in tor], color='C0', label='low'); axs[1].barh([t[0] for t in tor], [t[2] for t in tor], color='C3', label='high')
axs[1].axvline(0, color='k', lw=.8); axs[1].set_title('One-at-a-time change in S3 value'); axs[1].legend(); fig.tight_layout(); fig.savefig(f'{F}/fig4_sensitivity.png', dpi=160); plt.close(fig)

# ---------------- Table 7: validation -----------------
emit('T7a_parameter_concordance', pd.read_csv(f'{R}/validation_parameter_concordance.csv').drop(columns=['register_low', 'register_high']), 'Table 7a. Simulator defaults vs parameter register')
emit('T7b_structural_checks', pd.read_csv(f'{R}/validation_structural.csv'), 'Table 7b. Structural checks')
cal = pd.read_csv(f'{R}/validation_calibrated.csv'); emit('T7c_register_calibrated', cal, 'Table 7c. Headline comparison at register base values and referral-share sweep (30 seeds)')
fig, ax = plt.subplots(figsize=(8.5, 4)); w = .2
for i, col in enumerate(('V_S2', 'V_S3', 'V_S5', 'V_S5-noinfo')):
    ax.bar(np.arange(len(cal)) + (i - 1.5) * w, cal[col], w, label=col[2:])
ax.set_xticks(range(len(cal))); ax.set_xticklabels([s.replace(' (', '\n(') for s in cal.scenario], fontsize=7); ax.set_ylabel('Reduction vs nearest'); ax.legend(); fig.tight_layout(); fig.savefig(f'{F}/fig5_register_calibration.png', dpi=160); plt.close(fig)
reg = cal[cal.scenario == 'register base (load 0.8, ref_share 0.10)'].iloc[0]

# ---------------- Table 8: monsoon road closures (E4b) -----------------
closure_ok = None
p4 = f'{R}/E4b_closure.csv'
if os.path.exists(p4):
    e4 = pd.read_csv(p4); rows = []; order = {}
    for (ref_share, cl), g in e4.groupby(['ref_share', 'closure']):
        P = g.pivot(index='seed', columns='label', values='rerefer')
        Q = g.pivot(index='seed', columns='label', values='tta_p95')
        order[(ref_share, cl)] = list(P.mean().sort_values().index)
        for label in ('S0', 'S2', 'S3', 'S5', 'S5-noinfo'):
            value, ci, _ = paired(P['S0'], P[label])
            spreader_gain, spreader_ci, _ = paired(P['S5-noinfo'], P[label])
            rows.append(
                dict(
                    ref_share=ref_share,
                    closure_prob=cl,
                    strategy=label,
                    rerefer=P[label].mean(),
                    p95_hours=Q[label].mean(),
                    V_vs_S0=value,
                    V_vs_S0_ci=ci,
                    gain_vs_spreader=spreader_gain,
                    gain_vs_spreader_ci=spreader_ci,
                )
            )
    t8 = pd.DataFrame(rows)
    emit(
        'T8_E4b_closures',
        t8,
        'Table 8. Monsoon road closures at both referral shares (N = 6 h, load 0.7, 30 seeds)',
        'ref_share=0.10 is the register base; 0.40 is the sensitivity case. closure_prob is per link per day; a closed link triples travel time. '
        'gain_vs_spreader > 0 means better than the information-free spreader (S5-noinfo).',
    )
    fig, axs = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    for row_index, ref_share in enumerate((REGISTER_REF_SHARE, SENSITIVITY_REF_SHARE)):
        for label in ('S0', 'S2', 'S3', 'S5', 'S5-noinfo'):
            subset = t8[(t8.strategy == label) & (t8.ref_share == ref_share)]
            axs[row_index, 0].plot(subset.closure_prob, subset.rerefer, marker='o', label=label)
            axs[row_index, 1].plot(subset.closure_prob, subset.p95_hours, marker='o', label=label)
        axs[row_index, 0].set_ylabel(f'ref_share {ref_share:.2f}\nRe-referral rate')
        axs[row_index, 1].set_ylabel('95th percentile time (h)')
    for axis in axs[-1, :]:
        axis.set_xlabel('Closure probability per link-day')
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=5, fontsize=8, frameon=False)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(f'{F}/fig6_monsoon_closures.png', dpi=160)
    plt.close(fig)
    closure_ok = len({tuple(value) for value in order.values()}) == 1
    closure_order = ' < '.join(next(iter(order.values())))

# ---------------- Verdicts -----------------
ver = pd.DataFrame([
    dict(hypothesis='H1: live capacity-aware beats nearest (re-referral rate)', rule='95% CI of paired difference excludes 0 at load 0.7 and same direction at 0.5, 0.9', result='SUPPORTED' if H1 else 'NOT SUPPORTED',
         evidence=f"S1 reductions {', '.join(f'{x:.2f}' for x in h1.reduction)} (loads 0.5, 0.7, 0.9)"),
    dict(hypothesis='H2a: benefit of stale capacity-aware routing falls with staleness', rule='V(N=1) - V(N=168) > 0, CI excludes 0', result='SUPPORTED' if H2a else 'NOT SUPPORTED',
         evidence=f'difference {H2a_difference:.3f} +- {H2a_ci:.3f}; V never crosses zero (min over E2 grid {lo.value_vs_nearest:.3f} at N={lo.N:g}, p={lo.p_miss:g}); but S2 is below the information-free spreader at every N'),
    dict(hypothesis='H2b: forecasting recovers lost benefit', rule='positive recovered share, CI excludes 0', result='SUPPORTED WITH CAVEATS' if H2b else 'NOT SUPPORTED',
         evidence=f"hard-rule S4h tuned at tau={best_hard.selected_tau:g} on seeds 101-130; held-out gain vs S3 at ref_share=0.10 is {best_hard.vs_S3:+.3f} +- {best_hard.vs_S3_ci:.3f}. S3-soft is reported as the no-forecast continuous-score control."),
    dict(hypothesis='Robustness to register-calibrated referral share (0.10)', rule='S3 beats info-free spreader', result='DOES NOT HOLD' if reg.S3_vs_noinfo < 0 else 'HOLDS',
         evidence=f"at register base S3 minus spreader = {reg.S3_vs_noinfo:+.3f} +- {reg.S3_vs_noinfo_ci:.3f} (negative = worse); S2 still below spreader ({reg.S2_vs_noinfo:+.3f})")]
    + ([dict(hypothesis='E4b: strategy ranking is unchanged under monsoon closures', rule='same re-referral ordering at every closure level',
             result='HOLDS' if closure_ok else 'DOES NOT HOLD',
             evidence=f'ordering (best first) {closure_order}' if closure_ok else 'ordering differs between closure levels')]
       if closure_ok is not None else []))
emit('T0_verdicts', ver, 'Table 0. Hypothesis verdicts under the plan decision rules')
with open(f'{R}/tables.md', 'w') as f:
    f.write('# Results tables (auto-generated by make_results.py)\n' + ''.join(md))
print(ver[['hypothesis', 'result']].to_string(index=False)); print('wrote', len(glob.glob(f'{T}/*.csv')), 'tables and', len(glob.glob(f'{F}/*.png')), 'figures')
