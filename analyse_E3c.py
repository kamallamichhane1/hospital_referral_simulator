import glob, numpy as np, pandas as pd
df = pd.concat([pd.read_csv(f) for f in glob.glob('./results/E3c/load*.csv')])
rows = []
for (ref_share, load), g in df.groupby(['ref_share', 'load']):
    P = g.pivot(index='seed', columns='label', values='rerefer'); T = g.pivot(index='seed', columns='label', values='tta_mean')
    for lab in P.columns:
        v = P['S0'] - P[lab]
        row = dict(ref_share=ref_share, load=load, strategy=lab, V=v.mean(),
                   V_ci=1.96 * v.std(ddof=1) / np.sqrt(len(v)) if lab != 'S0' else 0.0,
                   rerefer=P[lab].mean(), tta_h=T[lab].mean())
        for ref in ('S5-noinfo', 'S6'):
            d = P[ref] - P[lab]; row[f'gain_vs_{ref}'] = d.mean(); row[f'ci_vs_{ref}'] = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
        rows.append(row)
out = pd.DataFrame(rows); out.to_csv('./results/E3c_summary.csv', index=False)
pd.set_option('display.width', 220)
print(out.round(3).to_string(index=False))
