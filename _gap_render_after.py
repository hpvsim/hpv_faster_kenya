"""Render ONLY the genuine-v3 figure groups (age_causal, vx_efficacy) from a
resfolder. Usage: python _gap_render_after.py <resfolder> <outdir>"""
import sys, os, shutil, traceback
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, pandas as pd

resfolder = sys.argv[1]
outdir = sys.argv[2]
os.makedirs(outdir, exist_ok=True)
os.makedirs('figures', exist_ok=True)

import plot_age_causal as pac

loc = 'kenya'


def render_vx_efficacy(location, resfolder):
    df = pd.read_csv(f'{resfolder}/vx_efficacy_{location}.csv')
    ages = sorted(df['start_age'].unique())
    base = df[df.scenario == 'Baseline'].set_index('start_age')
    brate, vrate, pct = [], [], []
    for age in ages:
        bc = float(base.loc[age, 'cancers']); bn = float(base.loc[age, 'n_cohort'])
        vsub = df[(df.scenario == f'Vax at {age}') & (df.start_age == age)]
        vc = float(vsub['cancers'].iloc[0]) if len(vsub) else 0.0
        vn = float(vsub['n_cohort'].iloc[0]) if len(vsub) else bn
        rb = 1e5 * bc / bn if bn > 0 else 0
        rv = 1e5 * vc / vn if vn > 0 else 0
        brate.append(rb); vrate.append(rv); pct.append(100 * (rb - rv) / rb if rb > 0 else 0)
    x = np.arange(len(ages)); w = 0.35
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    ax1.bar(x - w/2, brate, w, label='No vaccination', color='#e74c3c', alpha=0.7)
    ax1.bar(x + w/2, vrate, w, label='With vaccination', color='#3498db', alpha=0.7)
    ax1.set_xlabel('Age at vaccination'); ax1.set_ylabel('Lifetime cancers per 100k women')
    ax1.set_title('Lifetime cancer rate:\nbaseline vs vaccinated')
    ax1.set_xticks(x); ax1.set_xticklabels(ages); ax1.legend(); ax1.grid(alpha=0.3, axis='y')
    ax2.bar(x, pct, color='#27ae60', alpha=0.7, edgecolor='black')
    for xi, val in zip(x, pct):
        ax2.text(xi, val + 1, f'{val:.0f}%', ha='center', va='bottom', fontweight='bold')
    ax2.set_xlabel('Age at vaccination'); ax2.set_ylabel('% reduction in lifetime cancers')
    ax2.set_title('Vaccine efficacy by\nage at vaccination')
    ax2.set_xticks(x); ax2.set_xticklabels(ages); ax2.set_ylim(0, 105); ax2.grid(alpha=0.3, axis='y')
    fig.suptitle(f'HPV vaccine impact by age at vaccination - {location.capitalize()}\n(100% coverage, unvaccinated population)')
    fig.tight_layout()
    fig.savefig(f'figures/vx_efficacy_by_age_{location}.png', dpi=150, bbox_inches='tight')


tasks = [
    (lambda: pac.plot_age_causal(location=loc, resfolder=resfolder), 'age_causal_kenya.png'),
    (lambda: pac.plot_age_causal_bar(location=loc, resfolder=resfolder), 'age_causal_bar_kenya.png'),
    (lambda: pac.plot_age_causal_violin(location=loc, resfolder=resfolder), 'age_causal_violin_kenya.png'),
    (lambda: render_vx_efficacy(loc, resfolder), 'vx_efficacy_by_age_kenya.png'),
]

ok, fail = [], []
for fn, out in tasks:
    try: os.remove(os.path.join('figures', out))
    except OSError: pass
    try:
        fn(); plt.close('all')
        src = os.path.join('figures', out)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(outdir, out)); ok.append(out); print('OK   ', out, flush=True)
        else:
            fail.append(out); print('NOOUT', out, flush=True)
    except Exception as e:
        fail.append(out); print('FAIL ', out, repr(e), flush=True); traceback.print_exc()

print(f'\nAFTER RENDER {resfolder}: ok={ok} fail={fail}')
