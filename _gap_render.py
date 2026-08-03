"""Render CSV-driven kenya figures from a given resfolder into an output dir.
Usage: python _gap_render.py <resfolder> <outdir>"""
import sys, os, shutil, traceback
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

resfolder = sys.argv[1]
outdir = sys.argv[2]
os.makedirs(outdir, exist_ok=True)
os.makedirs('figures', exist_ok=True)

import numpy as np
import pandas as pd
import plot_bars as pb
import plot_tt_comparisons as tt
import plot_age_causal as pac

loc = 'kenya'


def render_coverage_sweep(location='kenya', resfolder=None):
    """Reproduce run_coverage_sweep's coverage-vs-impact plot from the summary CSV."""
    df = pd.read_csv(f'{resfolder}/coverage_sweep_{location}.csv')
    upper_ages = sorted(df['upper_age'].unique())
    colors = {30: '#1f77b4', 35: '#ff7f0e', 40: '#2ca02c', 45: '#d62728'}
    fig, ax = plt.subplots(figsize=(9, 7))
    for ua in upper_ages:
        sub = df[df['upper_age'] == ua].sort_values('coverage_pct')
        color = colors.get(ua, None)
        ax.fill_between(sub['coverage_pct'], sub['pct_averted_low'], sub['pct_averted_high'], alpha=0.15, color=color)
        ax.plot(sub['coverage_pct'], sub['pct_averted'], '-o', color=color, linewidth=2.5, markersize=7, label=f'Catch-up 10-{int(ua)}')
    ax.set_xlabel('Catch-up campaign coverage (%)')
    ax.set_ylabel('Cancers averted in 10-60 cohort (%)')
    ax.set_title(f'Impact of catch-up vaccination by coverage level\n({location.capitalize()})')
    ax.set_xlim(0, 100); ax.set_ylim(bottom=0)
    ax.legend(loc='upper left', frameon=False); ax.grid(alpha=0.3, linestyle='--')
    fig.tight_layout()
    sc_savefig(f'figures/coverage_sweep_{location}.png', fig)


def render_vx_efficacy(location='kenya', resfolder=None):
    """Reproduce vx-efficacy-by-age bars from the plot-ready CSV."""
    df = pd.read_csv(f'{resfolder}/vx_efficacy_{location}.csv')
    ages = sorted(df['start_age'].unique())
    base = df[df.scenario == 'Baseline'].set_index('start_age')
    brate, vrate, pct = [], [], []
    for age in ages:
        bc = float(base.loc[age, 'cancers']); bn = float(base.loc[age, 'n_cohort'])
        vsub = df[(df.scenario == f'Vax at {age}') & (df.start_age == age)]
        if len(vsub):
            vc = float(vsub['cancers'].iloc[0]); vn = float(vsub['n_cohort'].iloc[0])
        else:
            vc, vn = 0.0, bn
        rb = 1e5 * bc / bn if bn > 0 else 0
        rv = 1e5 * vc / vn if vn > 0 else 0
        brate.append(rb); vrate.append(rv)
        pct.append(100 * (rb - rv) / rb if rb > 0 else 0)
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
    sc_savefig(f'figures/vx_efficacy_by_age_{location}.png', fig)


def sc_savefig(path, fig):
    fig.savefig(path, dpi=150, bbox_inches='tight')


tasks = []
def add(fn, kwargs, outs): tasks.append((fn, kwargs, outs))

add(pb.plot_stacked_bars, dict(location=loc, coverage=90, add_tt=False, resfolder=resfolder), ['catchup_vax_cohorts_kenya_90.png'])
add(pb.plot_stacked_bars, dict(location=loc, coverage=90, add_tt=True, resfolder=resfolder), ['catchup_vax_cohorts_kenya_90_tt.png'])
add(pb.plot_single_bar, dict(location=loc, coverage=90, resfolder=resfolder), ['catchup_vax_benefit_distribution_90.png'])
add(pb.plot_stacked_bars_pct, dict(location=loc, resfolder=resfolder), ['catchup_vax_cohorts_pct_kenya.png'])
add(pb.plot_stacked_bars_pct_2panel, dict(location=loc, resfolder=resfolder), ['catchup_vax_cohorts_pct_2panel_kenya.png'])
add(pb.plot_benefit_distribution_combined, dict(location=loc, resfolder=resfolder), ['catchup_vax_benefit_distribution_combined_kenya.png'])
add(pb.plot_cohorts_all_coverages, dict(location=loc, resfolder=resfolder), ['catchup_vax_cohorts_all_coverages_kenya.png'])
add(tt.plot_tt_comparison, dict(location=loc, coverage=70, resfolder=resfolder), ['tt_vs_vax_comparison_kenya_70.png', 'tt_vs_vax_bars_kenya_70.png'])
add(tt.plot_efficiency_frontier, dict(location=loc, coverage=90, resfolder=resfolder), ['efficiency_frontier_kenya_90.png'])
add(tt.plot_combined_impact, dict(location=loc, coverage=90, resfolder=resfolder), ['combined_impact_6panel_kenya_90.png'])
add(tt.plot_combined_impact_2panel, dict(location=loc, coverage=90, resfolder=resfolder), ['combined_impact_2panel_kenya_90.png'])
add(tt.plot_heatmaps, dict(location=loc, coverage=90, resfolder=resfolder), ['cohort_interventions_heatmap.png'])
add(pac.plot_age_causal, dict(location=loc, resfolder=resfolder), ['age_causal_kenya.png'])
add(pac.plot_age_causal_bar, dict(location=loc, resfolder=resfolder), ['age_causal_bar_kenya.png'])
add(pac.plot_age_causal_violin, dict(location=loc, resfolder=resfolder), ['age_causal_violin_kenya.png'])
add(render_coverage_sweep, dict(location=loc, resfolder=resfolder), ['coverage_sweep_kenya.png'])
add(render_vx_efficacy, dict(location=loc, resfolder=resfolder), ['vx_efficacy_by_age_kenya.png'])

ok, fail = [], []
for fn, kwargs, outs in tasks:
    for o in outs:
        try: os.remove(os.path.join('figures', o))
        except OSError: pass
    try:
        fn(**kwargs)
        plt.close('all')
        for o in outs:
            src = os.path.join('figures', o)
            if os.path.exists(src):
                shutil.copy(src, os.path.join(outdir, o)); ok.append(o); print('OK   ', o, flush=True)
            else:
                fail.append(o); print('NOOUT', o, flush=True)
    except Exception as e:
        for o in outs: fail.append(o)
        print('FAIL ', fn.__name__, kwargs.get('coverage', ''), repr(e), flush=True)
        traceback.print_exc()

print(f'\nRENDER SUMMARY {resfolder} -> {outdir}: ok={len(ok)} fail={len(fail)}')
if fail: print('failed:', fail)
