"""Merge coverage-sweep chunks -> results/coverage_sweep_kenya.csv + _ttv_cohort.csv."""
import glob
import numpy as np, pandas as pd, sciris as sc
import utils as ut

LOWER = 10
UPPER_AGES = [30, 40]
COVERAGE_PCTS = [10, 20, 30, 40, 50, 60, 70, 80, 90]
ALL_KEYS = ['10_15', '15_20', '20_25', '25_30', '30_35', '35_40', '40_45', '45_50', '50_55', '55_60']


def sum_cohort(mres, suffix=''):
    return sum(mres.get(f'cohort_cancers_{c}{suffix}', 0) for c in ALL_KEYS)


md = sc.objdict()
for f in sorted(glob.glob('raw_results/_gap_covsweep_chunk_*.obj')):
    for scen, mres in sc.loadobj(f).items():
        md[scen] = mres
print(f'merged {len(md)} scenarios')

base = sum_cohort(md['Baseline'])
base_lo = sum_cohort(md['Baseline'], '_low')
base_hi = sum_cohort(md['Baseline'], '_high')

rows = []
for ua in UPPER_AGES:
    for cov_pct in COVERAGE_PCTS:
        key = f'Catch-up {LOWER}-{ua} {cov_pct}%'
        mres = md[key]
        sc_c = sum_cohort(mres); sc_lo = sum_cohort(mres, '_low'); sc_hi = sum_cohort(mres, '_high')
        averted = base - sc_c
        pct = 100 * averted / base if base > 0 else 0
        a_lo = base_lo - sc_hi; a_hi = base_hi - sc_lo
        p_lo = 100 * a_lo / base_hi if base_hi > 0 else 0
        p_hi = 100 * a_hi / base_lo if base_lo > 0 else 0
        rows.append(dict(upper_age=ua, coverage_pct=cov_pct, cancers_baseline=base,
                         cancers_scenario=sc_c, cancers_averted=averted, pct_averted=pct,
                         pct_averted_low=p_lo, pct_averted_high=p_hi))

pd.DataFrame(rows).to_csv('results/coverage_sweep_kenya.csv', index=False)
ut.msim_dict_to_csvs(md, 'coverage_sweep_kenya_ttv', resfolder='results',
                     location='kenya', ts_metrics=None)
print('Wrote results/coverage_sweep_kenya.csv and coverage_sweep_kenya_ttv_cohort.csv')
