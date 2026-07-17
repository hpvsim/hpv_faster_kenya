'''
Evaluate how catch-up campaign effectiveness depends on when routine
vaccination started. Migrated to v3: reuses run_scenarios' v3 intervention
builders + run_scenario_set (MultiSim.merge/.split are gone).
'''

import os
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                  NUMEXPR_NUM_THREADS='1', MKL_NUM_THREADS='1')

import numpy as np
import sciris as sc
import hpvsim as hpv

import run_scenarios as rsc
import utils as ut


def make_routine_vx_flexible(product='nonavalent', start_year=2019):
    """Routine vaccination with a variable start year (v3)."""
    routine_age = (9, 10)
    eligibility = lambda sim: ~sim.interventions['Routine vx'].vaccinated
    vx_years = np.arange(start_year, 2100 + 1)
    scaleup = [0.25, 0.33, 0.29, 0.25, 0.62, 0.79]
    vx_cov = np.concatenate([scaleup + [0.9] * (len(vx_years) - len(scaleup))])
    routine_vx = hpv.campaign_vx(
        prob=vx_cov, years=vx_years, product=rsc._vx_product('vx_routine', product),
        age_range=routine_age, eligibility=eligibility, interpolate=False,
        name='Routine vx', label='Routine vx')
    return [routine_vx]


def run_routine_timing_analysis(location='kenya',
                                routine_start_years=(2015, 2019, 2022),
                                catchup_age_ranges=((10, 30),),
                                catchup_year=2026, catchup_cov=0.9, n_seeds=2):
    calib_pars = sc.loadobj(f'results/{location}_pars.obj')
    all_results = sc.objdict()

    for routine_start in routine_start_years:
        print(f'\n=== routine start {routine_start} ===', flush=True)
        background = rsc.make_st() + make_routine_vx_flexible(start_year=routine_start)
        scenarios = sc.objdict()
        scenarios['Baseline'] = background
        for lo, hi in catchup_age_ranges:
            scenarios[f'Catchup {lo}-{hi}'] = background + rsc.make_catchup_vx(
                catchup_cov=catchup_cov, lower_age=lo, upper_age=hi,
                start_year=catchup_year, add_tt=False, add_vx=True)

        md = rsc.run_scenario_set(location=location, calib_pars=calib_pars,
                                  scenarios=scenarios, end=2100, n_seeds=n_seeds)
        # routine_timing_to_csv reads scen['cancers'][-1] (final-year cancers)
        # and scen['Baseline']; _ResultTS supports [-1] indexing.
        all_results[f'routine_{routine_start}'] = md

    sc.saveobj(f'raw_results/routine_timing_analysis_{location}.obj', all_results)
    ut.routine_timing_to_csv(all_results, f'results/routine_timing_{location}.csv',
                             catchup_year=catchup_year)
    print(f'Plot-ready CSV: results/routine_timing_{location}.csv')
    return all_results


if __name__ == '__main__':
    assert hpv.__version__ == '3.0.0', f'expected 3.0.0, got {hpv.__version__}'
    T = sc.timer()
    run_routine_timing_analysis(location='kenya',
                                routine_start_years=[2015, 2019, 2022],
                                catchup_age_ranges=[(10, 30)],
                                catchup_year=2026, catchup_cov=0.9, n_seeds=2)
    T.toc('Done')
