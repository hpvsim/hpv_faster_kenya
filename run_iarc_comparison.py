"""
IARC-style comparison: routine vax, catch-up vax, and one-time S&T scenarios.
Migrated to v3 (reuses run_scenarios' builders + run_scenario_set).

Note: v3 has no `asr_cancer_incidence` result, so the emitted timeseries carries
annual `cancers` only (the v2 IARC plot's ASR panel needs recomputation in v3).
"""
import os
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                  NUMEXPR_NUM_THREADS='1', MKL_NUM_THREADS='1')

import sciris as sc
import hpvsim as hpv

import run_scenarios as rsc
import utils as ut

debug = 0
n_seeds = [6, 2][debug]
location = 'kenya'
coverage = 70
catchup_cov = coverage / 100


def make_campaign_st(catchup_cov=0.7, lower_age=40, upper_age=65, start_year=2026):
    """One-time campaign screen & treat (v3; unique product module names)."""
    primary = rsc._dx_product('hpv', 'dx_hpv_camp', csv='hpvdna.csv')
    screening = hpv.campaign_screening(
        prob=catchup_cov, interpolate=False, years=[start_year], product=primary,
        age_range=[lower_age, upper_age], name='screening_campaign', label='screening_campaign')

    tx_assigner = rsc._dx_product('tx_assigner', 'txasgn_camp', csv='tx_assigner_faster.csv')
    screen_positive = lambda sim: sim.interventions['screening_campaign'].outcomes['positive']
    assign_treatment = hpv.campaign_triage(
        years=[start_year], prob=1, interpolate=False, product=tx_assigner,
        eligibility=screen_positive, name='tx_assigner_campaign', label='tx_assigner_campaign')

    import starsim as ss
    ablation_eligible = lambda sim: sim.interventions['tx_assigner_campaign'].outcomes['ablation']
    ablation = hpv.treat_num(prob=0.9, product=rsc._tx_product('ablation', 'tx_ablation_camp'),
                             eligibility=ablation_eligible, name='ablation_campaign', label='ablation_campaign')
    excision_eligible = lambda sim: ss.uids(sorted(set(
        sim.interventions['tx_assigner_campaign'].outcomes['excision'].tolist() +
        sim.interventions['ablation_campaign'].outcomes['unsuccessful'].tolist())))
    excision = hpv.treat_num(prob=0.9, product=rsc._tx_product('excision', 'tx_excision_camp'),
                             eligibility=excision_eligible, name='excision_campaign', label='excision_campaign')
    radiation_eligible = lambda sim: sim.interventions['tx_assigner_campaign'].outcomes['radiation']
    radiation = hpv.treat_num(prob=0.9, product=rsc._radiation_product('tx_radiation_camp'),
                              eligibility=radiation_eligible, name='radiation_campaign', label='radiation_campaign')
    return [screening, assign_treatment, ablation, excision, radiation]


def define_scenarios():
    background = rsc.make_st() + rsc.make_routine_vx()
    scen = sc.objdict()
    scen['No interventions'] = []
    scen['Routine vax only'] = background
    scen['Catch-up to 30'] = background + rsc.make_catchup_vx(
        catchup_cov=catchup_cov, lower_age=10, upper_age=30, add_tt=False, add_vx=True)
    scen['Catch-up to 40'] = background + rsc.make_catchup_vx(
        catchup_cov=catchup_cov, lower_age=10, upper_age=40, add_tt=False, add_vx=True)
    scen['Catch-up to 40 + S&T to 65'] = background + rsc.make_catchup_vx(
        catchup_cov=catchup_cov, lower_age=10, upper_age=40, add_tt=False, add_vx=True
    ) + make_campaign_st(catchup_cov=catchup_cov, lower_age=10, upper_age=65)
    scen['S&T 10-65 only'] = background + make_campaign_st(
        catchup_cov=catchup_cov, lower_age=10, upper_age=65)
    return scen


if __name__ == '__main__':
    assert hpv.__version__ == '3.0.0', f'expected 3.0.0, got {hpv.__version__}'
    T = sc.timer()
    calib_pars = sc.loadobj(f'results/{location}_pars.obj')
    scenarios = define_scenarios()
    msim_dict = rsc.run_scenario_set(location=location, calib_pars=calib_pars,
                                     scenarios=scenarios, end=2100, n_seeds=n_seeds)
    sc.saveobj(f'raw_results/iarc_comparison_{location}_{coverage}.obj', msim_dict)
    # v3 has no asr_cancer_incidence -> emit annual 'cancers' timeseries only.
    ut.msim_dict_to_csvs(msim_dict, f'iarc_{location}_{coverage}', resfolder='results',
                         location=location, coverage=coverage, year_start=2020,
                         ts_metrics=['cancers'])
    print(f'Saved plot-ready CSVs: results/iarc_{location}_{coverage}_*.csv')
    T.toc()
