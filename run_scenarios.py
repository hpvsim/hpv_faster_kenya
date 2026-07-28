'''
Run HPVsim v3 scenarios (catch-up vaccination x test-and-treat), migrated from v2.

Migration highlights:
  * hpv.default_dx('x') -> hpv.dx(name='x'); set .df afterwards.
  * Interventions keyed by `name` (not label); each gets an explicit unique
    name, and a treatment's name MUST differ from its product name
    (product='ablation' -> name='ablation_rx').
  * sim.get_intervention('x') is gone -> sim.interventions['x'].
  * Re-screen eligibility uses the module-level ti_screened (NaN = never) rather
    than the removed people.date_screened.
  * hpv.MultiSim.merge/.split are gone; scenarios are run seed-by-seed and
    reduced by hand into a utils-compatible msim_dict.
'''

import os
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                  NUMEXPR_NUM_THREADS='1', MKL_NUM_THREADS='1')

import numpy as np
import sciris as sc
import hpvsim as hpv
import starsim as ss
import pandas as pd

import run_sims as rs
import run_sims_nigeria as rsn
import utils as ut
from analyzers import cohort_cancers


debug = 0
n_seeds = [2, 1][debug]

COHORT_BANDS = [[10, 15], [15, 20], [20, 25], [25, 30], [30, 35],
                [35, 40], [40, 45], [45, 50], [50, 55], [55, 60]]


# Products are ss.Modules added to People by name; v3 raises if two modules
# share a name. Interventions that reference the same product type (e.g. the
# background S&T ablation and the catch-up TT ablation) must therefore use
# DISTINCT product module names. df/hierarchy are resolved at construction, so
# renaming .name afterwards is behaviour-preserving.
def _dx_product(name, modname, csv=None):
    p = hpv.dx(name=name)
    if csv is not None:
        p.df = pd.read_csv(csv)
    p.name = modname
    return p


def _tx_product(name, modname):
    p = hpv.tx(name=name)
    p.name = modname
    return p


def _radiation_product(modname):
    p = hpv.radiation()
    p.name = modname
    return p


# %% Intervention builders
def make_st(screen_coverage=0.15, triage_coverage=0.9, treat_coverage=0.75, start_year=2020):
    """Background routine screen & treat cascade."""
    age_range = [30, 50]
    len_age_range = (age_range[1] - age_range[0]) / 2
    model_annual_screen_prob = 1 - (1 - screen_coverage) ** (1 / len_age_range)

    def screen_eligible(sim):
        s = sim.interventions['screening']
        ti = s.ti_screened
        never = np.isnan(ti.values)
        due = (float(sim.ti) - ti.values) * float(sim.t.dt) > 5
        return ti.auids[never | due]

    screening = hpv.routine_screening(
        prob=model_annual_screen_prob, eligibility=screen_eligible,
        start_year=start_year, product=_dx_product('hpv', 'dx_hpv_bg'), age_range=age_range,
        name='screening', label='screening')

    screen_positive = lambda sim: sim.interventions['screening'].outcomes['positive']
    assign_treatment = hpv.routine_triage(
        start_year=start_year, prob=triage_coverage, annual_prob=False,
        product=_dx_product('tx_assigner', 'txasgn_bg'), eligibility=screen_positive,
        name='assign_tx', label='tx assigner')

    ablation_eligible = lambda sim: sim.interventions['assign_tx'].outcomes['ablation']
    ablation = hpv.treat_num(prob=treat_coverage, product=_tx_product('ablation', 'tx_ablation_bg'),
                             eligibility=ablation_eligible, name='ablation_rx', label='ablation')

    excision_eligible = lambda sim: ss.uids(sorted(set(
        sim.interventions['assign_tx'].outcomes['excision'].tolist() +
        sim.interventions['ablation_rx'].outcomes['unsuccessful'].tolist())))
    excision = hpv.treat_num(prob=treat_coverage, product=_tx_product('excision', 'tx_excision_bg'),
                             eligibility=excision_eligible, name='excision_rx', label='excision')

    radiation_eligible = lambda sim: sim.interventions['assign_tx'].outcomes['radiation']
    radiation = hpv.treat_num(prob=treat_coverage / 4, product=_radiation_product('tx_radiation_bg'),
                              eligibility=radiation_eligible, name='radiation_rx', label='radiation')

    return [screening, assign_treatment, ablation, excision, radiation]


def make_routine_vx(product='nonavalent', start_year=2019):
    routine_age = (9, 10)
    # v2 used people.doses==0 (never vaccinated); v3 tracks per-intervention
    # `vaccinated` BoolArr on the module.
    eligibility = lambda sim: ~sim.interventions['Routine vx'].vaccinated
    vx_years = np.arange(start_year, 2100 + 1)
    scaleup = [0.25, 0.33, 0.29, 0.25, 0.62, 0.79]
    final_cov = 0.9
    vx_cov = np.concatenate([scaleup + [final_cov] * (len(vx_years) - len(scaleup))])

    routine_vx = hpv.campaign_vx(
        prob=vx_cov, years=vx_years, product=_vx_product('vx_routine', product),
        age_range=routine_age, eligibility=eligibility, interpolate=False,
        name='Routine vx', label='Routine vx')
    return [routine_vx]


def make_hpv_test():
    hpvdna = hpv.dx(name='hpv')
    hpvdna.df = pd.read_csv('hpvdna.csv')
    return hpvdna


def _vx_product(modname, name='nonavalent'):
    """Build a prophylactic vaccine product with a UNIQUE module name.

    Two vaccination interventions (routine + catch-up) each create their own
    product module; v3 names every hpv.vx module 'vx' by default, so adding a
    second one raises "Module vx already added". Behaviour keys off the `name`
    par (data lookup), not the module name, so overriding module.name is safe.
    """
    p = hpv.vx(name=name)
    p.name = modname
    return p


def make_catchup_vx(product='nonavalent', catchup_cov=0.9, lower_age=10, upper_age=15,
                    start_year=2026, add_tt=False, add_vx=True):
    intvs = []
    age_range = [lower_age, upper_age]

    if add_vx:
        elig = lambda sim: ~sim.interventions['Catchup vx'].vaccinated
        routine_vx = hpv.campaign_vx(
            prob=catchup_cov, years=[start_year], product=_vx_product('vx_catchup', product),
            age_range=age_range, eligibility=elig, interpolate=False,
            name='Catchup vx', label='Catchup vx')
        intvs = [routine_vx]

    if add_tt:
        primary = _dx_product('hpv', 'dx_hpv_tt', csv='hpvdna.csv')
        screening = hpv.campaign_screening(
            prob=catchup_cov, interpolate=False, years=[start_year], product=primary,
            age_range=age_range, name='screening_older', label='screening_older')

        tx_assigner = _dx_product('tx_assigner', 'txasgn_tt', csv='tx_assigner_faster.csv')
        screen_positive = lambda sim: sim.interventions['screening_older'].outcomes['positive']
        assign_treatment = hpv.campaign_triage(
            years=[start_year], prob=1, interpolate=False,
            product=tx_assigner, eligibility=screen_positive,
            name='tx_assigner_faster', label='tx_assigner_faster')

        ablation_eligible = lambda sim: sim.interventions['tx_assigner_faster'].outcomes['ablation']
        ablation = hpv.treat_num(prob=0.9, product=_tx_product('ablation', 'tx_ablation_tt'),
                                 eligibility=ablation_eligible, name='ablation_faster', label='ablation_faster')
        excision_eligible = lambda sim: ss.uids(sorted(set(
            sim.interventions['tx_assigner_faster'].outcomes['excision'].tolist() +
            sim.interventions['ablation_faster'].outcomes['unsuccessful'].tolist())))
        excision = hpv.treat_num(prob=0.9, product=_tx_product('excision', 'tx_excision_tt'),
                                 eligibility=excision_eligible, name='excision_faster', label='excision_faster')
        radiation_eligible = lambda sim: sim.interventions['tx_assigner_faster'].outcomes['radiation']
        radiation = hpv.treat_num(prob=0.9, product=_radiation_product('tx_radiation_tt'),
                                  eligibility=radiation_eligible, name='radiation_faster', label='radiation_faster')

        intvs += [screening, assign_treatment, ablation, excision, radiation]

    return intvs


# %% Run + process (MultiSim-free)
def _make_cohort_analyzers():
    return [cohort_cancers(cohort_age=list(b), start=2026) for b in COHORT_BANDS]


def _annualize(sim, arr):
    yv = np.floor(np.asarray(sim.timevec.years)).astype(int)
    arr = np.asarray(arr)
    uy = np.unique(yv)
    return uy, np.array([arr[yv == y].sum() for y in uy])


def _vaccinations_total(sim):
    """Scale-weighted total catch-up vaccinations (v3 has no per-year dose result)."""
    try:
        iv = sim.interventions['Catchup vx']
    except Exception:
        return 0.0
    return float(np.asarray(sim.people.scale[iv.vaccinated.uids]).sum())


def _process_scenario(sims):
    mres = sc.objdict()
    # Cohort-cancer analyzers (looked up by name; iterating an ss.ndict yields
    # keys, not modules, so build the label list from COHORT_BANDS directly).
    labels = [f'cohort_cancers_{b[0]}_{b[1]}' for b in COHORT_BANDS]
    for alabel in labels:
        alist = [s.analyzers[alabel] for s in sims]
        red = cohort_cancers.reduce(alist)
        mres[alabel] = float(red.cum_cancers_best)
        mres[f'{alabel}_low'] = float(red.cum_cancers_low)
        mres[f'{alabel}_high'] = float(red.cum_cancers_high)

    # Annual cancers / cancer_deaths (scale-aware: use sim.results.all_hpv)
    # NB: engine renamed the pooled group hpvtotal -> all_hpv (claudecontrol
    # commit cad718b4); this keeps the scenario reducer working under 3.0.0.
    per_c, per_d, years = [], [], None
    for s in sims:
        years, ac = _annualize(s, s.results.all_hpv.new_cancers)
        _, ad = _annualize(s, s.results.all_hpv.new_cancer_deaths)
        per_c.append(ac); per_d.append(ad)
    C = np.vstack(per_c); D = np.vstack(per_d)
    mres['year'] = years.astype(float)
    mres['cancers'] = ut._ResultTS(np.median(C, 0), np.quantile(C, 0.1, 0), np.quantile(C, 0.9, 0))
    mres['cancer_deaths'] = ut._ResultTS(np.median(D, 0), np.quantile(D, 0.1, 0), np.quantile(D, 0.9, 0))
    mres['vaccinations'] = np.array([np.median([_vaccinations_total(s) for s in sims])])
    return mres


def run_scenario_set(location='kenya', calib_pars=None, scenarios=None, end=2100,
                     n_seeds=n_seeds, verbose=-1):
    """Run each scenario x n_seeds and return a utils-compatible msim_dict."""
    make_sim = rsn.make_sim if location == 'nigeria' else rs.make_sim
    msim_dict = sc.objdict()
    for name, interventions in scenarios.items():
        seed_sims = []
        for seed in range(n_seeds):
            sim = make_sim(location=location, calib_pars=calib_pars, debug=debug,
                           interventions=sc.dcp(list(interventions)),
                           analyzers=_make_cohort_analyzers(),
                           end=end, seed=seed, verbose=verbose)
            sim.label = f'{name}-{seed}'
            sim.run()
            seed_sims.append(sim)
        msim_dict[name] = _process_scenario(seed_sims)
        print(f'  scenario "{name}": cancers 2025+ = '
              f'{np.sum(msim_dict[name]["cancers"].values):.0f}', flush=True)
    return msim_dict


# %% Run as a script (full sweep; heavy — use run_reduced.py for verification)
if __name__ == '__main__':
    assert hpv.__version__ == '3.0.0', f'expected 3.0.0, got {hpv.__version__}'
    T = sc.timer()
    location = 'kenya'
    coverage_levels = [30, 40, 50, 70, 90]
    calib_pars = sc.loadobj(f'results/{location}_pars.obj')

    mds = {}
    for coverage in coverage_levels:
        catchup_cov = coverage / 100
        scenarios = sc.objdict()
        scenarios['No interventions'] = []
        background_intvs = make_st() + make_routine_vx()
        scenarios['Baseline'] = background_intvs
        for lower_age in [10, 15, 20, 25, 30, 35, 40, 45, 50, 55]:
            for age_band in [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]:
                if lower_age + age_band > 60:
                    continue
                upper_age = lower_age + age_band
                for add_vx in [True, False]:
                    for add_tt in [True, False]:
                        if not add_vx and not add_tt:
                            continue
                        scen = f'Catch-up {lower_age}-{upper_age}: ' + ('TT' if add_tt else '') + ('V' if add_vx else '')
                        scenarios[scen] = background_intvs + make_catchup_vx(
                            catchup_cov=catchup_cov, lower_age=lower_age, upper_age=upper_age,
                            add_tt=add_tt, add_vx=add_vx)
        mds[coverage] = run_scenario_set(location=location, calib_pars=calib_pars,
                                         scenarios=scenarios, end=2100)

    ut.merge_coverage_csvs(mds, f'scens_{location}', resfolder='results',
                           location=location, year_start=2015, ts_metrics=None)
    T.toc()
