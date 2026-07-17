"""
Patched-v2.3.1 REFERENCE baseline at the SAME reduced config as run_v3_reduced.py,
so v3.0 vs v2.3.1 is apples-to-apples. Self-contained (does not import the
v3-migrated run_sims / run_scenarios / analyzers modules) so it runs correctly
under the v2.3.1 env regardless of the working-tree branch.

Kenya only; 6 scenarios matching compare_baselines.DEFAULT_SCENARIOS.
Config: n_agents=10k, dt=0.25, start=1960, ms_agent_ratio=100, exclusive seeding.

Run with the patched v2.3.1 env (from THIS repo dir):
  .venv/Scripts/python.exe run_v2ref_reduced.py
"""
import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import sciris as sc
import hpvsim as hpv
import hpvsim.utils as hpu

assert hpv.__version__ == '2.3.1', f'expected patched 2.3.1, got {hpv.__version__} from {hpv.__file__}'

import utils as ut

LOCATION = 'kenya'
COHORT_BANDS = [[10, 15], [15, 20], [20, 25], [25, 30], [30, 35],
                [35, 40], [40, 45], [45, 50], [50, 55], [55, 60]]


# ---- v2 annual-probability helpers (from v2.3-prob-conversion) ----
def _to_annual_prob(p, dt):
    p = np.clip(np.asarray(p, dtype=float), 0, 1 - 1e-10)
    return 1 - (1 - p) ** (1 / dt)


def _layer_probs_to_annual(layer_probs, dt):
    out = {}
    for lkey, lp in layer_probs.items():
        a = np.asarray(lp, dtype=float).copy()
        for row in (1, 2):
            a[row, :] = _to_annual_prob(a[row, :], dt)
        out[lkey] = a
    return out


def _convert_calib_pars_to_annual(calib_pars, dt):
    if calib_pars is None:
        return calib_pars
    out = dict(calib_pars)
    out.pop('hiv_pars', None)  # HIV not modelled here
    for key in ('m_cross_layer', 'f_cross_layer'):
        if key in out and out[key] is not None:
            out[key] = float(_to_annual_prob(out[key], dt))
    if out.get('layer_probs') is not None:
        out['layer_probs'] = _layer_probs_to_annual(out['layer_probs'], dt)
    return out


# ---- v2 cohort_cancers analyzer (verbatim behaviour from analyzers.py@v2) ----
class cohort_cancers(hpv.Analyzer):
    def __init__(self, cohort_age=None, label=None, start=None, **kwargs):
        super().__init__(**kwargs)
        self.start = start or 2026
        self.cohort_age = cohort_age or [10, 15]
        self.label = label or f'cohort_cancers_{self.cohort_age[0]}_{self.cohort_age[1]}'

    def initialize(self, sim):
        super().initialize()
        self.si = sc.findfirst(sim.res_yearvec, self.start)
        self.years = sim.res_yearvec[self.si:]
        self.npts = len(self.years)
        self.results = np.zeros(self.npts)

    def apply(self, sim):
        if sim.yearvec[sim.t] >= self.start:
            li = np.floor(sim.yearvec[sim.t])
            idx = sc.findfirst(self.years, li)
            ppl = sim.people
            te = sim.yearvec[sim.t] - self.start
            car = [self.cohort_age[0] + te, self.cohort_age[1] + te]
            cic = (ppl.date_cancerous == sim.t) & (ppl.age >= car[0]) & (ppl.age <= car[1])
            if cic.any():
                self.results[idx] += sum(ppl.scale[hpu.true(cic)])

    @staticmethod
    def reduce(analyzers, quantiles=None):
        if quantiles is None:
            quantiles = {'low': 0.1, 'high': 0.9}
        base = analyzers[0]
        reduced = sc.dcp(base)
        raw = np.zeros(base.results.shape + (len(analyzers),))
        for a, an in enumerate(analyzers):
            raw[:, a] = an.results
        reduced.raw = raw
        sums = raw.sum(axis=0)
        reduced.cum_cancers_best = np.quantile(sums, 0.5)
        reduced.cum_cancers_low = np.quantile(sums, quantiles['low'])
        reduced.cum_cancers_high = np.quantile(sums, quantiles['high'])
        return reduced


# ---- v2 make_sim (kenya) ----
def make_sim(calib_pars=None, interventions=None, analyzers=None, seed=1, end=2100, verbose=-1):
    dt = 0.25
    pars = sc.objdict(
        n_agents=10e3, dt=dt, start=1960, end=end,
        genotypes=[16, 18, 'hi5', 'ohr'], location=LOCATION,
        ms_agent_ratio=100, verbose=verbose, rand_seed=seed,
    )
    pars.debut = dict(f=dict(dist='lognormal', par1=17, par2=4),
                      m=dict(dist='lognormal', par1=18, par2=4))
    pars.layer_probs = dict(
        m=np.array([
            [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75],
            [0, 0, 0, 0.1, 0.7, 0.8, 0.8, 0.6, 0.65, 0.3, 0.2, 0.2, 0.1, 0.07, 0.035, 0.007],
            [0, 0, 0, 0.1, 0.2, 0.71, 0.9, 0.6, 0.6, 0.45, 0.3, 0.3, 0.1, 0.1, 0.05, 0.01]]),
        c=np.array([
            [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75],
            [0, 0, 0.05, 0.2, 0.6, 0.5, 0.4, 0.35, 0.35, 0.3, 0.2, 0.2, 0.10, 0.02, 0.02, 0.02],
            [0, 0, 0.01, 0.2, 0.4, 0.5, 0.5, 0.5, 0.6, 0.5, 0.3, 0.2, 0.02, 0.02, 0.02, 0.02]]))
    pars.layer_probs = _layer_probs_to_annual(pars.layer_probs, dt)
    pars.m_partners = dict(m=dict(dist='poisson1', par1=0.01), c=dict(dist='poisson1', par1=0.2))
    pars.f_partners = dict(m=dict(dist='poisson1', par1=0.01), c=dict(dist='poisson1', par1=0.2))
    if calib_pars is not None:
        pars = sc.mergedicts(pars, _convert_calib_pars_to_annual(calib_pars, dt))
    return hpv.Sim(pars=pars, interventions=interventions or [], analyzers=analyzers or [])


# ---- v2 intervention builders (verbatim v2 API) ----
def make_st(screen_coverage=0.15, triage_coverage=0.9, treat_coverage=0.75, start_year=2020):
    age_range = [30, 50]
    lar = (age_range[1] - age_range[0]) / 2
    p = 1 - (1 - screen_coverage) ** (1 / lar)
    screen_eligible = lambda sim: np.isnan(sim.people.date_screened) | \
        (sim.t > (sim.people.date_screened + 5 / sim['dt']))
    screening = hpv.routine_screening(prob=p, eligibility=screen_eligible, start_year=start_year,
                                      product='hpv', age_range=age_range, label='screening')
    screen_positive = lambda sim: sim.get_intervention('screening').outcomes['positive']
    assign = hpv.routine_triage(start_year=start_year, prob=triage_coverage, annual_prob=False,
                                product='tx_assigner', eligibility=screen_positive, label='tx assigner')
    abl_e = lambda sim: sim.get_intervention('tx assigner').outcomes['ablation']
    abl = hpv.treat_num(prob=treat_coverage, product='ablation', eligibility=abl_e, label='ablation')
    exc_e = lambda sim: list(set(sim.get_intervention('tx assigner').outcomes['excision'].tolist() +
                                 sim.get_intervention('ablation').outcomes['unsuccessful'].tolist()))
    exc = hpv.treat_num(prob=treat_coverage, product='excision', eligibility=exc_e, label='excision')
    rad_e = lambda sim: sim.get_intervention('tx assigner').outcomes['radiation']
    rad = hpv.treat_num(prob=treat_coverage / 4, product=hpv.radiation(), eligibility=rad_e, label='radiation')
    return [screening, assign, abl, exc, rad]


def make_routine_vx(product='nonavalent', start_year=2019):
    eligibility = lambda sim: (sim.people.doses == 0)
    vx_years = np.arange(start_year, 2100 + 1)
    scaleup = [0.25, 0.33, 0.29, 0.25, 0.62, 0.79]
    vx_cov = np.concatenate([scaleup + [0.9] * (len(vx_years) - len(scaleup))])
    return [hpv.campaign_vx(prob=vx_cov, years=vx_years, product=product, age_range=(9, 10),
                            eligibility=eligibility, interpolate=False, annual_prob=False, label='Routine vx')]


def make_hpv_test():
    d = hpv.default_dx('hpv'); d.df = pd.read_csv('hpvdna.csv'); return d


def make_catchup_vx(catchup_cov=0.9, lower_age=10, upper_age=15, start_year=2026, add_tt=False, add_vx=True, product='nonavalent'):
    intvs = []
    ar = [lower_age, upper_age]
    if add_vx:
        eligibility = lambda sim: (sim.people.doses == 0)
        intvs = [hpv.campaign_vx(prob=catchup_cov, years=[start_year], product=product, age_range=ar,
                                 eligibility=eligibility, interpolate=False, annual_prob=False, label='Catchup vx')]
    if add_tt:
        primary = make_hpv_test()
        screening = hpv.campaign_screening(prob=catchup_cov, interpolate=False, annual_prob=False,
                                           years=[start_year], product=primary, age_range=ar, label='screening_older')
        txa = hpv.default_dx('tx_assigner'); txa.df = pd.read_csv('tx_assigner_faster.csv')
        sp = lambda sim: sim.get_intervention('screening_older').outcomes['positive']
        assign = hpv.campaign_triage(years=start_year, prob=1, annual_prob=False, interpolate=False,
                                     product=txa, eligibility=sp, label='tx_assigner_faster')
        abl_e = lambda sim: sim.get_intervention('tx_assigner_faster').outcomes['ablation']
        abl = hpv.treat_num(prob=0.9, product='ablation', eligibility=abl_e, label='ablation_faster')
        exc_e = lambda sim: list(set(sim.get_intervention('tx_assigner_faster').outcomes['excision'].tolist() +
                                     sim.get_intervention('ablation_faster').outcomes['unsuccessful'].tolist()))
        exc = hpv.treat_num(prob=0.9, product='excision', eligibility=exc_e, label='excision_faster')
        rad_e = lambda sim: sim.get_intervention('tx_assigner_faster').outcomes['radiation']
        rad = hpv.treat_num(prob=0.9, product=hpv.radiation(), eligibility=rad_e, label='radiation_faster')
        intvs += [screening, assign, abl, exc, rad]
    return intvs


def build_scenarios(catchup_cov):
    bg = make_st() + make_routine_vx()
    scen = sc.objdict()
    scen['Baseline'] = bg
    for hi in (20, 30, 40, 60):
        scen[f'Catch-up 10-{hi}: V'] = bg + make_catchup_vx(catchup_cov=catchup_cov, lower_age=10, upper_age=hi, add_tt=False, add_vx=True)
    scen['Catch-up 10-60: TTV'] = bg + make_catchup_vx(catchup_cov=catchup_cov, lower_age=10, upper_age=60, add_tt=True, add_vx=True)
    return scen


def process_scenario(sims):
    mres = sc.objdict()
    for b in COHORT_BANDS:
        alabel = f'cohort_cancers_{b[0]}_{b[1]}'
        alist = [s.get_analyzer(alabel) for s in sims]
        red = cohort_cancers.reduce(alist)
        mres[alabel] = float(red.cum_cancers_best)
        mres[f'{alabel}_low'] = float(red.cum_cancers_low)
        mres[f'{alabel}_high'] = float(red.cum_cancers_high)
    year = np.asarray(sims[0].results['year'])
    C = np.vstack([np.asarray(s.results['cancers']) for s in sims])
    D = np.vstack([np.asarray(s.results['cancer_deaths']) for s in sims])
    mres['year'] = year.astype(float)
    mres['cancers'] = ut._ResultTS(np.median(C, 0), np.quantile(C, 0.1, 0), np.quantile(C, 0.9, 0))
    mres['cancer_deaths'] = ut._ResultTS(np.median(D, 0), np.quantile(D, 0.1, 0), np.quantile(D, 0.9, 0))
    vax = []
    for s in sims:
        iv = s.get_intervention('Catchup vx', die=False)
        vax.append(float(iv.n_products_used.values.sum()) if iv is not None else 0.0)
    mres['vaccinations'] = np.array([np.median(vax)])
    return mres


def run_scenario_set(calib_pars, scenarios, end, n_seeds):
    md = sc.objdict()
    for name, interventions in scenarios.items():
        sims = []
        for seed in range(n_seeds):
            an = [cohort_cancers(cohort_age=list(b), start=2026) for b in COHORT_BANDS]
            sim = make_sim(calib_pars=calib_pars, interventions=sc.dcp(list(interventions)),
                           analyzers=an, seed=seed, end=end, verbose=-1)
            sim.label = f'{name}-{seed}'
            sim.run()
            sims.append(sim)
        md[name] = process_scenario(sims)
        print(f'  scenario "{name}": cancers 2025+ = {np.sum(md[name]["cancers"].values):.0f}', flush=True)
    return md


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--outdir', default='results/v2.3.1_baseline')
    parser.add_argument('--coverages', type=int, nargs='+', default=[90])
    parser.add_argument('--n-seeds', type=int, default=2)
    parser.add_argument('--end', type=int, default=2100)
    parser.add_argument('--only', nargs='+', default=None)
    args = parser.parse_args()

    T = sc.timer()
    calib_pars = sc.loadobj(f'results/{LOCATION}_pars.obj')
    mds = {}
    for cov in args.coverages:
        print(f'\n=== v2.3.1 coverage {cov}% ===', flush=True)
        scen = build_scenarios(cov / 100)
        if args.only:
            scen = sc.objdict({k: v for k, v in scen.items() if k in args.only})
        mds[cov] = run_scenario_set(calib_pars, scen, args.end, args.n_seeds)

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    ut.merge_coverage_csvs(mds, f'scens_{LOCATION}', resfolder=str(outdir),
                           location=LOCATION, year_start=2015, ts_metrics=None)
    (outdir / 'manifest.json').write_text(json.dumps({
        'hpvsim_version': hpv.__version__,
        'engine': 'hpvsim_v23_frozen @ fix-multiscale-cin-regate (patched v2.3.1)',
        'location': LOCATION, 'coverages': args.coverages, 'n_seeds': args.n_seeds,
        'config': 'n_agents=10000 dt=0.25 start=1960 ms_agent_ratio=100',
        'end': args.end, 'date': date.today().isoformat(),
    }, indent=2))
    T.toc()
    print(f'Saved v2.3.1 reference baseline to {outdir}')
