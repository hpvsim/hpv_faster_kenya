"""
Define an HPVsim v3 simulation for Kenya, including calibration.

Migrated from HPVsim v2 -> v3 (Starsim). Key changes:
  * hpv.Sim(pars) -> hpv.Sim(**kwargs); first positional is now `location`.
  * `end=` -> `stop=`.
  * Sexual-behaviour pars (debut, layer_probs, m/f_partners, m/f_cross_layer)
    are NETWORK-level -> built via hpv.SexualNetwork(**country._network_pars(...)).
  * Disease/immunity pars (beta, imm_init, cell_imm_init, age_risk) and the
    per-genotype natural-history pars are passed via `genotype_pars=`.
  * v2's global `beta` is broadcast to every genotype (per-genotype `rel_beta`
    is preserved), matching v2's beta*rel_beta effective transmission.
  * layer_probs and the cross-layer probabilities were calibrated as
    per-timestep values; v3 (like v2.3) treats them as ANNUAL, so they are
    converted with _to_annual_prob (partner *counts* are left untouched).
"""

# Standard imports
import numpy as np
import sciris as sc
import hpvsim as hpv
import starsim as ss
from hpvsim.data import country as C
from hpvsim.hpv import get_genotype_pars

# Imports from this repository
import utils as ut  # noqa: F401  (kept for API parity / downstream imports)

# %% Settings and filepaths

debug = 0
do_shrink = True
do_save = True
save_plots = True

# Calibration settings (calibration itself is NOT run here; see note in run_calib)
keep_db = True
n_trials  = [1500, 2][debug]
n_workers = [75, 1][debug]
storage = None

GENOTYPES = [16, 18, 'hi5', 'ohr']
GENOTYPE_KEYS = ['hpv16', 'hpv18', 'hi5', 'ohr']
MS_AGENT_RATIO = 100


# %% v2.3/v3 annual-probability helpers
def _to_annual_prob(p, dt):
    """Convert a per-timestep probability to an annual probability."""
    p = np.clip(np.asarray(p, dtype=float), 0, 1 - 1e-10)
    return 1 - (1 - p) ** (1 / dt)


def _annualize_layer_probs(layer_probs, dt):
    out = {}
    for lkey, lp in layer_probs.items():
        lp_new = np.asarray(lp, dtype=float).copy()
        for row in (1, 2):
            lp_new[row, :] = _to_annual_prob(lp_new[row, :], dt)
        out[lkey] = lp_new
    return out


# %% Network construction
def _kenya_network_overrides():
    """Per-timestep-calibrated Kenya network parameters (annualized later)."""
    debut = dict(
        f=dict(dist='lognormal', par1=17, par2=4),
        m=dict(dist='lognormal', par1=18, par2=4),
    )
    layer_probs = dict(
        m=np.array([
            [0, 5, 10,  15,   20,   25,   30,   35,   40,    45,   50,   55,   60,   65,    70,    75],
            [0, 0,  0,  0.1,  0.7,  0.8,  0.8,  0.6,  0.65,  0.3,  0.2,  0.2,  0.1,  0.07,  0.035, 0.007],
            [0, 0,  0,  0.1,  0.2,  0.71, 0.9,  0.6,  0.6,   0.45, 0.3,  0.3,  0.1,  0.1,   0.05,  0.01],
        ]),
        c=np.array([
            [0, 5,  10,   15,  20,  25,  30,  35,   40,   45,  50,  55,  60,   65,   70,   75],
            [0, 0,  0.05, 0.2, 0.6, 0.5, 0.4, 0.35, 0.35, 0.3, 0.2, 0.2, 0.10, 0.02, 0.02, 0.02],
            [0, 0,  0.01, 0.2, 0.4, 0.5, 0.5, 0.5,  0.6,  0.5, 0.3, 0.2, 0.02, 0.02, 0.02, 0.02],
        ]),
    )
    m_partners = dict(m=dict(dist='poisson1', par1=0.01), c=dict(dist='poisson1', par1=0.2))
    f_partners = dict(m=dict(dist='poisson1', par1=0.01), c=dict(dist='poisson1', par1=0.2))
    return dict(debut=debut, layer_probs=layer_probs,
                m_partners=m_partners, f_partners=f_partners)


def make_network(location='kenya', calib_pars=None, dt=0.25, overrides=None):
    """Build a v3 hpv.SexualNetwork with calibrated + annualized parameters."""
    ov = overrides if overrides is not None else _kenya_network_overrides()
    ov = sc.dcp(ov)
    calib = calib_pars or {}

    # Fold in calibrated network parameters (per-timestep values).
    for key in ('m_partners', 'f_partners'):
        if key in calib and calib[key] is not None:
            ov.setdefault(key, {})
            for lk, lv in calib[key].items():
                ov[key][lk] = lv
    if 'debut' in calib and calib['debut'] is not None:
        ov['debut'] = calib['debut']

    # v2.3+/v3 treat layer_probs AND cross_layer as ANNUAL probabilities and
    # convert to per-step internally via 1-(1-p)^dt (SexualNetwork calls
    # layer_probs['f'/'m'].to_prob(dt); see hpvsim/network.py). This project's
    # values are calibrated PER-TIMESTEP (the v2.2.6 convention, before the
    # issue-#13 annual-scaling change added in v2.3), so BOTH must be annualized
    # here — otherwise the engine under-converts them (e.g. 0.7 -> 0.26/step),
    # transmission drops below R=1, and the epidemic collapses. (This matches
    # the _layer_probs_to_annual step on the v2.3-prob-conversion branch.)
    if ov.get('layer_probs') is not None:
        ov['layer_probs'] = _annualize_layer_probs(ov['layer_probs'], dt)
    m_cross = calib.get('m_cross_layer', None)
    f_cross = calib.get('f_cross_layer', None)
    if m_cross is not None:
        ov['m_cross_layer'] = float(_to_annual_prob(m_cross, dt))
    if f_cross is not None:
        ov['f_cross_layer'] = float(_to_annual_prob(f_cross, dt))

    return hpv.SexualNetwork(**C._network_pars(location, overrides=ov))


# %% Genotype-parameter construction
def _beta_mean_to_ab(mean, var):
    """Convert a v2 beta_mean(mean, variance) spec to v3 beta_dist (a, b) params.

    v2's `beta_mean` distribution is parameterized by (mean, variance); this
    matches v3's default (e.g. imm_init mean=0.35, var=0.025 -> beta_dist(2.835, 5.265)).
    Returned as a plain {'a', 'b'} dict so starsim updates the existing Dist
    in place (replacing the Dist object breaks its RNG wiring).
    """
    mean = float(mean); var = float(var)
    span = mean * (1 - mean)
    var = min(var, span * 0.999)  # guard: variance must be < mean*(1-mean)
    common = span / var - 1
    return {'a': mean * common, 'b': (1 - mean) * common}


def _dur_dist(spec):
    """Build a time-unit-aware lognormal duration from a v2 {dist, par1, par2} spec.

    v3's HPV duration dists carry ``ss.years`` TimePars (mean/std); a plain
    float loses the unit and silently truncates the duration to timesteps,
    collapsing the epidemic. So the mean/std MUST be wrapped in ss.years.
    """
    return ss.lognorm_ex(mean=ss.years(spec['par1']), std=ss.years(spec['par2']))


def make_genotype_pars(calib_pars=None):
    """Map a v2 calib_pars dict to v3 per-genotype ``genotype_pars``.

    * v2 global ``beta`` (+ per-genotype ``rel_beta``) -> the module's derived
      directional ``beta`` dict {'sexualnetwork': [beta*rel_beta*transf2m,
      beta*rel_beta*transm2f]}. rel_beta is NOT re-applied at runtime, so it is
      baked into the beta dict directly.
    * global ``imm_init`` / ``cell_imm_init`` (beta_mean) -> beta_dist {a, b}.
    * global ``age_risk`` -> per-genotype age_risk dict.
    * durations -> ss.years-wrapped lognormals.
    * ``cancer_fn`` (partial {method, transform_prob}) -> full curve dict
      rebuilt from cin_fn (form/k/x_infl/ttc).
    """
    calib = calib_pars or {}
    global_beta = calib.get('beta', None)
    base = {}
    for key in ('imm_init', 'cell_imm_init'):
        v = calib.get(key)
        if isinstance(v, dict) and 'par1' in v:
            base[key] = _beta_mean_to_ab(v['par1'], v['par2'])
    if calib.get('age_risk') is not None:
        base['age_risk'] = calib['age_risk']

    cal_gpars = calib.get('genotype_pars', {}) or {}
    gpars = {}
    for g in GENOTYPE_KEYS:
        gp = get_genotype_pars(g)  # for transf2m / transm2f directional multipliers
        cg = dict(cal_gpars.get(g, {}))
        out = sc.dcp(base)

        for dk in ('dur_precin', 'dur_cin', 'dur_cancer', 'dur_inf_male'):
            if isinstance(cg.get(dk), dict) and 'dist' in cg[dk]:
                out[dk] = _dur_dist(cg[dk])

        if 'cin_fn' in cg:
            out['cin_fn'] = dict(cg['cin_fn'])
        if isinstance(cg.get('cancer_fn'), dict):
            cf = dict(cg['cancer_fn'])
            if 'form' not in cf:
                cin = dict(cg.get('cin_fn', {}))
                cf = sc.mergedicts(
                    {'form': cin.get('form', 'logf2'), 'k': cin.get('k', 0.3),
                     'x_infl': cin.get('x_infl', 0), 'ttc': cin.get('ttc', 50),
                     'method': 'cin_integral'}, cf)
            out['cancer_fn'] = cf
        if 'sero_prob' in cg:
            out['sero_prob'] = cg['sero_prob']

        rel_beta = float(cg.get('rel_beta', 1.0))
        if global_beta is not None:
            b = float(global_beta) * rel_beta
            out['beta'] = {'sexualnetwork': [b * gp.transf2m, b * gp.transm2f]}
        gpars[g] = out
    return gpars


# %% Simulation creation
def make_sim(location='kenya', calib_pars=None, debug=0, interventions=None,
             analyzers=None, seed=1, end=2020, verbose=0.1, network_overrides=None):
    """Define parameters, analyzers, and interventions for a v3 simulation."""
    n_agents = [10e3, 1e3][debug]
    dt       = [0.25, 1.0][debug]
    start    = [1960, 1980][debug]

    net = make_network(location=location, calib_pars=calib_pars, dt=dt,
                       overrides=network_overrides)
    gpars = make_genotype_pars(calib_pars)

    sim = hpv.Sim(
        location=location,
        genotypes=GENOTYPES,
        genotype_pars=gpars,
        n_agents=n_agents,
        start=start,
        stop=end,
        dt=dt,
        ms_agent_ratio=MS_AGENT_RATIO,
        init_seeding='exclusive',
        networks=[net],
        interventions=interventions or [],
        analyzers=analyzers or [],
        rand_seed=seed,
        verbose=verbose,
    )
    return sim


# %% Simulation running
def run_sim(calib_pars=None, analyzers=None, debug=debug, seed=1, verbose=.1,
            do_shrink=do_shrink, do_save=do_save, end=2020, location='kenya'):
    sim = make_sim(location=location, debug=debug, seed=seed, analyzers=analyzers,
                   calib_pars=calib_pars, end=end, verbose=verbose)
    sim.label = f'Sim-{seed}'
    sim.run()
    if do_shrink:
        sim.shrink()
    if do_save:
        sim.save('raw_results/kenya.sim')
    return sim


# %% Calibration (NOT run in the v3 migration — reuse committed calibrated pars)
def make_calib(n_trials=None, n_workers=None, keep_db=True):
    """Kept for reference. Calibration is an Optuna search; do NOT run at scale.

    The v3 hpv.Calibration API differs from v2; if recalibration is needed,
    port this to the v3 calibration signature (see docs/tutorials/tut_calibration.qmd).
    """
    raise NotImplementedError(
        'Calibration is not run in the v3 migration; reuse results/kenya_pars.obj. '
        'See tut_calibration.qmd for the v3 Calibration API.'
    )


def run_calib(*args, **kwargs):
    raise NotImplementedError('Calibration not run in the v3 migration.')


# %% Run as a script
if __name__ == '__main__':
    assert hpv.__version__ == '3.0.0', f'expected hpvsim 3.0.0, got {hpv.__version__}'

    to_run = ['run_sim']
    location = 'kenya'
    end = 2100
    T = sc.timer()

    if 'run_sim' in to_run:
        calib_pars = sc.loadobj('results/kenya_pars.obj')
        analyzers = [hpv.age_causal_infection(start=2020)]
        sim = run_sim(calib_pars=calib_pars, do_save=False, do_shrink=False,
                      analyzers=analyzers, end=end, location=location)
        sc.saveobj('raw_results/sim_kenya.sim', sim)
        df = ut.get_age_causal_df(sim)
        ut.age_causal_df_to_csv(df, 'results/age_causal_kenya.csv')

    T.toc('Done')
