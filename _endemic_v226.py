"""Measure the v2.2.6 endemic HPV prevalence target (n_infected/n_alive,
2010-2019 mean) for kenya. Self-contained: inlines the main-branch (v2.2.6)
make_sim so it does NOT import the v3-migrated repo modules.

layer_probs / cross-layer are applied RAW (per-timestep) — the v2.2.6 convention
(before the issue-#13 annual-scaling change). No interventions (pure endemic).

Run from repo dir with the v2.2.6 env:
  C:/Users/ryanhu/PycharmProjects/_hpvsim226_env/Scripts/python.exe _endemic_v226.py
"""
import numpy as np
import sciris as sc
import hpvsim as hpv

assert hpv.__version__ == '2.2.6', f'expected 2.2.6, got {hpv.__version__}'

LOCATION = 'kenya'


def make_sim(calib_pars=None, seed=0, end=2020, verbose=0):
    pars = sc.objdict(
        n_agents=10e3, dt=0.25, start=1960, end=end,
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
    pars.layer_probs['m'][1] *= 1
    pars.m_partners = dict(m=dict(dist='poisson1', par1=0.01), c=dict(dist='poisson1', par1=0.2))
    pars.f_partners = dict(m=dict(dist='poisson1', par1=0.01), c=dict(dist='poisson1', par1=0.2))
    if calib_pars is not None:
        cp = dict(calib_pars)
        cp.pop('hiv_pars', None)  # HIV not modelled (match v3 apples-to-apples)
        pars = sc.mergedicts(pars, cp)
    return hpv.Sim(pars=pars, interventions=[], analyzers=[])


def main(end=2020):
    cp = sc.loadobj('results/kenya_pars.obj')
    sim = make_sim(calib_pars=cp, seed=0, end=end, verbose=0)
    sim.run()
    r = sim.results
    yrs = np.floor(np.asarray(r['year'])).astype(int)
    n_inf = np.asarray(r['n_infected'])
    n_alive = np.asarray(r['n_alive'])
    prev = n_inf / n_alive
    has_prev = 'hpv_prevalence' in r
    mask = (yrs >= 2010) & (yrs <= 2019)
    print('\nyear  n_infected   n_alive   prev(n_inf/n_alive)' + ('   results.hpv_prevalence' if has_prev else ''))
    for i, (y, ni, na, p) in enumerate(zip(yrs, n_inf, n_alive, prev)):
        tag = '*' if 2010 <= y <= 2019 else ' '
        extra = f'   {np.asarray(r["hpv_prevalence"])[i]:.4f}' if has_prev else ''
        print(f'{tag}{y}  {ni:12.0f} {na:10.0f}   {p:8.4f}{extra}')
    print(f'\n=== v2.2.6 2010-2019 mean prev (n_infected/n_alive) = {prev[mask].mean():.4f} ===')
    if has_prev:
        print(f'=== v2.2.6 2010-2019 mean results.hpv_prevalence = {np.asarray(r["hpv_prevalence"])[mask].mean():.4f} ===')


if __name__ == '__main__':
    main()
