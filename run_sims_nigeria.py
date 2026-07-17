'''
Define an HPVsim v3 simulation for Nigeria (comparator to Kenya).

Migrated from v2 -> v3; reuses the shared v3 builders in run_sims.py
(make_network / make_genotype_pars) with Nigeria's own network calibration.
'''

import numpy as np
import sciris as sc
import hpvsim as hpv

import utils as ut  # noqa: F401
import run_sims as rs

debug = 0
do_shrink = True
do_save = True


def _nigeria_network_overrides():
    debut = dict(
        f=dict(dist='lognormal', par1=16., par2=4),
        m=dict(dist='lognormal', par1=18., par2=4),
    )
    layer_probs = dict(
        m=np.array([
            [0, 5, 10, 15,  20,  25,   30,   35,   40,  45,  50,  55,  60,  65,   70,    75],
            [0, 0,  0, 0.1, 0.1, 0.15, 0.15, 0.15, 0.2, 0.3, 0.4, 0.4, 0.2, 0.07, 0.035, 0.007],
            [0, 0,  0, 0.1, 0.1, 0.15, 0.15, 0.2,  0.2, 0.4, 0.4, 0.4, 0.2, 0.1,  0.05,  0.01],
        ]),
        c=np.array([
            [0, 5,  10,  15,  20,  25,  30,  35,  40,  45,  50,  55,  60,   65,   70,   75],
            [0, 0,  0.2, 0.4, 0.4, 0.4, 0.4, 0.4, 0.7, 0.7, 0.6, 0.2, 0.10, 0.02, 0.02, 0.02],
            [0, 0,  0.2, 0.4, 0.4, 0.4, 0.4, 0.4, 0.5, 0.6, 0.5, 0.2, 0.02, 0.02, 0.02, 0.02],
        ]),
    )
    m_partners = dict(m=dict(dist='poisson1', par1=0.01), c=dict(dist='poisson1', par1=0.2))
    f_partners = dict(m=dict(dist='poisson1', par1=0.01), c=dict(dist='poisson1', par1=0.2))
    return dict(debut=debut, layer_probs=layer_probs,
                m_partners=m_partners, f_partners=f_partners)


def make_sim(location='nigeria', calib_pars=None, debug=0, verbose=-1,
             interventions=None, analyzers=None, datafile=None, seed=1, end=2020):
    n_agents = [20e3, 1e3][debug]
    dt       = [0.25, 1.0][debug]
    start    = [1960, 1980][debug]

    net = rs.make_network(location=location, calib_pars=calib_pars, dt=dt,
                          overrides=_nigeria_network_overrides())
    gpars = rs.make_genotype_pars(calib_pars)

    sim = hpv.Sim(
        location=location, genotypes=rs.GENOTYPES, genotype_pars=gpars,
        n_agents=n_agents, start=start, stop=end, dt=dt,
        ms_agent_ratio=rs.MS_AGENT_RATIO, init_seeding='exclusive',
        networks=[net], interventions=interventions or [],
        analyzers=analyzers or [], rand_seed=seed, verbose=verbose)
    return sim


def run_sim(calib_pars=None, analyzers=None, debug=debug, datafile=None, seed=1,
            verbose=.1, do_shrink=do_shrink, do_save=do_save, end=2020):
    sim = make_sim(location='nigeria', calib_pars=calib_pars, debug=debug,
                   analyzers=analyzers, seed=seed, end=end, verbose=verbose)
    sim.label = f'Nigeria-{seed}'
    sim.run()
    if do_shrink:
        sim.shrink()
    if do_save:
        sim.save('raw_results/nigeria.sim')
    return sim


if __name__ == '__main__':
    assert hpv.__version__ == '3.0.0', f'expected 3.0.0, got {hpv.__version__}'
    T = sc.timer()
    calib_pars = sc.loadobj('results/nigeria_pars.obj')
    analyzers = [hpv.age_causal_infection(start=2020)]
    sim = run_sim(calib_pars=calib_pars, do_save=False, do_shrink=False,
                  analyzers=analyzers, end=2100)
    sc.saveobj('raw_results/sim_nigeria.sim', sim)
    df = ut.get_age_causal_df(sim)
    ut.age_causal_df_to_csv(df, 'results/age_causal_nigeria.csv')
    T.toc('Done')
