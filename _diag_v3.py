"""Reconcile v3 prevalence scaling (grow-multiscale) and measure casual-edge
median age. Runs to 2005 (endemic already stable) for speed.

  .venv-v3/Scripts/python.exe _diag_v3.py
"""
import numpy as np
import sciris as sc
import hpvsim as hpv
import starsim as ss

import run_sims as rs

assert hpv.__version__ == '3.0.0'


def main(end=2005):
    cp = dict(sc.loadobj('results/kenya_pars.obj'))
    sim = rs.make_sim(location='kenya', calib_pars=cp, debug=0, end=end, seed=0, verbose=0)
    sim.run()
    ppl = sim.people
    r = sim.results
    ti = -1

    # ---- prevalence scaling reconciliation ----
    alive_uids = ppl.alive.uids
    n_alive_sw = float(ppl.scale_flows(alive_uids))
    n_alive_plain = int(len(alive_uids))
    n_alive_result = float(np.asarray(r.n_alive)[ti])

    # union infected across genotype modules (alive only)
    auids = ppl.auids
    alive_mask = ppl.alive.values
    infected = np.zeros(len(auids), dtype=bool)
    for gk in sim.diseases.keys():
        infected |= sim.diseases[gk].infected.values
    infected &= alive_mask
    inf_uids = auids[infected]
    n_inf_sw = float(ppl.scale_flows(inf_uids))
    n_inf_plain = int(len(inf_uids))
    n_inf_result = float(np.asarray(r.hpvtotal.n_infected)[ti])

    scale = np.asarray(ppl.scale[alive_uids])
    n_fine = int((scale < 1).sum())

    print('\n===== PREVALENCE SCALING RECONCILIATION (final step) =====')
    print(f'alive: plain-count={n_alive_plain}  scale_flows={n_alive_sw:.0f}  r.n_alive(result)={n_alive_result:.0f}')
    print(f'  fine agents among alive (scale<1): {n_fine}/{n_alive_plain}  (ms_agent_ratio=100)')
    print(f'infected(any HPV): plain-count={n_inf_plain}  scale_flows={n_inf_sw:.0f}  r.hpvtotal.n_infected={n_inf_result:.0f}')
    print('\nprevalence candidates:')
    print(f'  scale_wtd n_inf / scale_wtd alive   = {n_inf_sw/n_alive_sw:.4f}   <- scale-consistent (== hpvtotal.prevalence)')
    print(f'  plain n_inf / plain alive           = {n_inf_plain/n_alive_plain:.4f}   <- unweighted, also consistent')
    print(f'  r.hpvtotal.n_infected / r.n_alive   = {n_inf_result/n_alive_result:.4f}   <- MIXED (scaled num / result denom)')
    print(f'  built-in r.hpvtotal.prevalence[-1]  = {np.asarray(r.hpvtotal.prevalence)[ti]:.4f}')

    # ---- casual-edge median age ----
    net = sim.networks['sexualnetwork'] if 'sexualnetwork' in sim.networks else sim.networks[0]
    print('\n===== NETWORK =====')
    print('layers:', net.layers)
    e = net.edges
    layer_id = np.asarray(e['layer_id'])
    p1 = np.asarray(e['p1']); p2 = np.asarray(e['p2'])
    age = ppl.age
    print('edge cols:', list(e.keys()), 'n_edges=', len(p1))
    # map layer name->id via net.layers order
    layers = list(net.layers) if hasattr(net, 'layers') else None
    for lid in np.unique(layer_id):
        m = layer_id == lid
        a1 = np.asarray(age[ss.uids(p1[m])]); a2 = np.asarray(age[ss.uids(p2[m])])
        ages = np.concatenate([a1, a2])
        name = layers[int(lid)] if layers is not None and int(lid) < len(layers) else '?'
        frac_prime = float(np.mean((ages >= 15) & (ages <= 40)))
        print(f'  layer_id={lid} ({name}): n_edges={m.sum()} median_age={np.median(ages):.1f} '
              f'mean_age={ages.mean():.1f} frac_endpoints_15-40={frac_prime:.2f}')


if __name__ == '__main__':
    main()
