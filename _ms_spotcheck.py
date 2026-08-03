"""Spot-check: is v3 cancer output ms-invariant? Run kenya baseline (no
interventions) at ms=3 vs ms=100, 2 seeds each, SERIAL (one sim at a time so
memory stays low). Compare the scale-weighted pooled cumulative cancers.
"""
import os
import numpy as np
import sciris as sc
import run_sims as rs

cp = None
if os.path.exists('results/kenya_pars.obj'):
    cp = sc.loadobj('results/kenya_pars.obj')
    if isinstance(cp, dict):
        cp.pop('hiv_pars', None)
    print('loaded calibrated kenya_pars.obj', flush=True)
else:
    print('no kenya_pars.obj -> default pars (invariance still holds)', flush=True)

END = 2060
res = {}
for ms in [3, 100]:
    rs.MS_AGENT_RATIO = ms
    vals = []
    for seed in [0, 1]:
        sim = rs.make_sim(location='kenya', calib_pars=cp, seed=seed, end=END, verbose=0)
        sim.run()
        pooled = getattr(sim.results, 'all_hpv', None) or sim.results.hpvtotal
        cc = float(np.asarray(pooled.cum_cancers)[-1])
        # endemic HPV prevalence readout (scale-weighted infected / scale-weighted alive proxy)
        ninf = float(np.asarray(pooled.n_infected)[-1])
        naliv = float(np.asarray(sim.results.n_alive)[-1])
        vals.append(cc)
        print(f'  ms={ms:>3} seed={seed}: cum_cancers@{END}={cc:10.1f}   n_infected/n_alive={ninf/naliv:.4f}', flush=True)
    res[ms] = float(np.mean(vals))

print(flush=True)
print(f'MEAN cum_cancers@{END}:  ms=3 = {res[3]:.1f}   ms=100 = {res[100]:.1f}', flush=True)
print(f'ratio ms3/ms100 = {res[3]/res[100]:.3f}  (near 1.0 => ms-invariant central estimate)', flush=True)
