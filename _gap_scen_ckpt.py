"""Per-scenario CHECKPOINTED scenario worker (resumable across env kills).
Each scenario's result is saved to raw_results/_scenckpt/cov<cov>/<safe>.obj
IMMEDIATELY after it finishes; already-checkpointed scenarios are skipped.

Usage: python _gap_scen_ckpt.py <coverage> <chunk_idx> <n_chunks>
"""
import os, sys, re
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                  NUMEXPR_NUM_THREADS='1', MKL_NUM_THREADS='1')
import sciris as sc
import hpvsim as hpv
import run_scenarios as rsc
import run_sims

assert hpv.__version__ == '3.0.0', hpv.__version__
# ms_agent_ratio=3 is ms-invariant for kenya (cum_cancers ratio ~0.95 vs ms=100)
# and uses ~30x less memory -> avoids the OOM kills. make_sim reads this global.
run_sims.MS_AGENT_RATIO = 3
N_SEEDS = 1  # single seed -> flat bands (2 seeds would be ~2x wall, infeasible serially)


def safe(name):
    return re.sub(r'[^A-Za-z0-9]+', '_', name).strip('_')


def build_scenarios(coverage):
    catchup_cov = coverage / 100
    scenarios = sc.objdict()
    scenarios['No interventions'] = []
    background = rsc.make_st() + rsc.make_routine_vx()
    scenarios['Baseline'] = background
    for lower_age in [10, 15, 20, 25, 30, 35, 40, 45, 50, 55]:
        for age_band in [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]:
            if lower_age + age_band > 60:
                continue
            upper_age = lower_age + age_band
            for add_vx, add_tt in [(True, False), (False, True), (True, True)]:
                scen = f'Catch-up {lower_age}-{upper_age}: ' + ('TT' if add_tt else '') + ('V' if add_vx else '')
                scenarios[scen] = background + rsc.make_catchup_vx(
                    catchup_cov=catchup_cov, lower_age=lower_age, upper_age=upper_age,
                    add_tt=add_tt, add_vx=add_vx)
    return scenarios


def main():
    coverage = int(sys.argv[1]); chunk_idx = int(sys.argv[2]); n_chunks = int(sys.argv[3])
    ckdir = f'raw_results/_scenckpt/cov{coverage}'
    os.makedirs(ckdir, exist_ok=True)
    calib = sc.loadobj('results/kenya_pars.obj')
    full = build_scenarios(coverage)
    names = list(full.keys())
    mine = [nm for i, nm in enumerate(names) if i % n_chunks == chunk_idx]
    for nm in mine:
        path = f'{ckdir}/{safe(nm)}.obj'
        if os.path.exists(path):
            continue
        sub = sc.objdict(); sub[nm] = full[nm]
        md = rsc.run_scenario_set(location='kenya', calib_pars=calib, scenarios=sub,
                                  end=2100, n_seeds=N_SEEDS, verbose=-1)
        sc.saveobj(path, dict(md[nm]))
        print(f'[cov{coverage} chunk{chunk_idx}] saved {nm}', flush=True)
    print(f'[cov{coverage} chunk{chunk_idx}] done ({len(mine)} assigned)', flush=True)


if __name__ == '__main__':
    main()
