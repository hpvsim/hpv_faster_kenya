"""GAP driver: coverage-sweep chunk worker (n_seeds=1). Mirrors run_coverage_sweep.
Usage: python _gap_covsweep_worker.py <chunk_idx> <n_chunks>
Saves raw_results/_gap_covsweep_chunk_<idx>.obj = {scen_name: mres}."""
import os, sys
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                  NUMEXPR_NUM_THREADS='1', MKL_NUM_THREADS='1')
import sciris as sc, hpvsim as hpv
import run_scenarios as rsc
import run_sims
from run_scenarios import make_st, make_routine_vx, make_catchup_vx

assert hpv.__version__ == '3.0.0', hpv.__version__
run_sims.MS_AGENT_RATIO = 3  # ms-invariant + ~30x less memory (avoids OOM)
LOWER = 10
UPPER_AGES = [30, 40]  # reduced from [30,35,40,45] for tractability
COVERAGE_PCTS = [10, 20, 30, 40, 50, 60, 70, 80, 90]


def build():
    background = make_st() + make_routine_vx()
    scenarios = sc.objdict()
    scenarios['Baseline'] = background
    for ua in UPPER_AGES:
        for cov_pct in COVERAGE_PCTS:
            cov = cov_pct / 100
            scenarios[f'Catch-up {LOWER}-{ua} {cov_pct}%'] = background + make_catchup_vx(
                catchup_cov=cov, lower_age=LOWER, upper_age=ua, add_tt=True, add_vx=True)
    return scenarios


def main():
    idx = int(sys.argv[1]); n = int(sys.argv[2])
    calib = sc.loadobj('results/kenya_pars.obj')
    full = build()
    names = list(full.keys())
    mine = [nm for i, nm in enumerate(names) if i % n == idx]
    sub = sc.objdict()
    for nm in mine:
        sub[nm] = full[nm]
    print(f'[covsweep chunk {idx}] {len(sub)} scenarios: {mine}', flush=True)
    md = rsc.run_scenario_set(location='kenya', calib_pars=calib, scenarios=sub,
                              end=2100, n_seeds=1, verbose=-1)
    sc.saveobj(f'raw_results/_gap_covsweep_chunk_{idx}.obj', dict(md))
    print(f'covsweep chunk {idx} done', flush=True)


if __name__ == '__main__':
    main()
