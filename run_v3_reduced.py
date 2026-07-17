"""
Reduced-scale v3.0 scenario run for verification against the patched v2.3.1
reference (run_v2ref_reduced.py). Kenya only, a 6-scenario subset matching
compare_baselines.DEFAULT_SCENARIOS, at reduced coverage/seeds.

Writes results/v3.0_baseline/scens_kenya_{cumulative,cohort}.csv.

Run with the v3 env (from THIS repo dir, so import hpvsim resolves to 3.0.0):
  .venv-v3/Scripts/python.exe run_v3_reduced.py
"""
import argparse
import json
from datetime import date
from pathlib import Path

import sciris as sc
import hpvsim as hpv

assert hpv.__version__ == '3.0.0', f'expected 3.0.0, got {hpv.__version__} from {hpv.__file__}'

import run_scenarios as rsc
import utils as ut

LOCATION = 'kenya'


def build_scenarios(catchup_cov):
    """The 6 DEFAULT_SCENARIOS: Baseline + catch-up 10-20/30/40/60 (V) + 10-60 TTV."""
    background = rsc.make_st() + rsc.make_routine_vx()
    scen = sc.objdict()
    scen['Baseline'] = background
    for hi in (20, 30, 40, 60):
        scen[f'Catch-up 10-{hi}: V'] = background + rsc.make_catchup_vx(
            catchup_cov=catchup_cov, lower_age=10, upper_age=hi, add_tt=False, add_vx=True)
    scen['Catch-up 10-60: TTV'] = background + rsc.make_catchup_vx(
        catchup_cov=catchup_cov, lower_age=10, upper_age=60, add_tt=True, add_vx=True)
    return scen


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--outdir', default='results/v3.0_baseline')
    parser.add_argument('--coverages', type=int, nargs='+', default=[90])
    parser.add_argument('--n-seeds', type=int, default=2)
    parser.add_argument('--end', type=int, default=2100)
    parser.add_argument('--only', nargs='+', default=None)
    args = parser.parse_args()

    rsc.n_seeds = args.n_seeds
    T = sc.timer()
    calib_pars = sc.loadobj(f'results/{LOCATION}_pars.obj')

    mds = {}
    for cov in args.coverages:
        print(f'\n=== v3.0 coverage {cov}% ===', flush=True)
        scen = build_scenarios(cov / 100)
        if args.only:
            scen = sc.objdict({k: v for k, v in scen.items() if k in args.only})
        mds[cov] = rsc.run_scenario_set(location=LOCATION, calib_pars=calib_pars,
                                        scenarios=scen, end=args.end, n_seeds=args.n_seeds)

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    ut.merge_coverage_csvs(mds, f'scens_{LOCATION}', resfolder=str(outdir),
                           location=LOCATION, year_start=2015, ts_metrics=None)
    (outdir / 'manifest.json').write_text(json.dumps({
        'hpvsim_version': hpv.__version__, 'engine': 'v3.0 (starsim, grow multiscale)',
        'location': LOCATION, 'coverages': args.coverages, 'n_seeds': args.n_seeds,
        'config': 'n_agents=10000 dt=0.25 start=1960 ms_agent_ratio=100 init_seeding=exclusive',
        'end': args.end, 'date': date.today().isoformat(),
    }, indent=2))
    T.toc()
    print(f'Saved v3.0 reduced baseline to {outdir}')
