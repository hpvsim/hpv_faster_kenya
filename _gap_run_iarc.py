"""GAP driver: IARC comparison, reduced to n_seeds=2 (serial inside run_scenario_set)."""
import os
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                  NUMEXPR_NUM_THREADS='1', MKL_NUM_THREADS='1')
import sciris as sc, hpvsim as hpv
import run_iarc_comparison as ri
import run_scenarios as rsc
import run_sims
import utils as ut

assert hpv.__version__ == '3.0.0', hpv.__version__
run_sims.MS_AGENT_RATIO = 3  # ms-invariant + ~30x less memory (avoids OOM)
T = sc.timer()
calib = sc.loadobj('results/kenya_pars.obj')
scen = ri.define_scenarios()
md = rsc.run_scenario_set(location='kenya', calib_pars=calib, scenarios=scen,
                          end=2100, n_seeds=1, verbose=-1)
sc.saveobj('raw_results/iarc_comparison_kenya_70.obj', md)
ut.msim_dict_to_csvs(md, 'iarc_kenya_70', resfolder='results', location='kenya',
                     coverage=70, year_start=2020, ts_metrics=['cancers'])
print('Wrote results/iarc_kenya_70_*.csv')
T.toc('iarc done')
