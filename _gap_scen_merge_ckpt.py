"""Build scens_kenya_* CSVs from per-scenario checkpoints (partial-tolerant).
Reads raw_results/_scenckpt/cov<cov>/*.obj for every coverage present."""
import os, glob, re, sciris as sc
import utils as ut
import _gap_scen_ckpt as ck

combined = {}
for covdir in sorted(glob.glob('raw_results/_scenckpt/cov*')):
    cov = int(re.search(r'cov(\d+)', covdir).group(1))
    names = list(ck.build_scenarios(cov).keys())
    safe2name = {ck.safe(nm): nm for nm in names}
    md = sc.objdict()
    for f in glob.glob(f'{covdir}/*.obj'):
        key = os.path.splitext(os.path.basename(f))[0]
        nm = safe2name.get(key, key)
        md[nm] = sc.objdict(sc.loadobj(f))
    if len(md):
        combined[cov] = md
        print(f'coverage {cov}: {len(md)}/{len(names)} scenarios', flush=True)

if combined:
    ut.merge_coverage_csvs(combined, 'scens_kenya', resfolder='results',
                           location='kenya', year_start=2015, ts_metrics=None)
    print('Wrote results/scens_kenya_{timeseries,cumulative,cohort}.csv')
else:
    print('No checkpoints found.')
