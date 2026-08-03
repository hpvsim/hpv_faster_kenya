# Regenerating the v3 figures (hpv_faster_kenya)

Which script produces which figure for the v2→v3 review. Run from this repo dir with the v3
venv (`.venv-v3`, hpvsim 3.0.0); confirm `hpvsim.__version__ == '3.0.0'` first. All v3 drivers set
`run_sims.MS_AGENT_RATIO = 3` (validated ms-invariant vs 100 — spot-check `_ms_spotcheck.py` gives
a cum-cancers ratio ~0.95; ~30× less memory, which is what avoids the OOM kills). Run one driver at
a time in a normal foreground session.

## Scenario / coverage figures (catch-up cohorts, combined-impact, efficiency frontier, heatmaps, pct, all-coverages)
1. For each coverage C in {30,40,50,70,90}: `python _gap_scen_ckpt.py C 0 1`
   — per-scenario **checkpointed** run (resumable across interruptions); saves
   `raw_results/_scenckpt/covC/<scenario>.obj` (167 scenarios each, 1 seed).
2. `python _gap_scen_merge_ckpt.py` — merges all coverages into `results/scens_kenya_{timeseries,cumulative,cohort}.csv`. Copy those into `results/_v3gap/`.
3. Render before/after from a resfolder: `python _gap_render.py results/v2.2.6_baseline <before_dir>` and `python _gap_render.py results/_v3gap <after_dir>` (renders the CSV-driven `plot_bars` / `plot_tt_comparisons` figures). `plot_bars`/`plot_tt_comparisons` also work directly with `resfolder=results/_v3gap`.

## Age-causal + vaccine-efficacy-by-age
- `python run_sims.py` (debug=0) writes `results/age_causal_kenya.csv`; `_gap_run_vx` / `_gap_render_after.py` render `vx_efficacy_by_age_kenya.png`.

## IARC comparison (tt-vs-vax)
- `python _gap_run_iarc.py` → `results/iarc_kenya_70_*.csv` → `plot_tt_comparisons.plot_tt_comparison(coverage=70, resfolder=...)`.

## Coverage sweep
- `python _gap_covsweep_worker.py 0 2` and `... 1 2` (2 chunks), then `python _gap_covsweep_merge.py` → `results/coverage_sweep_kenya.csv` → `_gap_render.render_coverage_sweep`.

## Baseline + cohort diagnostics (baseline_sim, cohort_simplified_2025, cohort_decomposition_2025)
- These `plot_bars.py` functions are now migrated to v3. Build a no-intervention baseline sim with
  the analyzers `plot_bars.build_baseline_analyzers()` attached, run it, then call
  `plot_baseline(sim)` / `plot_cohort_simplified(sim)` / `plot_cohort_decomposition(sim)`.

Notes: v3 absolute cancer counts are ~250–800× below the v2.2.6 national-scaled baseline
(`total_pop=n_agents`); compare trends/gradients and relative (%-averted, ASR) metrics, which
reproduce cleanly. Full write-up in the review repo `hpvsim_v23_migration_review`.
