"""
Custom analyzers, migrated from HPVsim v2 -> v3 (Starsim).

Key migration points:
  * base class hpv.Analyzer -> ss.Analyzer
  * initialize(sim) -> init_pre(sim); apply(sim) -> step(); no sim arg on step
  * sim.res_yearvec / sim.yearvec[sim.t] -> sim.timevec[sim.ti].years
  * person-level ppl.date_cancerous is gone; cancer is per-genotype on the HPV
    disease modules -> detect new cancers via ((m.ti_cancerous == ti) & m.cancerous)
  * agent weighting by people.scale is REQUIRED on the grow-multiscale engine
    (extra cancers are real fine agents with scale = 1/ms_agent_ratio); raw
    counts over agents are wrong at ms_agent_ratio > 1.
"""

import numpy as np
import pandas as pd
import sciris as sc
import starsim as ss
import matplotlib.pyplot as plt


def _hpv_modules(sim):
    from hpvsim.hpv import HPV
    return [d for d in sim.diseases.values() if isinstance(d, HPV)]


def _new_cancer_uids(hpv_modules, ti):
    """Union (person-level) of agents whose cancer onset is this timestep."""
    uid_set = None
    for m in hpv_modules:
        u = ((m.ti_cancerous == ti) & m.cancerous).uids
        uid_set = set(u.tolist()) if uid_set is None else (uid_set | set(u.tolist()))
    return np.array(sorted(uid_set), dtype=int) if uid_set else np.array([], dtype=int)


class cohort_cancers(ss.Analyzer):
    """Scale-weighted cervical cancers within a cohort whose age band advances
    with calendar time (tracks the same women as they age).
    """

    def __init__(self, cohort_age=None, label=None, start=None, name=None, **kwargs):
        self.start = start or 2026
        self.cohort_age = cohort_age or [10, 15]
        self.label = label or f'cohort_cancers_{self.cohort_age[0]}_{self.cohort_age[1]}'
        # name is how the analyzer is looked up (sim.analyzers[name]); v3
        # has no sim.get_analyzer, so name must be the label string.
        if name is None:
            name = self.label
        super().__init__(name=name, label=self.label, **kwargs)
        self.years = None
        self.cohort_results = None  # 'results' is a locked ss.Module attribute
        self.hpv_modules = None

    def init_pre(self, sim):
        super().init_pre(sim)
        self.hpv_modules = _hpv_modules(sim)
        years = np.floor(np.asarray(sim.timevec.years)).astype(int)
        self.year_grid = np.arange(int(self.start), years.max() + 1)
        self.npts = len(self.year_grid)
        self.years = self.year_grid.astype(float)
        self.cohort_results = np.zeros(self.npts)

    def step(self):
        sim = self.sim
        cur_year = float(sim.timevec[sim.ti].years)
        if cur_year < self.start:
            return
        li = int(np.floor(cur_year))
        idx = sc.findfirst(self.year_grid, li)

        time_elapsed = cur_year - self.start
        lo = self.cohort_age[0] + time_elapsed
        hi = self.cohort_age[1] + time_elapsed

        new = _new_cancer_uids(self.hpv_modules, sim.ti)
        if len(new):
            ppl = sim.people
            age = np.asarray(ppl.age[ss.uids(new)])
            band = (age >= lo) & (age <= hi)
            if band.any():
                sel = ss.uids(new[band])
                self.cohort_results[idx] += float(np.asarray(ppl.scale[sel]).sum())

    @staticmethod
    def reduce(analyzers, use_mean=False, quantiles=None):
        if quantiles is None:
            quantiles = {'low': 0.1, 'high': 0.9}
        if not isinstance(quantiles, dict):
            quantiles = {'low': float(quantiles[0]), 'high': float(quantiles[1])}

        base_analyzer = analyzers[0]
        reduced = sc.dcp(base_analyzer)
        ashape = base_analyzer.cohort_results.shape
        raw = np.zeros(ashape + (len(analyzers),))
        for a, analyzer in enumerate(analyzers):
            raw[:, a] = analyzer.cohort_results

        reduced.raw = raw
        reduced.cohort_results = np.quantile(raw, q=0.5, axis=-1)
        reduced.low = np.quantile(raw, q=quantiles['low'], axis=-1)
        reduced.high = np.quantile(raw, q=quantiles['high'], axis=-1)

        sums = raw.sum(axis=0)
        reduced.cum_cancers_best = np.quantile(sums, q=0.5)
        reduced.cum_cancers_low = np.quantile(sums, q=quantiles['low'])
        reduced.cum_cancers_high = np.quantile(sums, q=quantiles['high'])
        return reduced


class person_years(ss.Analyzer):
    """Person-years at risk for cervical cancer, weighted by people.scale."""

    def __init__(self, start_year=2025, end_year=2100, min_age=15, max_age=85, sex='f', **kwargs):
        super().__init__(**kwargs)
        self.start_year = start_year
        self.end_year = end_year
        self.min_age = min_age
        self.max_age = max_age
        self.sex = sex
        self.person_years = 0
        self.annual_pys = {}

    def init_pre(self, sim):
        super().init_pre(sim)
        self.person_years = 0
        self.annual_pys = {y: 0 for y in range(self.start_year, self.end_year + 1)}

    def step(self):
        sim = self.sim
        cur_year = float(sim.timevec[sim.ti].years)
        if not (self.start_year <= cur_year <= self.end_year):
            return
        ppl = sim.people
        alive = ppl.alive.asnew()
        if self.sex == 'f':
            cond = alive & ppl.female
        else:
            cond = alive
        cond = cond & (ppl.age >= self.min_age) & (ppl.age <= self.max_age)
        uids = cond.uids
        dt = float(sim.t.dt)
        pys = float(np.asarray(ppl.scale[uids]).sum()) * dt
        self.person_years += pys
        yk = int(np.floor(cur_year))
        if yk in self.annual_pys:
            self.annual_pys[yk] += pys

    def finalize(self):
        super().finalize()
        self.total_person_years = self.person_years
        span = (self.end_year - self.start_year + 1)
        self.average_annual_population = self.person_years / span

    def to_json(self):
        return {
            'total_person_years': getattr(self, 'total_person_years', self.person_years),
            'annual_person_years': self.annual_pys,
            'parameters': dict(start_year=self.start_year, end_year=self.end_year,
                               min_age=self.min_age, max_age=self.max_age, sex=self.sex),
        }


class vx_potential(ss.Analyzer):
    """Capture HPV exposure / disease / partner status by age cohort at a timepoint.

    Migrated to v3: infection/disease status is read from the per-genotype HPV
    modules (module.infected / module.cin / module.cancerous), not from a
    per-person people.* array. Counts are scale-weighted.
    """

    def __init__(self, timepoint=2025, cohort_edges=None, **kwargs):
        super().__init__(**kwargs)
        self.timepoint = timepoint
        self.cohort_edges = cohort_edges or ([0, 10, 15] + list(range(20, 65, 5)))
        self.cohort_labels = [f'{self.cohort_edges[i]}-{self.cohort_edges[i+1]}'
                              for i in range(len(self.cohort_edges) - 1)]
        self.captured = False
        self.cohort_status = {}
        self.summary_df = None

    def init_pre(self, sim):
        super().init_pre(sim)
        self.hpv_modules = _hpv_modules(sim)

    def step(self):
        sim = self.sim
        if not self.captured and float(sim.timevec[sim.ti].years) >= self.timepoint:
            self._capture(sim)
            self.captured = True

    def _any_state(self, sim, attr):
        """Boolean over agents: True if any HPV module has `attr` set."""
        n = len(sim.people)
        out = np.zeros(n, dtype=bool)
        for m in self.hpv_modules:
            arr = getattr(m, attr)
            out |= np.asarray(arr.asnew().values if hasattr(arr, 'asnew') else arr, dtype=bool)
        return out

    def _capture(self, sim):
        ppl = sim.people
        alive = np.asarray(ppl.alive.values, dtype=bool)
        female = np.asarray(ppl.female.values, dtype=bool)
        age = np.asarray(ppl.age.values, dtype=float)
        scale = np.asarray(ppl.scale.values, dtype=float)
        target = alive & female

        infected = self._any_state(sim, 'infected')
        cin = self._any_state(sim, 'cin') if hasattr(self.hpv_modules[0], 'cin') else np.zeros_like(alive)
        cancer = self._any_state(sim, 'cancerous')

        for i, lbl in enumerate(self.cohort_labels):
            lo, hi = self.cohort_edges[i], self.cohort_edges[i + 1]
            m = target & (age >= lo) & (age < hi)
            ntot = float(scale[m].sum())
            self.cohort_status[lbl] = {
                'n_total': ntot,
                'n_currently_infected': float(scale[m & infected].sum()),
                'n_cin': float(scale[m & cin].sum()),
                'n_cancerous': float(scale[m & cancer].sum()),
                'n_never_infected': float(scale[m & ~infected].sum()),
            }

    def finalize(self):
        super().finalize()
        rows = []
        for lbl in self.cohort_labels:
            res = self.cohort_status.get(lbl)
            if not res or res['n_total'] <= 0:
                continue
            nt = res['n_total']
            rows.append({
                'cohort': lbl, 'n_total': nt,
                'pct_never_infected': 100 * res['n_never_infected'] / nt,
                'pct_currently_infected': 100 * res['n_currently_infected'] / nt,
                'pct_cin': 100 * res['n_cin'] / nt,
                'pct_cancerous': 100 * res['n_cancerous'] / nt,
            })
        self.summary_df = pd.DataFrame(rows)

    def to_csv(self, filename='cohort_status_summary.csv'):
        if self.summary_df is not None:
            self.summary_df.to_csv(filename, index=False)


# The AFS and prop_married analyzers below relied on v2-only People attributes
# (people.level0, people.current_partners, people.n_rships, hpvsim.utils.true).
# They are NOT on the verification path for this analysis; they are ported to
# the ss.Analyzer base class so the module imports cleanly, but their step()
# bodies would need the v3 network-partnership API to run and are left as
# best-effort stubs pending that migration.
class AFS(ss.Analyzer):
    def __init__(self, bins=None, cohort_starts=None, **kwargs):
        super().__init__(**kwargs)
        self.bins = bins if bins is not None else np.arange(12, 31, 1)
        self.cohort_starts = cohort_starts

    def step(self):
        # Requires v3 partnership-count API (n_rships equivalent); not migrated.
        return


class prop_married(ss.Analyzer):
    def __init__(self, bins=None, years=None, includelast=True, yearstride=5, binspan=5, **kwargs):
        super().__init__(**kwargs)
        self.bins = bins if bins is not None else np.arange(15, 50, binspan)
        self.years = years
        self.df = None

    def step(self):
        # Requires v3 current_partners API; not migrated.
        return
