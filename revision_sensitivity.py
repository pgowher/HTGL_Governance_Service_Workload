"""Post-review sensitivity calculations (not new hardware benchmark results).

Uses the bundled calibrated inputs and the same baseline model as model.py/uq.py.
Outputs are separate from the baseline tables to distinguish scenario assumptions.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import stats

import bursts
import model
import uq

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "model"


def independent_error_rates(p: model.Inputs) -> dict:
    """One separate diagnostic record per reported API error, at every
    granularity. Retain baseline rejected-consent approximation. No additional
    retries: observed invocation counts already contain attempted calls."""
    rates = model.component_rates(p)
    consents = p.n_consumers * p.consents_per_consumer
    grants = consents / p.consent_lifetime_days
    rates["failed"] = (consents * p.requests_per_consent_day * p.server_error_rate
                       + grants * p.consent_rejection_rate / (1 - p.consent_rejection_rate))
    core = sum(rates[c] for c in ("consent", "authz", "failed", "revocation", "der"))
    rates["checkpoint"] = np.maximum(model.actors(p) * model.SECONDS_PER_DAY / p.checkpoint_interval_s,
                                      core / p.checkpoint_batch_max)
    return rates


def failure_policy_sensitivity(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for case, spec in model.cases(table).items():
        for g in model.GRANULARITIES:
            p = uq.base_inputs(case, spec, table, 0.3, g)
            baseline, alternate = model.component_rates(p), independent_error_rates(p)
            rows.append(dict(case=case, K=0.3, granularity=g,
                             baseline_events_per_s=float(sum(baseline.values())) / model.SECONDS_PER_DAY,
                             independent_error_events_per_s=float(sum(alternate.values())) / model.SECONDS_PER_DAY,
                             independent_failure_records_per_s=float(alternate["failed"]) / model.SECONDS_PER_DAY))
    result = pd.DataFrame(rows)
    for col, name in (("baseline_events_per_s", "baseline_request_over_consent"),
                      ("independent_error_events_per_s", "independent_request_over_consent")):
        d = result.pivot(index="case", columns="granularity", values=col)
        result[name] = result.case.map(d["request"] / d["consent"])
    return result


def bounded_distributions(case: str, spec: dict, table: pd.DataFrame) -> dict:
    """Replace only calibrated marginal distributions with bounded triangular
    scenarios; retain structural and swept distributions and copula handling."""
    d = uq.input_distributions(case, spec, table)
    fields = dict(uq.CALIBRATED)
    fields["der_registration_per_year"] = ("der_net_registration_rate", uq.CASE_REGISTRATION[case])
    fields["tenancy_change_per_site_year"] = uq.CASE_TENANCY[case]
    for name, (parameter, context) in fields.items():
        row = table[(table.parameter == parameter) & (table.context == context)].iloc[0]
        lo, hi, mode = map(float, (row.lower, row.upper, row.estimate))
        if not lo <= mode <= hi or hi <= lo:
            raise ValueError(f"Invalid bounded parameters: {name}, {context}")
        d[name] = (stats.triang((mode - lo) / (hi - lo), loc=lo, scale=hi - lo),
                   "bounded triangular scenario")
    return d


def distribution_sensitivity(table: pd.DataFrame, draws: int = 100_000) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(uq.SEED)
    for case, spec in model.cases(table).items():
        baseline, bounded = uq.input_distributions(case, spec, table), bounded_distributions(case, spec, table)
        u = rng.random((draws, len(baseline)))
        samples_a, samples_b = uq.sample(baseline, u), uq.sample(bounded, u)
        for g in model.GRANULARITIES:
            p = uq.base_inputs(case, spec, table, .3, g)
            a = np.percentile(uq.evaluate(p, samples_a) / model.SECONDS_PER_DAY, [5, 50, 95])
            b = np.percentile(uq.evaluate(p, samples_b) / model.SECONDS_PER_DAY, [5, 50, 95])
            rows.append(dict(case=case, K=.3, granularity=g, draws=draws,
                             baseline_p5=a[0], baseline_p50=a[1], baseline_p95=a[2],
                             baseline_p95_over_p5=a[2]/a[0],
                             triangular_p5=b[0], triangular_p50=b[1], triangular_p95=b[2],
                             triangular_p95_over_p5=b[2]/b[0]))
    return pd.DataFrame(rows)


def actor_scaling_sensitivity(table: pd.DataFrame) -> pd.DataFrame:
    case = "Australia (NECF regions)"
    p = uq.base_inputs(case, model.cases(table)[case], table, .3, "consent")
    rows = []
    calibrated_beta = p.actor_beta
    # Include the rounded 0.52 used in the revision's displayed table,
    # interval endpoints, fixed control and linear comparison.
    for n in (7_000_000, 50_000_000, 250_000_000, 450_000_000):
        for beta in (0., .40, .52, .63, 1.0):
            scenario = replace(p, n_consumers=n, actor_beta=beta)
            rows.append(dict(reference_case=case, K=.3, granularity="consent",
                             reference_population=p.consumers_ref, reference_actors=p.actors_ref,
                             consumers=n, beta=beta, calibration_beta_exact=calibrated_beta,
                             estimated_actors=float(model.actors(scenario)),
                             mean_events_per_s=float(sum(model.component_rates(scenario).values())) / model.SECONDS_PER_DAY))
    return pd.DataFrame(rows)


def aligned_boundary_checks() -> pd.DataFrame:
    rows = []
    for f in (0., .26, 1.):
        for period, jitter in ((900,10), (3600,60), (3600,1), (900,900)):
            intensity = bursts.intensity_aligned(1.0, f, period, jitter)
            for window in sorted({1,jitter,jitter+1,period-1,period,period+1,period+jitter,2*period+1}):
                analytical = bursts.par_aligned(f, period, jitter, window)
                numerical = float(bursts.window_counts(intensity, window).max() / window)
                if not np.isclose(analytical,numerical,rtol=1e-9,atol=1e-9):
                    raise AssertionError((f,period,jitter,window,analytical,numerical))
                rows.append(dict(f=f, period_s=period, jitter_s=jitter, window_s=window,
                                 analytical_PAR=analytical, numerical_PAR=numerical,
                                 abs_difference=abs(analytical-numerical)))
    return pd.DataFrame(rows)


def main() -> None:
    t = model.calibration()
    outputs = {"failure_policy_sensitivity.csv": failure_policy_sensitivity(t),
               "distribution_sensitivity.csv": distribution_sensitivity(t),
               "actor_scaling_sensitivity.csv": actor_scaling_sensitivity(t),
               "aligned_boundary_checks.csv": aligned_boundary_checks()}
    for filename, frame in outputs.items():
        frame.to_csv(OUT / filename, index=False, float_format="%.10g")
        print(filename, len(frame), "rows")


if __name__ == "__main__":
    main()
