#!/usr/bin/env python3
"""Uncertainty propagation and variance decomposition for the v2 workload model.

1. Monte Carlo: every uncertain input is drawn from its calibrated
   distribution (``parameter_calibration.csv``) or, for swept inputs, from a
   declared log-uniform range. Output: p5/p50/p95 of mean load and storage per
   case x adoption x granularity.
2. Closed-form variance decomposition: the model is a sum of products, and its
   dominant terms are multiplicative, so to first order
       ln W ~ sum_i eps_i ln X_i   =>   S_i ~ (eps_i s_i)^2 / sum_j (eps_j s_j)^2,
   with eps_i the elasticity of W at the median and s_i = sd(ln X_i).
3. Numerical check: Saltelli (2010) first-order and Jansen total-effect Sobol
   estimators on the exact model (ln W), from the same distributions.
4. Lever vs. uncertainty: the spread caused by input uncertainty (p95/p5) is
   compared with the spread caused by design levers (granularity) and adoption.

Usage: python uq.py   -> data/model/{uq_summary,sobol_indices,lever_vs_uncertainty}.csv
"""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import model
import schemas

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "model"
SEED = 20261130
N_MC = 100_000
N_SOBOL = 2 ** 14

# Inputs drawn from calibration rows: field -> (parameter, context or None for case-specific)
CALIBRATED = {
    "requests_per_consent_day": ("access_requests_per_authorisation_day", "CDR energy"),
    "calls_per_session": ("calls_per_session", "CDR energy"),
    "consent_lifetime_days": ("consent_mean_lifetime", "CDR energy"),
    "lifecycle_events_per_consent_year": ("consent_lifecycle_events_per_consent_year", "CDR energy"),
    "revocation_share": ("revocation_share_of_consent_endings", "CDR energy"),
    "server_error_rate": ("server_side_error_rate", "CDR energy"),
    "consent_rejection_rate": ("consent_flow_rejected_authorisation_rate", "CDR energy"),
}
CASE_REGISTRATION = {"Australia (NECF regions)": "Australia DER Register",
                     "California": "California residential PV", "Norway": "Norway prosumer metering points"}
CASE_TENANCY = {"Australia (NECF regions)": ("tenancy_change_rate_owner_adjusted", "Australia"),
                "California": ("tenancy_change_rate_owner_occupied", "United States"),
                "Norway": ("tenancy_change_rate_owner_adjusted", "Norway")}
# Swept inputs: declared ranges (log-uniform unless noted). Labelled as swept in outputs.
SWEPT = {
    "der_firmware_per_year": ("loguniform", 0.5, 4.0),
    "der_settings_per_year": ("loguniform", 0.25, 4.0),
    "der_programme_per_year": ("loguniform", 0.05, 1.0),
    "key_rotation_days": ("loguniform", 30.0, 365.0),
    "policy_updates_per_month": ("loguniform", 0.25, 4.0),
    "dispute_fraction": ("loguniform", 1e-4, 1e-2),
    "retry_factor": ("uniform", 0.0, 1.0),
}
STRUCTURAL_REL = 0.10  # +/-10% (90%) lognormal on case DER site fraction and devices per site


def _dist(kind: str, params: dict | tuple):
    if kind == "lognormal":
        return stats.lognorm(s=params["sigma"], scale=np.exp(params["mu"]))
    if kind == "beta":
        return stats.beta(params["a"], params["b"])
    if kind == "normal":
        return stats.norm(params["mu"], params["sigma"])
    if kind == "loguniform":
        return stats.loguniform(params[0], params[1])
    if kind == "uniform":
        return stats.uniform(params[0], params[1] - params[0])
    raise ValueError(kind)


def input_distributions(case: str, spec: dict, table: pd.DataFrame) -> dict:
    d = {}
    for f, (par, ctx) in CALIBRATED.items():
        row = table[(table.parameter == par) & (table.context == ctx)].iloc[0]
        d[f] = (_dist(row.distribution, json.loads(row.dist_params)), "calibrated")
    row = table[(table.parameter == "der_net_registration_rate")
                & (table.context == CASE_REGISTRATION[case])].iloc[0]
    d["der_registration_per_year"] = (_dist(row.distribution, json.loads(row.dist_params)), "calibrated")
    for f, (kind, lo, hi) in SWEPT.items():
        d[f] = (_dist(kind, (lo, hi)), "swept")
    par, ctx = CASE_TENANCY[case]
    row = table[(table.parameter == par) & (table.context == ctx)].iloc[0]
    d["tenancy_change_per_site_year"] = (_dist(row.distribution, json.loads(row.dist_params)), "calibrated")
    sig = STRUCTURAL_REL / stats.norm.ppf(0.95)
    for f in ("der_site_fraction", "devices_per_site"):
        d[f] = (stats.lognorm(s=sig, scale=spec[f]), "structural +/-10%")
    return d


def base_inputs(case: str, spec: dict, table: pd.DataFrame, k: float, g: str) -> model.Inputs:
    return model.Inputs(consents_per_consumer=k, granularity=g, label=case,
                        **model.base_energy_inputs(table), **spec)


def evaluate(base: model.Inputs, samples: dict[str, np.ndarray]) -> np.ndarray:
    """Total events/day for a matrix of sampled inputs (vectorised)."""

    p = replace(base, **samples)
    rates = model.component_rates(p)
    return sum(rates.values())


def rho_s_correlation() -> float:
    """Pearson correlation of ln(requests per consent) and ln(calls per session), CDR energy, all quarters."""

    q = pd.read_csv(ROOT / "data" / "calibration" / "cdr_quarterly.csv").dropna(subset=["active_mean"])
    g = q[q.sector == "energy"]
    return float(np.corrcoef(np.log(g.requests_per_authorisation_day), np.log(g.calls_per_session))[0, 1])


RHO_S_CORR = None  # filled lazily; None -> estimate from data, 0.0 -> independence (sensitivity check)


def sample(dists: dict, u: np.ndarray, corr: float | None = None) -> dict[str, np.ndarray]:
    names = list(dists)
    u = np.clip(u, 1e-12, 1 - 1e-12).copy()
    # Gaussian copula between rho and s (observed to be negatively correlated in CDR energy data).
    r = rho_s_correlation() if corr is None else corr
    if r and "requests_per_consent_day" in names and "calls_per_session" in names:
        i, j = names.index("requests_per_consent_day"), names.index("calls_per_session")
        z1, z2 = stats.norm.ppf(u[:, i]), stats.norm.ppf(u[:, j])
        u[:, j] = np.clip(stats.norm.cdf(r * z1 + np.sqrt(1 - r * r) * z2), 1e-12, 1 - 1e-12)
    out = {n: dists[n][0].ppf(u[:, i]) for i, n in enumerate(names)}
    # Fractions must stay below 1 for the model's validity checks.
    for n in ("der_site_fraction", "server_error_rate", "consent_rejection_rate", "revocation_share"):
        if n in out:
            out[n] = np.minimum(out[n], 0.999)
    return out


def monte_carlo(table: pd.DataFrame, sizes: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for case, spec in model.cases(table).items():
        dists = input_distributions(case, spec, table)
        u = rng.random((N_MC, len(dists)))
        draws = sample(dists, u)
        draws_indep = sample(dists, u, corr=0.0)
        for adoption, k in model.ADOPTION.items():
            for g in model.GRANULARITIES:
                base = base_inputs(case, spec, table, k, g)
                p = replace(base, **draws)
                rates = model.component_rates(p)
                total = sum(rates.values())
                eps = total / model.SECONDS_PER_DAY
                gb = sum(rates[c] * float(sizes.loc[model.RECORD_CLASS[c], "bytes_protobuf"])
                         for c in model.CLASSES) * 365 / 1e9
                point = model.summarise(base)["mean_events_per_s"]
                eps_ind = sum(model.component_rates(replace(base, **draws_indep)).values()) / model.SECONDS_PER_DAY
                qi = np.percentile(eps_ind, [5, 95])
                q = np.percentile(eps, [5, 50, 95])
                qg = np.percentile(gb, [5, 50, 95])
                rows.append({"case": case, "adoption": adoption, "K": k, "granularity": g,
                             "point_events_per_s": point, "p5_events_per_s": q[0],
                             "p50_events_per_s": q[1], "p95_events_per_s": q[2],
                             "p95_over_p5": q[2] / q[0], "p95_over_p5_if_independent": qi[1] / qi[0],
                             "rho_s_correlation": rho_s_correlation(), "p5_gb_year_protobuf": qg[0],
                             "p50_gb_year_protobuf": qg[1], "p95_gb_year_protobuf": qg[2]})
    return pd.DataFrame(rows)


def elasticities(base: model.Inputs, names: list[str], medians: dict, h: float = 1e-4) -> dict:
    """Central-difference elasticities d ln W / d ln x at the input medians."""

    at = replace(base, **medians)
    out = {}
    for n in names:
        x = medians[n]
        up = evaluate(at, {n: x * np.exp(h)})
        dn = evaluate(at, {n: x * np.exp(-h)})
        out[n] = float((np.log(up) - np.log(dn)) / (2 * h))
    return out


def sobol(table: pd.DataFrame, case: str, k: float, g: str) -> pd.DataFrame:
    spec = model.cases(table)[case]
    dists = input_distributions(case, spec, table)
    names = list(dists)
    base = base_inputs(case, spec, table, k, g)
    rng = np.random.default_rng(SEED + 1)
    a, b = rng.random((N_SOBOL, len(names))), rng.random((N_SOBOL, len(names)))
    # Sobol estimators assume independent inputs, so the copula is switched off here (corr=0).
    fa = np.log(evaluate(base, sample(dists, a, corr=0.0)))
    fb = np.log(evaluate(base, sample(dists, b, corr=0.0)))
    centre = np.mean(np.concatenate([fa, fb]))  # centring removes the large ln W offset (variance reduction)
    fa, fb = fa - centre, fb - centre
    var = np.var(np.concatenate([fa, fb]))
    medians = {n: float(dists[n][0].ppf(0.5)) for n in names}
    eps = elasticities(base, names, medians)
    u = np.random.default_rng(SEED + 2).random(200_000)
    log_sd = {n: float(np.std(np.log(np.maximum(dists[n][0].ppf(np.clip(u, 1e-12, 1 - 1e-12)), 1e-300))))
              for n in names}
    denom = sum((eps[n] * log_sd[n]) ** 2 for n in names)
    rows = []
    for i, n in enumerate(names):
        abi = a.copy()
        abi[:, i] = b[:, i]
        fabi = np.log(evaluate(base, sample(dists, abi, corr=0.0))) - centre
        s1 = float(np.mean(fb * (fabi - fa)) / var)          # Saltelli 2010
        st = float(np.mean((fa - fabi) ** 2) / (2 * var))    # Jansen 1999
        boot = np.random.default_rng(SEED + 10 + i).integers(0, N_SOBOL, (200, N_SOBOL))
        s1_b = [np.mean(fb[j] * (fabi[j] - fa[j])) / np.var(np.concatenate([fa[j], fb[j]])) for j in boot]
        st_b = [np.mean((fa[j] - fabi[j]) ** 2) / (2 * np.var(np.concatenate([fa[j], fb[j]]))) for j in boot]
        rows.append({"case": case, "K": k, "granularity": g, "input": n, "source": dists[n][1],
                     "elasticity_at_median": eps[n], "sd_log_input": log_sd[n],
                     "S1_closed_form": (eps[n] * log_sd[n]) ** 2 / denom,
                     "S1_numerical": s1, "S1_ci95": float(1.96 * np.std(s1_b)),
                     "ST_numerical": st, "ST_ci95": float(1.96 * np.std(st_b))})
    out = pd.DataFrame(rows).sort_values("ST_numerical", ascending=False)
    out["var_lnW"] = var
    return out


def lever_vs_uncertainty(mc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (case, adoption), g in mc.groupby(["case", "adoption"]):
        by = g.set_index("granularity")
        rows.append({"case": case, "adoption": adoption,
                     "uncertainty_p95_over_p5_session": by.loc["session", "p95_over_p5"],
                     "granularity_range_request_over_consent":
                         by.loc["request", "p50_events_per_s"] / by.loc["consent", "p50_events_per_s"],
                     "granularity_range_session_over_consent":
                         by.loc["session", "p50_events_per_s"] / by.loc["consent", "p50_events_per_s"]})
    out = pd.DataFrame(rows)
    adopt = (mc[mc.granularity == "session"].groupby("case").p50_events_per_s.agg(["max", "min"]))
    out["adoption_range_session"] = out.case.map(adopt["max"] / adopt["min"])
    return out


FANOUT_LEVER = (1.0, 3.0, 10.0)  # revocation fan-out is an architectural choice, reported as a lever


def fanout_lever(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for case, spec in model.cases(table).items():
        for g in model.GRANULARITIES:
            base = base_inputs(case, spec, table, 0.3, g)
            vals = {f: model.summarise(replace(base, revocation_fanout=f))["mean_events_per_s"] for f in FANOUT_LEVER}
            rows.append({"case": case, "granularity": g, "K": 0.3,
                         **{f"events_per_s_fanout_{int(f)}": v for f, v in vals.items()},
                         "fanout_range_10_over_1": vals[10.0] / vals[1.0]})
    return pd.DataFrame(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    table = model.calibration()
    sizes = schemas.record_sizes().set_index("event_class")
    mc = monte_carlo(table, sizes)
    mc.to_csv(OUT / "uq_summary.csv", index=False, float_format="%.10g")
    sob = pd.concat([sobol(table, c, 0.3, g) for c in model.cases(table) for g in ("session", "consent")])
    sob.to_csv(OUT / "sobol_indices.csv", index=False, float_format="%.10g")
    lev = lever_vs_uncertainty(mc)
    lev.to_csv(OUT / "lever_vs_uncertainty.csv", index=False, float_format="%.10g")
    fan = fanout_lever(table)
    fan.to_csv(OUT / "fanout_lever.csv", index=False, float_format="%.10g")
    print(fan.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    pd.set_option("display.width", 230)
    print(mc[mc.adoption.str.startswith("mature")][["case", "granularity", "point_events_per_s",
          "p5_events_per_s", "p50_events_per_s", "p95_events_per_s", "p95_over_p5"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    for (c, g), s in sob.groupby(["case", "granularity"]):
        print(f"\n{c} / {g}: var(lnW)={s.var_lnW.iloc[0]:.4f}")
        print(s.head(5)[["input", "source", "elasticity_at_median", "S1_closed_form", "S1_numerical",
                         "S1_ci95", "ST_numerical", "ST_ci95"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print()
    print(lev.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
