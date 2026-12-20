#!/usr/bin/env python3
"""Peak-load models for the governance control plane: closed forms + simulation.

Two burst mechanisms, each with interpretable parameters:

A. Clock-aligned automation. A fraction f of a stream with mean rate lam is
   scheduled at period boundaries (period P) and spread uniformly over a
   jitter J. Expected peak-to-average ratio in a window of length D placed at
   a burst start:
       n = floor(D/P), r = D - n*P
       PAR(D) = (1-f) + f*P/D * (n + min(r,J)/J), for D>0, 0<J<=P
B. Trigger clusters (shot noise). Triggers arrive as Poisson(nu per day);
   each releases C events spread uniformly over w seconds. During a burst
       PAR(D) = 1 + C / (lam max(D, w))   (window inside or covering the burst)
   and for counting windows D >= w the index of dispersion is
       IDC(D) = 1 + nu_s*(E[C^2]-E[C])/(lam+nu_s*E[C])*(1-w/(3D)),
       nu_s = nu / 86400. Independent uniform event offsets within each cluster.

For deterministic intensity profiles (periodic automation and a Poissonized
isolated trigger), peak-window counts are Poisson conditional on the profile.
Recurring random clusters use a separate overdispersed model. A one-second
simulation is an implementation check, not independent empirical validation.

Calibration anchors:
* f: share of "unattended" (background) API calls in CDR (energy 26 %,
  banking 55 %, full period) motivates alignment scenarios, not measured synchrony.
* Sustained regime shifts observed in data: CDR energy consent-flow
  abandonments in 2026 vs 2025, and Elhub supplier switching in the 2022/23
  price crisis vs the post-crisis median.
* Swept (labelled): P, J, cluster share q, dispatch participation, w.

Usage: python bursts.py -> data/model/{burst_closed_form,burst_simulation,burst_regime_shifts}.csv
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import model

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "model"
CAL = ROOT / "data" / "calibration"
SNAP = ROOT / "data" / "raw_sources" / "snapshots"
SEED = 20261201
DAY = 86_400
WINDOWS = (1, 60, 900)


# --------------------------------------------------------------------------- #
# Closed forms
# --------------------------------------------------------------------------- #
def par_aligned(f: float, period: float, jitter: float, window: float) -> float:
    """Maximum expected window-averaged rate / long-run mean."""
    if not (0 <= f <= 1 and 0 < jitter <= period and window > 0):
        raise ValueError("Require 0 <= f <= 1, 0 < jitter <= period, window > 0")
    n, r = divmod(window, period)
    return (1 - f) + f * period / window * (n + min(r, jitter) / jitter)

def par_cluster(lam: float, cluster: float, spread: float, window: float) -> float:
    return 1 + cluster / (lam * max(window, spread))


def idc_cluster(lam: float, nu_per_day: float, c_mean: float, c_sq_mean: float,
                spread: float = 0.0, window: float = np.inf) -> float:
    """Continuous-time IDC for Poisson background and independent clusters
    with iid uniform event offsets; valid for window >= spread."""
    if (lam < 0 or nu_per_day < 0 or c_mean < 0 or c_sq_mean < c_mean
            or spread < 0 or window <= 0 or spread > window):
        raise ValueError("Invalid cluster parameters")
    nu_s = nu_per_day / DAY
    mean_rate = lam + nu_s * c_mean
    if mean_rate <= 0:
        raise ValueError("IDC requires a positive mean event rate")
    edge = 1 - spread / (3 * window)
    return 1 + nu_s * (c_sq_mean - c_mean) * edge / mean_rate

def expected_daily_max_rate(expected_count: float, window: float, n_peak_windows: float) -> float:
    """Daily-maximum quantile proxy (not exact expected maximum); M approximates peak-window opportunities."""

    return float(stats.poisson.ppf(1 - 1 / (n_peak_windows + 1), expected_count)) / window


def poisson_p999_rate(expected_count: float, window: float) -> float:
    return float(stats.poisson.ppf(0.999, expected_count)) / window


# --------------------------------------------------------------------------- #
# Simulation (1-second bins, one day)
# --------------------------------------------------------------------------- #
def intensity_aligned(lam: float, f: float, period: int, jitter: int) -> np.ndarray:
    t = np.arange(DAY)
    lam_t = np.full(DAY, lam * (1 - f))
    lam_t += np.where((t % period) < jitter, lam * f * period / jitter, 0.0)
    return lam_t


def window_counts(counts: np.ndarray, window: int) -> np.ndarray:
    c = np.concatenate([[0], np.cumsum(counts)])
    return c[window:] - c[:-window]


def simulate_peak(lam_t: np.ndarray, window: int, rng) -> tuple[float, float]:
    counts = rng.poisson(lam_t)
    w = window_counts(counts, window)
    return float(w.max() / window), float(np.percentile(w, 99.9) / window)


def simulate_idc(lam: float, nu_per_day: float, cluster: int, spread: int, window: int, rng,
                 days: int = 20) -> float:
    """Empirical IDC of window counts with Poisson base + Poisson-arriving clusters."""

    total = np.zeros(DAY * days)
    total += rng.poisson(lam, DAY * days)
    n_trig = rng.poisson(nu_per_day * days)
    starts = rng.integers(0, DAY * days - spread, n_trig)
    for s in starts:
        offs = rng.integers(0, spread, cluster)
        np.add.at(total, s + offs, 1)
    w = window_counts(total, window)[::window]  # non-overlapping windows
    return float(w.var() / w.mean())


# --------------------------------------------------------------------------- #
# Scenarios
# --------------------------------------------------------------------------- #
def cdr_unattended_shares() -> dict:
    data = json.loads((SNAP / "cdr_quarterly_transcription.json").read_text())
    tiers = data["api_tiers_full_period"]
    out = {}
    for sector in ("energy", "banking"):
        row = dict(zip(tiers["columns"], tiers[sector]))
        total_calls = sum(row[k] for k in ("high_priority", "low_priority", "unauthenticated",
                                           "unattended", "large_payload"))
        out[sector] = row["unattended"] / total_calls
    return out


def regime_shift_multipliers() -> dict:
    """Observed sustained surges, as multipliers on the affected event class."""

    data = json.loads((SNAP / "cdr_quarterly_transcription.json").read_text())
    ab = {r["end"]: dict(zip(data["abandonments_cumulative"]["columns"], r["energy"]))
          for r in data["abandonments_cumulative"]["rows"]}
    cons = {r["end"]: dict(zip(data["consent_metrics_cumulative"]["columns"], r["energy"]))
            for r in data["consent_metrics_cumulative"]["rows"]}
    def flows(a, b):
        done = (cons[b]["new_ongoing"] + cons[b]["once_off"]) - (cons[a]["new_ongoing"] + cons[a]["once_off"])
        return (ab[b]["total"] - ab[a]["total"]) / done
    abandon_2025 = flows("2024-12-31", "2025-12-31")
    abandon_2026 = flows("2025-12-31", "2026-11-29")
    el = pd.read_csv(CAL / "elhub_monthly.csv", index_col=0)
    rate = el.switch_rate_per_household_year
    post = rate[rate.index >= "2024-01-01"].median()
    return {"cdr_energy_abandonments_per_completed_2025": abandon_2025,
            "cdr_energy_abandonments_per_completed_2026": abandon_2026,
            "cdr_abandonment_surge_multiplier": abandon_2026 / abandon_2025,
            "elhub_switch_rate_peak_month": float(rate.max()),
            "elhub_switch_rate_post_crisis_median": float(post),
            "elhub_switch_surge_multiplier": float(rate.max() / post),
            "elhub_peak_month": str(rate.idxmax())}


def headline_inputs(case: str, granularity: str = "session", k: float = 0.3) -> model.Inputs:
    t = model.calibration()
    return model.Inputs(consents_per_consumer=k, granularity=granularity, label=case,
                        **model.base_energy_inputs(t), **model.cases(t)[case])


def closed_form_table() -> pd.DataFrame:
    shares = cdr_unattended_shares()
    rows = []
    for case in model.cases(model.calibration()):
        for g in ("request", "session"):
            p = headline_inputs(case, g)
            rates = model.component_rates(p)
            lam = float(sum(rates.values())) / DAY
            consents = p.n_consumers * p.consents_per_consumer
            for f_label, f in (("energy unattended share", shares["energy"]),
                               ("banking unattended share", shares["banking"])):
                for period in (900, 3600):
                    for jitter in (1, 10, 60):
                        for win in WINDOWS:
                            par = par_aligned(f, period, jitter, win)
                            rows.append({"case": case, "granularity": g, "mechanism": "clock-aligned",
                                         "scenario": f"f={f_label}; P={period}s; J={jitter}s",
                                         "window_s": win, "mean_events_per_s": lam, "PAR": par,
                                         "expected_peak_events_per_s": lam * par,
                                         "p999_peak_events_per_s": poisson_p999_rate(lam * par * win, win)})
            for q in (0.01, 0.10):  # share of consents held by one recipient that is offboarded
                cluster = q * consents * (1 + p.revocation_fanout)
                for spread in (600, 3600):
                    for win in WINDOWS:
                        par = par_cluster(lam, cluster, spread, win)
                        rows.append({"case": case, "granularity": g, "mechanism": "mass revocation",
                                     "scenario": f"q={q}; w={spread}s; fan-out={p.revocation_fanout:g}",
                                     "window_s": win, "mean_events_per_s": lam, "PAR": par,
                                     "expected_peak_events_per_s": lam * par,
                                     "p999_peak_events_per_s": poisson_p999_rate(lam * par * win, win)})
            sites = p.n_consumers * p.der_site_fraction
            for part in (0.05, 0.20):  # share of DER sites in one dispatch programme event
                cluster = part * sites
                for spread in (60, 300):
                    for win in WINDOWS:
                        par = par_cluster(lam, cluster, spread, win)
                        rows.append({"case": case, "granularity": g, "mechanism": "synchronised dispatch",
                                     "scenario": f"participation={part}; w={spread}s",
                                     "window_s": win, "mean_events_per_s": lam, "PAR": par,
                                     "expected_peak_events_per_s": lam * par,
                                     "p999_peak_events_per_s": poisson_p999_rate(lam * par * win, win)})
    return pd.DataFrame(rows)


def simulation_check() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    lam = float(sum(model.component_rates(headline_inputs("Australia (NECF regions)")).values())) / DAY
    f = cdr_unattended_shares()["energy"]
    for period, jitter in ((900, 10), (3600, 60), (3600, 1)):
        lam_t = intensity_aligned(lam, f, period, jitter)
        for win in WINDOWS:
            expected = lam * par_aligned(f, period, jitter, win)
            sim_max, _ = simulate_peak(lam_t, win, rng)
            p999 = poisson_p999_rate(expected * win, win)
            m_win = (DAY / period) * max(1.0, jitter / win) if win < period else DAY / win
            cf_max = expected_daily_max_rate(expected * win, win, m_win)
            rows.append({"mechanism": "clock-aligned", "params": f"lam={lam:.1f}; f={f:.3f}; P={period}; J={jitter}",
                         "window_s": win, "closed_form_expected_peak": expected,
                         "closed_form_p999_peak": p999, "closed_form_daily_max": cf_max,
                         "simulated_daily_max": sim_max, "relative_gap": sim_max / cf_max - 1})
    # Single mass-revocation cluster at a known time.
    cluster, spread = 200_000, 3600
    lam_t = np.full(DAY, lam)
    lam_t[40_000:40_000 + spread] += cluster / spread
    for win in WINDOWS:
        expected = lam * par_cluster(lam, cluster, spread, win)
        sim_max, _ = simulate_peak(lam_t, win, rng)
        cf_max = expected_daily_max_rate(expected * win, win, max(1.0, spread / win))
        rows.append({"mechanism": "mass revocation", "params": f"lam={lam:.1f}; C={cluster}; w={spread}",
                     "window_s": win, "closed_form_expected_peak": expected,
                     "closed_form_p999_peak": poisson_p999_rate(expected * win, win),
                     "closed_form_daily_max": cf_max, "simulated_daily_max": sim_max,
                     "relative_gap": sim_max / cf_max - 1})
    # IDC of many small clusters.
    for nu, c, w, win in ((200, 500, 60, 900), (50, 2000, 300, 900)):
        idc_cf = idc_cluster(lam, nu, c, c * c, spread=w, window=win)
        idc_sim = simulate_idc(lam, nu, c, w, win, rng)
        rows.append({"mechanism": "cluster IDC", "params": f"lam={lam:.1f}; nu={nu}/day; C={c}; w={w}",
                     "window_s": win, "idc_closed_form": idc_cf, "idc_simulated": idc_sim,
                     "relative_gap": idc_sim / idc_cf - 1})
    return pd.DataFrame(rows)


def abandonment_storm_rates(p: model.Inputs, abandonments_per_completed: float) -> dict:
    """Replace the baseline rejected-flow component, retain API-error records,
    and recalculate volume-triggered checkpoints."""
    if abandonments_per_completed < 0:
        raise ValueError("Abandonment ratio must be nonnegative")
    rates = model.component_rates(p)
    grants = p.n_consumers * p.consents_per_consumer / p.consent_lifetime_days
    baseline_rejections = grants * p.consent_rejection_rate / (1 - p.consent_rejection_rate)
    rates["failed"] = rates["failed"] - baseline_rejections + grants * abandonments_per_completed
    core = sum(rates[c] for c in ("consent", "authz", "failed", "revocation", "der"))
    rates["checkpoint"] = np.maximum(model.actors(p) * DAY / p.checkpoint_interval_s,
                                      core / p.checkpoint_batch_max)
    return rates


def regime_shift_table() -> pd.DataFrame:
    m = regime_shift_multipliers()
    rows = []
    for case in model.cases(model.calibration()):
        for g in model.GRANULARITIES:
            p = headline_inputs(case, g)
            base = float(sum(model.component_rates(p).values()))
            # (i) Elhub-type churn surge: consent lifecycle events multiplied.
            churn = replace(p, lifecycle_events_per_consent_year=p.lifecycle_events_per_consent_year
                            * m["elhub_switch_surge_multiplier"])
            # (ii) Replace baseline rejection records with one record per
            # abandoned flow in the operationally motivated storm scenario.
            storm_rates = abandonment_storm_rates(p, m["cdr_energy_abandonments_per_completed_2026"])
            storm_total = float(sum(storm_rates.values()))
            rows.append({"case": case, "granularity": g, "baseline_events_per_s": base / DAY,
                         "churn_surge_multiplier_on_total": float(sum(model.component_rates(churn).values())) / base,
                         "abandonment_storm_multiplier_on_total": storm_total / base})
    out = pd.DataFrame(rows)
    for k, v in m.items():
        out[k] = v
    return out


def plausibility_envelope() -> pd.DataFrame:
    """Observed peak/average TPS from the CDR dashboard (per-data-holder aggregates).

    Not a calibration: the dashboard's TPS aggregation is undocumented and per holder.
    It only checks that the modelled peak-to-average ratios are not beyond burstiness
    already observed in an operating consent-gated ecosystem.
    """

    full = json.loads((SNAP / "cdr_quarterly_transcription.json").read_text())["tps_full_period"]
    snap = json.loads((SNAP / "cdr_dashboard_2026-11-29.json").read_text())["transactions_per_second_30d"]
    rows = []
    for label, block in (("2023-10-01 to 2026-11-29", full), ("30 days to 2026-11-29", snap)):
        cols = block["columns"]
        for sector in ("energy", "banking"):
            v = dict(zip(cols, block[sector]))
            rows.append({"window": label, "sector": sector, "average_tps": v["average_tps"],
                         "peak_tps": v["peak_tps"], "observed_peak_over_average": v["peak_tps"] / v["average_tps"]})
    out = pd.DataFrame(rows)
    cf = closed_form_table()
    out["modelled_max_PAR_1s_all_scenarios"] = float(cf[cf.window_s == 1].PAR.max())
    out["modelled_max_PAR_60s_all_scenarios"] = float(cf[cf.window_s == 60].PAR.max())
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cf = closed_form_table()
    cf.to_csv(OUT / "burst_closed_form.csv", index=False, float_format="%.10g")
    sim = simulation_check()
    sim.to_csv(OUT / "burst_simulation.csv", index=False, float_format="%.10g")
    reg = regime_shift_table()
    reg.to_csv(OUT / "burst_regime_shifts.csv", index=False, float_format="%.10g")
    env = plausibility_envelope()
    env.to_csv(OUT / "burst_plausibility.csv", index=False, float_format="%.10g")
    print(env.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    pd.set_option("display.width", 230)
    print(sim.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(json.dumps(regime_shift_multipliers(), indent=1))
    print(reg[["case", "granularity", "baseline_events_per_s", "churn_surge_multiplier_on_total",
               "abandonment_storm_multiplier_on_total"]].to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    view = cf[(cf.case == "Australia (NECF regions)") & (cf.granularity == "session") & (cf.window_s == 1)]
    print(view.groupby("mechanism").PAR.agg(["min", "max"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
