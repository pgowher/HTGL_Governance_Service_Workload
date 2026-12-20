#!/usr/bin/env python3
"""Stage 2 offline calibration of governance-workload parameters.

Reads only files archived by ``fetch_sources.py`` (after verifying their
SHA-256 digests) plus dated manual transcriptions in
``data/raw_sources/snapshots/``.  Writes to ``data/calibration/``:

* ``parameter_calibration.csv``: one row per (parameter, context) with an
  estimate, an interval, the basis of the interval, a fitted distribution for
  Monte Carlo use, the evidence tier and the source ids;
* ``provenance.csv``: the 12-field provenance record for every row;
* intermediate tables (``us_states.csv``, ``beta_regression.csv``,
  ``aemo_quarterly.csv``, ``obl_monthly.csv``, ``elhub_monthly.csv``,
  ``sahamati_monthly.csv``) so every number can be traced.

The CDR (Australia) inputs come from the full ACCC export when it is present
and from the dated 30-day dashboard transcription otherwise (fallback mode,
recorded in every affected row).

Usage
-----
    python calibration.py            # verify sources, calibrate, write outputs
    python calibration.py --check    # also assert invariants (used by tests)
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import sys
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import fetch_sources

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw_sources"
SNAP = RAW / "snapshots"
OUT = ROOT / "data" / "calibration"
CODE_VERSION = "calibration-v1-2026-11-30"
EXTRACTION_DATE = "2026-11-30"
Z90 = stats.norm.ppf(0.95)

US_STATES = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL",
    "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE",
    "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD",
    "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
}


class CalibrationError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# Parameter records
# --------------------------------------------------------------------------- #
@dataclass
class Param:
    parameter: str
    symbol: str
    context: str
    estimate: float
    lower: float
    upper: float
    unit: str
    interval_basis: str
    evidence_tier: str  # A energy-native, B cross-sector analogue, C structural/derived
    source_ids: list[str]
    derivation: str
    numerator: str
    denominator: str
    inclusion_rules: str
    dedup_method: str
    observation_period: str
    jurisdiction: str
    caveats: str = ""
    kind: str = "rate"  # rate | fraction | count | exponent
    distribution: str = field(default="", init=False)
    dist_params: str = field(default="", init=False)

    def __post_init__(self) -> None:
        for name in ("estimate", "lower", "upper"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise CalibrationError(f"{self.parameter}/{self.context}: non-finite {name}")
            setattr(self, name, value)
        if not self.lower <= self.estimate <= self.upper:
            raise CalibrationError(
                f"{self.parameter}/{self.context}: estimate {self.estimate} outside "
                f"[{self.lower}, {self.upper}]"
            )
        self.distribution, self.dist_params = fit_distribution(self)


def fit_distribution(p: Param) -> tuple[str, str]:
    """Parameterize scenario distributions using the reported range as a
    nominal spread reference, not exact probability bounds. Beta parameters
    use approximate moment matching; their quantiles need not match the range."""

    if p.kind == "count":
        return "point", json.dumps({"value": p.estimate})
    if p.upper - p.lower <= 0:
        return "point", json.dumps({"value": p.estimate})
    if p.kind == "fraction":
        mean = p.estimate
        sd = (p.upper - p.lower) / (2 * Z90)
        var = min(sd * sd, mean * (1 - mean) * 0.999)
        common = mean * (1 - mean) / var - 1
        return "beta", json.dumps({"a": round(mean * common, 6), "b": round((1 - mean) * common, 6)})
    if p.kind == "exponent":
        sd = (p.upper - p.lower) / (2 * Z90)
        return "normal", json.dumps({"mu": round(p.estimate, 6), "sigma": round(sd, 6)})
    if p.lower <= 0:
        raise CalibrationError(f"{p.parameter}/{p.context}: lognormal needs a positive lower bound")
    mu = math.log(p.estimate)
    sigma = max(math.log(p.upper) - mu, mu - math.log(p.lower)) / Z90
    return "lognormal", json.dumps({"mu": round(mu, 6), "sigma": round(sigma, 6)})


def poisson_interval(count: float, alpha: float = 0.10) -> tuple[float, float]:
    """Exact (Garwood) interval for a Poisson count."""

    lo = 0.0 if count == 0 else stats.chi2.ppf(alpha / 2, 2 * count) / 2
    hi = stats.chi2.ppf(1 - alpha / 2, 2 * count + 2) / 2
    return lo, hi


def manifest_digest(source_id: str, manifest: dict) -> str:
    entry = manifest["entries"].get(source_id)
    if entry:
        return entry["sha256"]
    path = SNAP / source_id
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    raise CalibrationError(f"No digest for source {source_id}")


# --------------------------------------------------------------------------- #
# CDR (Australia): full export if present, else 30-day transcription
# --------------------------------------------------------------------------- #
CDR_SNAPSHOT = "cdr_dashboard_2026-11-29.json"
CDR_EXPORT = RAW / "cdr_dashboard_export" / "cdr_get_metrics_export.csv"
CDR_QUARTERLY = SNAP / "cdr_quarterly_transcription.json"


def cdr_params() -> tuple[list[Param], str, pd.DataFrame]:
    """CDR inputs in priority order: ACCC export > quarterly transcription > 30-day snapshot."""

    if CDR_EXPORT.exists():
        raise CalibrationError(
            "CDR export found, but its parser is not written yet because the file format is "
            "unknown until the ACCC replies. Implement load_cdr_export() for the received "
            "format before calibrating."
        )
    if CDR_QUARTERLY.exists():
        return cdr_params_quarterly()
    params, mode = cdr_params_snapshot()
    return params, mode, pd.DataFrame()


def cdr_quarterly_frame() -> pd.DataFrame:
    """Quarterly flows per sector from the cumulative transcription."""

    data = json.loads(CDR_QUARTERLY.read_text(encoding="utf-8"))
    rows = []
    for block, key in (("consent_metrics_cumulative", "consent"), ("api_invocations_cumulative", "api")):
        cols = data[block]["columns"]
        for r in data[block]["rows"]:
            for sector in ("banking", "energy"):
                rows.append({"end": r["end"], "sector": sector,
                             **{f"{key}_{c}": v for c, v in zip(cols, r[sector])}})
    cum = (pd.DataFrame(rows).groupby(["sector", "end"]).first().reset_index())
    cum["end"] = pd.to_datetime(cum["end"])
    out = []
    for sector, g in cum.groupby("sector"):
        g = g.sort_values("end").reset_index(drop=True)
        start = pd.Timestamp("2023-09-30")
        prev = None
        for _, r in g.iterrows():
            days = (r.end - (start if prev is None else prev.end)).days
            flow = {c: r[c] - (0 if prev is None else prev[c]) for c in g.columns
                    if c.startswith(("consent_", "api_")) and c != "consent_active_ongoing"}
            out.append({"sector": sector, "end": r.end.date().isoformat(), "days": days,
                        "active_end": r.consent_active_ongoing,
                        "active_start": np.nan if prev is None else prev.consent_active_ongoing,
                        **flow})
            prev = r
    q = pd.DataFrame(out)
    q["active_mean"] = (q.active_start + q.active_end) / 2
    q["lifetime_days"] = q.active_mean / (q.consent_new_ongoing / q.days)
    q["lifecycle_per_consent_year"] = ((q.consent_new_ongoing + q.consent_expired + q.consent_revoked
                                        + q.consent_amended) / q.days * 365 / q.active_mean)
    q["revocation_share"] = q.consent_revoked / (q.consent_expired + q.consent_revoked)
    q["requests_per_authorisation_day"] = q.api_total_invocations / q.days / q.active_mean
    q["calls_per_session"] = q.api_total_invocations / q.api_sessions
    q["server_error_rate"] = q.api_server_side_errors / q.api_total_invocations
    flow_cols = [c for c in q.columns if c.startswith(("consent_", "api_"))]
    if (q[flow_cols] < 0).any().any():
        raise CalibrationError("Negative quarterly flow in CDR transcription")
    return q


def cdr_params_quarterly() -> tuple[list[Param], str, pd.DataFrame]:
    data = json.loads(CDR_QUARTERLY.read_text(encoding="utf-8"))
    q = cdr_quarterly_frame()
    out: list[Param] = []
    base = dict(source_ids=["cdr_quarterly_transcription.json"], jurisdiction="Australia",
                dedup_method="Data-holder self-reported Get Metrics aggregates; ACCC aggregation")
    specs = [
        ("consent_mean_lifetime", "D_c", "lifetime_days", "days",
         "Little's law per quarter: mean active ongoing / (new ongoing per day)",
         "mean of start/end active ongoing authorisations", "new ongoing authorisations per day"),
        ("consent_lifecycle_events_per_consent_year", "nu_c", "lifecycle_per_consent_year",
         "events / active consent / year",
         "(new + expired + revoked + amended) per year / mean active ongoing",
         "lifecycle events in quarter", "mean active ongoing authorisations"),
        ("revocation_share_of_consent_endings", "pi_rev", "revocation_share", "fraction",
         "revoked / (expired + revoked) per quarter", "revoked", "expired + revoked"),
        ("access_requests_per_authorisation_day", "rho", "requests_per_authorisation_day",
         "API calls / active authorisation / day",
         "API invocations per day / mean active ongoing authorisations",
         "API invocations in quarter", "mean active ongoing authorisations"),
        ("calls_per_session", "s", "calls_per_session", "API calls / session",
         "API invocations / sessions per quarter", "API invocations", "sessions"),
        ("server_side_error_rate", "eps_srv", "server_error_rate", "fraction of API calls",
         "server-side errors / API invocations per quarter", "server-side errors", "API invocations"),
    ]
    for sector, tier in (("energy", "A"), ("banking", "B")):
        g = q[q.sector == sector].dropna(subset=["active_mean"])
        last4 = g.iloc[-4:]
        period = f"{last4.end.iloc[0]} quarter to {last4.end.iloc[-1]}"
        for name, symbol, col, unit, deriv, num, den in specs:
            vals = last4[col].astype(float)
            kind = "fraction" if unit.startswith("fraction") else "rate"
            out.append(Param(
                name, symbol, f"CDR {sector}", float(vals.median()), float(vals.min()),
                float(vals.max()), unit, "Range over the last 4 quarters (quarterly transcription)",
                tier, kind=kind, derivation=deriv + "; median of last 4 quarters",
                numerator=num, denominator=den, observation_period=period,
                inclusion_rules="Ongoing authorisations; all API tiers",
                caveats="Manual dashboard transcription (B1) with sum and additivity checks; "
                        "replace with the ACCC series when received.", **base))
        # Abandonment rates per calendar period from cumulative counts.
        ab = data["abandonments_cumulative"]
        cons = {r["end"]: dict(zip(data["consent_metrics_cumulative"]["columns"], r[sector]))
                for r in data["consent_metrics_cumulative"]["rows"]}
        rates = {k: [] for k in ("rejected_authorisation", "failed_token_exchange", "total")}
        prev_a, prev_c = None, None
        for r in ab["rows"]:
            a = dict(zip(ab["columns"], r[sector]))
            c = cons[r["end"]]
            da = {k: a[k] - (prev_a[k] if prev_a else 0) for k in a}
            completed = (c["new_ongoing"] + c["once_off"]
                         - ((prev_c["new_ongoing"] + prev_c["once_off"]) if prev_c else 0))
            flows = completed + da["total"]
            for k in rates:
                rates[k].append(da[k] / flows)
            prev_a, prev_c = a, c
        for key, symbol in (("rejected_authorisation", "eps_rej"), ("failed_token_exchange", "eps_tok"),
                            ("total", "eps_abandon")):
            v = rates[key]
            out.append(Param(
                f"consent_flow_{key}_rate", symbol, f"CDR {sector}", float(v[-1]), float(min(v)),
                float(max(v)), "fraction of consent flows",
                "Range over 2023Q4-2024, 2025, 2026 YTD periods", tier, kind="fraction",
                derivation=f"{key.replace('_', ' ')} / (completed consents + all abandonments), "
                           "latest period as estimate",
                numerator=f"{key} abandonments (difference of cumulative counts)",
                denominator="completed (new ongoing + once-off) + total abandonments",
                observation_period="2023-10-01 to 2026-11-29 (three periods)",
                inclusion_rules="Consent flows reported under Get Metrics abandonment fields",
                caveats="Banking stage counts exceed its reported total; energy pre-identification "
                        "abandonments surged in 2026.", **base))
    return out, "quarterly_transcription", q


def cdr_params_snapshot() -> tuple[list[Param], str]:
    snap = json.loads((SNAP / CDR_SNAPSHOT).read_text(encoding="utf-8"))
    days = snap["window"]["days"]
    period = f"{snap['window']['start']} to {snap['window']['end']}"
    cols = snap["consent_metrics_30d"]["columns"]
    out: list[Param] = []
    base = dict(
        source_ids=[CDR_SNAPSHOT], jurisdiction="Australia", observation_period=period,
        dedup_method="Data-holder self-reported Get Metrics aggregates; ACCC aggregation",
    )
    sectors = {"energy": "A", "banking": "B"}
    invocations = {
        "energy": snap["overview"]["energy"]["api_invocations_30d"],
        "banking": snap["overview"]["all_sectors"]["api_invocations_30d"]
        - snap["overview"]["energy"]["api_invocations_30d"],
    }
    for sector, tier in sectors.items():
        c = dict(zip(cols, snap["consent_metrics_30d"][sector]))
        active, new = c["active_ongoing"], c["new_ongoing"]
        ctx = f"CDR {sector}"
        note = ("Fallback: single 30-day dashboard transcription; interval reflects Poisson "
                "sampling only and will widen when the multi-year series is available.")
        # Mean consent lifetime by Little's law, W = L / lambda.
        lo_new, hi_new = poisson_interval(new)
        out.append(Param(
            "consent_mean_lifetime", "D_c", ctx, active / (new / days),
            active / (hi_new / days), active / (lo_new / days), "days",
            "Poisson 90% on new-authorisation count", tier,
            derivation="Little's law: active ongoing / (new ongoing per day)",
            numerator=f"active ongoing authorisations = {active}",
            denominator=f"new ongoing authorisations per day = {new}/{days}",
            inclusion_rules="Ongoing authorisations only; once-off excluded",
            caveats=note + " Assumes stationarity; new < endings in this window.", **base))
        events = c["new_ongoing"] + c["expired"] + c["revoked"] + c["amended"]
        lo, hi = poisson_interval(events)
        scale = 365.0 / days / active
        out.append(Param(
            "consent_lifecycle_events_per_consent_year", "nu_c", ctx, events * scale,
            lo * scale, hi * scale, "events / active consent / year",
            "Poisson 90% on event count", tier,
            derivation="(new + expired + revoked + amended) x 365/days / active ongoing",
            numerator=f"lifecycle events in window = {events}",
            denominator=f"active ongoing authorisations = {active}",
            inclusion_rules="Ongoing authorisations; once-off grants excluded",
            caveats=note, **base))
        endings = c["expired"] + c["revoked"]
        rev_share = c["revoked"] / endings
        se = math.sqrt(rev_share * (1 - rev_share) / endings)
        out.append(Param(
            "revocation_share_of_consent_endings", "pi_rev", ctx, rev_share,
            max(rev_share - Z90 * se, 1e-6), min(rev_share + Z90 * se, 1 - 1e-6), "fraction",
            "Binomial normal-approximation 90%", tier, kind="fraction",
            derivation="revoked / (expired + revoked)",
            numerator=f"revoked = {c['revoked']}", denominator=f"expired + revoked = {endings}",
            inclusion_rules="Ongoing authorisations", caveats=note, **base))
        inv = invocations[sector]
        lo, hi = poisson_interval(inv)
        scale = 1.0 / days / active
        out.append(Param(
            "access_requests_per_authorisation_day", "rho", ctx, inv * scale, lo * scale,
            hi * scale, "API calls / active authorisation / day",
            "Poisson 90% on invocation count", tier,
            derivation="API invocations / days / active ongoing authorisations",
            numerator=f"API invocations in window = {inv}",
            denominator=f"active ongoing authorisations = {active}",
            inclusion_rules="All invocations, including unauthenticated product-reference calls",
            caveats=note + " Upper bound: unauthenticated calls are not tied to an authorisation.",
            **base))
        acols = snap["abandonment_rates_pct_30d"]["columns"]
        a = dict(zip(acols, snap["abandonment_rates_pct_30d"][sector]))
        flows = c["new_ongoing"] + c["once_off"]
        for key, symbol, label in (
            ("rejected_authorisation", "eps_rej", "rejected authorisations"),
            ("failed_token_exchange", "eps_tok", "failed token exchanges"),
            ("total", "eps_abandon", "all abandonments"),
        ):
            pval = a[key] / 100
            n = flows / (1 - a["total"] / 100)  # approximate number of consent flows started
            se = math.sqrt(pval * (1 - pval) / n)
            out.append(Param(
                f"consent_flow_{key}_rate", symbol, ctx, pval, max(pval - Z90 * se, 1e-6),
                min(pval + Z90 * se, 1 - 1e-6), "fraction of consent flows",
                "Binomial 90% with flows reconstructed from completions", tier, kind="fraction",
                derivation=f"Dashboard rate of {label} per consent flow",
                numerator=f"{label} (rate {a[key]}%)",
                denominator=f"consent flows started ~ completed / (1 - total abandonment) = {n:.0f}",
                inclusion_rules="Consent flows reported under Get Metrics abandonment fields",
                caveats=note + " Flow count reconstructed, not reported.", **base))
    err = snap["overview"]["energy"]["server_side_error_rate_pct"] / 100
    n = invocations["energy"]
    se = math.sqrt(err * (1 - err) / n)
    out.append(Param(
        "server_side_error_rate", "eps_srv", "CDR energy", err, err - Z90 * se, err + Z90 * se,
        "fraction of API calls", "Binomial 90%", "A", kind="fraction",
        derivation="Dashboard server-side errors per API invocation",
        numerator="server-side errors", denominator=f"API invocations = {n}",
        inclusion_rules="All API invocations", caveats="Fallback: single 30-day transcription.",
        **base))
    return out, "snapshot_30d"


# --------------------------------------------------------------------------- #
# UK Open Banking (cross-sector analogue)
# --------------------------------------------------------------------------- #
def obl_params() -> tuple[list[Param], pd.DataFrame]:
    path = RAW / "obl_api_performance_csv" / "Historic-Data-Download-csv-October-2026.csv"
    raw = pd.read_csv(path)
    raw = raw.set_index(raw.columns[0])
    monthly = raw.T
    monthly.index = pd.PeriodIndex([f"{c[:4]}-{c[4:]}" for c in monthly.index], freq="M")

    def num(series: pd.Series) -> pd.Series:
        return pd.to_numeric(series.astype(str).str.replace(r"[,%\s]", "", regex=True), errors="coerce")

    frame = pd.DataFrame({
        "calls_successful": num(monthly["# of API Calls Successful"]),
        "calls_ais": num(monthly["# of API Calls Successful - AIS"]),
        "calls_failed": num(monthly["# of API Calls Failed"]),
        "calls_rejected": num(monthly["# of API Calls with Rejected Status"]),
        "failed_business": num(monthly["# of API Calls failed for Business Reasons"]),
        "failed_technical": num(monthly["# of API Calls failed for Technical Reasons"]),
    })
    frame["days"] = frame.index.days_in_month
    frame["ais_share"] = frame.calls_ais / frame.calls_successful
    total = frame.calls_successful + frame.calls_failed + frame.calls_rejected
    frame["failed_fraction"] = frame.calls_failed / total
    frame["rejected_fraction"] = frame.calls_rejected / total

    pub = json.loads((SNAP / "obl_published_figures.json").read_text(encoding="utf-8"))
    fig = {(f["metric"], f["period"]): f["value"] for f in pub["figures"]}
    june = frame.loc[pd.Period("2026-06", "M"), "calls_successful"]
    if abs(june / fig[("successful_api_calls_month", "2026-06")] - 1) > 0.02:
        raise CalibrationError("OBL CSV June 2026 total disagrees with the published figure by >2%")
    y2025 = frame.loc[frame.index.year == 2025, "calls_successful"].sum()
    if abs(y2025 / fig[("successful_api_calls_calendar_year", "2025")] - 1) > 0.03:
        raise CalibrationError("OBL CSV 2025 total disagrees with the published annual figure by >3%")

    rates = []
    for period, conn_key in (("2025-12", ("user_connections", "2025-12")),
                             ("2026-06", ("user_connections", "2026-06"))):
        row = frame.loc[pd.Period(period, "M")]
        rates.append(row.calls_successful / row.days / fig[conn_key])
    est = float(np.mean(rates))
    base = dict(source_ids=["obl_api_performance_csv", "obl_published_figures.json"],
                jurisdiction="United Kingdom", evidence_tier="B",
                dedup_method="Per-brand connection counts (not unique persons)")
    out = [Param(
        "access_requests_per_connection_day", "rho_obl", "UK Open Banking", est, min(rates),
        max(rates), "successful API calls / user connection / day",
        "Range over the two months with published connection counts",
        derivation="monthly successful calls / days / published user connections",
        numerator="successful API calls in month (CSV)",
        denominator="published user connections (2025-12: 16.5 M; 2026-06: 18.81 M)",
        inclusion_rules="All successful calls (AIS, PIS, COF)", observation_period="2025-12, 2026-06",
        caveats="Connections counted per brand, so per-person rates are higher.", **base)]
    last12 = frame.iloc[-12:]
    for col, name, symbol in (("failed_fraction", "api_call_failed_fraction", "eps_fail_obl"),
                              ("rejected_fraction", "api_call_rejected_fraction", "eps_rej_obl"),
                              ("ais_share", "ais_share_of_successful_calls", "s_ais")):
        series = last12[col]
        out.append(Param(
            name, symbol, "UK Open Banking", float(series.mean()), float(series.min()),
            float(series.max()), "fraction", "Range over last 12 months", kind="fraction",
            derivation=f"monthly {col.replace('_', ' ')}, mean of last 12 months",
            numerator=col, denominator="successful + failed + rejected calls" if col != "ais_share"
            else "successful calls", inclusion_rules="All reporting brands",
            observation_period=f"{last12.index[0]} to {last12.index[-1]}",
            caveats="HSBC includes abandoned consents in rejected calls (OBL note).", **base))
    frame.index = frame.index.astype(str)
    return out, frame


# --------------------------------------------------------------------------- #
# India AA / Sahamati (analogue)
# --------------------------------------------------------------------------- #
def sahamati_params() -> tuple[list[Param], pd.DataFrame]:
    data = json.loads((RAW / "sahamati_dashboard_2026-10" / "sahamati_aa_usage_2026-10.json")
                      .read_text(encoding="utf-8"))
    frame = pd.DataFrame(data["rows"]).set_index("month")
    frame["deliveries_per_new_consent"] = (frame.data_delivered_monthly_m
                                           / frame.consents_fulfilled_new_monthly_m)
    r = frame.deliveries_per_new_consent
    out = [Param(
        "data_deliveries_per_new_consent_monthly_flow", "r_dc", "India AA", float(r.median()),
        float(r.min()), float(r.max()), "deliveries / newly fulfilled consent (monthly flows)",
        "Range over Apr-Oct 2026", "B", ["sahamati_dashboard_2026-10"],
        derivation="monthly data delivered / monthly new consents fulfilled (median)",
        numerator="monthly data delivered on linked accounts",
        denominator="monthly new consents fulfilled",
        inclusion_rules="Successful data pulls only", dedup_method="Sahamati aggregation",
        observation_period="2026-04 to 2026-10", jurisdiction="India",
        caveats="Ratio of flows, not deliveries per consent over its lifetime; cumulative fetches "
                "are not published (v4's 12:1 cumulative ratio cannot be sourced).")]
    return out, frame


# --------------------------------------------------------------------------- #
# Norway / Elhub (energy-native)
# --------------------------------------------------------------------------- #
def elhub_params() -> tuple[list[Param], pd.DataFrame, dict]:
    sw = pd.read_csv(RAW / "elhub_supplier_switches" / "balance_supplier_changes_monthly.csv",
                     parse_dates=["MONTH"])
    private = sw[sw.CONSUMPTION_GROUP == "Private"].groupby("MONTH")["COUNT"].sum()
    cons = pd.read_csv(RAW / "elhub_consumption_hourly" / "consumption_per_group_mba_hour.csv",
                       usecols=["START_TIME", "CONSUMPTION_GROUP", "METERINGPOINT_COUNT"])
    cons = cons[cons.CONSUMPTION_GROUP == "Household"]
    cons["MONTH"] = pd.to_datetime(cons.START_TIME.str[:7] + "-01")
    hh = cons.groupby(["MONTH", "START_TIME"]).METERINGPOINT_COUNT.sum().groupby("MONTH").mean()
    monthly = pd.DataFrame({"private_switches": private, "household_metering_points": hh}).dropna()
    monthly["switch_rate_per_household_year"] = (
        monthly.private_switches * 12 / monthly.household_metering_points)
    roll = monthly.private_switches.rolling(12).sum() / monthly.household_metering_points
    annual = roll.dropna()
    est = float(annual.iloc[-1])
    mp = pd.read_csv(RAW / "elhub_metering_points" / "active_meteringpoints_per_month_mptype.csv",
                     parse_dates=["MONTH"])
    last = mp[mp.MONTH == mp.MONTH.max()].set_index("METERINGPOINT_TYPE")["COUNT"]
    prov = pd.read_csv(RAW / "elhub_providers" / "providers_per_month_provider_type.csv",
                       parse_dates=["MONTH"])
    actors = prov[prov.MONTH == prov.MONTH.max()].set_index("ACTOR_TYPE")["COUNT"]
    combined = mp[mp.METERINGPOINT_TYPE == "Combined"].set_index("MONTH")["COUNT"]
    consumption = mp[mp.METERINGPOINT_TYPE == "Consumption"].set_index("MONTH")["COUNT"]
    prosumer_share = (combined / consumption).dropna()
    base = dict(jurisdiction="Norway", evidence_tier="A",
                dedup_method="Elhub central hub counts (one record per metering point)")
    case = {
        "N_c_metering_points": int(last["Consumption"]),
        "N_c_households": int(monthly.household_metering_points.iloc[-1]),
        "N_a_by_type": {k: int(v) for k, v in actors.items()},
        "as_of": str(mp.MONTH.max().date()),
    }
    out = [
        Param("supplier_switch_rate", "nu_sw", "Norway households", est,
              float(annual.iloc[-24:].min()), float(annual.iloc[-24:].max()),
              "switches / household / year",
              "Range of rolling 12-month rates over the last 24 months (post-2022/23 price-crisis regime)",
              source_ids=["elhub_supplier_switches", "elhub_consumption_hourly"],
              derivation="rolling 12-month private switches / mean household metering points",
              numerator="private-customer supplier switches (12 months)",
              denominator="household metering points (monthly mean of hourly counts)",
              inclusion_rules="Private customers only; business switches excluded",
              observation_period=f"{annual.index[-24].date()} to {annual.index[-1].date()}",
              caveats="Rolling rates reached 0.25 in late 2022 (price crisis); that regime is "
                      "excluded from the interval but kept in elhub_monthly.csv. A switch triggers several consent/authorization changes, so this is a "
                      "lower bound for energy consent events per household.", **base),
        Param("prosumer_share_of_metering_points", "alpha_d", "Norway", float(prosumer_share.iloc[-1]),
              float(prosumer_share.iloc[-12:].min()), float(prosumer_share.iloc[-12:].max()),
              "fraction", "Range over last 12 months", kind="fraction",
              source_ids=["elhub_metering_points"],
              derivation="combined (production+consumption) metering points / consumption points",
              numerator="combined metering points", denominator="consumption metering points",
              inclusion_rules="All grid areas",
              observation_period=f"{prosumer_share.index[-12].date()} to {prosumer_share.index[-1].date()}",
              caveats="Counts metered prosumers, not individual DER devices.", **base),
    ]
    win = combined[combined.index >= combined.index.max() - pd.DateOffset(years=3)]
    yrs = (win.index - win.index[0]).days / 365.25
    fit = stats.linregress(yrs, np.log(win.values.astype(float)))
    t90 = stats.t.ppf(0.95, len(win) - 2)
    out.append(Param(
        "der_net_registration_rate", "nu_reg", "Norway prosumer metering points", fit.slope,
        fit.slope - t90 * fit.stderr, fit.slope + t90 * fit.stderr,
        "net new prosumer metering points / existing / year", "t 90% on log-linear slope (last 3 years, monthly)",
        source_ids=["elhub_metering_points"],
        derivation="slope of ln(combined metering points) vs time, last 36 months",
        numerator="change in combined (production+consumption) metering points",
        denominator="combined metering points", inclusion_rules="All grid areas",
        observation_period=f"{win.index[0].date()} to {win.index[-1].date()}",
        caveats="Counts metered prosumer sites, not devices; growth is slowing (higher in 2022-23).", **base))
    monthly.index = monthly.index.astype(str)
    return out, monthly, case


# --------------------------------------------------------------------------- #
# Australia / AEMO DER Register (energy-native)
# --------------------------------------------------------------------------- #
AEMO_COLUMN_ALIASES = {
    "state": ["state", "DERR data"],
    "postcode": ["postcode", "post_code"],
    "segment": ["NMI_Bus_res", "Bus_Resid", "nmi_bus_res2"],
    "der_connections": ["Sum of Num_DER_Connections"],
    "der_sites": ["Sum of Num_DER_Sites"],
    "solar_connections": ["Sum of Solar_Connections"],
    "battery_connections": ["Sum of Battery_Connections"],
    "other_connections": ["Sum of Num_Other_Connections"],
}
AEMO_REVISION = pd.Timestamp("2025-09-30")  # AEMO data-quality revision from the Sep 2025 quarter


def _aemo_frame(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path) if path.suffix == ".xlsx" else pd.read_csv(path, encoding="utf-8-sig")
    out = pd.DataFrame()
    for name, aliases in AEMO_COLUMN_ALIASES.items():
        match = next((a for a in aliases if a in df.columns), None)
        out[name] = df[match] if match else np.nan
    out["state"] = out.state.astype(str).str.strip().str.upper()
    out["segment"] = out.segment.astype(str).str.strip().str.upper()
    out = out[out.state.notna() & ~out.state.str.contains("TOTAL")]
    out = out[~out.postcode.astype(str).str.contains("Total", case=False, na=False)]
    # WA left the national files in mid-2024 (separate WA dashboard); keep the NEM only.
    out = out[(out.state != "WA") & (out.segment != "WA")]
    for col in ("solar_connections", "battery_connections", "other_connections",
                "der_connections", "der_sites"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def aemo_params() -> tuple[list[Param], pd.DataFrame]:
    rows = []
    for folder in sorted(RAW.glob("aemo_derr_*")):
        year, month = folder.name.split("_")[2:4]
        path = next(folder.iterdir())
        df = _aemo_frame(path)
        res = df[df.segment == "RESIDENTIAL"]
        tech = df[["solar_connections", "battery_connections", "other_connections"]].fillna(0)
        rows.append({
            "reporting_date": pd.Timestamp(int(year), int(month), 1) + pd.offsets.MonthEnd(0),
            "der_connections": tech.sum().sum(),
            "solar_connections": df.solar_connections.sum(),
            "battery_connections": df.battery_connections.sum(),
            "res_solar_connections": res.solar_connections.sum(),
            "res_battery_connections": res.battery_connections.sum(),
            "der_sites": df.der_sites.sum() if df.der_sites.notna().any() else np.nan,
            "res_der_sites": res.der_sites.sum() if res.der_sites.notna().any() else np.nan,
            "res_der_connections": res[["solar_connections", "battery_connections",
                                        "other_connections"]].fillna(0).sum().sum(),
        })
    q = pd.DataFrame(rows).set_index("reporting_date").sort_index()
    q["res_battery_attach_ratio"] = q.res_battery_connections / q.res_solar_connections
    q["res_connections_per_site"] = q.res_der_connections / q.res_der_sites
    q["methodology"] = np.where(q.index >= AEMO_REVISION, "post_2025Q3_revision", "pre_revision")
    years = (q.index - q.index[0]).days / 365.25
    # Log-linear growth of DER connections: d ln N / dt = registrations net of removals.
    # Use the last 3 years before AEMO's Sep 2025 revision so the series is consistent.
    pre = q.index < AEMO_REVISION
    window = pre & (q.index >= q.index[pre][-1] - pd.DateOffset(years=3))
    fit = stats.linregress(years[window], np.log(q.der_connections[window]))
    g, g_se = fit.slope, fit.stderr
    t90 = stats.t.ppf(0.95, window.sum() - 2)
    base = dict(jurisdiction="Australia (NEM)", evidence_tier="A",
                dedup_method="AEMO DER Register; postcodes with <10 sites aggregated to state")
    last = q.iloc[-1]
    sites = q.res_connections_per_site.dropna()
    out = [
        Param("der_net_registration_rate", "nu_reg", "Australia DER Register", g, g - t90 * g_se,
              g + t90 * g_se, "net new DER connections / existing connection / year",
              "t 90% on log-linear slope (last 3 years of quarterly data)",
              source_ids=[f.name for f in sorted(RAW.glob("aemo_derr_*"))],
              derivation="slope of ln(NEM DER connections = solar + battery + other) vs time, "
                         "3 years before the Sep 2025 AEMO revision",
              numerator="change in registered DER connections", denominator="registered DER connections",
              inclusion_rules="All DER connections (solar, battery, other)",
              observation_period=f"{q.index[window][0].date()} to {q.index[-1].date()}",
              caveats="Net of decommissioning; gross registrations are slightly higher. WA excluded "
                      "(separate files from 2024). The Sep 2025 revision raised counts by ~45% and "
                      "is excluded from the fit.", **base),
        Param("battery_attach_ratio_residential", "m_bat", "Australia residential",
              float(last.res_battery_attach_ratio), float(q.res_battery_attach_ratio.iloc[-4:].min()),
              float(q.res_battery_attach_ratio.iloc[-4:].max()), "battery connections / solar connections",
              "Range over last 4 quarters", kind="fraction",
              source_ids=[f.name for f in sorted(RAW.glob("aemo_derr_*"))[-4:]],
              derivation="residential battery connections / residential solar connections",
              numerator="residential battery connections", denominator="residential solar connections",
              inclusion_rules="Residential NMIs only", observation_period=f"{q.index[-4].date()} to {q.index[-1].date()}",
              **base),
        Param("der_connections_per_site_residential", "m_site", "Australia residential",
              float(sites.iloc[-1]), float(sites.min()), float(sites.max()),
              "DER connections / DER site", f"Range over {len(sites)} quarters with site counts",
              source_ids=[f.name for f in sorted(RAW.glob("aemo_derr_*"))[-len(sites):]],
              derivation="residential DER connections / residential DER sites",
              numerator="residential DER connections", denominator="residential DER sites",
              inclusion_rules="Residential NMIs; quarters reporting Num_DER_Sites",
              observation_period=f"{sites.index[0].date()} to {sites.index[-1].date()}",
              caveats="Device counts are not used: their definition changed in 2026. The interval "
                      "spans the Sep 2025 methodology revision.", **base),
    ]
    q.index = q.index.astype(str)
    return out, q


# --------------------------------------------------------------------------- #
# United States / EIA-861 (energy-native) and actor-scaling exponent beta
# --------------------------------------------------------------------------- #
def _eia_book(year: int, name: str, sheet: str, header_rows: int) -> pd.DataFrame:
    with zipfile.ZipFile(RAW / f"eia861_{year}" / f"f861{year}.zip") as zf:
        raw = pd.read_excel(io.BytesIO(zf.read(f"{name}_{year}.xlsx")), sheet_name=sheet, header=None)
    top = [raw.iloc[i].ffill() for i in range(header_rows - 1)]
    cols = []
    for j in range(raw.shape[1]):
        parts = [str(t[j]) for t in top if str(t[j]) != "nan"] + [str(raw.iloc[header_rows - 1, j])]
        cols.append(" | ".join(parts))
    df = raw.iloc[header_rows:].copy()
    df.columns = cols
    return df


def _to_num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(0.0)  # EIA uses "." for missing


def net_metering_state_level(year: int, prefer_state_sheet: bool = True) -> pd.DataFrame:
    """State totals of the net-metering workbook.

    2025 ships a state-level sheet; 2024 has only utility-level rows, which are summed
    per state including EIA's 'State Adjustment' rows so totals match EIA's state figures.
    """

    with zipfile.ZipFile(RAW / f"eia861_{year}" / f"f861{year}.zip") as zf:
        sheets = pd.ExcelFile(io.BytesIO(zf.read(f"Net_Metering_{year}.xlsx"))).sheet_names
    if prefer_state_sheet and "States- State Level" in sheets:
        nm = _eia_book(year, "Net_Metering", "States- State Level", 3)
        nstate = next(c for c in nm.columns if c.endswith("State"))
        nm = nm[nm[nstate].isin(US_STATES)].set_index(nstate)
    else:
        sheet = "States- Utility Level" if "States- Utility Level" in sheets else "States"
        util = _eia_book(year, "Net_Metering", sheet, 3)
        nstate = next(c for c in util.columns if c.endswith("State"))
        util = util[util[nstate].isin(US_STATES)]
        value_cols = [c for c in util.columns if c.split(" | ")[0] not in ("Utility Characteristics",)]
        nm = util[value_cols].apply(_to_num).groupby(util[nstate]).sum()
        return nm
    value_cols = [c for c in nm.columns if not c.startswith("Utility Characteristics")]
    return nm[value_cols].apply(_to_num)


def eia_states(year: int) -> pd.DataFrame:
    sales = _eia_book(year, "Sales_Ult_Cust", "States", 3)
    state_col = next(c for c in sales.columns if c.endswith("State"))
    util_col = next(c for c in sales.columns if c.endswith("Utility Number"))
    svc_col = next(c for c in sales.columns if c.endswith("Service Type"))
    sales = sales[sales[state_col].isin(US_STATES)]
    sales = sales[pd.to_numeric(sales[util_col], errors="coerce") != 99999]
    wires = sales[sales[svc_col].isin(["Bundled", "Delivery"])]
    cust = {seg: next(c for c in sales.columns if c.startswith(seg) and c.endswith("Count"))
            for seg in ("RESIDENTIAL", "COMMERCIAL", "INDUSTRIAL", "TOTAL")}
    g = wires.groupby(state_col)
    states = pd.DataFrame({
        "customers_total": g[cust["TOTAL"]].apply(lambda s: _to_num(s).sum()),
        "customers_residential": g[cust["RESIDENTIAL"]].apply(lambda s: _to_num(s).sum()),
        "distribution_utilities": g[util_col].nunique(),
        "retail_entities": sales.groupby(state_col)[util_col].nunique(),
    })
    nm = net_metering_state_level(year)

    def col(prefix: str) -> pd.Series:
        return nm[next(c for c in nm.columns if c.startswith(prefix))]

    states["pv_installations_residential"] = col("Photovoltaic | Installations | Residential")
    states["pv_installations_total"] = col("Photovoltaic | Installations | Total")
    states["pv_paired_battery_residential"] = col("Battery | PV-Paired Installations | Residential")
    states["year"] = year
    states.index.name = "state"
    return states


def eia_params() -> tuple[list[Param], pd.DataFrame, pd.DataFrame, dict]:
    s25, s24 = eia_states(2025), eia_states(2024)
    # Check: summing utility-level rows reproduces EIA's 2025 state-level totals.
    key = "Photovoltaic | Installations | Residential"
    by_util = net_metering_state_level(2025, prefer_state_sheet=False)[key]
    by_state = net_metering_state_level(2025)[key]
    gap = (by_util.reindex(by_state.index) / by_state - 1).abs().max()
    if gap > 0.01:
        raise CalibrationError(f"EIA utility-level aggregation differs from state sheet by {gap:.2%}")
    s25["pv_growth_res_2024_2025"] = s25.pv_installations_residential / s24.pv_installations_residential - 1
    s25["alpha_d_residential"] = s25.pv_installations_residential / s25.customers_residential
    s25["battery_attach_residential"] = s25.pv_paired_battery_residential / s25.pv_installations_residential
    base = dict(source_ids=["eia861_2025", "eia861_2024"], evidence_tier="A",
                dedup_method="EIA-861 Bundled + Delivery rows only, so each end-use customer "
                             "is counted once in retail-choice states",
                observation_period="2024 and 2025 annual (EIA final releases)")
    reg_rows = []
    out: list[Param] = []
    for definition in ("distribution_utilities", "retail_entities"):
        x = np.log(s25.customers_total.astype(float))
        y = np.log(s25[definition].astype(float))
        fit = stats.linregress(x, y)
        t90 = stats.t.ppf(0.95, len(x) - 2)
        reg_rows.append({"definition": definition, "beta": fit.slope, "beta_se": fit.stderr,
                         "intercept": fit.intercept, "r2": fit.rvalue ** 2, "n_states": len(x)})
        out.append(Param(
            f"actor_scaling_exponent_{definition}", "beta", "US states (cross-section)", fit.slope,
            fit.slope - t90 * fit.stderr, fit.slope + t90 * fit.stderr, "dimensionless",
            "OLS t 90% on log-log slope", kind="exponent", jurisdiction="United States (50 + DC)",
            derivation=f"OLS of ln({definition}) on ln(customers) across states; R^2={fit.rvalue**2:.2f}",
            numerator=f"{definition} per state", denominator="retail customers per state",
            inclusion_rules="50 states + DC; State Adjustment rows (99999) removed", **base))
    ca = s25.loc["CA"]
    out += [
        Param("der_adoption_fraction_residential", "alpha_d", "California residential",
              float(ca.alpha_d_residential), float(s24.loc["CA"].pv_installations_residential
                                                  / s24.loc["CA"].customers_residential),
              float(ca.alpha_d_residential), "fraction", "2024 to 2025 change", kind="fraction",
              jurisdiction="California", derivation="net-metered residential PV installations / residential customers",
              numerator=f"residential PV installations = {int(ca.pv_installations_residential)}",
              denominator=f"residential customers = {int(ca.customers_residential)}",
              inclusion_rules="Net-metered PV including NEM successor tariffs reported to EIA",
              caveats="Installations, not unique customers; virtual net metering excluded.", **base),
        Param("battery_attach_ratio_residential", "m_bat", "California residential",
              float(ca.battery_attach_residential),
              float(s24.loc["CA"].pv_paired_battery_residential / s24.loc["CA"].pv_installations_residential),
              float(ca.battery_attach_residential), "PV-paired batteries / PV installations",
              "2024 to 2025 change", kind="fraction", jurisdiction="California",
              derivation="PV-paired residential battery installations / residential PV installations",
              numerator=f"PV-paired batteries = {int(ca.pv_paired_battery_residential)}",
              denominator=f"residential PV installations = {int(ca.pv_installations_residential)}",
              inclusion_rules="Net-metered PV-paired storage", caveats="Replaces the DG Stats estimate "
              "while DG Stats permission is pending.", **base),
        Param("der_net_registration_rate", "nu_reg", "California residential PV",
              float(ca.pv_growth_res_2024_2025), float(s25.pv_growth_res_2024_2025.quantile(0.25)),
              float(s25.pv_growth_res_2024_2025.quantile(0.75)), "net new installations / installation / year",
              "Inter-quartile range across US states", jurisdiction="California",
              derivation="residential PV installations 2025 / 2024 - 1",
              numerator="change in residential PV installations", denominator="2024 installations",
              inclusion_rules="Net-metered residential PV", caveats="Net of removals.", **base),
    ]
    case = {"N_c": int(ca.customers_total), "N_c_residential": int(ca.customers_residential),
            "N_a_distribution_utilities": int(ca.distribution_utilities),
            "N_a_retail_entities": int(ca.retail_entities), "as_of": "2025"}
    return out, s25, pd.DataFrame(reg_rows), case


# --------------------------------------------------------------------------- #
# Tenancy (address change at DER sites) and Australian actor counts
# --------------------------------------------------------------------------- #
def _census_a4_tenure() -> pd.DataFrame:
    raw = pd.read_excel(RAW / "census_cps_mobility_a4" / "tab-a-4.xls", header=None)
    start = raw.index[raw[0].astype(str).str.strip() == "PERCENTAGES"][0]
    rows, period = [], None
    for _, r in raw.iloc[start + 1:].iterrows():
        label = str(r[0]).strip()
        if label[:4].isdigit() and "-" in label[:9]:
            period = label[:9]
        elif label.startswith(".Total") and period:
            rows.append({"period": period, "group": "all", "mover_rate": float(r[3]) / 100})
        elif "owner-occupied" in label and period:
            rows.append({"period": period, "group": "owner", "mover_rate": float(r[3]) / 100})
        if len(rows) >= 12:
            break
    return pd.DataFrame(rows).pivot(index="period", columns="group", values="mover_rate").sort_index()


def tenancy_params() -> tuple[list[Param], pd.DataFrame]:
    a4 = _census_a4_tenure().iloc[-6:]  # six most recent periods (to 2019-2020)
    ratio = a4.owner / a4["all"]
    figs = {f["id"]: f for f in json.loads((SNAP / "published_figures_week3.json").read_text())["figures"]}
    abs_lo, abs_hi = figs["abs_mobility_1yr_2021"]["value"], figs["abs_mobility_1yr_2021"]["alt_value"]
    ssb = figs["ssb_intermunicipal_moves_2024"]["value"]
    common = dict(kind="fraction", dedup_method="Official statistics (person-level)",
                  inclusion_rules="Persons aged 1+ (US CPS), 2021 Census population (ABS), mean population (SSB)")
    owner_last = float(a4.owner.iloc[-1])
    out = [
        Param("tenancy_change_rate_owner_occupied", "nu_ten", "United States", owner_last,
              float(a4.owner.min()), float(a4["all"].iloc[-1]), "address changes / person / year",
              "Owner-occupier rates 2015-2020 (low) to all-person rate 2019-20 (high)", "A",
              ["census_cps_mobility_a4"], derivation="CPS ASEC Table A-4: movers in owner-occupied units",
              numerator="movers in owner-occupied units", denominator="persons in owner-occupied units",
              observation_period=f"{a4.index[0]} to {a4.index[-1]}", jurisdiction="United States",
              caveats="Latest year in the archived table is 2019-2020; DER sites are mostly owner-occupied.",
              **common),
        Param("tenancy_change_rate_owner_adjusted", "nu_ten", "Australia", abs_lo * float(ratio.median()),
              abs_lo * float(ratio.min()), abs_hi, "address changes / person / year",
              "ABS all-person rate x US owner/all ratio range (low) to ABS all-person rate (high)", "C",
              ["published_figures_week3.json", "census_cps_mobility_a4"],
              derivation="ABS 2021 one-year mover share x median US owner/all mover ratio (2015-2020)",
              numerator="ABS: persons who changed address within Australia in year before 2021 Census",
              denominator="2021 Census population", observation_period="2020-2021 (ABS), 2015-2020 (ratio)",
              jurisdiction="Australia", caveats="Owner adjustment transferred from US data (no ABS one-year tenure split).",
              **common),
        Param("tenancy_change_rate_owner_adjusted", "nu_ten", "Norway", ssb * float(ratio.median()),
              ssb * float(ratio.min()), 2 * ssb, "address changes / person / year",
              "SSB between-municipality rate x owner ratio (low) to 2x SSB rate (high, allows within-municipality moves)",
              "C", ["published_figures_week3.json", "census_cps_mobility_a4"],
              derivation="SSB 2024 moves between municipalities per person x median US owner/all ratio",
              numerator="moves between municipalities (SSB Table 4)", denominator="mean population",
              observation_period="2024 (SSB), 2015-2020 (ratio)", jurisdiction="Norway",
              caveats="Within-municipality moves are not counted by SSB; the upper bound (2x) is an assumption.",
              **common),
    ]
    return out, a4.assign(owner_to_all_ratio=ratio)


def au_actor_params() -> list[Param]:
    from urllib.parse import urlparse
    holders = json.loads((RAW / "cdr_register_energy_data_holders" / "energy_data_holder_brands.json")
                         .read_text())["data"]
    recipients = json.loads((RAW / "cdr_register_data_recipients" / "data_recipients.json").read_text())["data"]
    brands = len(holders)
    platforms = len({urlparse(h["publicBaseUri"]).hostname.split(".", 1)[-1] for h in holders})
    active_adr = sum(1 for r in recipients if r["status"] == "ACTIVE")
    return [Param(
        "federation_actors_cdr_registered", "N_a", "Australia CDR energy", brands + active_adr,
        platforms + active_adr, brands + active_adr, "actors", "Distinct platforms (low) to brands (high)",
        "A", ["cdr_register_energy_data_holders", "cdr_register_data_recipients"], kind="count",
        derivation="energy data-holder brands + ACTIVE accredited data recipients (CDR Register)",
        numerator=f"{brands} energy data-holder brands ({platforms} distinct platforms); {active_adr} active ADRs",
        denominator="n/a (count)", inclusion_rules="Register snapshot; recipients are cross-sector",
        dedup_method="Brand level (high) vs base-URI domain (low)", observation_period=EXTRACTION_DATE,
        jurisdiction="Australia (national CDR)",
        caveats="Excludes distribution network operators and AEMO (not CDR data holders); national, not NECF-only.")]


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
PROVENANCE_FIELDS = [
    "parameter", "context", "source_dataset", "jurisdiction", "observation_period",
    "extraction_date", "immutable_source_digest", "inclusion_exclusion_rules",
    "deduplication_method", "event_numerator", "exposure_denominator",
    "transformation_code_ref", "resulting_estimate", "uncertainty_interval",
]


def calibrate() -> dict:
    manifest = fetch_sources.verify_manifest()
    params: list[Param] = []
    cdr, cdr_mode, cdr_frame = cdr_params()
    params += cdr
    obl, obl_frame = obl_params()
    sah, sah_frame = sahamati_params()
    elh, elh_frame, norway = elhub_params()
    aem, aemo_frame = aemo_params()
    eia, us_frame, beta_frame, california = eia_params()
    ten, tenure_frame = tenancy_params()
    params += obl + sah + elh + aem + eia + ten + au_actor_params()

    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([asdict(p) for p in params])
    # What the interval represents, so uncertainty propagation cannot mistake a
    # sampling-only interval (single short window) for total uncertainty.
    def scope(basis: str) -> str:
        if "Poisson" in basis or "Binomial" in basis:
            return "sampling_only"
        if "OLS" in basis or "slope" in basis:
            return "estimation"
        if "across US states" in basis:
            return "cross_sectional"
        return "temporal"
    table.insert(table.columns.get_loc("interval_basis") + 1, "interval_scope",
                 table.interval_basis.map(scope))
    table["source_ids"] = table.source_ids.map(";".join)
    table.insert(0, "code_version", CODE_VERSION)
    table.to_csv(OUT / "parameter_calibration.csv", index=False, float_format="%.10g")

    prov = []
    for p in params:
        prov.append({
            "parameter": p.parameter, "context": p.context,
            "source_dataset": ";".join(p.source_ids), "jurisdiction": p.jurisdiction,
            "observation_period": p.observation_period, "extraction_date": EXTRACTION_DATE,
            "immutable_source_digest": ";".join(manifest_digest(s, manifest) for s in p.source_ids),
            "inclusion_exclusion_rules": p.inclusion_rules, "deduplication_method": p.dedup_method,
            "event_numerator": p.numerator, "exposure_denominator": p.denominator,
            "transformation_code_ref": f"calibration.py@{CODE_VERSION}",
            "resulting_estimate": f"{p.estimate:.6g} {p.unit}",
            "uncertainty_interval": f"[{p.lower:.6g}, {p.upper:.6g}] ({p.interval_basis})",
        })
    pd.DataFrame(prov, columns=PROVENANCE_FIELDS).to_csv(OUT / "provenance.csv", index=False)
    us_frame.to_csv(OUT / "us_states.csv", float_format="%.10g")
    beta_frame.to_csv(OUT / "beta_regression.csv", index=False, float_format="%.10g")
    aemo_frame.to_csv(OUT / "aemo_quarterly.csv", float_format="%.10g")
    obl_frame.to_csv(OUT / "obl_monthly.csv", float_format="%.10g")
    elh_frame.to_csv(OUT / "elhub_monthly.csv", float_format="%.10g")
    sah_frame.to_csv(OUT / "sahamati_monthly.csv", float_format="%.10g")
    tenure_frame.to_csv(OUT / "us_tenure_mobility.csv", float_format="%.10g")
    if not cdr_frame.empty:
        cdr_frame.to_csv(OUT / "cdr_quarterly.csv", index=False, float_format="%.10g")
    summary = {
        "code_version": CODE_VERSION, "cdr_mode": cdr_mode, "parameters": len(params),
        "case_studies": {"norway": norway, "california": california},
        # Hashed with CRLF normalised to LF, so the value is the same on Windows and Linux.
        "outputs_sha256": {f.name: hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                           for f in sorted(OUT.glob("*.csv"))},
    }
    (OUT / "calibration_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return {"params": params, "summary": summary, "table": table}


def check(result: dict) -> None:
    table = result["table"]
    for _, row in table.iterrows():
        if row.kind == "fraction" and not 0 <= row.lower <= row.upper <= 1:
            raise CalibrationError(f"{row.parameter}/{row.context}: fraction outside [0,1]")
        if row.kind == "rate" and row.lower <= 0:
            raise CalibrationError(f"{row.parameter}/{row.context}: non-positive rate bound")
    prov = pd.read_csv(OUT / "provenance.csv")
    if prov.isna().any().any() or (prov.astype(str).apply(lambda c: c.str.strip() == "")).any().any():
        raise CalibrationError("Provenance table has empty fields")
    print(f"All calibration invariants hold for {len(table)} parameter rows.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="Assert invariants after calibrating.")
    args = parser.parse_args(argv)
    try:
        result = calibrate()
        if args.check:
            check(result)
        s = result["summary"]
        print(f"Calibrated {s['parameters']} parameter rows (CDR mode: {s['cdr_mode']}).")
        print(f"Outputs written to {OUT.relative_to(ROOT)}/")
        return 0
    except (CalibrationError, fetch_sources.SourceError, KeyError, StopIteration) as error:
        sys.stderr.write(f"calibration: FAILED: {type(error).__name__}: {error}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
