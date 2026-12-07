#!/usr/bin/env python3
"""Execute the pre-registered validation plan (validation/validation_plan.json).

The plan's SHA-256 is checked against validation/plan_digest.txt first, so the
tests, splits and thresholds cannot have changed since registration. Every
test is scored exactly as specified; FAILs are reported, never re-tuned.

Usage: python validation.py -> validation/results.json, validation/results.csv
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import model

ROOT = Path(__file__).resolve().parent
VAL = ROOT / "validation"
CAL = ROOT / "data" / "calibration"
SNAP = ROOT / "data" / "raw_sources" / "snapshots"
Z90 = stats.norm.ppf(0.95)


class PlanError(RuntimeError):
    pass


def load_plan() -> dict:
    plan_path = VAL / "validation_plan.json"
    expected = (VAL / "plan_digest.txt").read_text().split()[0]
    actual = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    if actual != expected:
        raise PlanError(f"Plan digest mismatch: {actual} != registered {expected}")
    return json.loads(plan_path.read_text(encoding="utf-8"))


def mape(pred: np.ndarray, obs: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - obs) / obs))


def interval_coverage(pred: np.ndarray, obs: np.ndarray, log_sd: float) -> tuple[float, int, int]:
    lo, hi = pred * np.exp(-Z90 * log_sd), pred * np.exp(Z90 * log_sd)
    inside = int(np.sum((obs >= lo) & (obs <= hi)))
    return inside / len(obs), inside, len(obs)


def cdr() -> pd.DataFrame:
    q = pd.read_csv(CAL / "cdr_quarterly.csv")
    q["exposure"] = q.active_mean * q.days
    return q


def intensity_backtest(q: pd.DataFrame, fit_sector: str, test_sector: str, column: str,
                       fit_ends: tuple[str, str], hold_ends: tuple[str, str]) -> dict:
    fit = q[(q.sector == fit_sector) & (q.end >= fit_ends[0]) & (q.end <= fit_ends[1])]
    hold = q[(q.sector == test_sector) & (q.end >= hold_ends[0]) & (q.end <= hold_ends[1])]
    rate = fit[column].sum() / fit.exposure.sum()
    log_sd = float(np.std(np.log(fit[column] / fit.exposure), ddof=1))
    pred = rate * hold.exposure.to_numpy()
    obs = hold[column].to_numpy(dtype=float)
    cov, inside, n = interval_coverage(pred, obs, log_sd)
    return {"fit_rate_per_consent_day": rate, "fit_log_sd": log_sd, "n_fit": len(fit), "n_holdout": n,
            "MAPE": mape(pred, obs), "coverage": cov, "inside": inside,
            "signed_bias": float(np.mean((pred - obs) / obs)),
            "periods": [{"end": e, "observed": float(o), "predicted": float(p),
                         "rel_error": float(p / o - 1)} for e, o, p in zip(hold.end, obs, pred)]}


def run(plan: dict) -> list[dict]:
    q = cdr()
    tests = {t["id"]: t for t in plan["tests"]}
    fit, hold = ("2024-06-30", "2025-06-30"), ("2025-09-30", "2026-11-29")
    out = []

    def record(tid: str, metrics: dict, passed: bool) -> None:
        out.append({"id": tid, "name": tests[tid]["name"], "pass_if": tests[tid].get("pass_if"),
                    "result": "PASS" if passed else "FAIL", **metrics})

    m = intensity_backtest(q, "banking", "banking", "api_total_invocations", fit, hold)
    record("V1", m, m["MAPE"] <= 0.15 and m["coverage"] >= 0.80)
    m = intensity_backtest(q, "banking", "banking", "api_sessions", fit, hold)
    record("V2", m, m["MAPE"] <= 0.20 and m["coverage"] >= 0.80)
    m = intensity_backtest(q, "energy", "energy", "api_total_invocations", fit, hold)
    record("V3", m, m["MAPE"] <= 0.20 and m["coverage"] >= 0.80)
    m = intensity_backtest(q, "banking", "energy", "api_total_invocations", fit, hold)
    record("V4", m, m["MAPE"] <= 0.50)

    b = q[(q.sector == "banking") & (q.end >= "2024-06-30")]
    fitb = stats.linregress(np.log(b.active_mean), np.log(b.api_total_invocations / b.days))
    t975 = stats.t.ppf(0.975, len(b) - 2)
    ci = (fitb.slope - t975 * fitb.stderr, fitb.slope + t975 * fitb.stderr)
    record("V5", {"exponent_b": fitb.slope, "ci95": list(ci), "n": len(b), "r2": fitb.rvalue ** 2},
           ci[0] <= 1.0 <= ci[1])

    s = q[q.end >= "2024-06-30"].copy()
    s["lifetime_inflow"] = s.active_mean / (s.consent_new_ongoing / s.days)
    s["lifetime_outflow"] = s.active_mean / ((s.consent_expired + s.consent_revoked) / s.days)
    s["ratio"] = s.lifetime_inflow / s.lifetime_outflow
    ok = s.ratio.between(0.667, 1.5)
    record("V6", {"share_within": float(ok.mean()), "n": int(len(s)),
                  "by_sector": {k: float(g.ratio.between(0.667, 1.5).mean()) for k, g in s.groupby("sector")},
                  "ratios": [{"sector": r.sector, "end": r.end, "ratio": float(r.ratio)} for r in s.itertuples()]},
           float(ok.mean()) >= 0.75)

    el = pd.read_csv(CAL / "elhub_monthly.csv", parse_dates=["MONTH"])
    el["exposure"] = el.household_metering_points / 12
    f = el[el.MONTH.dt.year == 2024]
    nu = f.private_switches.sum() / f.exposure.sum()
    fblk = f.assign(blk=(f.MONTH.dt.month - 1) // 3).groupby("blk")[["private_switches", "exposure"]].sum()
    log_sd = float(np.std(np.log(fblk.private_switches / fblk.exposure), ddof=1))
    h = el[el.MONTH >= "2025-01-01"].reset_index(drop=True)
    h = h.iloc[: (len(h) // 3) * 3].assign(blk=lambda d: d.index // 3)
    hb = h.groupby("blk").agg(start=("MONTH", "first"), obs=("private_switches", "sum"), exp=("exposure", "sum"))
    pred = nu * hb.exp.to_numpy()
    cov, inside, n = interval_coverage(pred, hb.obs.to_numpy(float), log_sd)
    record("V7", {"fit_rate_per_household_year": nu, "fit_log_sd": log_sd, "n_holdout_blocks": n,
                  "MAPE": mape(pred, hb.obs.to_numpy(float)), "coverage": cov, "inside": inside,
                  "blocks": [{"start": str(s_.date()), "observed": float(o), "predicted": float(p)}
                             for s_, o, p in zip(hb.start, hb.obs, pred)]},
           mape(pred, hb.obs.to_numpy(float)) <= 0.25 and cov >= 0.80)

    obl = pd.read_csv(CAL / "obl_monthly.csv", index_col=0)
    figs = {(x["metric"], x["period"]): x["value"]
            for x in json.loads((SNAP / "obl_published_figures.json").read_text())["figures"]}
    r = {per: obl.loc[per, "calls_successful"] / obl.loc[per, "days"] / figs[("user_connections", per)]
         for per in ("2025-12", "2026-06")}
    rel = abs(r["2026-06"] - r["2025-12"]) / r["2025-12"]
    record("V8", {"calls_per_connection_day": r, "relative_difference": rel}, rel <= 0.15)

    errs = [abs(model.summarise(model.v1_inputs(n))["mean_events_per_s"] / ref - 1)
            for n, ref in ((50e6, 350.532090309), (150e6, 1051.318), (450e6, 3153.678))]
    record("V9", {"max_relative_error": max(errs)}, max(errs) <= 1e-6)
    return out


def exploratory_rolling(q: pd.DataFrame) -> list[dict]:
    """POST-HOC, NOT PRE-REGISTERED: one-quarter-ahead forecasts refitted each quarter on the
    previous 4 quarters (how an operator would recalibrate). Reported separately; it does not
    change any PASS/FAIL above."""

    rows = []
    for sector in ("banking", "energy"):
        g = q[(q.sector == sector) & q.active_mean.notna()].reset_index(drop=True)
        for col in ("api_total_invocations", "api_sessions"):
            errs = []
            for i in range(4, len(g)):
                w = g.iloc[i - 4:i]
                pred = w[col].sum() / w.exposure.sum() * g.exposure.iloc[i]
                errs.append(abs(pred / g[col].iloc[i] - 1))
            rows.append({"sector": sector, "quantity": col, "n_forecasts": len(errs),
                         "MAPE_one_step": float(np.mean(errs)), "max_abs_error": float(np.max(errs))})
    return rows


def main() -> int:
    try:
        plan = load_plan()
    except PlanError as e:
        sys.stderr.write(f"validation: FAILED: {e}\n")
        return 1
    results = run(plan)
    explo = exploratory_rolling(cdr())
    (VAL / "results.json").write_text(json.dumps(
        {"plan_sha256": (VAL / "plan_digest.txt").read_text().split()[0], "results": results,
         "exploratory_post_hoc": {"label": "NOT PRE-REGISTERED; does not affect PASS/FAIL",
                                  "one_step_rolling_forecast": explo}},
        indent=2, default=float) + "\n", encoding="utf-8")
    flat = [{"id": r["id"], "name": r["name"], "result": r["result"],
             **{k: v for k, v in r.items() if isinstance(v, (int, float)) and k not in ("id",)}} for r in results]
    pd.DataFrame(flat).to_csv(VAL / "results.csv", index=False, float_format="%.6g")
    for r in results:
        key = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
               if k in ("MAPE", "coverage", "inside", "n_holdout", "n_holdout_blocks", "signed_bias", "exponent_b",
                        "ci95", "share_within", "relative_difference", "max_relative_error")}
        print(f"{r['id']} {r['result']:4}  {r['name']}\n      {key}")
    print("\nExploratory (post hoc, not pre-registered): one-step rolling forecasts")
    print(pd.DataFrame(explo).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
