#!/usr/bin/env python3
"""Analysis of a v2 benchmark campaign under the pre-registered protocol (BENCH_PROTOCOL.json).

Reads   <results>/{pg_full,trillian_full,fabric_full}/  (a bench/results_v2/<RUN_ID> folder)
Writes  bench/v2/analysis/<RUN_ID>/  (CSV tables + summary.json)

Pre-specified tests (protocol "prespecified_tests"):
  P1  Pollaczek-Khinchine mean lock wait with calibration-step moments, B1 grid steps u 0.3-0.85
  P2  same with same-step moments
  P3  sustained capacity per backend and SLO tier (sustained_capacity_rule)
  P4  CV of closed-loop capacity across repetitions
  P5  generator validity (dispatch lag p99 <= 2 ms, generator CPU < 80 %)
Also: capacity-to-demand headroom against the calibrated demand (uq_summary.csv) with the
same reference burst scenario as the paper (bursts.par_aligned).

Usage: python bench/v2/analyze_v2.py <results_dir>
"""

from __future__ import annotations

import glob
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import bursts  # noqa: E402

PROTO = json.loads((ROOT / "bench" / "v2" / "BENCH_PROTOCOL.json").read_text())
CRIT = PROTO["slos"]["critical_path"]
AUDIT = PROTO["slos"]["audit_path"]
LAG_MAX, CPU_MAX = 0.002, 0.80
REF_BURST = {"period": 3600, "jitter": 60}


def valid(d: pd.DataFrame) -> pd.Series:
    """P5 rule per step."""
    return (d.lag_p99_s <= LAG_MAX) & (d.generator_cpu_mean < CPU_MAX)


def sustained(d: pd.DataFrame, level: str, rate: str, passes, reps: list[int]) -> dict:
    """Highest level at which every repetition has a valid, passing step (sustained_capacity_rule)."""
    best = None
    for u in sorted(d[level].unique()):
        rows = d[d[level] == u]
        ok = all(((rows.rep == r) & rows.apply(passes, axis=1) & rows.valid).any() for r in reps)
        if ok:
            best = u
    if best is None:
        return {"level": None, "capacity_per_s": 0.0}
    rows = d[d[level] == best]
    return {"level": float(best), "capacity_per_s": float(rows[rate].min()),
            "range_per_s": [float(rows[rate].min()), float(rows[rate].max())]}


def pk(lam, es, es2):
    rho = lam * es
    return np.where(rho < 1, lam * es2 / (2 * (1 - rho)), np.inf)


def analyse_pg(res: Path, out: Path) -> dict:
    s = pd.read_csv(res / "pg_full" / "steps.csv")
    s["valid"] = valid(s)
    g = s[s.phase == "grid"].copy()
    reps = sorted(g.rep.unique())
    g["ratio"] = g.achieved_per_s / g.offered_per_s
    crit = lambda r: (r.resp_p99_s <= CRIT["p99_s"] and r.resp_p999_s <= CRIT["p999_s"]
                      and r.ratio >= 0.98 and r.failures == 0)
    aud = lambda r: r.resp_p99_s <= AUDIT["p99_s"] and r.ratio >= 0.98 and r.failures == 0
    lam = g.achieved_per_s
    g["W_pred_P1"] = pk(lam, g.cal_S_mean_s, g.cal_S_second_moment_s2)
    g["W_pred_P2"] = pk(lam, g.S_mean_s, g.S_second_moment_s2)
    g["err_P1"] = g.W_pred_P1 / g.W_lock_mean_s - 1
    g["err_P2"] = g.W_pred_P2 / g.W_lock_mean_s - 1
    w = g[(g.target_utilisation >= 0.3) & (g.target_utilisation <= 0.85)]
    g.to_csv(out / "pg_grid_with_predictions.csv", index=False)
    p1 = {"mape": float(w.err_P1.abs().mean()), "max_abs_error": float(w.err_P1.abs().max()), "steps": int(len(w))}
    p1["pass"] = p1["mape"] <= 0.25 and p1["max_abs_error"] <= 0.50
    p2 = {"mape": float(w.err_P2.abs().mean()), "steps": int(len(w))}
    p2["pass"] = p2["mape"] <= 0.15
    c = pd.read_csv(res / "pg_full" / "closed_loop.csv")
    c = c[c.phase.isna()]
    per_rep = c.groupby("rep").events_per_s.max()
    b = pd.read_csv(res / "pg_full" / "batching.csv")
    cb = pd.read_csv(res / "pg_full" / "closed_loop.csv")
    cb = cb[cb.phase == "batching"].groupby("batch").events_per_s.agg(["mean", "min", "max"])
    batch = b.groupby(["batch", "target_utilisation"]).agg(
        offered=("offered_per_s", "mean"), achieved=("achieved_per_s", "mean"),
        total_p99_max_s=("total_p99_s", "max"), total_p999_max_s=("total_p999_s", "max"))
    batch.to_csv(out / "pg_batching_summary.csv")
    cb.to_csv(out / "pg_batching_closed_loop.csv")
    return {
        "P1": p1, "P2": p2,
        "P3_critical": sustained(g, "target_utilisation", "offered_per_s", crit, reps),
        "P3_audit": sustained(g, "target_utilisation", "offered_per_s", aud, reps),
        "P4": {"per_rep_closed_loop_max": per_rep.round(1).tolist(),
               "cv": float(per_rep.std(ddof=1) / per_rep.mean())},
        "P5": {"steps": int(len(s)), "invalid": s.loc[~s.valid, ["rep", "phase", "target_utilisation", "lag_p99_s"]]
               .to_dict("records"), "max_generator_cpu": float(s.generator_cpu_mean.max())},
        "chain_verified_all": bool(pd.read_csv(res / "pg_full" / "chain_verification.csv").chain_verified.all()),
        "calibration_mean_service_ms": float(s[s.phase == "calibration"].S_mean_s.mean() * 1e3),
        "batching_closed_loop_events_per_s": cb["mean"].round(0).to_dict(),
    }


def analyse_trillian(res: Path, out: Path) -> dict:
    s = pd.read_csv(res / "trillian_full" / "steps.csv")
    s["valid"] = valid(s)
    s["ratio"] = s.achieved_per_s / s.offered_per_s
    # FIFO integration estimate is meaningful only if its median is non-negative (signer keeps up).
    s["integration_estimate_valid"] = s.integration_p50_s >= 0
    s.to_csv(out / "trillian_steps.csv", index=False)
    m = s[s.config == "main"]
    reps = sorted(m.rep.unique())
    crit = lambda r: (r.accept_p99_s <= CRIT["p99_s"] and r.accept_p999_s <= CRIT["p999_s"]
                      and r.ratio >= 0.98 and r.failures == 0)
    aud = lambda r: (r.accept_p99_s <= AUDIT["p99_s"] and r.integration_estimate_valid
                     and r.integration_p99_s <= AUDIT["p99_s"] and r.ratio >= 0.98 and r.failures == 0)
    c = pd.read_csv(res / "trillian_full" / "closed_loop.csv")
    per_rep = c[c.config == "main"].groupby("rep").accepted_per_s.max()
    integ = (s[s.integration_estimate_valid & s.valid & (s.failures == 0)]
             .groupby(["config", "target_utilisation"])[["integration_p50_s", "integration_p99_s"]].median())
    integ.to_csv(out / "trillian_integration_delay.csv")
    by_rep = m.pivot_table(index="target_utilisation", columns="rep", values="accept_p99_s")
    by_rep.to_csv(out / "trillian_accept_p99_by_rep.csv")
    return {
        "P3_critical": sustained(m, "target_utilisation", "offered_per_s", crit, reps),
        "P3_audit": sustained(m, "target_utilisation", "offered_per_s", aud, reps),
        "P4": {"per_rep_closed_loop_max": per_rep.round(1).tolist(),
               "cv": float(per_rep.std(ddof=1) / per_rep.mean()),
               "note": "repetitions share one log; capacity declines monotonically as the tree grows"},
        "P5": {"steps": int(len(s)), "invalid": s.loc[~s.valid, ["config", "rep", "target_utilisation", "lag_p99_s"]]
               .to_dict("records"), "max_generator_cpu": float(s.generator_cpu_mean.max())},
        "integration_delay_median_by_config_s": {f"{k[0]} u={k[1]}": [round(float(v.iloc[0]), 4),
                                                                      round(float(v.iloc[1]), 4)]
                                                 for k, v in integ.iterrows()},
    }


def analyse_fabric(res: Path, out: Path) -> dict:
    rows = []
    for f in glob.glob(str(res / "fabric_full" / "latencies" / "*.csv")):
        m = re.match(r".*rep(\d+)_tps(\d+)_w(\d+)\.csv", f)
        d = pd.read_csv(f)
        d["rep"], d["tps"] = int(m[1]), int(m[2])
        rows.append(d)
    d = pd.concat(rows)
    out_rows = []
    for (r, t), g in d.groupby(["rep", "tps"]):
        ok = g[g.ok == 1]
        span = (g.end_ms.max() - g.end_ms.min()) / 1e3
        out_rows.append({"rep": r, "tps": t, "submitted": len(g), "failures": int((g.ok != 1).sum()),
                         "throughput": len(ok) / span, "p50_s": ok.latency_s.quantile(.5),
                         "p99_s": ok.latency_s.quantile(.99), "p999_s": ok.latency_s.quantile(.999)})
    f = pd.DataFrame(out_rows).sort_values(["tps", "rep"])
    f["ratio"] = f.throughput / f.tps
    f["valid"] = True  # Caliper fixed-rate controller; dispatch lag not observable (declared deviation)
    f.to_csv(out / "fabric_rounds.csv", index=False)
    reps = sorted(f.rep.unique())
    crit = lambda r: r.p99_s <= CRIT["p99_s"] and r.p999_s <= CRIT["p999_s"] and r.ratio >= 0.98 and r.failures == 0
    aud = lambda r: r.p99_s <= AUDIT["p99_s"] and r.ratio >= 0.98 and r.failures == 0
    meets = f.groupby("tps").apply(lambda g: bool(g.apply(crit, axis=1).all()), include_groups=False)
    return {
        "P3_critical": sustained(f, "tps", "tps", crit, reps),
        "P3_audit": sustained(f, "tps", "tps", aud, reps),
        "critical_tier_met_by_rate": {int(k): v for k, v in meets.items()},
        "saturated": bool((f.ratio < 0.98).any() or (f.failures > 0).any()),
        "highest_rate_tested": int(f.tps.max()),
        "P4": {"cv_throughput_at_max_rate": float(f[f.tps == f.tps.max()].throughput.std(ddof=1)
                                                  / f[f.tps == f.tps.max()].throughput.mean())},
    }


def headroom(caps: dict, out: Path) -> pd.DataFrame:
    mc = pd.read_csv(ROOT / "data" / "model" / "uq_summary.csv")
    f = bursts.cdr_unattended_shares()["energy"]
    par1 = bursts.par_aligned(f, REF_BURST["period"], REF_BURST["jitter"], 1)
    rows = []
    for r in mc.itertuples():
        for name, cap in caps.items():
            if not cap:
                continue
            for label, demand in (("mean p95", r.p95_events_per_s), ("peak 1 s (p95 mean x PAR)", r.p95_events_per_s * par1)):
                rows.append({"case": r.case, "adoption": r.adoption, "K": r.K, "granularity": r.granularity,
                             "backend_tier": name, "capacity_events_per_s": cap, "demand_metric": label,
                             "demand_events_per_s": demand, "headroom": cap / demand,
                             "instances_needed": max(1, math.ceil(demand / cap))})
    h = pd.DataFrame(rows)
    h.to_csv(out / "headroom.csv", index=False)
    return h


def validate_protocol_digests(digests: dict, protocol_path: Path, digest_path: Path) -> None:
    """Reject mixed campaigns; digest equality alone does not prove pre-registration."""
    if not digest_path.is_file():
        raise RuntimeError("Historical protocol digest is missing; recover original registration evidence.")
    registered = digest_path.read_text().split()
    actual = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    if not registered or registered[0] != actual:
        raise RuntimeError("Protocol differs from registered digest")
    if not digests or any(digest != actual for digest in digests.values()):
        raise RuntimeError("Benchmark runs do not match the registered protocol")


def main() -> int:
    res = Path(sys.argv[1]).resolve()
    out = ROOT / "bench" / "v2" / "analysis" / res.name
    out.mkdir(parents=True, exist_ok=True)
    digests = {d: json.loads((res / d / "run_config.json").read_text())["protocol_sha256"]
               for d in ("pg_full", "trillian_full", "fabric_full")}
    validate_protocol_digests(digests, ROOT / "bench/v2/BENCH_PROTOCOL.json",
                              ROOT / "bench/v2/protocol_digest.txt")
    summary = {"run_id": res.name, "protocol_sha256_in_runs": digests,
               "pg": analyse_pg(res, out), "trillian": analyse_trillian(res, out), "fabric": analyse_fabric(res, out)}
    summary["interpretation"] = {
        "pg_P1_P2": "Historical timing proxies; inconclusive as isolated M/G/1 tests.",
        "trillian_audit": "Component-wise acceptance and FIFO-estimated integration; not paired end-to-end.",
        "fabric_P5": "Not instrumented (fixed-rate controller).",
        "headroom": "Analytical independent balanced partition projection, not deployment measurements."
    }
    caps = {
        "PostgreSQL 1 event/tx, critical tier": summary["pg"]["P3_critical"]["capacity_per_s"],
        "Trillian, critical tier (acceptance)": summary["trillian"]["P3_critical"]["capacity_per_s"],
        "Trillian, audit tier (acceptance + integration)": summary["trillian"]["P3_audit"]["capacity_per_s"],
        "Fabric, audit tier (lower bound, not saturated)": summary["fabric"]["P3_audit"]["capacity_per_s"],
    }
    h = headroom(caps, out)
    summary["headroom_instances_needed_peak_1s"] = (
        h[(h.demand_metric.str.startswith("peak")) & (h.case.str.startswith("Australia")) & (h.K == 0.3)]
        .pivot_table(index="granularity", columns="backend_tier", values="instances_needed").to_dict())
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
