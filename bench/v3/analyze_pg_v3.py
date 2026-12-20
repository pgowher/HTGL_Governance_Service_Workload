"""Analyze only a prospectively executed, registered v3 PostgreSQL full run."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import common

PROTO = json.loads(common.PROTOCOL.read_text())
CRIT, AUDIT = PROTO["slos"]["critical_path"], PROTO["slos"]["audit_path"]
LAG_MAX, CPU_MAX = .002, .80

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
    reps = list(range(PROTO["backends"]["B1_postgresql_hash_chain"]["main_experiment"]["repetitions"]))
    g["ratio"] = g.achieved_per_s / g.offered_per_s
    crit = lambda r: (r.resp_p99_s <= CRIT["p99_s"] and r.resp_p999_s <= CRIT["p999_s"]
                      and r.ratio >= 0.98 and r.failures == 0)
    aud = lambda r: r.resp_p99_s <= AUDIT["p99_s"] and r.ratio >= 0.98 and r.failures == 0
    lam = g.achieved_per_s
    g["W_pred_P1"] = pk(lam, g.cal_S_mean_s, g.cal_S_second_moment_s2)
    g["W_pred_P2"] = pk(lam, g.S_mean_s, g.S_second_moment_s2)
    g["err_P1"] = g.W_pred_P1 / g.W_lock_mean_s - 1
    g["err_P2"] = g.W_pred_P2 / g.W_lock_mean_s - 1
    w = g[(g.target_utilisation >= 0.3) & (g.target_utilisation <= 0.85) & g.valid]
    g.to_csv(out / "pg_grid_with_predictions.csv", index=False)
    p1 = {"mape": float(w.err_P1.abs().mean()), "max_abs_error": float(w.err_P1.abs().max()), "steps": int(len(w))}
    complete = len(w) == len(reps) * 6
    p1["complete_grid"] = complete
    p1["pass"] = bool(complete and p1["mape"] <= 0.25 and p1["max_abs_error"] <= 0.50)
    p2 = {"mape": float(w.err_P2.abs().mean()), "steps": int(len(w))}
    p2["complete_grid"] = complete
    p2["pass"] = bool(complete and p2["mape"] <= 0.15)
    c = pd.read_csv(res / "pg_full" / "closed_loop.csv")
    c = c[c.phase.isna()] if "phase" in c else c
    per_rep = c.groupby("rep").events_per_s.max()
    batching = {}
    if (res / "pg_full" / "batching.csv").stat().st_size > 1:
        b = pd.read_csv(res / "pg_full" / "batching.csv")
        cb = pd.read_csv(res / "pg_full" / "closed_loop.csv")
        cb = cb[cb.phase == "batching"].groupby("batch").events_per_s.agg(["mean", "min", "max"])
        batch = b.groupby(["batch", "target_utilisation"]).agg(
            offered=("offered_per_s", "mean"), achieved=("achieved_per_s", "mean"),
            total_p99_max_s=("total_p99_s", "max"), total_p999_max_s=("total_p999_s", "max"))
        batch.to_csv(out / "pg_batching_summary.csv")
        cb.to_csv(out / "pg_batching_closed_loop.csv")
        batching = cb["mean"].round(0).to_dict()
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
        "batching_closed_loop_events_per_s": batching,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    args = parser.parse_args()
    res = args.results_dir.resolve()
    proto = common.load_protocol()
    config = json.loads((res / "pg_full/run_config.json").read_text())
    if config.get("profile") != "full" or config.get("protocol_sha256") != proto["_sha256"]:
        raise RuntimeError("Not a registered v3 full run")
    out = Path(__file__).resolve().parent / "analysis" / res.name
    out.mkdir(parents=True, exist_ok=False)
    summary = analyse_pg(res, out)
    summary["protocol_sha256"] = proto["_sha256"]
    summary["interpretation"] = "P1/P2 compare timing proxies, not exact M/G/1 waiting/service measurements."
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))

if __name__ == "__main__":
    main()
