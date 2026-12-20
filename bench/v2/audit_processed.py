"""Recalculate diagnostics from the supplied historical processed CSVs.
This does not rerun hardware or establish per-event Trillian end-to-end SLOs.
"""
from pathlib import Path
import json
import pandas as pd
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
H = ROOT / "bench/v2/analysis/host_20261203T1212"

def main():
    g = pd.read_csv(H/"pg_grid_with_predictions.csv").query("0.3 <= target_utilisation <= 0.85")
    def mape(es,es2):
        rate=g.achieved_per_s
        pred=rate*es2/(2*(1-rate*es))
        return float((pred/g.W_lock_mean_s-1).abs().mean())
    t=pd.read_csv(H/"trillian_steps.csv").query('config=="main" and target_utilisation==0.5').copy()
    t["p999_component_sum_s"]=t.accept_p999_s+t.integration_p999_s
    h=pd.read_csv(H/"headroom.csv")
    h=h[h.demand_metric.str.startswith("peak")]
    stats={
        "scope":"Historical processed CSVs only; no raw latency replay or hardware rerun.",
        "pg_legacy_proxy_P1_MAPE":mape(g.cal_S_mean_s,g.cal_S_second_moment_s2),
        "pg_legacy_proxy_P2_MAPE":mape(g.S_mean_s,g.S_second_moment_s2),
        "trillian_audit_component_sums":t[["rep","accept_p999_s","integration_p999_s","integrated_fraction","p999_component_sum_s"]].to_dict("records"),
        "max_trillian_p999_component_sum_s":float(t.p999_component_sum_s.max()),
        "fabric_generator_validity":"not instrumented",
        "max_estimated_instances":h.groupby(["backend_tier","granularity"]).instances_needed.max().unstack().astype(int).to_dict("index"),
    }
    out=ROOT/"revision_reports"
    out.mkdir(exist_ok=True)
    (out/"historical_benchmark_diagnostics.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(json.dumps(stats,indent=2))

if __name__=="__main__":
    main()
