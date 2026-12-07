#!/usr/bin/env python3
"""Headroom of measured backends against calibrated governance demand.

Demand: p50 and p95 mean load (uq_summary.csv) for each case x adoption x granularity,
and the p95 peak in 1-s and 60-s windows under a reference burst scenario
(clock-aligned unattended traffic, f = CDR energy unattended share, hourly period,
60-s jitter). Capacity: measured sustained capacities from bench/results.

Headroom = capacity / demand. Where headroom < 1, `shards_needed` is the number of
independent hash chains (e.g. one per data custodian) required at that capacity each.

Usage: python bench/headroom.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bursts  # noqa: E402

RES = ROOT / "bench" / "results"
REF_BURST = {"period": 3600, "jitter": 60}


def capacities() -> dict[str, float]:
    caps = {}
    pg = json.loads((RES / "pg_summary.json").read_text())
    caps["PostgreSQL hash chain, 1 event/tx"] = pg["sustained_capacity_events_per_s"]
    batch = {int(k): v for k, v in pg["batching_events_per_s"].items()}
    caps["PostgreSQL hash chain, 10 events/tx"] = batch[10]
    tpath = RES / "trillian_summary.json"
    if tpath.exists():
        tr = json.loads(tpath.read_text())
        caps["Trillian transparency log"] = tr["sustained_capacity_events_per_s"]
    return caps


def main() -> int:
    mc = pd.read_csv(ROOT / "data" / "model" / "uq_summary.csv")
    f = bursts.cdr_unattended_shares()["energy"]
    par1 = bursts.par_aligned(f, REF_BURST["period"], REF_BURST["jitter"], 1)
    par60 = bursts.par_aligned(f, REF_BURST["period"], REF_BURST["jitter"], 60)
    caps = capacities()
    rows = []
    for r in mc.itertuples():
        for name, cap in caps.items():
            for label, demand in (("mean p50", r.p50_events_per_s), ("mean p95", r.p95_events_per_s),
                                  ("peak 60 s (p95 mean x PAR)", r.p95_events_per_s * par60),
                                  ("peak 1 s (p95 mean x PAR)", r.p95_events_per_s * par1)):
                rows.append({"case": r.case, "adoption": r.adoption, "K": r.K, "granularity": r.granularity,
                             "backend": name, "capacity_events_per_s": cap, "demand_metric": label,
                             "demand_events_per_s": demand, "headroom": cap / demand,
                             "shards_needed": max(1, math.ceil(demand / cap))})
    out = pd.DataFrame(rows)
    out.to_csv(RES / "headroom.csv", index=False, float_format="%.6g")
    meta = {"reference_burst": {**REF_BURST, "f_unattended_energy": f, "PAR_1s": par1, "PAR_60s": par60},
            "capacities_events_per_s": caps}
    (RES / "headroom_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    view = out[(out.adoption.str.startswith("mature")) & (out.granularity.isin(["request", "session", "consent"]))
               & (out.demand_metric.isin(["mean p95", "peak 1 s (p95 mean x PAR)"]))]
    print(view.pivot_table(index=["case", "granularity", "demand_metric"], columns="backend",
                           values="headroom").round(2).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
