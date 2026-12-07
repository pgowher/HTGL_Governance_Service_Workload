#!/usr/bin/env python3
"""Post-hoc analysis of the PostgreSQL benchmark (labelled as such in pg_analysis.json).

The pre-specified M/G/1 parameterisation (c_s^2 from inter-completion times at saturation)
failed: group commit releases commits in clumps, so inter-departure variability does not
measure service variability. This script records the failure and the planning-relevant
quantities: the flat-response region, the capacity knee, and the M/D/1 bound.
"""
import json
from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parent / "results"
d = pd.read_csv(RES / "pg_e3_open_loop.csv")
summary = json.loads((RES / "pg_summary.json").read_text())
d["err_mg1"] = d.predicted_mean_s / d.mean_s - 1
d["err_md1"] = d.predicted_mean_s_md1 / d.mean_s - 1
mid = d[(d.utilisation >= 0.3) & (d.utilisation <= 0.9) & d.stable_p99_lt_100ms]
unstable = d[~d.stable_p99_lt_100ms]
out = {
    "label": "POST-HOC analysis; the pre-specified queue model is reported as FAILED",
    "prespecified_model": summary["queue_model"],
    "prespecified_result": "FAIL",
    "prespecified_mean_abs_rel_error_rho_0.3_to_0.8": summary["out_of_sample_mean_abs_rel_error_rho_0.3_to_0.8"],
    "diagnosis": "Group commit completes commits in clumps; inter-completion SCV at saturation (about 7-21) "
                 "does not estimate service-time SCV, so Pollaczek-Khinchine over-predicts delay.",
    "md1_bound_mean_rel_error_rho_0.3_to_0.8": float(mid[mid.utilisation <= 0.8].err_md1.mean()),
    "md1_bound_always_conservative": bool((mid.err_md1 > 0).all()),
    "flat_response_ms_rho_0.3_to_0.9": [float(mid.mean_s.min() * 1e3), float(mid.mean_s.max() * 1e3)],
    "p99_ms_rho_0.3_to_0.9_max": float(mid.p99_s.max() * 1e3),
    "sustained_capacity_events_per_s": summary["sustained_capacity_events_per_s"],
    "first_unstable_offered_per_s": [float(x) for x in unstable.offered_per_s],
    "closed_loop_capacity_by_rep": summary["closed_loop_capacity_tx_per_s_by_rep"],
    "batching_events_per_s": summary["batching_events_per_s"],
    "planning_rule": "Provision against the measured sustained capacity with margin; the textbook single-server "
                     "queue is conservative (safe) by 2-35x for group-commit backends.",
}
(RES / "pg_analysis.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
