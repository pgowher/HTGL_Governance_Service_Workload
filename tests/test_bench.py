"""Tests for benchmark logic that does not need Docker (queue formula, workload mix, headroom)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
import headroom  # noqa: E402
import model  # noqa: E402
import pg_bench  # noqa: E402


def test_queue_prediction_limits():
    assert pg_bench.queue_prediction(0.0, 1000.0, 1.0, 0.002) == pytest.approx(0.002)
    # M/M/1 waiting time at rho = 0.5 with mu = 1000/s: rho/(mu (1 - rho)) = 1 ms
    assert pg_bench.queue_prediction(500.0, 1000.0, 1.0, 0.0) == pytest.approx(0.001)
    # M/D/1 waits half as long as M/M/1
    assert pg_bench.queue_prediction(500.0, 1000.0, 0.0, 0.0) == pytest.approx(0.0005)


def test_benchmark_workload_matches_model_mix():
    rng = np.random.default_rng(0)
    cls, pay = pg_bench.workload(50_000, rng)
    t = model.calibration()
    p = model.Inputs(consents_per_consumer=0.3, granularity="session",
                     **model.base_energy_inputs(t), **model.cases(t)["Australia (NECF regions)"])
    rates = model.component_rates(p)
    share = np.array([float(rates[c]) for c in model.CLASSES]); share /= share.sum()
    observed = np.bincount(cls, minlength=len(share)) / len(cls)
    assert np.allclose(observed, share, atol=0.01)
    assert len(pay) == 50_000 and min(len(x) for x in pay) > 100


def test_headroom_and_shards(tmp_path, monkeypatch):
    (tmp_path / "pg_summary.json").write_text(json.dumps(
        {"sustained_capacity_events_per_s": 800.0, "batching_events_per_s": {"1": 800.0, "10": 2000.0}}))
    monkeypatch.setattr(headroom, "RES", tmp_path)
    caps = headroom.capacities()
    assert caps["PostgreSQL hash chain, 1 event/tx"] == 800.0
    assert caps["PostgreSQL hash chain, 10 events/tx"] == 2000.0
    headroom.main()
    out = pd.read_csv(tmp_path / "headroom.csv")
    assert np.allclose(out.headroom, out.capacity_events_per_s / out.demand_events_per_s)
    assert (out.shards_needed == np.maximum(1, np.ceil(out.demand_events_per_s / out.capacity_events_per_s))).all()
