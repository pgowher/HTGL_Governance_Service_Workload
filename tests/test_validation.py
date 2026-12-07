"""Tests for the pre-registered validation runner."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import validation  # noqa: E402


def test_plan_digest_is_enforced(tmp_path, monkeypatch):
    shutil.copy(validation.VAL / "validation_plan.json", tmp_path / "validation_plan.json")
    shutil.copy(validation.VAL / "plan_digest.txt", tmp_path / "plan_digest.txt")
    monkeypatch.setattr(validation, "VAL", tmp_path)
    validation.load_plan()
    plan = json.loads((tmp_path / "validation_plan.json").read_text())
    plan["tests"][0]["pass_if"]["MAPE_max"] = 0.5  # attempt to loosen a threshold
    (tmp_path / "validation_plan.json").write_text(json.dumps(plan))
    with pytest.raises(validation.PlanError):
        validation.load_plan()


def test_every_registered_test_is_scored_once():
    plan = validation.load_plan()
    results = validation.run(plan)
    assert [r["id"] for r in results] == [t["id"] for t in plan["tests"]]
    assert all(r["result"] in ("PASS", "FAIL") for r in results)


def test_results_deterministic():
    plan = validation.load_plan()
    assert validation.run(plan) == validation.run(plan)


def test_v9_nesting_passes():
    res = {r["id"]: r for r in validation.run(validation.load_plan())}
    assert res["V9"]["result"] == "PASS"
