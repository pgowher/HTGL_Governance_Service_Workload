"""Tests for the Stage 1/2 source gate and the Stage 2 calibration."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calibration  # noqa: E402
import fetch_sources  # noqa: E402


@pytest.fixture(scope="module")
def result():
    return calibration.calibrate()


def test_manifest_verifies():
    manifest = fetch_sources.verify_manifest()
    assert len(manifest["entries"]) >= 30


def test_manifest_detects_tampering(tmp_path, monkeypatch):
    data = tmp_path / "data" / "raw_sources" / "x"
    data.mkdir(parents=True)
    (data / "file.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    manifest = {"schema_version": 1, "entries": {"x": {
        "path": "data/raw_sources/x/file.csv", "bytes": 8,
        "sha256": hashlib.sha256(b"a,b\n1,2\n").hexdigest()}}}
    (tmp_path / "data" / "raw_sources" / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(fetch_sources, "ROOT", tmp_path)
    monkeypatch.setattr(fetch_sources, "MANIFEST", tmp_path / "data" / "raw_sources" / "manifest.json")
    fetch_sources.verify_manifest()
    (data / "file.csv").write_text("a,b\n1,3\n", encoding="utf-8")
    with pytest.raises(fetch_sources.SourceError):
        fetch_sources.verify_manifest()


def test_invariants(result):
    calibration.check(result)


def test_deterministic_outputs(result):
    again = calibration.calibrate()
    assert again["summary"]["outputs_sha256"] == result["summary"]["outputs_sha256"]


def test_cdr_mode_and_interval_scope(result):
    assert result["summary"]["cdr_mode"] == "quarterly_transcription"
    cdr_rows = result["table"][result["table"].context.str.startswith("CDR")]
    assert (cdr_rows.interval_scope == "temporal").all()


def test_snapshot_fallback_still_works(monkeypatch, tmp_path):
    monkeypatch.setattr(calibration, "CDR_QUARTERLY", tmp_path / "absent.json")
    params, mode, frame = calibration.cdr_params()
    assert mode == "snapshot_30d" and frame.empty and len(params) > 0


def test_export_without_parser_fails_closed(tmp_path, monkeypatch):
    export = tmp_path / "cdr_get_metrics_export.csv"
    export.write_text("placeholder\n", encoding="utf-8")
    monkeypatch.setattr(calibration, "CDR_EXPORT", export)
    with pytest.raises(calibration.CalibrationError):
        calibration.cdr_params()


def test_transcription_rows_sum_to_totals():
    data = json.loads(calibration.CDR_QUARTERLY.read_text())
    for block in ("consent_metrics_cumulative", "api_invocations_cumulative", "abandonments_cumulative"):
        for row in data[block]["rows"]:
            nbl = row["non_bank_lending"] or [0] * len(row["total"])
            assert [b + e + n for b, e, n in zip(row["banking"], row["energy"], nbl)] == row["total"]


def test_transcription_is_monotone_cumulative():
    q = calibration.cdr_quarterly_frame()
    flows = [c for c in q.columns if c.startswith(("consent_", "api_"))]
    assert (q[flows] >= 0).all().all()


def test_littles_law_consistency():
    q = calibration.cdr_quarterly_frame().dropna(subset=["active_mean"])
    lhs = q.lifetime_days * q.consent_new_ongoing / q.days
    assert np.allclose(lhs, q.active_mean, rtol=1e-12)


def test_beta_matches_numpy_polyfit(result):
    states = pd.read_csv(calibration.OUT / "us_states.csv", index_col=0)
    slope = np.polyfit(np.log(states.customers_total), np.log(states.distribution_utilities), 1)[0]
    row = result["table"].query(
        "parameter == 'actor_scaling_exponent_distribution_utilities'").iloc[0]
    assert row.estimate == pytest.approx(slope, rel=1e-9)
    assert len(states) == 51


def test_distributions_reproduce_estimates(result):
    for _, row in result["table"].iterrows():
        params = json.loads(row.dist_params)
        if row.distribution == "lognormal":
            assert np.exp(params["mu"]) == pytest.approx(row.estimate, rel=1e-5)
        elif row.distribution == "beta":
            assert params["a"] / (params["a"] + params["b"]) == pytest.approx(row.estimate, rel=1e-4)


def test_tenancy_rates_are_owner_adjusted_and_bounded(result):
    t = result["table"]
    rows = t[t.parameter.str.startswith("tenancy_change_rate")]
    assert set(rows.context) == {"United States", "Australia", "Norway"}
    us = rows[rows.context == "United States"].iloc[0]
    assert us.estimate == pytest.approx(0.055) and us.upper == pytest.approx(0.093)
    assert (rows.estimate <= rows.upper).all() and (rows.upper <= 0.15).all()


def test_australian_actor_count_from_register(result):
    row = result["table"].query("parameter == 'federation_actors_cdr_registered'").iloc[0]
    holders = json.loads((calibration.RAW / "cdr_register_energy_data_holders"
                          / "energy_data_holder_brands.json").read_text())["data"]
    recips = json.loads((calibration.RAW / "cdr_register_data_recipients" / "data_recipients.json").read_text())["data"]
    assert row.estimate == len(holders) + sum(r["status"] == "ACTIVE" for r in recips)


def test_norway_has_own_der_growth(result):
    row = result["table"].query("parameter == 'der_net_registration_rate' and "
                                "context == 'Norway prosumer metering points'").iloc[0]
    assert 0 < row.lower < row.estimate < row.upper < 0.5
