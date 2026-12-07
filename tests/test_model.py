"""Tests for the v2 workload model and record-size schemas."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model  # noqa: E402
import schemas  # noqa: E402


@pytest.mark.parametrize("n, expected", [(50e6, 350.532090309), (150e6, 1051.318), (450e6, 3153.678)])
def test_v1_baseline_is_a_special_case(n, expected):
    s = model.summarise(model.v1_inputs(n))
    assert s["mean_events_per_s"] == pytest.approx(expected, rel=1e-6)


def test_v1_combined_scenario_is_a_special_case():
    p = replace(model.v1_inputs(450e6), requests_per_consent_day=1.0, der_site_fraction=0.25,
                der_registration_per_year=730.0)
    assert model.summarise(p)["mean_events_per_s"] == pytest.approx(7841.18, abs=0.01)


@pytest.fixture(scope="module")
def calibrated():
    t = model.calibration()
    spec = model.cases(t)["Australia (NECF regions)"]
    return model.Inputs(consents_per_consumer=0.3, **model.base_energy_inputs(t), **spec)


def test_granularity_ordering(calibrated):
    totals = {g: model.summarise(replace(calibrated, granularity=g))["total_per_day"]
              for g in model.GRANULARITIES}
    assert totals["request"] >= totals["session"] >= totals["token"] > totals["consent"]


def test_short_tokens_bind_only_when_sessions_are_frequent(calibrated):
    p = replace(calibrated, granularity="token", token_lifetime_s=600.0)
    sessions = calibrated.requests_per_consent_day / calibrated.calls_per_session
    assert model.decisions_per_consent_day(p) == pytest.approx(min(sessions, 144.0))


def test_vectorised_equals_scalar(calibrated):
    ks = np.array([0.01, 0.1, 1.0])
    vec = model.component_rates(replace(calibrated, consents_per_consumer=ks))
    for i, k in enumerate(ks):
        sca = model.component_rates(replace(calibrated, consents_per_consumer=float(k)))
        for c in model.CLASSES:
            assert vec[c][i] == pytest.approx(float(sca[c]))


def test_dual_trigger_checkpoints(calibrated):
    time_only = model.component_rates(calibrated)["checkpoint"]
    dual = model.component_rates(replace(calibrated, checkpoint_batch_max=10.0))["checkpoint"]
    core = sum(model.component_rates(calibrated)[c] for c in ("consent", "authz", "failed", "revocation", "der"))
    assert dual == pytest.approx(max(float(time_only), float(core) / 10.0))


def test_actor_scaling_exponent(calibrated):
    a1 = model.actors(calibrated)
    a2 = model.actors(replace(calibrated, n_consumers=calibrated.n_consumers * 4))
    assert a2 / a1 == pytest.approx(4 ** calibrated.actor_beta)


def test_invalid_inputs_rejected(calibrated):
    with pytest.raises(ValueError):
        model.component_rates(replace(calibrated, granularity="per-call"))
    with pytest.raises(ValueError):
        model.component_rates(replace(calibrated, server_error_rate=1.0))


def test_schema_size_ordering_and_determinism():
    a, b = schemas.record_sizes(), schemas.record_sizes()
    assert a.equals(b)
    assert (a.bytes_protobuf <= a.bytes_cbor).all() and (a.bytes_cbor <= a.bytes_json).all()
    assert (a.bytes_crypto_raw < a.bytes_protobuf).all()


def test_cbor_and_protobuf_primitives():
    assert schemas._cbor(0) == b"\x00" and schemas._cbor(24) == b"\x18\x18" and schemas._cbor(-1) == b"\x20"
    assert schemas._cbor("a") == b"\x61a" and schemas._cbor(b"\x01") == b"\x41\x01"
    assert schemas._varint(1) == b"\x01" and schemas._varint(300) == b"\xac\x02"
