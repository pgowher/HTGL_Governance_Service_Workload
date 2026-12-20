"""Tests for uncertainty propagation (uq.py) and burst models (bursts.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bursts  # noqa: E402
import model  # noqa: E402
import uq  # noqa: E402


def test_par_aligned_identities():
    assert bursts.par_aligned(0.0, 3600, 10, 1) == pytest.approx(1.0)
    assert bursts.par_aligned(0.5, 3600, 3600, 1) == pytest.approx(1.0)  # jitter = period -> flat
    assert bursts.par_aligned(1.0, 3600, 60, 60) == pytest.approx(60.0)


def test_par_cluster_and_idc_limits():
    assert bursts.par_cluster(100.0, 0.0, 60, 1) == pytest.approx(1.0)
    assert bursts.par_cluster(100.0, 6000.0, 60, 1) == pytest.approx(2.0)
    assert bursts.idc_cluster(100.0, 0.0, 10, 100) == pytest.approx(1.0)
    no_edge = bursts.idc_cluster(100.0, 100.0, 50, 2500)
    with_edge = bursts.idc_cluster(100.0, 100.0, 50, 2500, spread=0.0, window=900)
    assert no_edge == pytest.approx(with_edge)


def test_closed_forms_match_simulation():
    sim = bursts.simulation_check()
    assert (sim.relative_gap.abs() < 0.05).all(), sim[["mechanism", "params", "window_s", "relative_gap"]]


def test_regime_shift_multipliers_from_data():
    m = bursts.regime_shift_multipliers()
    assert m["cdr_abandonment_surge_multiplier"] > 5
    assert m["elhub_peak_month"].startswith("2022")
    assert m["elhub_switch_surge_multiplier"] > 2


def test_unattended_shares_are_fractions():
    s = bursts.cdr_unattended_shares()
    assert 0 < s["energy"] < s["banking"] < 1


@pytest.fixture(scope="module")
def sobol_session():
    t = model.calibration()
    return uq.sobol(t, "Australia (NECF regions)", 0.3, "session")


def test_closed_form_sobol_matches_numerical(sobol_session):
    top = sobol_session.head(2)
    assert np.allclose(top.S1_closed_form, top.S1_numerical, atol=0.05)
    assert sobol_session.S1_numerical.sum() <= 1.05


def test_monte_carlo_deterministic_and_ordered(monkeypatch):
    monkeypatch.setattr(uq, "N_MC", 2000)
    t = model.calibration()
    import schemas
    sizes = schemas.record_sizes().set_index("event_class")
    a, b = uq.monte_carlo(t, sizes), uq.monte_carlo(t, sizes)
    assert a.equals(b)
    assert (a.p5_events_per_s < a.p50_events_per_s).all() and (a.p50_events_per_s < a.p95_events_per_s).all()


def test_copula_reproduces_observed_rho_s_correlation():
    t = model.calibration()
    spec = model.cases(t)["Australia (NECF regions)"]
    dists = uq.input_distributions("Australia (NECF regions)", spec, t)
    u = np.random.default_rng(1).random((50_000, len(dists)))
    draws = uq.sample(dists, u)
    r = np.corrcoef(np.log(draws["requests_per_consent_day"]), np.log(draws["calls_per_session"]))[0, 1]
    assert r == pytest.approx(uq.rho_s_correlation(), abs=0.03)
    indep = uq.sample(dists, u, corr=0.0)
    assert abs(np.corrcoef(np.log(indep["requests_per_consent_day"]), np.log(indep["calls_per_session"]))[0, 1]) < 0.02


def test_burst_scenarios_within_observed_envelope():
    env = bursts.plausibility_envelope()
    assert (env.modelled_max_PAR_60s_all_scenarios < env.observed_peak_over_average).all()


def test_par_aligned_multi_period_windows():
    import revision_sensitivity
    checks = revision_sensitivity.aligned_boundary_checks()
    assert len(checks) == 84
    assert checks.abs_difference.max() < 1e-9


def test_cluster_idc_boundary_conditions():
    assert bursts.idc_cluster(10, 0, 5, 25, 60, 900) == pytest.approx(1)
    assert bursts.idc_cluster(1, 86400, 1, 1, 60, 60) == pytest.approx(1)
    assert bursts.idc_cluster(1, 86400, 5, 25, 0, 60) == pytest.approx(26/6)
    assert 1 <= bursts.idc_cluster(1, 86400, 5, 25, 60, 60) <= bursts.idc_cluster(1, 86400, 5, 25, 0, 60)
