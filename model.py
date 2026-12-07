#!/usr/bin/env python3
"""Governance-control-plane (GCP) workload model, v2.

A parameterised family of closed-form models. Each event class is generated
by an explicit mechanism, and the architectural *design levers* are explicit
inputs, so the model shows how much load each design choice causes.

Event classes (events/day):
  consent     R_c   = N_c K nu_c / 365
  authz       R_a   = N_c K g(rho, s, tau, D_c)        (granularity g, below)
  failed      R_f   = R_a eps_srv/(1-eps_srv) (1+r) + N_c K (365/D_c)/365 eps_rej/(1-eps_rej)
  revocation  R_rev = N_c K pi_rev f_out / D_c
  der         R_m   = N_d (nu_reg + nu_fw + nu_set + nu_prog)/365 + N_sites nu_ten/365,
                      N_sites = N_c alpha_d,  N_d = N_sites m
  checkpoint  R_i   = max(N_a 86400/T_i, R_core / B_max)   (B_max = inf -> time-triggered)
  housekeep   R_h   = N_a/T_key + U_pol N_a 12/365 + delta R_rev/f_out
  actors      N_a   = N_a0 (N_c/N_c0)^beta

Authorization granularity g (decisions per consent per day):
  request : rho
  session : rho / s
  token   : min(rho / s, 86400 / tau)
  consent : 1 / D_c   (one decision at grant; capability reused thereafter)

All functions accept NumPy arrays so the uncertainty step can vectorise.
The v1 paper's model is the special case: granularity=request, K rho = 0.5,
K nu_c = 2, alpha_d = 0.1, m = 1, per-DER metadata = 365/yr, N_a = 500,
beta = 0, T_i = 3600 s, and all new classes switched off (see v1_inputs()).

Usage: python model.py   -> data/model/case_estimates.csv
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

import schemas

ROOT = Path(__file__).resolve().parent
CAL = ROOT / "data" / "calibration"
SNAP = ROOT / "data" / "raw_sources" / "snapshots"
OUT = ROOT / "data" / "model"
SECONDS_PER_DAY = 86_400.0
GRANULARITIES = ("request", "session", "token", "consent")
CLASSES = ("consent", "authz", "failed", "revocation", "der", "checkpoint", "housekeep")
RECORD_CLASS = {"consent": "consent_state_change", "authz": "authorization_decision",
                "failed": "failed_authorization", "revocation": "revocation_notice",
                "der": "der_metadata_change", "checkpoint": "integrity_checkpoint",
                "housekeep": "housekeeping"}


@dataclass(frozen=True)
class Inputs:
    # Population and adoption
    n_consumers: float
    consents_per_consumer: float          # K
    # Consent-sharing behaviour (CDR calibrated)
    requests_per_consent_day: float       # rho
    calls_per_session: float              # s
    consent_lifetime_days: float          # D_c
    lifecycle_events_per_consent_year: float  # nu_c
    revocation_share: float               # pi_rev
    server_error_rate: float              # eps_srv
    consent_rejection_rate: float         # eps_rej
    # DER
    der_site_fraction: float              # alpha_d
    devices_per_site: float               # m
    der_registration_per_year: float      # nu_reg (net growth)
    der_firmware_per_year: float          # nu_fw (swept)
    der_settings_per_year: float          # nu_set (swept)
    der_programme_per_year: float         # nu_prog (swept)
    tenancy_change_per_site_year: float   # nu_ten (mobility)
    # Federation actors
    actors_ref: float                     # N_a0
    consumers_ref: float                  # N_c0
    actor_beta: float                     # beta
    # Design levers
    granularity: str = "session"
    token_lifetime_s: float = 600.0       # tau
    checkpoint_interval_s: float = 3600.0  # T_i
    checkpoint_batch_max: float = np.inf  # B_max (inf = time-triggered only)
    revocation_fanout: float = 3.0        # f_out
    retry_factor: float = 0.0             # r
    key_rotation_days: float = 90.0       # T_key
    policy_updates_per_month: float = 1.0  # U_pol
    dispute_fraction: float = 0.001       # delta
    label: str = ""

    def validate(self) -> None:
        if self.granularity not in GRANULARITIES:
            raise ValueError(f"granularity must be one of {GRANULARITIES}")
        for name in ("server_error_rate", "consent_rejection_rate", "revocation_share",
                     "der_site_fraction"):
            v = np.asarray(getattr(self, name))
            if np.any((v < 0) | (v >= 1)):
                raise ValueError(f"{name} must be in [0, 1)")


def actors(p: Inputs):
    return p.actors_ref * (np.asarray(p.n_consumers) / p.consumers_ref) ** p.actor_beta


def decisions_per_consent_day(p: Inputs):
    sessions = np.asarray(p.requests_per_consent_day) / p.calls_per_session
    if p.granularity == "request":
        return np.asarray(p.requests_per_consent_day, dtype=float)
    if p.granularity == "session":
        return sessions
    if p.granularity == "token":
        return np.minimum(sessions, SECONDS_PER_DAY / p.token_lifetime_s)
    return 1.0 / np.asarray(p.consent_lifetime_days)


def component_rates(p: Inputs) -> dict[str, np.ndarray]:
    """Expected events/day per class."""

    p.validate()
    consents = np.asarray(p.n_consumers) * p.consents_per_consumer
    grants_per_day = consents / np.asarray(p.consent_lifetime_days)
    r = {}
    r["consent"] = consents * p.lifecycle_events_per_consent_year / 365.0
    r["authz"] = consents * decisions_per_consent_day(p)
    r["failed"] = (r["authz"] * p.server_error_rate / (1 - p.server_error_rate) * (1 + p.retry_factor)
                   + grants_per_day * p.consent_rejection_rate / (1 - p.consent_rejection_rate))
    revocations = grants_per_day * p.revocation_share  # steady state: endings = grants
    r["revocation"] = revocations * p.revocation_fanout
    sites = np.asarray(p.n_consumers) * p.der_site_fraction
    devices = sites * p.devices_per_site
    per_device = (p.der_registration_per_year + p.der_firmware_per_year + p.der_settings_per_year
                  + p.der_programme_per_year)
    r["der"] = devices * per_device / 365.0 + sites * p.tenancy_change_per_site_year / 365.0
    n_a = actors(p)
    core = r["consent"] + r["authz"] + r["failed"] + r["revocation"] + r["der"]
    r["checkpoint"] = np.maximum(n_a * SECONDS_PER_DAY / p.checkpoint_interval_s,
                                 core / p.checkpoint_batch_max)
    r["housekeep"] = (n_a / p.key_rotation_days + p.policy_updates_per_month * n_a * 12 / 365.0
                      + revocations * p.dispute_fraction)
    keys = list(r)
    arrays = np.broadcast_arrays(*[np.asarray(r[k], dtype=float) for k in keys])
    return {k: np.array(a) for k, a in zip(keys, arrays)}


def summarise(p: Inputs, sizes: pd.DataFrame | None = None) -> dict:
    r = component_rates(p)
    total = sum(r.values())
    out = {f"{k}_per_day": float(np.squeeze(v)) for k, v in r.items()}
    out["total_per_day"] = float(np.squeeze(total))
    out["mean_events_per_s"] = out["total_per_day"] / SECONDS_PER_DAY
    out["actors"] = float(np.squeeze(actors(p)))
    for k in CLASSES:
        out[f"share_{k}"] = out[f"{k}_per_day"] / out["total_per_day"]
    if sizes is not None:
        for fmt in ("protobuf", "cbor", "json"):
            col = f"bytes_{fmt}"
            b = sum(out[f"{k}_per_day"] * float(sizes.loc[RECORD_CLASS[k], col]) for k in CLASSES)
            out[f"logical_gb_per_year_{fmt}"] = b * 365 / 1e9
    return out


# --------------------------------------------------------------------------- #
# Calibrated inputs and case studies
# --------------------------------------------------------------------------- #
def calibration() -> pd.DataFrame:
    return pd.read_csv(CAL / "parameter_calibration.csv")


def cal(table: pd.DataFrame, parameter: str, context: str) -> float:
    row = table[(table.parameter == parameter) & (table.context == context)]
    if len(row) != 1:
        raise KeyError(f"{parameter} / {context}")
    return float(row.estimate.iloc[0])


UNVERIFIED_USED: set[str] = set()


def published(fig_id: str) -> float:
    """Value of a published figure; records it if it has not been verified at source."""

    figs = json.loads((SNAP / "published_figures_week3.json").read_text(encoding="utf-8"))["figures"]
    fig = next(f for f in figs if f["id"] == fig_id)
    if not fig.get("verified", False):
        UNVERIFIED_USED.add(fig_id)
    return fig["value"]


SWEPT_DEFAULTS = {"der_firmware_per_year": 2.0, "der_settings_per_year": 1.0,
                  "der_programme_per_year": 0.2}
ADOPTION = {"low (current energy CDR order)": 0.001, "mid": 0.1,
            "mature (UK open-banking order)": 0.3, "high": 1.0}


def aemo_necf_der() -> dict:
    """Residential DER sites/connections in NECF states (NSW, QLD, SA, TAS, ACT), latest quarter."""

    import calibration as calmod
    folder = sorted(calmod.RAW.glob("aemo_derr_*"))[-1]
    df = calmod._aemo_frame(next(folder.iterdir()))
    res = df[(df.segment == "RESIDENTIAL") & df.state.isin({"NSW", "QLD", "SA", "TAS", "ACT"})]
    sites = float(res.der_sites.sum())
    conns = float(res[["solar_connections", "battery_connections", "other_connections"]].fillna(0).sum().sum())
    return {"sites": sites, "connections": conns, "quarter": folder.name}


def actor_regression_prediction(n_consumers: float, definition: str = "retail_entities") -> float:
    """Actors predicted by the EIA-861 cross-state regression ln N_a = a + beta ln N_c."""

    reg = pd.read_csv(CAL / "beta_regression.csv").set_index("definition").loc[definition]
    return float(np.exp(reg.intercept) * n_consumers ** reg.beta)


def base_energy_inputs(t: pd.DataFrame, **over) -> dict:
    return dict(
        requests_per_consent_day=cal(t, "access_requests_per_authorisation_day", "CDR energy"),
        calls_per_session=cal(t, "calls_per_session", "CDR energy"),
        consent_lifetime_days=cal(t, "consent_mean_lifetime", "CDR energy"),
        lifecycle_events_per_consent_year=cal(t, "consent_lifecycle_events_per_consent_year", "CDR energy"),
        revocation_share=cal(t, "revocation_share_of_consent_endings", "CDR energy"),
        server_error_rate=cal(t, "server_side_error_rate", "CDR energy"),
        consent_rejection_rate=cal(t, "consent_flow_rejected_authorisation_rate", "CDR energy"),
        actor_beta=cal(t, "actor_scaling_exponent_retail_entities", "US states (cross-section)"),
        **SWEPT_DEFAULTS, **over)


def cases(t: pd.DataFrame) -> dict[str, dict]:
    summary = json.loads((CAL / "calibration_summary.json").read_text())["case_studies"]
    au = aemo_necf_der()
    n_au = published("aer_residential_customers_necf_2025q4")
    no, ca = summary["norway"], summary["california"]
    return {
        "Australia (NECF regions)": dict(
            n_consumers=n_au, der_site_fraction=au["sites"] / n_au,
            devices_per_site=au["connections"] / au["sites"],
            der_registration_per_year=cal(t, "der_net_registration_rate", "Australia DER Register"),
            tenancy_change_per_site_year=cal(t, "tenancy_change_rate_owner_adjusted", "Australia"),
            actors_ref=cal(t, "federation_actors_cdr_registered", "Australia CDR energy"),
            consumers_ref=n_au),
        "California": dict(
            n_consumers=ca["N_c"],
            der_site_fraction=cal(t, "der_adoption_fraction_residential", "California residential")
            * ca["N_c_residential"] / ca["N_c"],
            devices_per_site=1 + cal(t, "battery_attach_ratio_residential", "California residential"),
            der_registration_per_year=cal(t, "der_net_registration_rate", "California residential PV"),
            tenancy_change_per_site_year=cal(t, "tenancy_change_rate_owner_occupied", "United States"),
            actors_ref=ca["N_a_retail_entities"], consumers_ref=ca["N_c"]),
        "Norway": dict(
            n_consumers=no["N_c_metering_points"],
            der_site_fraction=cal(t, "prosumer_share_of_metering_points", "Norway"),
            devices_per_site=1.0,
            der_registration_per_year=cal(t, "der_net_registration_rate", "Norway prosumer metering points"),
            tenancy_change_per_site_year=cal(t, "tenancy_change_rate_owner_adjusted", "Norway"),
            actors_ref=float(sum(no["N_a_by_type"].values())), consumers_ref=no["N_c_metering_points"]),
    }


def v1_inputs(n_consumers: float) -> Inputs:
    """The v1 paper's baseline as a special case of the v2 model."""

    return Inputs(
        n_consumers=n_consumers, consents_per_consumer=1.0, requests_per_consent_day=0.5,
        calls_per_session=1.0, consent_lifetime_days=1e18, lifecycle_events_per_consent_year=2.0,
        revocation_share=0.0, server_error_rate=0.0, consent_rejection_rate=0.0,
        der_site_fraction=0.10, devices_per_site=1.0, der_registration_per_year=365.0,
        der_firmware_per_year=0.0, der_settings_per_year=0.0, der_programme_per_year=0.0,
        tenancy_change_per_site_year=0.0, actors_ref=500, consumers_ref=n_consumers, actor_beta=0.0,
        granularity="request", checkpoint_interval_s=3600.0, revocation_fanout=0.0,
        key_rotation_days=np.inf, policy_updates_per_month=0.0, dispute_fraction=0.0, label="v1")


def run_cases() -> pd.DataFrame:
    t = calibration()
    sizes = schemas.record_sizes().set_index("event_class")
    rows = []
    for case, spec in cases(t).items():
        for adoption, k in ADOPTION.items():
            for g in GRANULARITIES:
                p = Inputs(consents_per_consumer=k, granularity=g, label=case,
                           **base_energy_inputs(t), **spec)
                flags = "aer_residential_customers_necf_2025q4" if (
                    case.startswith("Australia") and "aer_residential_customers_necf_2025q4" in UNVERIFIED_USED) else ""
                rows.append({"case": case, "adoption": adoption, "K": k, "granularity": g,
                             "unverified_inputs": flags,
                             "n_consumers": p.n_consumers, "der_sites": p.n_consumers * p.der_site_fraction,
                             **summarise(p, sizes)})
    return pd.DataFrame(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    table = run_cases()
    table.to_csv(OUT / "case_estimates.csv", index=False, float_format="%.10g")
    pd.set_option("display.width", 220)
    view = table[table.adoption.str.startswith("mature")][
        ["case", "granularity", "mean_events_per_s", "share_authz", "share_der", "share_consent",
         "share_checkpoint", "logical_gb_per_year_protobuf", "logical_gb_per_year_json"]]
    print(view.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
