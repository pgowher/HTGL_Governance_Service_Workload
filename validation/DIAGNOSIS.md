# Validation results and diagnosis

Plan: `validation_plan.json` (SHA-256 `1d062686…b396d`, committed in `98c4091` before
`validation.py` existed). `validation.py` refuses to run if the plan's digest changes.
Results: `results.json` and `results.csv`.

## Outcome: 6 PASS, 3 FAIL (thresholds unchanged)

| Test | Result | Key metric (threshold) |
|---|---|---|
| V1 CDR banking invocations back-test | **PASS** | MAPE 8.1 % (≤ 15 %); 6/6 inside the 90 % interval (≥ 80 %); bias +2.3 % |
| V2 CDR banking sessions back-test | **FAIL** | MAPE 31.2 % (≤ 20 %); 1/6 inside (≥ 80 %); bias −27 % |
| V3 CDR energy invocations back-test | **FAIL** | MAPE 20.2 % (≤ 20 %); 4/6 inside (≥ 80 %); bias +18 % |
| V4 Transfer banking → energy | **PASS** | MAPE 36.7 % (≤ 50 %); bias **−37 %** |
| V5 Constant per-consent intensity | **PASS** | exponent b = 1.005, 95 % CI [0.91, 1.10] contains 1 |
| V6 Little's-law stock–flow consistency | **PASS** | 77 % of quarters within [0.67, 1.5] (≥ 75 %); banking 91 %, energy 64 % |
| V7 Elhub switching back-test | **FAIL** | MAPE 32.2 % (≤ 25 %); 6/7 inside (≥ 80 %) |
| V8 UK Open Banking intensity stability | **PASS** | 8.5 % change (≤ 15 %) |
| V9 Nesting of the v1 model | **PASS** | exact (0 relative error) |

## Diagnosis of the failures

**V2: session size shifted structurally.** Banking request intensity stayed stable throughout
(V1, V5), but calls per session fell from 9.5–10.5 (2024 to Q3 2025) to 5.9–6.5 (Q4 2025 onward),
a one-quarter break. Sessions per consent therefore rose ~40 %, and a rate fitted before the
break under-predicts by ~30 %. *Interpretation:* load recorded per session is coupled to how data
users batch their calls, a client implementation choice outside the operator's control. This is
a substantive design finding: per-request load was predictable, per-session load was not. The
calibration used in the model (last 4 quarters) already postdates the break.

**V3: energy request intensity fell in late 2026.** For four hold-out quarters errors were 6–12 %
(inside the interval). In Q3 2026 and the partial Q4 2026, invocations per consent fell from ~26
to ~18 per day (−45 %), while consent counts were stable. This coincides with the 2026 surge in
pre-identification abandonments in energy; the cause is not identifiable from public aggregates.
MAPE missed the threshold by 0.2 percentage points; coverage missed by one period.

**V7: consent churn is episodic.** The 2024 rate predicts the first quarter of 2025 within 1 %.
Q4 2025 then shows a +60 % surge, followed by lows in 2026 (−44 % and −36 %). The surge coincides
with the introduction of Norway's *Norgespris* fixed-price option on 1 October 2025 (Elhub
publishes Norgespris counts from that date); a causal link was not tested. The wide fit-period
interval (log-sd 0.29) still covered 6/7 periods, but a static rate is the wrong model for churn.
This supports the existing regime-shift treatment of churn (`burst_regime_shifts.csv`, Elhub
2022 peak 4.6×).

**V4 (passed, but informative):** a banking-calibrated intensity under-predicts energy by 37 %.
Finance analogues are not safe substitutes; energy-native calibration is required, which is what
the model uses.

## Exploratory, post hoc (not pre-registered; does not change any result)

One-quarter-ahead forecasts refitted each quarter on the previous four quarters, which is how an
operator would recalibrate:

| Sector | Quantity | MAPE | Max error |
|---|---|---|---|
| Banking | invocations | 7.3 % | 14.7 % |
| Banking | sessions | 15.9 % | 32.6 % |
| Energy | invocations | 13.4 % | 39.1 % |
| Energy | sessions | 28.0 % | 85.0 % |

## What the paper can claim

1. Governance load scales linearly with active consents (V5), and per-request intensity
   back-tests within 8 % over six held-out quarters (V1).
2. Per-session load is roughly twice as volatile because it depends on client batching
   behaviour (V2, exploratory table). This strengthens the case for treating decision
   granularity as a first-class design lever.
3. Energy-native calibration is necessary (V4), and energy intensity is still non-stationary
   at today's low adoption (V3).
4. Consent churn needs scenario or regime treatment, not a constant rate (V7).
5. The paper reports all nine tests, including the three failures, with this diagnosis.
