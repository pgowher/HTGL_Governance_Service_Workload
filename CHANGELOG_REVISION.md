# TSC revision: implemented code and artifact changes

| Area | Implemented revision | Evidence |
|---|---|---|
| Clock-aligned aggregation | Exact aligned-window peak-to-average ratio with integer-period and partial-period decomposition; input validation | `bursts.py`, `aligned_boundary_checks.csv`, corrected Fig. 4 |
| Arrival dispersion | Continuous IDC expression and consistent boundary treatment | `bursts.py`, `tests/test_revision_unittest.py` |
| Abandonment storm | Replace baseline rejection count with checkpoint failure accounting that includes abandonment, rather than double-counting rejections | `bursts.py`, regenerated regime-shift results |
| Calibration language | Distribution interpretation clarified; diagnosis percentage corrected to approximately −31% | `calibration.py`, `validation/DIAGNOSIS.md` |
| Failure-record policy | Separate independent error records from per-granularity baseline rules; avoid double-counting validation failures | `revision_sensitivity.py`, `failure_policy_sensitivity.csv` |
| Distribution uncertainty | Triangular alternatives and reproducible Monte Carlo comparison | `distribution_sensitivity.csv` |
| Actor population extrapolation | Explicit reference-population power-law beta sensitivity | `actor_scaling_sensitivity.csv` |
| Reproduction boundaries | Strict raw-source gate; explicit fingerprinted calibrated-only option | `pipeline_v2.py`, `data/v2_manifest.json`, original manifest preserved |
| Benchmark provenance | v2 analysis rejects absent/mismatched protocol digests; historical processed summaries are preserved | `bench/v2/analyze_v2.py`, `bench/v2/audit_processed.py` |
| PostgreSQL timing | Separate prospective v3 instrument with explicit row lock and client acknowledgment timing; timing proxies, not true server lock-hold time | `bench/v3/` |
| Evidence interpretation | Processed-only P1/P2 MAPE, Trillian component-percentile sums, Fabric generator limitation, estimated headroom | `revision_reports/historical_benchmark_diagnostics.json` |
| Regression checks | Standalone stdlib unittest checks and additions to existing pytest suite | `tests/` |

## Reference outputs

- Australia, K=0.3: independent error-record consent rate 10.82134836 events/s,
  request-to-consent ratio 48.88198389 (analytical sensitivity).
- Australia, K=0.3, session granularity: triangular p95/p5 1.689052269.
- Australia-referenced consent actor sensitivity: 450 million consumers, beta 0.52,
  about 1,002.11 estimated actors and 100.39 mean events/s (scenario, not measurement).
- 84 aligned-window boundary test cases.
- Historical PostgreSQL timing-proxy P1/P2 MAPE: 43.32% and 42.07%; neither
  satisfies the corresponding prespecified mean-error criterion. Do not frame this
  as successful validation of the pure M/G/1 model.
- Historical Trillian: maximum sum of separate p99.9 components 0.66257 s.
  This is not an observed end-to-end p99.9. Do not relabel it as such.
- Fabric generator validity was not instrumented; historical estimated capacity
  is a lower bound, not a verified saturation point.
- v3 benchmark hardware execution, full-source recalibration, and raw benchmark
  replay remain outstanding. No simulated results or invented log files were
  inserted to stand in for these missing measurements.

## Merge into the full-source repository

This repository merges the revision above into the full-source repository, which
holds all 36 registered raw source files. The full pipeline (`python pipeline_v2.py`)
therefore regenerates the calibration from raw sources, and the manifest it writes
covers full reproduction. `--calibrated-only` remains available for readers who
do not download the raw sources. The benchmark analysis folder is named
`bench/v2/analysis/host_20261203T1212/`. Revised and full-source releases give
identical analytical outputs.
