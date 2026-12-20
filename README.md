# HTGL governance-service workload characterization

Code, data and reproducibility artifacts for "Modeling Governance Service Workloads in Consent-Gated Energy Data Spaces: Calibrated Demand and Measured Capacity". The repository contains the calibrated workload model, the uncertainty and sensitivity analyses, the burst model, the pre-registered validation, and the processed results of the pre-registered benchmark of three backends.

## Reproduce the analytical results

Use 64-bit CPython 3.12 or 3.13 and the exact dependency lock in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt -r requirements-dev.txt
python pipeline_v2.py --check        # full reproduction from raw sources
python -m pytest -q                  # test suite, including tests/test_revision_unittest.py
```

`pipeline_v2.py --check` verifies the SHA-256 digest of every registered raw source, regenerates the calibration from them, reruns the model, uncertainty, burst, validation and sensitivity stages, and fails unless all outputs match `data/v2_manifest.json`. Run `python pipeline_v2.py` without `--check` to rewrite the manifest.

Readers who do not download the raw sources can run `python pipeline_v2.py --calibrated-only --check`. It verifies the bundled calibration files against the original v2 manifest in `reproduction/history/original_v2/` and regenerates every downstream result. It does not regenerate the calibration itself.

Two further scripts regenerate derived artifacts:

```bash
python plot_revised_bursts.py        # revision_figures/fig4_clock_aligned_corrected.pdf
python bench/v2/audit_processed.py   # revision_reports/historical_benchmark_diagnostics.json
```

## Layout

- `calibration.py`, `model.py`, `uq.py`, `bursts.py`, `validation.py`, `revision_sensitivity.py`: pipeline stages, run in this order by `pipeline_v2.py`.
- `data/raw_sources/`: archived raw sources, with digests in `data/raw_sources/manifest.json`.
- `data/calibration/`, `data/model/`, `validation/`: pipeline outputs, bound to the manifest.
- `bench/v2/`: pre-registered benchmark protocol, drivers and processed results (`analysis/host_20261203T1212/`).
- `bench/v3/`: prospective PostgreSQL instrumentation follow-up. It has **not** been run, and no result in the paper comes from it.
- `ERRATA.md`, `CHANGELOG_REVISION.md`: corrections and revision changes.
- `reproduction/`: v1 reproduction records and the preserved v2 manifest.

The legacy v1 runner (`run_experiment.py`) is described in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
