# Reproducibility Notes

## Portable execution path (Linux, macOS, Windows)

```bash
python run_experiment.py
```

Use a 64-bit CPython 3.12 or 3.13 as the bootstrap interpreter. The runner
uses only the standard library. It:

- creates an isolated virtual environment (`.venv-htgl` by default);
- installs the exact dependency lock in `requirements.txt` (binary wheels only)
  and fails if the installed closure differs from the lock;
- runs the `simUp.py` and `plots.py` self-tests;
- publishes one data release and the figures for exactly that release;
- compares the deterministic release-frame digest with the published reference
  in `reproduction/expected_fingerprints.json` (default configuration only);
- writes a reproduction record to `reproduction/records/`.

The Windows-only PowerShell runner `run_experiment.ps1` remains available:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_experiment.ps1
```

## Cross-platform reproduction evidence

The deterministic release-frame digest of the default experiment (with daily
samples) is
`516f9daf7d20a68c1f5b3a3fd2f6fff700a8ee9b57f98e84518e5df291424c4c`.
It is identical across:

| Platform | Interpreter | NumPy | pandas | SciPy | Source |
|---|---|---|---|---|---|
| Windows 11 (AMD64) | CPython 3.13.12 | 2.4.4 | 3.0.2 | 1.18.0 | TSC-2026-08-1192 supplement |
| Linux 7.0 (x86_64) | CPython 3.12.16 | 2.3.5 | 2.2.3 | 1.17.0 | `run_experiment.py`, exact lock |
| Linux 7.0 (x86_64) | CPython 3.14.4 | 2.3.5 | 2.3.3 | 1.16.3 | direct `simUp.py` run, unlocked |

Records produced by the runner are kept in `reproduction/records/`.

## Source identity

The tag `tsc-submission-v1` marks commit `6846485`, whose `simUp.py`
(SHA-256 `470e5f47…`) and `plots.py` (`052cd084…`) are the sources bound in the
paper's supplement. Later commits changed docstrings only; one of them removed
the opening line of the `plots.py` docstring and was fixed in `1e45247`.

## What the scripts guarantee

### `simUp.py`

- Strict configuration validation
- Deterministic regeneration of release frames
- Immutable committed output directories
- Cryptographic file inventories and manifests
- Generated claim matrices and verification checks

### `plots.py`

- Input must be a committed analytical release
- Figure renders are generated twice and fingerprint-compared
- Figure metadata and input references are validated
- Output inventories and release manifests are published
