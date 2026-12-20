#!/usr/bin/env python3
"""Run the v2 analysis pipeline end to end and bind its outputs to a manifest.

Stages (each fail-closed): source-digest verification -> calibration -> record
sizes -> workload model -> uncertainty -> bursts. The manifest records the
SHA-256 of every code file and every output, plus the interpreter and package
versions.

    python pipeline_v2.py            # run and (re)write data/v2_manifest.json
    python pipeline_v2.py --check    # run and fail unless outputs match the manifest

Check rule: an output passes if its SHA-256 equals the manifest. Text outputs (.csv,
.json, .txt, .md) are hashed with line endings normalised to LF, so the CRLF endings
that pandas and Python write on Windows do not count as a difference. A CSV or JSON
output whose hash differs still passes as "numerically equivalent" if its structure
(CSV: header, shape; JSON: keys, list lengths, types) and every text value are identical
and every number satisfies
|new - ref| <= CSV_TOLERANCE["atol"] + CSV_TOLERANCE["rtol"] * |ref|.
This admits only floating-point noise from CPU-specific numerics (e.g. AVX-512 vs AVX2
summation order in Monte Carlo estimators); any other difference fails. Code files must
always match exactly. Equivalent files are restored to the reference bytes afterwards,
so the working tree stays clean, and the differences are reported.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import math
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "data" / "v2_manifest.json"
STAGES = [
    ["fetch_sources.py", "--verify"],
    ["calibration.py", "--check"],
    ["schemas.py"],
    ["model.py"],
    ["uq.py"],
    ["bursts.py"],
    ["validation.py"],
    ["revision_sensitivity.py"],
]
CODE = ["fetch_sources.py", "calibration.py", "schemas.py", "model.py", "uq.py", "bursts.py",
        "validation.py", "pipeline_v2.py", "revision_sensitivity.py", "data/sources.json", "validation/validation_plan.json"]
OUTPUT_DIRS = ["data/calibration", "data/model", "validation"]
PACKAGES = ["numpy", "pandas", "scipy", "openpyxl", "xlrd"]
CSV_TOLERANCE = {"rtol": 1e-7, "atol": 1e-12}


TEXT_SUFFIXES = {".csv", ".json", ".txt", ".md"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def output_sha(path: Path) -> str:
    """SHA-256 of an output; text outputs are hashed with CRLF normalised to LF."""
    data = path.read_bytes()
    if path.suffix in TEXT_SUFFIXES:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def snapshot() -> dict:
    outputs = {}
    for d in OUTPUT_DIRS:
        for f in sorted((ROOT / d).glob("*")):
            if f.is_file():
                outputs[f.relative_to(ROOT).as_posix()] = output_sha(f)
    return {
        "code_sha256": {c: sha(ROOT / c) for c in CODE},
        "outputs_sha256": outputs,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "packages": {p: importlib.metadata.version(p) for p in PACKAGES}},
    }


def compare_csv(ref_bytes: bytes, new_path: Path) -> tuple[bool, str]:
    """Return (equivalent, detail) for a CSV output against its reference bytes."""

    ref = list(csv.reader(io.StringIO(ref_bytes.decode("utf-8"), newline="")))
    new = list(csv.reader(io.StringIO(new_path.read_bytes().decode("utf-8"), newline="")))
    if len(ref) != len(new) or (ref and ref[0] != new[0]):
        return False, "header or number of rows differs"
    cells, max_abs, max_rel = 0, 0.0, 0.0
    for row, (ra, rn) in enumerate(zip(ref[1:], new[1:]), start=2):
        if len(ra) != len(rn):
            return False, f"row {row}: number of cells differs"
        for x, y in zip(ra, rn):
            if x == y:
                continue
            try:
                fx, fy = float(x), float(y)
            except ValueError:
                return False, f"row {row}: text cell differs ({x!r} vs {y!r})"
            if not (math.isfinite(fx) and math.isfinite(fy)):
                return False, f"row {row}: non-finite value differs ({x!r} vs {y!r})"
            diff = abs(fx - fy)
            if diff > CSV_TOLERANCE["atol"] + CSV_TOLERANCE["rtol"] * abs(fx):
                return False, f"row {row}: {x} vs {y} exceeds tolerance {CSV_TOLERANCE}"
            cells += 1
            max_abs = max(max_abs, diff)
            if fx != 0:
                max_rel = max(max_rel, diff / abs(fx))
    return True, f"{cells} numeric cells differ; max abs {max_abs:.3g}, max rel {max_rel:.3g}"


def compare_json(ref_bytes: bytes, new_path: Path) -> tuple[bool, str]:
    """Return (equivalent, detail) for a JSON output: same structure, numbers within tolerance."""

    stats = {"n": 0, "abs": 0.0, "rel": 0.0}

    def walk(a, b, where: str) -> str | None:
        if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str):
            return None if a == b else f"{where}: {a!r} vs {b!r}"
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if a == b:
                return None
            if not (math.isfinite(a) and math.isfinite(b)):
                return f"{where}: non-finite value differs ({a!r} vs {b!r})"
            diff = abs(a - b)
            if diff > CSV_TOLERANCE["atol"] + CSV_TOLERANCE["rtol"] * abs(a):
                return f"{where}: {a} vs {b} exceeds tolerance {CSV_TOLERANCE}"
            stats["n"] += 1
            stats["abs"] = max(stats["abs"], diff)
            if a:
                stats["rel"] = max(stats["rel"], diff / abs(a))
            return None
        if isinstance(a, dict) and isinstance(b, dict):
            if a.keys() != b.keys():
                return f"{where}: keys differ"
            return next((e for k in a if (e := walk(a[k], b[k], f"{where}.{k}"))), None)
        if isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                return f"{where}: list lengths differ"
            return next((e for i, (x, y) in enumerate(zip(a, b)) if (e := walk(x, y, f"{where}[{i}]"))), None)
        return f"{where}: types differ ({type(a).__name__} vs {type(b).__name__})"

    err = walk(json.loads(ref_bytes), json.loads(new_path.read_bytes()), "$")
    if err:
        return False, err
    return True, f"{stats['n']} numbers differ; max abs {stats['abs']:.3g}, max rel {stats['rel']:.3g}"


def verify_bundled_calibration() -> None:
    """Fail closed unless the shipped calibration files match the original archive.
    This checks integrity, not raw-source regeneration."""
    original = json.loads((ROOT / "reproduction/history/original_v2/v2_manifest.json").read_text())
    expected = {k: h for k, h in original["outputs_sha256"].items()
                if k.startswith("data/calibration/")}
    if not expected:
        raise SystemExit("No historical calibration fingerprints")
    for name, digest in expected.items():
        p = ROOT / name
        if not p.is_file() or output_sha(p) != digest:
            raise SystemExit(f"Bundled calibration mismatch: {name}")
    print(f"[pipeline_v2] verified {len(expected)} bundled calibration files; RAW-SOURCE REGENERATION SKIPPED", flush=True)


def run_stages(calibrated_only: bool = False) -> None:
    if calibrated_only:
        verify_bundled_calibration()
    for stage in (STAGES[2:] if calibrated_only else STAGES):
        print(f"[pipeline_v2] {' '.join(stage)}", flush=True)
        done = subprocess.run([sys.executable, *stage], cwd=ROOT, capture_output=True, text=True)
        if done.returncode != 0:
            sys.stderr.write(done.stdout[-2000:] + done.stderr[-4000:])
            raise SystemExit(f"[pipeline_v2] FAILED at {stage[0]}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--calibrated-only", action="store_true",
                        help="verify bundled calibration fingerprints; rerun downstream stages only")
    args = parser.parse_args(argv)
    ref = json.loads(MANIFEST.read_text(encoding="utf-8")) if args.check else None
    reference_bytes: dict[str, bytes] = {}
    if ref:  # keep the committed CSV/JSON outputs that match the manifest, for the tolerance check
        for k, h in ref["outputs_sha256"].items():
            p = ROOT / k
            if k.endswith((".csv", ".json")) and p.is_file() and output_sha(p) == h:
                reference_bytes[k] = p.read_bytes()
    run_stages(args.calibrated_only)
    snap = snapshot()
    snap["verification_scope"] = (
        "bundled calibration verified; downstream analysis regenerated; raw-source regeneration not performed"
        if args.calibrated_only else "full raw-source verification and calibration regeneration" 
    )
    snap["revision"] = "post-review analytical revision"
    if ref:
        diffs = sorted(k for k, v in snap["outputs_sha256"].items() if ref["outputs_sha256"].get(k) != v)
        missing = set(ref["outputs_sha256"]) - set(snap["outputs_sha256"])
        code = {k for k, v in snap["code_sha256"].items() if ref["code_sha256"].get(k) != v}
        equivalent, failed = {}, {}
        for k in diffs:
            if k not in reference_bytes:
                failed[k] = ("not a CSV/JSON, new output, or working copy already differed from the manifest "
                             "before the run")
                continue
            compare = compare_json if k.endswith(".json") else compare_csv
            ok, detail = compare(reference_bytes[k], ROOT / k)
            (equivalent if ok else failed)[k] = detail
        for k, detail in equivalent.items():
            (ROOT / k).write_bytes(reference_bytes[k])
            print(f"[pipeline_v2] NUMERICALLY EQUIVALENT {k}: {detail} "
                  f"(tolerance {CSV_TOLERANCE}; reference bytes restored)")
        if failed or missing or code:
            for k, detail in failed.items():
                print(f"[pipeline_v2] differs: {k}: {detail}")
            print(f"[pipeline_v2] MISMATCH outputs={sorted(failed)} missing={sorted(missing)} code={sorted(code)}")
            return 1
        n, e = len(snap["outputs_sha256"]), len(equivalent)
        print(f"[pipeline_v2] all {n} outputs match the manifest: {n - e} identical "
              f"(text line endings normalised), {e} numerically equivalent")
        return 0
    MANIFEST.write_text(json.dumps(snap, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[pipeline_v2] manifest written: {len(snap['outputs_sha256'])} outputs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
