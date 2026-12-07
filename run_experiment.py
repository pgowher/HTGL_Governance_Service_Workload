#!/usr/bin/env python3
"""Cross-platform, fail-closed runner for the HTGL workload experiment.

This is the portable equivalent of ``run_experiment.ps1`` and works on Linux,
macOS, and Windows with only the Python standard library.  It

1. checks that the bootstrap interpreter is a supported 64-bit CPython;
2. creates (or reuses) an isolated virtual environment;
3. installs the exact dependency lock from ``requirements.txt`` (binary
   wheels only) and verifies that the installed closure equals the lock;
4. runs the ``simUp.py`` and ``plots.py`` self-tests;
5. publishes one data release and the figures for exactly that release;
6. compares the deterministic release-frame digest with the reference
   digests in ``reproduction/expected_fingerprints.json`` when the default
   experiment configuration is used; and
7. writes a reproduction record (platform, interpreter, packages, digests,
   headline values) that can be pooled into a cross-platform table.

Examples
--------
    python run_experiment.py
    python run_experiment.py --no-daily-samples --formats pdf
    python run_experiment.py --skip-plots --record-dir reproduction/records
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import struct
import subprocess
import sys
import venv
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNNER_VERSION = "run-experiment-py-v2-2026-12-03"
CONTRACT_VERSION = "htgl-analytical-release-contract-v1"
SUPPORTED_MINORS = {(3, 12), (3, 13)}
PINNED_TOOLCHAIN = ("pip==26.0.1", "setuptools==82.0.1", "wheel==0.47.0")
EXPECTED_FINGERPRINTS = ROOT / "reproduction" / "expected_fingerprints.json"
DEFAULTS = {"replications": 30, "days_per_replication": 365, "seed": 20260722}


class RunnerError(RuntimeError):
    """Raised for any failed gate; the runner exits non-zero."""


def log(message: str) -> None:
    print(f"[run_experiment] {message}", flush=True)


def run(command: list[str], description: str) -> str:
    log(description)
    completed = subprocess.run(
        command, cwd=ROOT, text=True, capture_output=True, env=_child_env()
    )
    if completed.stdout:
        sys.stdout.write(completed.stdout)
    if completed.returncode != 0:
        sys.stderr.write(completed.stderr)
        raise RunnerError(f"{description} failed with exit code {completed.returncode}")
    return completed.stdout


def _child_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONIOENCODING"] = "utf-8"
    env["MPLBACKEND"] = "Agg"
    env.pop("PYTHONPATH", None)
    return env


def assert_interpreter(allow_unsupported: bool) -> None:
    if platform.python_implementation() != "CPython":
        raise RunnerError("A CPython interpreter is required.")
    if struct.calcsize("P") * 8 != 64:
        raise RunnerError("A 64-bit interpreter is required.")
    minor = sys.version_info[:2]
    if minor not in SUPPORTED_MINORS and not allow_unsupported:
        supported = ", ".join(f"{a}.{b}" for a, b in sorted(SUPPORTED_MINORS))
        raise RunnerError(
            f"CPython {minor[0]}.{minor[1]} is not in the supported set ({supported}). "
            "Use a supported interpreter, or pass --allow-unsupported-python to "
            "attempt the exact lock anyway (wheels may be unavailable)."
        )


def venv_python(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def read_lock(path: Path) -> dict[str, str]:
    lock: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if "==" not in line:
            raise RunnerError(f"Requirement is not exactly pinned: {line!r}")
        name, version = line.split("==", 1)
        lock[_normalise(name)] = version.strip()
    return lock


def _normalise(name: str) -> str:
    return name.strip().lower().replace("_", "-").replace(".", "-")


def installed_closure(python: Path) -> dict[str, str]:
    output = run(
        [str(python), "-m", "pip", "--isolated", "list", "--format=json",
         "--disable-pip-version-check", "--exclude-editable"],
        "Read installed package closure",
    )
    toolchain = {"pip", "setuptools", "wheel"}
    return {
        _normalise(item["name"]): item["version"]
        for item in json.loads(output.splitlines()[-1])
        if _normalise(item["name"]) not in toolchain
    }


def prepare_environment(venv_dir: Path, requirements: Path) -> Path:
    python = venv_python(venv_dir)
    if not python.exists():
        log(f"Create virtual environment {venv_dir}")
        venv.EnvBuilder(with_pip=True, clear=False).create(venv_dir)
    probe = run([str(python), "-c", "import sys; print('%d.%d' % sys.version_info[:2])"],
                "Probe virtual-environment interpreter").strip().splitlines()[-1]
    host = "%d.%d" % sys.version_info[:2]
    if probe != host:
        raise RunnerError(
            f"Existing environment uses CPython {probe} but the runner uses {host}. "
            f"Remove {venv_dir} or pass a different --venv."
        )
    pip = [str(python), "-m", "pip", "--isolated", "--disable-pip-version-check", "--no-input"]
    run(pip + ["install", "--upgrade", *PINNED_TOOLCHAIN], "Install pinned packaging toolchain")
    run(pip + ["install", "--upgrade", "--only-binary=:all:", "--requirement", str(requirements)],
        "Install exact runtime dependency lock")
    run([str(python), "-m", "pip", "--isolated", "check"], "Verify dependency consistency")
    expected, actual = read_lock(requirements), installed_closure(python)
    if expected != actual:
        missing = {k: v for k, v in expected.items() if actual.get(k) != v}
        extra = {k: v for k, v in actual.items() if k not in expected}
        raise RunnerError(f"Installed closure differs from lock. Mismatch: {missing}; extra: {extra}")
    log(f"Installed closure equals the {len(expected)}-package lock.")
    return python


def read_release(root: Path, contract: str) -> tuple[Path, dict]:
    pointer = json.loads((root / "latest.json").read_text(encoding="utf-8"))
    if pointer.get("contract_version") != contract:
        raise RunnerError(f"Unsupported release contract in {root / 'latest.json'}")
    run_dir = (root / pointer["relative_run_directory"]).resolve()
    if root.resolve() not in run_dir.parents or run_dir.name != pointer["run_id"]:
        raise RunnerError("Release pointer escapes its root or disagrees with its run ID.")
    commit = json.loads((run_dir / "RELEASE_COMMIT.json").read_text(encoding="utf-8"))
    if commit.get("complete") is not True:
        raise RunnerError(f"Release {run_dir} is not marked complete.")
    return run_dir, {**pointer, **commit}


def headline_values(run_dir: Path) -> dict[str, float]:
    values: dict[str, float] = {}
    with (run_dir / "analytical_workload_results.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = f"{int(float(row['population'])) // 1_000_000}M_{row['scenario']}"
            for column in ("expected_tps",):
                if column in row:
                    values[key] = float(row[column])
                    break
    return values


def check_expected(fingerprint: str, config_digest: str, daily: bool, is_default: bool) -> str:
    if not is_default or not EXPECTED_FINGERPRINTS.exists():
        return "not_checked (non-default configuration or no reference file)"
    reference = json.loads(EXPECTED_FINGERPRINTS.read_text(encoding="utf-8"))
    if reference.get("configuration_sha256") != config_digest:
        raise RunnerError("Default run produced an unexpected configuration digest.")
    key = "with_daily_samples" if daily else "without_daily_samples"
    expected = reference["deterministic_release_frame_sha256"][key]
    if fingerprint != expected:
        raise RunnerError(
            f"Release-frame digest {fingerprint} differs from the published reference {expected}."
        )
    return f"match ({key})"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--venv", default=".venv-htgl", help="Virtual-environment directory.")
    parser.add_argument("--output-dir", default="htgl_analytical_data")
    parser.add_argument("--artifact-dir", default="analytical_artifacts")
    parser.add_argument("--figure-dir", default="htgl_analytical_figures")
    parser.add_argument("--record-dir", default="reproduction/records",
                        help="Where the reproduction record JSON is written.")
    parser.add_argument("--config", default="", help="Optional strict JSON experiment config.")
    parser.add_argument("--replications", type=int, default=DEFAULTS["replications"])
    parser.add_argument("--days-per-replication", type=int, default=DEFAULTS["days_per_replication"])
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    parser.add_argument("--no-daily-samples", action="store_true")
    parser.add_argument("--formats", nargs="+", choices=("pdf", "png"), default=["pdf", "png"])
    parser.add_argument("--dpi", type=int, default=450)
    parser.add_argument("--primary-only", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--skip-v2", action="store_true",
                        help="Skip the v2 pipeline check (needs archived raw sources in data/raw_sources).")
    parser.add_argument("--use-current-interpreter", action="store_true",
                        help="Skip venv creation and lock installation (development only; "
                             "the record marks the run as unlocked).")
    parser.add_argument("--allow-unsupported-python", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        assert_interpreter(args.allow_unsupported_python or args.use_current_interpreter)
        requirements = ROOT / "requirements.txt"
        if args.use_current_interpreter:
            python, locked = Path(sys.executable), False
            log("Using the current interpreter without the lock (development mode).")
        else:
            python, locked = prepare_environment((ROOT / args.venv).resolve(), requirements), True

        run([str(python), "simUp.py", "--self-test"], "Run simUp.py self-tests")
        if not args.skip_plots:
            run([str(python), "plots.py", "--self-test"], "Run plots.py self-tests")

        data_root = (ROOT / args.output_dir).resolve()
        sim = [str(python), "simUp.py", "--output-dir", str(data_root),
               "--artifact-dir", str((ROOT / args.artifact_dir).resolve()),
               "--replications", str(args.replications),
               "--days-per-replication", str(args.days_per_replication),
               "--seed", str(args.seed)]
        if args.config:
            sim += ["--config", str((ROOT / args.config).resolve())]
        if args.no_daily_samples:
            sim.append("--no-daily-samples")
        run(sim, "Publish analytical workload experiment")
        data_dir, data_release = read_release(data_root, CONTRACT_VERSION)

        figure_release: dict = {}
        if not args.skip_plots:
            figure_root = (ROOT / args.figure_dir).resolve()
            plot = [str(python), "plots.py", "--data-dir", str(data_root),
                    "--figure-dir", str(figure_root), "--formats", *args.formats,
                    "--dpi", str(args.dpi), "--clean"]
            if args.primary_only:
                plot.append("--primary-only")
            run(plot, "Publish figures from the committed experiment")
            _, figure_release = read_release(figure_root, CONTRACT_VERSION)
            if figure_release.get("input_data_run_id") != data_release["run_id"]:
                raise RunnerError("Figure release does not reference this invocation's data run.")

        v2_status = "skipped"
        if not args.skip_v2:
            out = run([str(python), "pipeline_v2.py", "--check"],
                      "Run v2 pipeline (calibration, model, uncertainty, bursts) and check its manifest")
            lines = [l for l in out.splitlines()
                     if l.startswith("[pipeline_v2] all") or "NUMERICALLY EQUIVALENT" in l]
            v2_status = " | ".join(l.removeprefix("[pipeline_v2] ") for l in lines) or \
                "outputs match data/v2_manifest.json"

        is_default = (not args.config and args.replications == DEFAULTS["replications"]
                      and args.days_per_replication == DEFAULTS["days_per_replication"]
                      and args.seed == DEFAULTS["seed"])
        fingerprint = data_release["deterministic_release_frame_sha256"]
        verdict = check_expected(fingerprint, data_release["configuration_sha256"],
                                 not args.no_daily_samples, is_default)

        packages = installed_closure(python) if locked else {}
        record = {
            "runner_version": RUNNER_VERSION,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "locked_environment": locked,
            "packages": packages,
            "data_run_id": data_release["run_id"],
            "figure_run_id": figure_release.get("run_id"),
            "configuration_sha256": data_release["configuration_sha256"],
            "deterministic_release_frame_sha256": fingerprint,
            "daily_samples": not args.no_daily_samples,
            "reference_check": verdict,
            "v2_pipeline_check": v2_status,
            "headline_offered_events_per_s": headline_values(data_dir),
        }
        record_dir = (ROOT / args.record_dir).resolve()
        record_dir.mkdir(parents=True, exist_ok=True)
        name = f"{platform.system().lower()}-py{platform.python_version()}-{data_release['run_id']}.json"
        (record_dir / name).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n",
                                       encoding="utf-8")
        log(f"Reference check: {verdict}")
        log(f"Reproduction record: {record_dir / name}")
        log("Completed successfully.")
        return 0
    except RunnerError as error:
        sys.stderr.write(f"[run_experiment] FAILED: {error}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
