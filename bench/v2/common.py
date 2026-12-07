"""Shared helpers for the v2 benchmarks (protocol check, host split, workload, monitoring)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

V2 = Path(__file__).resolve().parent
ROOT = V2.parents[1]
sys.path.insert(0, str(ROOT))

PROTOCOL = V2 / "BENCH_PROTOCOL.json"
DIGEST = V2 / "protocol_digest.txt"


# --------------------------------------------------------------------------- protocol
def load_protocol(allow_unregistered: bool = False) -> dict:
    """Return the protocol; refuse to run if its SHA-256 differs from the registered digest."""

    actual = hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
    if DIGEST.exists():
        registered = DIGEST.read_text().split()[0]
        if registered != actual:
            raise SystemExit(f"Protocol digest mismatch: {actual} != registered {registered}. "
                             "Do not edit BENCH_PROTOCOL.json after registration.")
    elif not allow_unregistered:
        raise SystemExit("bench/v2/protocol_digest.txt is missing. Register the protocol first "
                         "(HTGL_Ryzen_Runbook.docx, step D4).")
    proto = json.loads(PROTOCOL.read_text())
    proto["_sha256"] = actual
    return proto


# --------------------------------------------------------------------------- host split
def host_env() -> dict:
    """Read bench/v2/host.env (KEY=VALUE lines); environment variables override it."""

    env = {}
    path = V2 / "host.env"
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"')
    for k in list(env):
        env[k] = os.environ.get(k, env[k])
    return env


def parse_cpuset(spec: str) -> list[int]:
    cpus: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            cpus.extend(range(int(a), int(b) + 1))
        else:
            cpus.append(int(part))
    return cpus


def run_id() -> str:
    rid = os.environ.get("HTGL_RUN_ID")
    if not rid:
        raise SystemExit("HTGL_RUN_ID is not set. Use bench/v2/run_all.sh, or export HTGL_RUN_ID first.")
    return rid


def out_dir(component: str) -> Path:
    d = ROOT / "bench" / "results_v2" / run_id() / component
    d.mkdir(parents=True, exist_ok=True)
    return d


# --------------------------------------------------------------------------- docker
def sh(*args: str, check: bool = True, input_: str | None = None) -> str:
    done = subprocess.run(args, capture_output=True, text=True, input=input_)
    if check and done.returncode != 0:
        raise RuntimeError(f"command failed ({done.returncode}): {' '.join(args)}\n{done.stderr[-2000:]}")
    return done.stdout.strip()


def image_digest(ref: str) -> str:
    return sh("docker", "image", "inspect", ref, "--format", "{{json .RepoDigests}}", check=False)


# --------------------------------------------------------------------------- workload
def workload_mix() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Class probabilities and Protobuf record sizes for the calibrated reference case."""

    import model
    import schemas
    t = model.calibration()
    p = model.Inputs(consents_per_consumer=0.3, granularity="session",
                     **model.base_energy_inputs(t), **model.cases(t)["Australia (NECF regions)"])
    rates = model.component_rates(p)
    classes = list(model.CLASSES)
    probs = np.array([float(rates[c]) for c in classes])
    probs /= probs.sum()
    sizes_tab = schemas.record_sizes().set_index("event_class")["bytes_protobuf"]
    sizes = np.array([int(sizes_tab[model.RECORD_CLASS[c]]) for c in classes])
    return probs, sizes, classes


def payload_pool(probs: np.ndarray, sizes: np.ndarray, n: int, seed: int) -> tuple[np.ndarray, list[bytes]]:
    rng = np.random.default_rng(seed)
    cls = rng.choice(len(probs), size=n, p=probs).astype(np.int16)
    return cls, [rng.bytes(int(sizes[c])) for c in cls]


# --------------------------------------------------------------------------- metrics
def pct(x: np.ndarray, q: float) -> float:
    return float(np.percentile(x, q)) if len(x) else float("nan")


def summarise_latency(prefix: str, x: np.ndarray) -> dict:
    if not len(x):
        return {f"{prefix}_n": 0}
    return {f"{prefix}_n": int(len(x)), f"{prefix}_mean_s": float(np.mean(x)), f"{prefix}_p50_s": pct(x, 50),
            f"{prefix}_p99_s": pct(x, 99), f"{prefix}_p999_s": pct(x, 99.9), f"{prefix}_max_s": float(np.max(x))}


def meets(row: dict, prefix: str, tier: dict) -> bool:
    p99, p999 = row.get(f"{prefix}_p99_s", float("inf")), row.get(f"{prefix}_p999_s", float("inf"))
    ok = p99 <= tier["p99_s"]
    if "p999_s" in tier:
        ok = ok and p999 <= tier["p999_s"]
    return bool(ok)


# --------------------------------------------------------------------------- monitor
class CpuMonitor:
    """Samples /proc/stat once per second; reports mean busy fraction of the given CPUs."""

    def __init__(self, cpus: list[int]):
        self.cpus = cpus
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    @staticmethod
    def _read() -> dict[int, tuple[int, int]]:
        out = {}
        for line in Path("/proc/stat").read_text().splitlines():
            if line.startswith("cpu") and line[3:4].isdigit():
                f = line.split()
                vals = list(map(int, f[1:]))
                idle = vals[3] + vals[4]
                out[int(f[0][3:])] = (sum(vals), idle)
        return out

    def _run(self) -> None:
        prev = self._read()
        while not self._stop.wait(1.0):
            cur = self._read()
            busy = []
            for c in self.cpus:
                if c in cur and c in prev:
                    dt = cur[c][0] - prev[c][0]
                    di = cur[c][1] - prev[c][1]
                    if dt > 0:
                        busy.append(1 - di / dt)
            if busy:
                self.samples.append((time.time(), float(np.mean(busy))))
            prev = cur

    def start(self) -> "CpuMonitor":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3)

    def mean_between(self, t0: float, t1: float) -> float:
        vals = [b for t, b in self.samples if t0 <= t <= t1]
        return float(np.mean(vals)) if vals else float("nan")


def write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, default=float) + "\n")
