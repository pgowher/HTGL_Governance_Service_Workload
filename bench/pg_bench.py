#!/usr/bin/env python3
"""Demand-to-capacity benchmark, backend B1: PostgreSQL hash-chained append log.

Every governance event is appended in its own durable transaction (fsync on,
synchronous_commit on) by a PL/pgSQL function that locks the chain head and
computes  h_i = SHA-256(h_{i-1} || record_i).  The head-row lock serialises
appends, so the backend behaves as a single-server queue.

Experiments
  E1  sequential client: latency at near-zero load (minimum response time D)
  E2  closed-loop saturation with many clients: bottleneck capacity mu and the
      squared coefficient of variation of inter-completion times (c_s^2)
  E3  open-loop Poisson arrivals at utilisation 0.1..0.9 of mu: measured mean
      response time vs the M/G/1 prediction T = D + rho/mu (1 + c_s^2) / (2 (1 - rho))
  E4  batching lever: capacity with 1, 10, 100 events per transaction

Records have the measured Protobuf sizes (schemas.py) and the calibrated event
mix (model.py, per-session decisions, Australia, K = 0.3).

Usage: .venv-bench/bin/python bench/pg_bench.py [--quick]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "bench" / "results"
IMAGE = "postgres:16.4@sha256:e62fbf9d3e2b49816a32c400ed2dba83e3b361e6833e624024309c35d334b412"
NAME = "htgl-bench-pg"
PORT = 55432
CPUS, MEM = "4", "4g"
DSN = f"postgresql://bench:bench@127.0.0.1:{PORT}/gov"
SEED = 20261201

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS pgcrypto;
DROP TABLE IF EXISTS gov_log; DROP TABLE IF EXISTS chain_head;
CREATE TABLE chain_head (id int PRIMARY KEY, seq bigint NOT NULL, hash bytea NOT NULL);
INSERT INTO chain_head VALUES (1, 0, decode(repeat('00', 32), 'hex'));
CREATE TABLE gov_log (seq bigint PRIMARY KEY, event_class smallint NOT NULL, payload bytea NOT NULL,
                      hash bytea NOT NULL, ts timestamptz NOT NULL DEFAULT clock_timestamp());
CREATE OR REPLACE FUNCTION append_event(cls smallint, p bytea) RETURNS bigint AS $$
DECLARE s bigint; h bytea;
BEGIN
  UPDATE chain_head SET seq = seq + 1, hash = digest(hash || p, 'sha256') WHERE id = 1 RETURNING seq, hash INTO s, h;
  INSERT INTO gov_log (seq, event_class, payload, hash) VALUES (s, cls, p, h);
  RETURN s;
END $$ LANGUAGE plpgsql;
CREATE OR REPLACE FUNCTION append_batch(cls smallint[], p bytea[]) RETURNS bigint AS $$
DECLARE s bigint; h bytea; i int;
BEGIN
  FOR i IN 1 .. array_length(p, 1) LOOP
    UPDATE chain_head SET seq = seq + 1, hash = digest(hash || p[i], 'sha256') WHERE id = 1 RETURNING seq, hash INTO s, h;
    INSERT INTO gov_log (seq, event_class, payload, hash) VALUES (s, cls[i], p[i], h);
  END LOOP;
  RETURN s;
END $$ LANGUAGE plpgsql;
CREATE OR REPLACE FUNCTION verify_chain() RETURNS boolean AS $$
DECLARE r record; h bytea := decode(repeat('00', 32), 'hex');
BEGIN
  FOR r IN SELECT payload, hash FROM gov_log ORDER BY seq LOOP
    h := digest(h || r.payload, 'sha256');
    IF h <> r.hash THEN RETURN false; END IF;
  END LOOP;
  RETURN true;
END $$ LANGUAGE plpgsql;
"""


def sh(*args: str, check: bool = True) -> str:
    return subprocess.run(args, capture_output=True, text=True, check=check).stdout.strip()


def start_backend() -> None:
    sh("docker", "rm", "-f", NAME, check=False)
    sh("docker", "volume", "rm", "-f", f"{NAME}-data", check=False)
    sh("docker", "run", "-d", "--name", NAME, "--cpus", CPUS, "--memory", MEM,
       "-e", "POSTGRES_USER=bench", "-e", "POSTGRES_PASSWORD=bench", "-e", "POSTGRES_DB=gov",
       "-v", f"{NAME}-data:/var/lib/postgresql/data", "-p", f"127.0.0.1:{PORT}:5432", IMAGE,
       "-c", "fsync=on", "-c", "synchronous_commit=on", "-c", "max_connections=200",
       "-c", "shared_buffers=1GB")
    for _ in range(60):
        if "accepting connections" in sh("docker", "exec", NAME, "pg_isready", "-U", "bench", check=False):
            time.sleep(1.0)
            return
        time.sleep(1.0)
    raise RuntimeError("PostgreSQL did not start")


def stop_backend() -> None:
    sh("docker", "rm", "-f", NAME, check=False)
    sh("docker", "volume", "rm", "-f", f"{NAME}-data", check=False)


def workload(n: int, rng: np.random.Generator) -> tuple[np.ndarray, list[bytes]]:
    import model
    import schemas
    t = model.calibration()
    p = model.Inputs(consents_per_consumer=0.3, granularity="session",
                     **model.base_energy_inputs(t), **model.cases(t)["Australia (NECF regions)"])
    rates = model.component_rates(p)
    classes = list(model.CLASSES)
    share = np.array([float(rates[c]) for c in classes])
    share /= share.sum()
    sizes = schemas.record_sizes().set_index("event_class")["bytes_protobuf"]
    cls = rng.choice(len(classes), size=n, p=share)
    payloads = [rng.bytes(int(sizes[model.RECORD_CLASS[classes[c]]])) for c in cls]
    return cls.astype(np.int16), payloads


async def e1_sequential(pool, cls, pay, n: int) -> pd.DataFrame:
    lat = []
    async with pool.acquire() as con:
        for i in range(n):
            t0 = time.perf_counter()
            await con.fetchval("SELECT append_event($1, $2)", int(cls[i]), pay[i])
            lat.append(time.perf_counter() - t0)
    return pd.DataFrame({"latency_s": lat})


async def e2_saturation(pool, cls, pay, clients: int, seconds: float, batch: int = 1) -> dict:
    done: list[float] = []
    stop = time.perf_counter() + seconds
    idx = 0

    async def worker() -> None:
        nonlocal idx
        async with pool.acquire() as con:
            while time.perf_counter() < stop:
                i = idx
                idx += batch
                j = [k % len(pay) for k in range(i, i + batch)]
                if batch == 1:
                    await con.fetchval("SELECT append_event($1, $2)", int(cls[j[0]]), pay[j[0]])
                else:
                    await con.fetchval("SELECT append_batch($1, $2)", [int(cls[k]) for k in j], [pay[k] for k in j])
                done.append(time.perf_counter())

    await asyncio.gather(*[worker() for _ in range(clients)])
    d = np.sort(np.array(done))
    d = d[(d > d[0] + 1.0)]  # drop warm-up second
    gaps = np.diff(d)
    span = d[-1] - d[0]
    return {"clients": clients, "batch": batch, "transactions": len(d),
            "tx_per_s": (len(d) - 1) / span, "events_per_s": (len(d) - 1) * batch / span,
            "interdeparture_mean_s": float(gaps.mean()), "interdeparture_scv": float(gaps.var() / gaps.mean() ** 2)}


async def e3_open_loop(pool, cls, pay, rate: float, seconds: float, rng) -> dict:
    n = int(rate * seconds)
    arrivals = np.cumsum(rng.exponential(1 / rate, n))
    t_start = time.perf_counter() + 0.5
    resp = np.empty(n)

    lag = np.empty(n)

    async def one(i: int) -> None:
        delay = t_start + arrivals[i] - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        sent = time.perf_counter()
        lag[i] = sent - (t_start + arrivals[i])  # client wake-up lag (load-generator artefact)
        async with pool.acquire() as con:
            await con.fetchval("SELECT append_event($1, $2)", int(cls[i % len(cls)]), pay[i % len(pay)])
        resp[i] = time.perf_counter() - sent      # backend response incl. queueing at the chain lock

    await asyncio.gather(*[one(i) for i in range(n)])
    k = slice(int(0.1 * n), None)  # drop first 10% (warm-up)
    keep = resp[k]
    span = arrivals[-1] - arrivals[int(0.1 * n)]
    return {"offered_per_s": rate, "n": len(keep), "mean_s": float(keep.mean()),
            "p50_s": float(np.percentile(keep, 50)), "p99_s": float(np.percentile(keep, 99)),
            "client_lag_mean_s": float(lag[k].mean()), "client_lag_p99_s": float(np.percentile(lag[k], 99)),
            "achieved_per_s": len(keep) / span}


def environment() -> dict:
    cpu = next((l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                if l.startswith("model name")), platform.processor())
    return {"host_cpu": cpu, "host_cpus": os.cpu_count(), "kernel": platform.release(),
            "docker": sh("docker", "version", "--format", "{{.Server.Version}}"),
            "image": IMAGE, "container_cpus": CPUS, "container_memory": MEM,
            "postgres_settings": "fsync=on, synchronous_commit=on, shared_buffers=1GB",
            "storage": sh("bash", "-c", "lsblk -dno MODEL,TRAN $(df --output=source /var/lib/docker | tail -1 | sed 's/p[0-9]*$//') 2>/dev/null || true")}


def queue_prediction(rate: float, mu: float, scv: float, d_min: float) -> float:
    rho = rate / mu
    return d_min + rho / mu * (1 + scv) / (2 * (1 - rho))


async def main_async(args) -> None:
    import asyncpg
    rng = np.random.default_rng(SEED)
    cls, pay = workload(200_000, rng)
    pool = await asyncpg.create_pool(DSN, min_size=128, max_size=128)  # pre-warmed
    async with pool.acquire() as con:
        await con.execute(SCHEMA)
    n1 = 3000 if args.quick else 20000
    reps = 1 if args.quick else 3
    step = 8 if args.quick else 20
    await e1_sequential(pool, cls, pay, 1000)  # warm-up
    e1 = await e1_sequential(pool, cls, pay, n1)
    sat, rows = [], []
    for rep in range(reps):
        s_rep = [dict(await e2_saturation(pool, cls, pay, c, 6 if args.quick else 15), rep=rep) for c in (16, 64, 128)]
        sat += s_rep
        best = max(s_rep, key=lambda r: r["tx_per_s"])
        mu, scv = best["tx_per_s"], best["interdeparture_scv"]
        d_min = None
        for u in (0.1, 0.3, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95):
            r = await e3_open_loop(pool, cls, pay, u * mu, step, rng)
            if d_min is None:
                d_min = r["mean_s"]  # fixed delay D from the rho = 0.1 run (calibration point)
            r.update(rep=rep, utilisation=u, mu_tx_per_s=mu, scv=scv, D_s=d_min,
                     predicted_mean_s=queue_prediction(r["offered_per_s"], mu, scv, d_min),
                     predicted_mean_s_md1=queue_prediction(r["offered_per_s"], mu, 0.0, d_min),
                     predicted_mean_s_mm1=queue_prediction(r["offered_per_s"], mu, 1.0, d_min),
                     stable_p99_lt_100ms=r["p99_s"] < 0.100)
            r["rel_error"] = r["predicted_mean_s"] / r["mean_s"] - 1
            rows.append(r)
            if r["mean_s"] > 1.0:  # diverged; higher loads would also diverge
                break
    batch = [await e2_saturation(pool, cls, pay, 64, 6 if args.quick else 15, b) for b in (1, 10, 100)]
    async with pool.acquire() as con:
        ok = await con.fetchval("SELECT verify_chain()")
        total = await con.fetchval("SELECT count(*) FROM gov_log")
    await pool.close()
    df = pd.DataFrame(rows)
    sustained = df.groupby("utilisation").agg(all_stable=("stable_p99_lt_100ms", "all"),
                                              n=("rep", "count"), offered=("offered_per_s", "min"))
    sustained = sustained[(sustained.n == reps) & sustained.all_stable]
    capacity_sustained = float(sustained.offered.max())
    oos = df[(df.utilisation >= 0.3) & (df.utilisation <= 0.8)]
    OUT.mkdir(parents=True, exist_ok=True)
    e1.describe(percentiles=[.5, .9, .99]).to_csv(OUT / "pg_e1_sequential_latency.csv")
    pd.DataFrame(sat).to_csv(OUT / "pg_e2_saturation.csv", index=False)
    df.to_csv(OUT / "pg_e3_open_loop.csv", index=False)
    pd.DataFrame(batch).to_csv(OUT / "pg_e4_batching.csv", index=False)
    summary = {"backend": "PostgreSQL hash-chained append log", "environment": environment(),
               "quick_mode": args.quick, "repetitions": reps, "step_seconds": step,
               "sequential_mean_response_s": float(e1.latency_s.mean()),
               "closed_loop_capacity_tx_per_s_by_rep": [max(r["tx_per_s"] for r in sat if r["rep"] == k) for k in range(reps)],
               "sustained_capacity_events_per_s": capacity_sustained,
               "sustained_rule": "highest offered rate with p99 < 100 ms in every repetition",
               "queue_model": "T = D + rho/mu (1 + c_s^2)/(2(1 - rho)); D from rho=0.1 run; mu, c_s^2 from closed-loop saturation",
               "out_of_sample_mean_abs_rel_error_rho_0.3_to_0.8": float(oos.rel_error.abs().mean()),
               "out_of_sample_max_abs_rel_error_rho_0.3_to_0.8": float(oos.rel_error.abs().max()),
               "chain_verified": bool(ok), "records_appended": int(total),
               "batching_events_per_s": {r["batch"]: r["events_per_s"] for r in batch}}
    (OUT / "pg_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(df[["rep", "utilisation", "offered_per_s", "mean_s", "p99_s", "predicted_mean_s", "rel_error"]].round(5).to_string(index=False))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--keep", action="store_true", help="Leave the container running.")
    args = ap.parse_args()
    start_backend()
    try:
        asyncio.run(main_async(args))
    finally:
        if not args.keep:
            stop_backend()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
