#!/usr/bin/env python3
"""B1 v2: PostgreSQL 16.4 hash-chained append log (protocol bench/v2/BENCH_PROTOCOL.json).

Per event the server records t_req (function entry) and t_acq (after acquiring the
chain-head row lock and updating the chain) with clock_timestamp(); the client
records dispatch, send and commit-acknowledged times with the same realtime clock
(time.time_ns). Hence, per event:
    lock wait      W = t_acq - t_req           (queueing at the bottleneck)
    service time   S = commit_ack - t_acq      (lock hold: chain update, insert, durable commit)
    response       R = commit_ack - send
    client lag       = send - scheduled arrival (generator validity)

Open-loop Poisson load comes from GEN_PROCS independent processes (their superposition
is Poisson). Each repetition starts from a fresh chain, which is verified at the end.

Run under the generator CPU set, e.g.:
    taskset -c "$GEN_CPUS" .venv-bench/bin/python bench/v2/pg_bench_v2.py --profile smoke
(bench/v2/run_all.sh does this for you.)
"""

from __future__ import annotations

import argparse
import asyncio
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

IMAGE = "postgres:16.4@sha256:e62fbf9d3e2b49816a32c400ed2dba83e3b361e6833e624024309c35d334b412"
NAME = "htgl-pg-v2"
PORT = 55432
DSN = f"postgresql://bench:bench@127.0.0.1:{PORT}/gov"
SEED = 20261202

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS pgcrypto;
DROP TABLE IF EXISTS gov_log; DROP TABLE IF EXISTS chain_head;
CREATE TABLE chain_head (id int PRIMARY KEY, seq bigint NOT NULL, hash bytea NOT NULL);
INSERT INTO chain_head VALUES (1, 0, decode(repeat('00', 32), 'hex'));
CREATE TABLE gov_log (seq bigint PRIMARY KEY, event_class smallint NOT NULL, payload bytea NOT NULL,
                      hash bytea NOT NULL, t_req timestamptz NOT NULL, t_acq timestamptz NOT NULL);
CREATE OR REPLACE FUNCTION append_event(cls smallint, p bytea) RETURNS bigint AS $$
DECLARE s bigint; h bytea; tr timestamptz; ta timestamptz;
BEGIN
  tr := clock_timestamp();
  UPDATE chain_head SET seq = seq + 1, hash = digest(hash || p, 'sha256') WHERE id = 1 RETURNING seq, hash INTO s, h;
  ta := clock_timestamp();
  INSERT INTO gov_log VALUES (s, cls, p, h, tr, ta);
  RETURN s;
END $$ LANGUAGE plpgsql;
CREATE OR REPLACE FUNCTION append_batch(cls smallint[], p bytea[]) RETURNS bigint AS $$
DECLARE s bigint; h bytea; tr timestamptz; ta timestamptz; i int;
BEGIN
  tr := clock_timestamp();
  FOR i IN 1 .. array_length(p, 1) LOOP
    UPDATE chain_head SET seq = seq + 1, hash = digest(hash || p[i], 'sha256') WHERE id = 1 RETURNING seq, hash INTO s, h;
    IF i = 1 THEN ta := clock_timestamp(); END IF;
    INSERT INTO gov_log VALUES (s, cls[i], p[i], h, tr, ta);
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

PROFILES = {
    "smoke": dict(reps=1, step=15, warmup=5, grid=[0.3, 0.7], batch_reps=1, batch_sizes=[1, 10],
                  batch_step=15, batch_warmup=5, batch_grid=[0.5, 0.9], sat_s=10),
}


# --------------------------------------------------------------------------- backend
def start_backend(cpus: str, mem: str) -> None:
    common.sh("docker", "rm", "-f", NAME, check=False)
    common.sh("docker", "volume", "rm", "-f", f"{NAME}-data", check=False)
    common.sh("docker", "run", "-d", "--name", NAME, "--cpuset-cpus", cpus, "--memory", mem, "--shm-size", "4g",
              "-e", "POSTGRES_USER=bench", "-e", "POSTGRES_PASSWORD=bench", "-e", "POSTGRES_DB=gov",
              "-v", f"{NAME}-data:/var/lib/postgresql/data", "-p", f"127.0.0.1:{PORT}:5432", IMAGE,
              "-c", "fsync=on", "-c", "synchronous_commit=on", "-c", "shared_buffers=8GB",
              "-c", "max_connections=700", "-c", "max_wal_size=32GB", "-c", "checkpoint_timeout=60min",
              "-c", "wal_buffers=64MB")
    for _ in range(90):
        if "accepting connections" in common.sh("docker", "exec", NAME, "pg_isready", "-U", "bench", check=False):
            time.sleep(2)
            return
        time.sleep(1)
    raise RuntimeError("PostgreSQL did not become ready")


def stop_backend() -> None:
    common.sh("docker", "rm", "-f", NAME, check=False)
    common.sh("docker", "volume", "rm", "-f", f"{NAME}-data", check=False)


# --------------------------------------------------------------------------- generator processes
def _open_worker(cfg: dict) -> str:
    """Open-loop Poisson stream in its own process; returns the path of an .npz with per-event times."""

    import asyncpg

    rng = np.random.default_rng(cfg["seed"])
    cls, pay = common.payload_pool(np.array(cfg["probs"]), np.array(cfg["sizes"]), 20000, cfg["seed"] + 7)
    rate, dur = cfg["rate"], cfg["duration"]
    arr = np.cumsum(rng.exponential(1.0 / rate, int(rate * dur * 1.3) + 200))
    arr = arr[arr < dur]
    n = len(arr)
    sched = np.int64(cfg["t0_ns"]) + (arr * 1e9).astype(np.int64)  # exact integer ns (no float64 rounding)
    send = np.zeros(n, np.int64)
    done = np.zeros(n, np.int64)
    seq = np.zeros(n, np.int64)
    ok = np.zeros(n, bool)
    batch, max_wait_ns = cfg["batch"], int(cfg["max_wait_s"] * 1e9)

    async def main() -> None:
        pool = await asyncpg.create_pool(cfg["dsn"], min_size=cfg["pool"], max_size=cfg["pool"])
        inflight: set = set()
        stop = [False]

        def track(coro) -> None:
            t = asyncio.create_task(coro)
            inflight.add(t)
            t.add_done_callback(inflight.discard)

        async def one(i: int) -> None:
            s0 = time.time_ns()
            try:
                async with pool.acquire() as con:
                    s = await con.fetchval("SELECT append_event($1, $2)", int(cls[i % len(cls)]), pay[i % len(pay)])
                done[i], send[i], seq[i], ok[i] = time.time_ns(), s0, s, True
            except Exception:  # noqa: BLE001 - counted as failure
                ok[i] = False

        async def flush(idx: list[int]) -> None:
            s0 = time.time_ns()
            try:
                async with pool.acquire() as con:
                    last = await con.fetchval("SELECT append_batch($1, $2)",
                                              [int(cls[i % len(cls)]) for i in idx], [pay[i % len(pay)] for i in idx])
                d = time.time_ns()
                first = last - len(idx) + 1
                for k, i in enumerate(idx):
                    done[i], send[i], seq[i], ok[i] = d, s0, first + k, True
            except Exception:  # noqa: BLE001
                for i in idx:
                    ok[i] = False

        buf: list[int] = []

        def do_flush() -> None:
            nonlocal buf
            idx, buf = buf, []
            track(flush(idx))

        async def timer() -> None:
            while not stop[0]:
                if buf and time.time_ns() - sched[buf[0]] >= max_wait_ns:
                    do_flush()
                await asyncio.sleep(0.001)

        tt = asyncio.create_task(timer()) if batch > 1 else None
        for i in range(n):
            delay = (sched[i] - time.time_ns()) / 1e9
            if delay > 0:
                await asyncio.sleep(delay)
            if batch == 1:
                track(one(i))
            else:
                buf.append(i)
                if len(buf) >= batch:
                    do_flush()
        stop[0] = True
        if tt is not None:
            await tt
            if buf:
                do_flush()
        while inflight:
            await asyncio.gather(*list(inflight), return_exceptions=True)
        await pool.close()

    asyncio.run(main())
    path = Path(cfg["tmpdir"]) / f"open_{cfg['idx']}.npz"
    np.savez(path, sched=sched, send=send, done=done, seq=seq, ok=ok)
    return str(path)


def _closed_worker(cfg: dict) -> str:
    """Closed loop: `clients` connections append back-to-back for `duration` s; returns completion times."""

    import asyncpg

    cls, pay = common.payload_pool(np.array(cfg["probs"]), np.array(cfg["sizes"]), 20000, cfg["seed"])
    comps: list[int] = []
    batch = cfg["batch"]

    async def main() -> None:
        pool = await asyncpg.create_pool(cfg["dsn"], min_size=cfg["clients"], max_size=cfg["clients"])
        end = cfg["t0_ns"] + int(cfg["duration"] * 1e9)
        while time.time_ns() < cfg["t0_ns"]:
            await asyncio.sleep(0.001)
        counter = [cfg["idx"] * 1_000_000]

        async def client() -> None:
            async with pool.acquire() as con:
                while time.time_ns() < end:
                    i = counter[0]
                    counter[0] += batch
                    if batch == 1:
                        await con.fetchval("SELECT append_event($1, $2)", int(cls[i % len(cls)]), pay[i % len(pay)])
                    else:
                        j = [k % len(pay) for k in range(i, i + batch)]
                        await con.fetchval("SELECT append_batch($1, $2)", [int(cls[k]) for k in j], [pay[k] for k in j])
                    comps.append(time.time_ns())

        await asyncio.gather(*[client() for _ in range(cfg["clients"])])
        await pool.close()

    asyncio.run(main())
    path = Path(cfg["tmpdir"]) / f"closed_{cfg['idx']}.npz"
    np.savez(path, done=np.array(comps, np.int64))
    return str(path)


# --------------------------------------------------------------------------- experiment steps
class Bench:
    def __init__(self, procs: int, probs: np.ndarray, sizes: np.ndarray, monitor: common.CpuMonitor, out: Path):
        self.procs, self.probs, self.sizes, self.monitor, self.out = procs, probs, sizes, monitor, out
        self.ctx = mp.get_context("spawn")
        self.tmp = Path(tempfile.mkdtemp(prefix="htglpg_"))
        self.step_counter = 0

    def _run(self, fn, cfgs: list[dict]) -> list[str]:
        with self.ctx.Pool(len(cfgs)) as pool:
            return pool.map(fn, cfgs)

    def closed(self, total_clients: int, duration: float, batch: int = 1) -> dict:
        t0 = time.time_ns() + int(3e9)
        per = max(1, total_clients // self.procs)
        cfgs = [dict(dsn=DSN, clients=per, duration=duration, batch=batch, t0_ns=t0, idx=k, seed=SEED + 100 + k,
                     probs=self.probs.tolist(), sizes=self.sizes.tolist(), tmpdir=str(self.tmp))
                for k in range(self.procs)]
        paths = self._run(_closed_worker, cfgs)
        d = np.sort(np.concatenate([np.load(p)["done"] for p in paths]))
        d = d[d > t0 + int(2e9)]  # drop first 2 s
        span = (d[-1] - d[0]) / 1e9
        return {"clients": per * self.procs, "batch": batch, "tx_per_s": (len(d) - 1) / span,
                "events_per_s": (len(d) - 1) * batch / span, "duration_s": duration}

    async def _db(self, sql: str, *args):
        import asyncpg
        con = await asyncpg.connect(DSN)
        try:
            return await con.fetch(sql, *args)
        finally:
            await con.close()

    def db(self, sql: str, *args):
        return asyncio.run(self._db(sql, *args))

    async def _execute(self, sql: str) -> None:
        import asyncpg
        con = await asyncpg.connect(DSN)
        try:
            await con.execute(sql)  # simple-query protocol: allows multiple statements
        finally:
            await con.close()

    def checkpoints(self) -> int:
        r = self.db("SELECT checkpoints_timed + checkpoints_req AS c FROM pg_stat_bgwriter")
        return int(r[0]["c"])

    def open_step(self, rate: float, step: float, warmup: float, batch: int, max_wait: float, label: dict) -> dict:
        dur = warmup + step
        t0 = time.time_ns() + int(3e9)
        pool_size = 64 if batch == 1 else 16
        cfgs = [dict(dsn=DSN, rate=rate / self.procs, duration=dur, t0_ns=t0, idx=k, seed=SEED + 1000 * self.step_counter + k,
                     batch=batch, max_wait_s=max_wait, pool=pool_size, probs=self.probs.tolist(),
                     sizes=self.sizes.tolist(), tmpdir=str(self.tmp)) for k in range(self.procs)]
        ck0 = self.checkpoints()
        paths = self._run(_open_worker, cfgs)
        ck1 = self.checkpoints()
        parts = [np.load(p) for p in paths]
        sched = np.concatenate([p["sched"] for p in parts])
        send = np.concatenate([p["send"] for p in parts])
        done = np.concatenate([p["done"] for p in parts])
        seq = np.concatenate([p["seq"] for p in parts])
        ok = np.concatenate([p["ok"] for p in parts])
        w0, w1 = t0 + int(warmup * 1e9), t0 + int(dur * 1e9)
        win = (sched >= w0) & (sched < w1)
        n_win, n_fail = int(win.sum()), int((win & ~ok).sum())
        m = win & ok
        lag = (send[m] - sched[m]) / 1e9
        resp = (done[m] - send[m]) / 1e9
        total = (done[m] - sched[m]) / 1e9
        completed_in_window = int(((done >= w0) & (done < w1) & ok).sum())
        row = {**label, "batch": batch, "offered_per_s": n_win / step, "target_rate_per_s": rate,
               "achieved_per_s": completed_in_window / step, "failures": n_fail,
               "checkpoints_during_step": ck1 - ck0,
               "generator_cpu_mean": self.monitor.mean_between(w0 / 1e9, w1 / 1e9)}
        row.update(common.summarise_latency("resp", resp))
        row.update(common.summarise_latency("total", total))
        row.update(common.summarise_latency("lag", lag))
        if m.any():
            lo, hi = int(seq[m].min()), int(seq[m].max())
            rec = self.db("SELECT seq, (extract(epoch FROM t_req) * 1e6)::bigint AS tr, "
                          "(extract(epoch FROM t_acq) * 1e6)::bigint AS ta FROM gov_log "
                          "WHERE seq BETWEEN $1 AND $2", lo, hi)
            idx = {r["seq"]: (r["tr"], r["ta"]) for r in rec}
            tr = np.array([idx[s][0] for s in seq[m]], np.float64)
            ta = np.array([idx[s][1] for s in seq[m]], np.float64)
            wait = (ta - tr) / 1e6
            service = (done[m] / 1e3 - ta) / 1e6
            if batch > 1:  # one lock hold per batch: keep one sample per transaction
                _, first = np.unique(ta, return_index=True)
                service_tx, wait_tx = service[first], wait[first]
            else:
                service_tx, wait_tx = service, wait
            es, es2 = float(np.mean(service_tx)), float(np.mean(service_tx ** 2))
            row.update({"S_mean_s": es, "S_second_moment_s2": es2, "S_scv": es2 / es ** 2 - 1,
                        "S_p99_s": common.pct(service_tx, 99), "transactions": int(len(service_tx)),
                        "W_lock_mean_s": float(np.mean(wait_tx)), "W_lock_p99_s": common.pct(wait_tx, 99),
                        "utilisation_measured": (row["achieved_per_s"] / batch) * es})
            sub = np.random.default_rng(self.step_counter).choice(int(m.sum()), size=min(20000, int(m.sum())),
                                                                  replace=False)
            np.savez_compressed(self.out / f"samples_step{self.step_counter:03d}.npz", resp=resp[sub],
                                total=total[sub], wait=wait[sub], service=service[sub], lag=lag[sub])
        row["step_id"] = self.step_counter
        self.step_counter += 1
        for p in paths:
            os.remove(p)
        return row

    def reset_chain(self) -> None:
        asyncio.run(self._execute(SCHEMA))

    def verify(self) -> tuple[bool, int]:
        ok = self.db("SELECT verify_chain() AS v")[0]["v"]
        n = self.db("SELECT count(*) AS n FROM gov_log")[0]["n"]
        return bool(ok), int(n)

    def cleanup(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)


def unstable(row: dict) -> bool:
    return row["achieved_per_s"] < 0.9 * row["offered_per_s"] or row.get("resp_p99_s", 0) > 5.0


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=["smoke", "full"], default="full")
    ap.add_argument("--skip-batching", action="store_true")
    args = ap.parse_args()
    proto = common.load_protocol(allow_unregistered=(args.profile == "smoke"))
    host = common.host_env()
    b1 = proto["backends"]["B1_postgresql_hash_chain"]
    if args.profile == "full":
        me, be = b1["main_experiment"], b1["batching_experiment"]
        cfg = dict(reps=me["repetitions"], step=me["step_s"], warmup=me["warmup_s"], grid=me["utilisation_grid"],
                   batch_reps=be["repetitions"], batch_sizes=be["batch_sizes"], batch_step=be["step_s"],
                   batch_warmup=be["warmup_s"], batch_grid=be["load_grid"], sat_s=30)
    else:
        cfg = PROFILES["smoke"]
    max_wait = b1["batching_experiment"]["max_wait_ms"] / 1000
    out = common.out_dir(f"pg_{args.profile}")
    procs = int(host.get("GEN_PROCS", "8"))
    probs, sizes, classes = common.workload_mix()
    monitor = common.CpuMonitor(common.parse_cpuset(host.get("GEN_CPUS", "8-15,24-31"))).start()
    start_backend(host.get("SUT_CPUS", "0-7,16-23"), host.get("PG_MEM", "24g"))
    bench = Bench(procs, probs, sizes, monitor, out)
    sat_rows, rows, verify_rows, batch_rows = [], [], [], []
    try:
        for rep in range(cfg["reps"]):
            bench.reset_chain()
            sats = [dict(bench.closed(c, cfg["sat_s"]), rep=rep) for c in (64, 256, 512)]
            sat_rows += sats
            mu_closed = max(s["tx_per_s"] for s in sats)
            cal = bench.open_step(0.5 * mu_closed, cfg["step"], cfg["warmup"], 1, max_wait,
                                  {"rep": rep, "phase": "calibration", "target_utilisation": 0.5})
            rows.append(cal)
            mu_s = 1.0 / cal["S_mean_s"]
            print(f"[pg] rep {rep}: closed-loop {mu_closed:.0f} tx/s; calibration E[S]={cal['S_mean_s']*1e3:.3f} ms "
                  f"-> mu_S={mu_s:.0f}/s", flush=True)
            for u in cfg["grid"]:
                r = bench.open_step(u * mu_s, cfg["step"], cfg["warmup"], 1, max_wait,
                                    {"rep": rep, "phase": "grid", "target_utilisation": u, "mu_S": mu_s,
                                     "cal_S_mean_s": cal["S_mean_s"], "cal_S_second_moment_s2": cal["S_second_moment_s2"]})
                rows.append(r)
                print(f"[pg] rep {rep} u={u}: offered {r['offered_per_s']:.0f}/s resp p99 "
                      f"{r.get('resp_p99_s', float('nan'))*1e3:.1f} ms", flush=True)
                pd.DataFrame(rows).to_csv(out / "steps.csv", index=False)
                if unstable(r):
                    break
            ok, n = bench.verify()
            verify_rows.append({"rep": rep, "chain_verified": ok, "records": n})
        if not args.skip_batching:
            for rep in range(cfg["batch_reps"]):
                for b in cfg["batch_sizes"]:
                    bench.reset_chain()
                    s = bench.closed(256, cfg["sat_s"] if args.profile == "smoke" else 20, batch=b)
                    s.update(rep=rep)
                    sat_rows.append({**s, "phase": "batching"})
                    for u in cfg["batch_grid"]:
                        r = bench.open_step(u * s["events_per_s"], cfg["batch_step"], cfg["batch_warmup"], b, max_wait,
                                            {"rep": rep, "phase": "batching", "target_utilisation": u,
                                             "closed_events_per_s": s["events_per_s"]})
                        batch_rows.append(r)
                        print(f"[pg] batch {b} rep {rep} u={u}: offered {r['offered_per_s']:.0f}/s total p99 "
                              f"{r.get('total_p99_s', float('nan'))*1e3:.1f} ms", flush=True)
                        pd.DataFrame(batch_rows).to_csv(out / "batching.csv", index=False)
                        if unstable(r):
                            break
    finally:
        monitor.stop()
        bench.cleanup()
        pd.DataFrame(sat_rows).to_csv(out / "closed_loop.csv", index=False)
        pd.DataFrame(rows).to_csv(out / "steps.csv", index=False)
        pd.DataFrame(batch_rows).to_csv(out / "batching.csv", index=False)
        pd.DataFrame(verify_rows).to_csv(out / "chain_verification.csv", index=False)
        pd.DataFrame(monitor.samples, columns=["t", "generator_cpu_busy"]).to_csv(out / "generator_cpu.csv", index=False)
        common.write_json(out / "run_config.json", {
            "profile": args.profile, "protocol_sha256": proto["_sha256"], "config": cfg, "max_wait_s": max_wait,
            "generator_processes": procs, "sut_cpus": host.get("SUT_CPUS"), "gen_cpus": host.get("GEN_CPUS"),
            "image": IMAGE, "image_repo_digests": common.image_digest(IMAGE),
            "event_classes": classes, "class_probs": probs.tolist(), "record_bytes": sizes.tolist()})
        stop_backend()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
