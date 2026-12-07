#!/usr/bin/env python3
"""B2 v2: Trillian v1.6.0 transparency log (protocol bench/v2/BENCH_PROTOCOL.json).

Stack per configuration (fresh database each time), CPU-pinned:
  MySQL (Trillian v1.6.0 schema, durable commits), trillian_log_server, trillian_log_signer.
Load: open-loop Poisson QueueLeaf from GEN_PROCS processes (Poisson superposition).
Measured: acceptance latency (QueueLeaf), and integration delay = time from acceptance
until a signed log root covers the leaf (FIFO approximation; root polled every 20 ms).

Run under the generator CPU set (bench/v2/run_all.sh does this):
    taskset -c "$GEN_CPUS" .venv-bench/bin/python bench/v2/trillian_bench_v2.py --profile smoke
"""

from __future__ import annotations

import argparse
import asyncio
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

GEN = common.ROOT / "bench" / "_gen"
sys.path.insert(0, str(GEN))  # generated gRPC stubs (also needed in spawned children)

NET = "htgl-trillian-v2"
DB_IMG = "gcr.io/trillian-opensource-ci/db_server:v1.4.0@sha256:0794abd3bdf44a567f5d6ef18a0b76802f388611b63aae33eaf28c3b0c5964d8"
SERVER_IMG = "ghcr.io/sigstore/scaffolding/trillian_log_server@sha256:beffee16bb07b5cb051dc4e476d3a1063521ed5ae0b670efc7fe6f3507d94d2b"
SIGNER_IMG = "ghcr.io/sigstore/scaffolding/trillian_log_signer@sha256:79d57af375cfa997ed5452cc0c02c0396d909fcc91d11065586f119490aa9214"
TAG = "v1.6.0"
RAW = f"https://raw.githubusercontent.com/google/trillian/{TAG}"
PROTOS = ["trillian.proto", "trillian_log_api.proto", "trillian_admin_api.proto"]
RPC_PORT = 58090
TARGET = f"127.0.0.1:{RPC_PORT}"
SEED = 20261203
UA = {"User-Agent": "htgl-workload-calibration/1.0 (research benchmark)"}

POOL = {"server": 600, "signer": 32}  # MySQL connections (max = max idle); MySQL allows 2000

SMOKE = dict(main=dict(reps=1, step=15, warmup=5, grid=[0.3, 0.7]), sens=[], sat_s=10)


# --------------------------------------------------------------------------- stubs and stack
def build_stubs() -> None:
    GEN.mkdir(parents=True, exist_ok=True)
    for name in PROTOS + ["storage.sql"]:
        path = GEN / name
        if not path.exists():
            url = f"{RAW}/storage/mysql/schema/storage.sql" if name == "storage.sql" else f"{RAW}/{name}"
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                path.write_bytes(r.read())
    from grpc_tools import protoc
    import grpc_tools
    import google.rpc
    inc = str(Path(grpc_tools.__file__).parent / "_proto")
    gapi = str(Path(list(google.rpc.__path__)[0]).parents[1])
    rc = protoc.main(["protoc", f"-I{GEN}", f"-I{inc}", f"-I{gapi}", f"--python_out={GEN}",
                      f"--grpc_python_out={GEN}", *[str(GEN / p) for p in PROTOS]])
    if rc != 0:
        raise RuntimeError("protoc failed")


def start_stack(host: dict, interval: str, batch_size: int) -> None:
    stop_stack()
    common.sh("docker", "network", "create", NET)
    common.sh("docker", "run", "-d", "--name", "htgl-tdb2", "--network", NET,
              "--cpuset-cpus", host.get("TRILLIAN_DB_CPUS", "0-5,16-21"), "--memory", host.get("TRILLIAN_DB_MEM", "16g"),
              "-e", "MYSQL_ROOT_PASSWORD=root", "-e", "MYSQL_DATABASE=test", "-e", "MYSQL_USER=test",
              "-e", "MYSQL_PASSWORD=zaphod", DB_IMG, "mysqld", "--innodb-buffer-pool-size=8G",
              "--innodb-flush-log-at-trx-commit=1", "--max-connections=2000")
    for _ in range(180):
        if common.sh("docker", "exec", "htgl-tdb2", "mysqladmin", "-uroot", "-proot", "ping",
                     check=False).endswith("alive"):
            break
        time.sleep(1)
    time.sleep(8)
    common.sh("docker", "exec", "-i", "htgl-tdb2", "mysql", "-uroot", "-proot", "-e",
              "DROP DATABASE IF EXISTS test; CREATE DATABASE test; GRANT ALL ON test.* TO 'test'@'%';")
    common.sh("docker", "exec", "-i", "htgl-tdb2", "mysql", "-uroot", "-proot", "test",
              input_=(GEN / "storage.sql").read_text())
    uri = "test:zaphod@tcp(htgl-tdb2:3306)/test"
    # Persistent MySQL connection pools. With Go's default (2 idle connections) the server opens and
    # closes a connection per request; at 64-512 clients the closed sockets exhaust the container's
    # local ports ("cannot assign requested address"). Pool sizes: POOL["server"/"signer"].
    net = ["--sysctl", "net.ipv4.ip_local_port_range=1024 65535", "--sysctl", "net.ipv4.tcp_tw_reuse=1"]
    common.sh("docker", "run", "-d", "--name", "htgl-tserver2", "--network", NET, *net,
              "--cpuset-cpus", host.get("TRILLIAN_SERVER_CPUS", "6,22"), "-p", f"127.0.0.1:{RPC_PORT}:8090",
              SERVER_IMG, "--storage_system=mysql", f"--mysql_uri={uri}", "--rpc_endpoint=0.0.0.0:8090",
              f"--mysql_max_conns={POOL['server']}", f"--mysql_max_idle_conns={POOL['server']}",
              "--http_endpoint=0.0.0.0:8091", "--alsologtostderr")
    common.sh("docker", "run", "-d", "--name", "htgl-tsigner2", "--network", NET, *net,
              "--cpuset-cpus", host.get("TRILLIAN_SIGNER_CPUS", "7,23"), SIGNER_IMG, "--storage_system=mysql",
              f"--mysql_uri={uri}", "--force_master", f"--sequencer_interval={interval}",
              f"--mysql_max_conns={POOL['signer']}", f"--mysql_max_idle_conns={POOL['signer']}",
              f"--batch_size={batch_size}", "--rpc_endpoint=0.0.0.0:8090", "--http_endpoint=0.0.0.0:8091",
              "--alsologtostderr")
    time.sleep(6)
    for c in ("htgl-tdb2", "htgl-tserver2", "htgl-tsigner2"):  # fail early, with the container's own log
        state = common.sh("docker", "inspect", "-f", "{{.State.Running}}", c, check=False).strip()
        if state != "true":
            logs = common.sh("sh", "-c", f"docker logs --tail 40 {c} 2>&1", check=False)
            raise RuntimeError(f"container {c} is not running after start-up; last log lines:\n{logs}")


def stop_stack() -> None:
    for c in ("htgl-tsigner2", "htgl-tserver2", "htgl-tdb2"):
        common.sh("docker", "rm", "-f", c, check=False)
    common.sh("docker", "network", "rm", NET, check=False)


def create_log() -> int:
    import grpc
    import trillian_admin_api_pb2 as admin
    import trillian_admin_api_pb2_grpc as admin_grpc
    import trillian_log_api_pb2 as logapi
    import trillian_log_api_pb2_grpc as log_grpc
    import trillian_pb2 as tr
    from google.protobuf import duration_pb2
    ch = grpc.insecure_channel(TARGET)
    tree = tr.Tree(tree_state=tr.ACTIVE, tree_type=tr.LOG, display_name="htgl-bench-v2",
                   max_root_duration=duration_pb2.Duration(seconds=3600))
    created = admin_grpc.TrillianAdminStub(ch).CreateTree(admin.CreateTreeRequest(tree=tree), timeout=30)
    log_grpc.TrillianLogStub(ch).InitLog(logapi.InitLogRequest(log_id=created.tree_id), timeout=30)
    ch.close()
    return created.tree_id


def tree_size_sync(stub, log_id: int) -> int:
    import trillian_log_api_pb2 as logapi
    r = stub.GetLatestSignedLogRoot(logapi.GetLatestSignedLogRootRequest(log_id=log_id), timeout=10)
    return int.from_bytes(r.signed_log_root.log_root[2:10], "big")  # LogRootV1: version(2) | tree_size(8)


# --------------------------------------------------------------------------- generator processes
def _leaf(pay: bytes, step: int, worker: int, i: int) -> bytes:
    return pay + step.to_bytes(4, "big") + worker.to_bytes(4, "big") + i.to_bytes(8, "big")  # unique leaf


def _open_worker(cfg: dict) -> str:
    import grpc
    import trillian_log_api_pb2 as logapi
    import trillian_log_api_pb2_grpc as log_grpc

    rng = np.random.default_rng(cfg["seed"])
    _, pay = common.payload_pool(np.array(cfg["probs"]), np.array(cfg["sizes"]), 20000, cfg["seed"] + 7)
    rate, dur = cfg["rate"], cfg["duration"]
    arr = np.cumsum(rng.exponential(1.0 / rate, int(rate * dur * 1.3) + 200))
    arr = arr[arr < dur]
    n = len(arr)
    sched = np.int64(cfg["t0_ns"]) + (arr * 1e9).astype(np.int64)
    send = np.zeros(n, np.int64)
    acc = np.zeros(n, np.int64)
    ok = np.zeros(n, bool)

    async def main() -> None:
        async with grpc.aio.insecure_channel(cfg["target"]) as ch:
            stub = log_grpc.TrillianLogStub(ch)
            inflight: set = set()

            async def one(i: int) -> None:
                s0 = time.time_ns()
                try:
                    await stub.QueueLeaf(logapi.QueueLeafRequest(
                        log_id=cfg["log_id"],
                        leaf=logapi.LogLeaf(leaf_value=_leaf(pay[i % len(pay)], cfg["step"], cfg["idx"], i))),
                        timeout=30)
                    acc[i], send[i], ok[i] = time.time_ns(), s0, True
                except Exception:  # noqa: BLE001
                    ok[i] = False

            for i in range(n):
                delay = (sched[i] - time.time_ns()) / 1e9
                if delay > 0:
                    await asyncio.sleep(delay)
                t = asyncio.create_task(one(i))
                inflight.add(t)
                t.add_done_callback(inflight.discard)
            while inflight:
                await asyncio.gather(*list(inflight), return_exceptions=True)

    asyncio.run(main())
    path = Path(cfg["tmpdir"]) / f"open_{cfg['step']}_{cfg['idx']}.npz"
    np.savez(path, sched=sched, send=send, acc=acc, ok=ok)
    return str(path)


def _closed_worker(cfg: dict) -> str:
    import grpc
    import trillian_log_api_pb2 as logapi
    import trillian_log_api_pb2_grpc as log_grpc

    _, pay = common.payload_pool(np.array(cfg["probs"]), np.array(cfg["sizes"]), 20000, cfg["seed"])
    comps: list[int] = []
    errors: list[int] = []
    first_error = [""]

    async def main() -> None:
        async with grpc.aio.insecure_channel(cfg["target"]) as ch:
            stub = log_grpc.TrillianLogStub(ch)
            end = cfg["t0_ns"] + int(cfg["duration"] * 1e9)
            while time.time_ns() < cfg["t0_ns"]:
                await asyncio.sleep(0.001)
            counter = [0]

            async def client() -> None:
                while time.time_ns() < end:
                    i = counter[0]
                    counter[0] += 1
                    try:
                        await stub.QueueLeaf(logapi.QueueLeafRequest(
                            log_id=cfg["log_id"],
                            leaf=logapi.LogLeaf(leaf_value=_leaf(pay[i % len(pay)], cfg["step"], cfg["idx"], i))),
                            timeout=30)
                        comps.append(time.time_ns())
                    except Exception as exc:  # noqa: BLE001  counted and reported, not fatal
                        errors.append(time.time_ns())
                        first_error[0] = first_error[0] or str(exc)[:300]
                        await asyncio.sleep(0.01)

            await asyncio.gather(*[client() for _ in range(cfg["clients"])])

    asyncio.run(main())
    path = Path(cfg["tmpdir"]) / f"closed_{cfg['step']}_{cfg['idx']}.npz"
    np.savez(path, done=np.array(comps, np.int64), err=np.array(errors, np.int64),
             first_error=np.array(first_error[0]))
    return str(path)


# --------------------------------------------------------------------------- bench driver
class Poller:
    def __init__(self, log_id: int):
        import grpc
        import trillian_log_api_pb2_grpc as log_grpc
        self.ch = grpc.insecure_channel(TARGET)
        self.stub = log_grpc.TrillianLogStub(self.ch)
        self.log_id = log_id
        self.samples: list[tuple[int, int]] = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.samples.append((time.time_ns(), tree_size_sync(self.stub, self.log_id)))
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.02)

    def start(self) -> "Poller":
        self._t.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._t.join(timeout=5)
        self.ch.close()

    def size_now(self) -> int:
        return tree_size_sync(self.stub, self.log_id)


class Bench:
    def __init__(self, procs, probs, sizes, monitor, out):
        self.procs, self.probs, self.sizes, self.monitor, self.out = procs, probs, sizes, monitor, out
        self.ctx = mp.get_context("spawn")
        self.tmp = Path(tempfile.mkdtemp(prefix="htgltr_"))
        self.step = 0

    def _run(self, fn, cfgs):
        with self.ctx.Pool(len(cfgs)) as pool:
            return pool.map(fn, cfgs)

    def _cfgs(self, log_id, t0, extra):
        self.step += 1
        return [dict(target=TARGET, log_id=log_id, t0_ns=t0, idx=k, step=self.step, seed=SEED + 1000 * self.step + k,
                     probs=self.probs.tolist(), sizes=self.sizes.tolist(), tmpdir=str(self.tmp), **extra)
                for k in range(self.procs)]

    def closed(self, log_id: int, total_clients: int, duration: float) -> dict:
        t0 = time.time_ns() + int(3e9)
        paths = self._run(_closed_worker, self._cfgs(log_id, t0, dict(clients=max(1, total_clients // self.procs),
                                                                       duration=duration)))
        parts = [np.load(p) for p in paths]
        d = np.sort(np.concatenate([p["done"] for p in parts]))
        d = d[d > t0 + int(2e9)]
        n_err = int(sum(len(p["err"]) for p in parts))
        msg = next((str(p["first_error"]) for p in parts if str(p["first_error"])), "")
        for p in paths:
            os.remove(p)
        if len(d) < 2:
            raise RuntimeError(f"closed loop with {total_clients} clients completed no requests; "
                               f"{n_err} errors, first: {msg}")
        if n_err:
            print(f"[trillian] WARNING closed loop {total_clients} clients: {n_err} failed requests; first: {msg}",
                  flush=True)
        return {"clients": total_clients, "accepted_per_s": (len(d) - 1) / ((d[-1] - d[0]) / 1e9),
                "failed_requests": n_err, "first_error": msg}

    def drain(self, poller: Poller, expected: int, limit_s: float = 60) -> None:
        end = time.time() + limit_s
        while time.time() < end and poller.size_now() < expected:
            time.sleep(0.2)

    def settle(self, poller: Poller, limit_s: float = 60) -> None:
        """Wait until the signed tree size stops growing (backlog integrated), bounded by limit_s."""

        end = time.time() + limit_s
        last = poller.size_now()
        while time.time() < end:
            time.sleep(1.0)
            now = poller.size_now()
            if now == last:
                return
            last = now

    def open_step(self, log_id: int, poller: Poller, rate: float, step: float, warmup: float, label: dict) -> dict:
        base = poller.size_now()
        dur = warmup + step
        t0 = time.time_ns() + int(3e9)
        first_poll = len(poller.samples)
        paths = self._run(_open_worker, self._cfgs(log_id, t0, dict(rate=rate / self.procs, duration=dur)))
        parts = [np.load(p) for p in paths]
        sched = np.concatenate([p["sched"] for p in parts])
        send = np.concatenate([p["send"] for p in parts])
        acc = np.concatenate([p["acc"] for p in parts])
        ok = np.concatenate([p["ok"] for p in parts])
        n_ok = int(ok.sum())
        self.drain(poller, base + n_ok)
        polls = np.array(poller.samples[first_poll:], dtype=np.int64)
        w0, w1 = t0 + int(warmup * 1e9), t0 + int(dur * 1e9)
        win = (sched >= w0) & (sched < w1)
        m = win & ok
        row = {**label, "offered_per_s": int(win.sum()) / step, "target_rate_per_s": rate,
               "achieved_per_s": int(((acc >= w0) & (acc < w1) & ok).sum()) / step,
               "failures": int((win & ~ok).sum()),
               "generator_cpu_mean": self.monitor.mean_between(w0 / 1e9, w1 / 1e9)}
        row.update(common.summarise_latency("accept", (acc[m] - send[m]) / 1e9))
        row.update(common.summarise_latency("lag", (send[m] - sched[m]) / 1e9))
        # Integration delay (FIFO): k-th accepted leaf is covered by the first root with size >= base + k.
        order = np.argsort(acc[ok])
        acc_sorted = acc[ok][order]
        if len(polls):
            sizes = polls[:, 1] - base
            k = np.arange(1, n_ok + 1)
            pos = np.searchsorted(np.maximum.accumulate(sizes), k, side="left")
            covered = pos < len(polls)
            integ = np.full(n_ok, np.nan)
            integ[covered] = (polls[pos[covered], 0] - acc_sorted[covered]) / 1e9
            in_win = np.isin(np.flatnonzero(ok)[order], np.flatnonzero(m))
            vals = integ[in_win]
            row["integrated_fraction"] = float(np.mean(~np.isnan(vals))) if len(vals) else float("nan")
            row.update(common.summarise_latency("integration", vals[~np.isnan(vals)]))
        row["step_id"] = self.step
        for p in paths:
            os.remove(p)
        return row

    def cleanup(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


def run_config(bench: Bench, host: dict, interval: str, batch_size: int, design: dict, sat_s: float,
               tag: str, rows: list, sat_rows: list, out: Path) -> None:
    start_stack(host, interval, batch_size)
    try:
        log_id = create_log()
        time.sleep(3)
        poller = Poller(log_id).start()
        try:
            for rep in range(design["reps"]):
                sats = [dict(bench.closed(log_id, c, sat_s), rep=rep, config=tag) for c in (64, 256, 512)]
                sat_rows += sats
                mu = max(s["accepted_per_s"] for s in sats)
                bench.settle(poller)  # let the signer integrate the closed-loop backlog
                print(f"[trillian {tag}] rep {rep}: closed-loop acceptance {mu:.0f}/s", flush=True)
                for u in design["grid"]:
                    r = bench.open_step(log_id, poller, u * mu, design["step"], design["warmup"],
                                        {"config": tag, "sequencer_interval": interval, "batch_size": batch_size,
                                         "rep": rep, "target_utilisation": u, "mu_closed": mu})
                    rows.append(r)
                    print(f"[trillian {tag}] rep {rep} u={u}: offered {r['offered_per_s']:.0f}/s accept p99 "
                          f"{r.get('accept_p99_s', float('nan'))*1e3:.1f} ms integration p99 "
                          f"{r.get('integration_p99_s', float('nan'))*1e3:.0f} ms", flush=True)
                    pd.DataFrame(rows).to_csv(out / "steps.csv", index=False)
                    if r["achieved_per_s"] < 0.9 * r["offered_per_s"] or r.get("accept_p99_s", 0) > 5:
                        break
        finally:
            poller.stop()
    finally:
        stop_stack()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=["smoke", "full"], default="full")
    args = ap.parse_args()
    proto = common.load_protocol(allow_unregistered=(args.profile == "smoke"))
    host = common.host_env()
    b2 = proto["backends"]["B2_trillian_v1_6_0"]
    if args.profile == "full":
        mc, sd = b2["main_config"], b2["sensitivity_design"]
        main_design = dict(reps=mc["repetitions"], step=mc["step_s"], warmup=mc["warmup_s"], grid=mc["utilisation_grid"])
        sens = [(c["sequencer_interval"], c["batch_size"]) for c in b2["sensitivity_configs"]]
        sens_design = dict(reps=sd["repetitions"], step=sd["step_s"], warmup=sd["warmup_s"], grid=sd["utilisation_grid"])
        sat_s = 30
    else:
        main_design, sens, sens_design, sat_s = SMOKE["main"], SMOKE["sens"], None, SMOKE["sat_s"]
        mc = {"sequencer_interval": "100ms", "batch_size": 1000}
    build_stubs()
    out = common.out_dir(f"trillian_{args.profile}")
    procs = int(host.get("GEN_PROCS", "8"))
    probs, sizes, classes = common.workload_mix()
    monitor = common.CpuMonitor(common.parse_cpuset(host.get("GEN_CPUS", "8-15,24-31"))).start()
    bench = Bench(procs, probs, sizes, monitor, out)
    rows, sat_rows = [], []
    try:
        run_config(bench, host, mc["sequencer_interval"], mc["batch_size"], main_design, sat_s, "main",
                   rows, sat_rows, out)
        for interval, bs in sens:
            run_config(bench, host, interval, bs, sens_design, sat_s, f"sens_{interval}_{bs}", rows, sat_rows, out)
    finally:
        monitor.stop()
        bench.cleanup()
        pd.DataFrame(rows).to_csv(out / "steps.csv", index=False)
        pd.DataFrame(sat_rows).to_csv(out / "closed_loop.csv", index=False)
        pd.DataFrame(monitor.samples, columns=["t", "generator_cpu_busy"]).to_csv(out / "generator_cpu.csv", index=False)
        common.write_json(out / "run_config.json", {
            "profile": args.profile, "protocol_sha256": proto["_sha256"], "main": main_design, "sensitivity": sens,
            "sensitivity_design": sens_design, "generator_processes": procs,
            "cpus": {k: host.get(k) for k in ("TRILLIAN_DB_CPUS", "TRILLIAN_SERVER_CPUS", "TRILLIAN_SIGNER_CPUS", "GEN_CPUS")},
            "images": {"db": DB_IMG, "server": SERVER_IMG, "signer": SIGNER_IMG},
            "mysql_connection_pool": POOL,
            "event_classes": classes, "class_probs": probs.tolist(), "record_bytes": sizes.tolist()})
        stop_stack()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
