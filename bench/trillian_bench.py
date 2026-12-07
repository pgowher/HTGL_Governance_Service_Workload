#!/usr/bin/env python3
"""Demand-to-capacity benchmark, backend B2: Trillian v1.6.0 transparency log.

Stack (Docker, private network): MySQL (Trillian v1.6.0 schema), trillian_log_server,
trillian_log_signer (sequencer). Governance records are submitted with QueueLeaf
(returns once the leaf is durably queued). The signer integrates queued leaves into
the Merkle tree and publishes a signed log root; we poll the root every 50 ms.

Experiments
  T1  closed-loop QueueLeaf saturation (acceptance capacity)
  T2  open-loop Poisson QueueLeaf at fractions of acceptance capacity:
      acceptance latency, integration throughput, and integration delay
      (time from acceptance to a signed root covering the leaf; FIFO approximation)

Usage: .venv-bench/bin/python bench/trillian_bench.py [--quick]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "bench" / "results"
GEN = ROOT / "bench" / "_gen"
NET = "htgl-trillian"
DB_IMG = "gcr.io/trillian-opensource-ci/db_server:v1.4.0@sha256:0794abd3bdf44a567f5d6ef18a0b76802f388611b63aae33eaf28c3b0c5964d8"
SERVER_IMG = "ghcr.io/sigstore/scaffolding/trillian_log_server@sha256:beffee16bb07b5cb051dc4e476d3a1063521ed5ae0b670efc7fe6f3507d94d2b"  # Trillian v1.6.0
SIGNER_IMG = "ghcr.io/sigstore/scaffolding/trillian_log_signer@sha256:79d57af375cfa997ed5452cc0c02c0396d909fcc91d11065586f119490aa9214"  # Trillian v1.6.0
TAG = "v1.6.0"
RAW = f"https://raw.githubusercontent.com/google/trillian/{TAG}"
PROTOS = ["trillian.proto", "trillian_log_api.proto", "trillian_admin_api.proto"]
SCHEMA_URL = f"{RAW}/storage/mysql/schema/storage.sql"
RPC_PORT = 58090
SEQ_INTERVAL, SEQ_BATCH = "100ms", "1000"
CPUS = {"db": "2", "server": "1", "signer": "1"}
SEED = 20261202
UA = {"User-Agent": "htgl-workload-calibration/1.0 (research benchmark)"}


def sh(*args: str, check: bool = True, input_: str | None = None) -> str:
    return subprocess.run(args, capture_output=True, text=True, check=check, input=input_).stdout.strip()


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


def build_stubs() -> None:
    GEN.mkdir(parents=True, exist_ok=True)
    for name in PROTOS:
        path = GEN / name
        if not path.exists():
            path.write_bytes(fetch(f"{RAW}/{name}"))
    if not (GEN / "storage.sql").exists():
        (GEN / "storage.sql").write_bytes(fetch(SCHEMA_URL))
    from grpc_tools import protoc
    import grpc_tools
    inc = str(Path(grpc_tools.__file__).parent / "_proto")
    import google.rpc  # googleapis-common-protos (provides google/rpc/status.proto)
    gapi = str(Path(list(google.rpc.__path__)[0]).parents[1])
    rc = protoc.main(["protoc", f"-I{GEN}", f"-I{inc}", f"-I{gapi}", f"--python_out={GEN}",
                      f"--grpc_python_out={GEN}", *[str(GEN / p) for p in PROTOS]])
    if rc != 0:
        raise RuntimeError("protoc failed")
    sys.path.insert(0, str(GEN))


def start_stack() -> None:
    stop_stack()
    sh("docker", "network", "create", NET)
    sh("docker", "run", "-d", "--name", "htgl-tdb", "--network", NET, "--cpus", CPUS["db"],
       "-e", "MYSQL_ROOT_PASSWORD=root", "-e", "MYSQL_DATABASE=test", "-e", "MYSQL_USER=test",
       "-e", "MYSQL_PASSWORD=zaphod", DB_IMG)
    for _ in range(120):
        if sh("docker", "exec", "htgl-tdb", "mysqladmin", "-uroot", "-proot", "ping", check=False).endswith("alive"):
            break
        time.sleep(1)
    time.sleep(5)
    schema = (GEN / "storage.sql").read_text()
    sh("docker", "exec", "-i", "htgl-tdb", "mysql", "-uroot", "-proot", "-e",
       "DROP DATABASE IF EXISTS test; CREATE DATABASE test; GRANT ALL ON test.* TO 'test'@'%';")
    sh("docker", "exec", "-i", "htgl-tdb", "mysql", "-uroot", "-proot", "test", input_=schema)
    uri = "test:zaphod@tcp(htgl-tdb:3306)/test"
    sh("docker", "run", "-d", "--name", "htgl-tserver", "--network", NET, "--cpus", CPUS["server"],
       "-p", f"127.0.0.1:{RPC_PORT}:8090", SERVER_IMG, "--storage_system=mysql", f"--mysql_uri={uri}",
       "--rpc_endpoint=0.0.0.0:8090", "--http_endpoint=0.0.0.0:8091", "--alsologtostderr")
    sh("docker", "run", "-d", "--name", "htgl-tsigner", "--network", NET, "--cpus", CPUS["signer"],
       SIGNER_IMG, "--storage_system=mysql", f"--mysql_uri={uri}", "--force_master",
       f"--sequencer_interval={SEQ_INTERVAL}", f"--batch_size={SEQ_BATCH}",
       "--rpc_endpoint=0.0.0.0:8090", "--http_endpoint=0.0.0.0:8091", "--alsologtostderr")
    time.sleep(4)


def stop_stack() -> None:
    for c in ("htgl-tsigner", "htgl-tserver", "htgl-tdb"):
        sh("docker", "rm", "-f", c, check=False)
    sh("docker", "network", "rm", NET, check=False)


async def create_log(channel):
    import trillian_admin_api_pb2 as admin
    import trillian_admin_api_pb2_grpc as admin_grpc
    import trillian_log_api_pb2 as logapi
    import trillian_log_api_pb2_grpc as log_grpc
    import trillian_pb2 as tr
    from google.protobuf import duration_pb2
    tree = tr.Tree(tree_state=tr.ACTIVE, tree_type=tr.LOG, display_name="htgl-bench",
                   max_root_duration=duration_pb2.Duration(seconds=3600))
    created = await admin_grpc.TrillianAdminStub(channel).CreateTree(admin.CreateTreeRequest(tree=tree))
    stub = log_grpc.TrillianLogStub(channel)
    await stub.InitLog(logapi.InitLogRequest(log_id=created.tree_id))
    return created.tree_id, stub


def workload(n: int, rng):
    import model
    import schemas
    t = model.calibration()
    p = model.Inputs(consents_per_consumer=0.3, granularity="session",
                     **model.base_energy_inputs(t), **model.cases(t)["Australia (NECF regions)"])
    rates = model.component_rates(p)
    classes = list(model.CLASSES)
    share = np.array([float(rates[c]) for c in classes]); share /= share.sum()
    sizes = schemas.record_sizes().set_index("event_class")["bytes_protobuf"]
    cls = rng.choice(len(classes), size=n, p=share)
    return [rng.bytes(int(sizes[model.RECORD_CLASS[classes[c]]])) for c in cls]


async def tree_size(stub, log_id) -> int:
    import trillian_log_api_pb2 as logapi
    import trillian_pb2  # noqa: F401
    r = await stub.GetLatestSignedLogRoot(logapi.GetLatestSignedLogRootRequest(log_id=log_id))
    raw = r.signed_log_root.log_root  # RFC 6962-style LogRootV1 encoding: version(2) | tree_size(8) | ...
    return int.from_bytes(raw[2:10], "big")


async def t1_saturation(stub, log_id, pay, clients: int, seconds: float, offset: int) -> dict:
    import trillian_log_api_pb2 as logapi
    import trillian_pb2 as tr
    done: list[float] = []
    stop = time.perf_counter() + seconds
    idx = offset

    async def worker():
        nonlocal idx
        while time.perf_counter() < stop:
            i = idx; idx += 1
            await stub.QueueLeaf(logapi.QueueLeafRequest(log_id=log_id, leaf=logapi.LogLeaf(leaf_value=pay[i % len(pay)] + i.to_bytes(8, "big"))))
            done.append(time.perf_counter())

    await asyncio.gather(*[worker() for _ in range(clients)])
    d = np.sort(done); d = d[d > d[0] + 1.0]
    return {"clients": clients, "accepted_per_s": (len(d) - 1) / (d[-1] - d[0]), "next_offset": idx}


async def t2_open_loop(stub, log_id, pay, rate: float, seconds: float, rng, offset: int) -> dict:
    import trillian_log_api_pb2 as logapi
    import trillian_pb2 as tr
    n = int(rate * seconds)
    arrivals = np.cumsum(rng.exponential(1 / rate, n))
    base_size = await tree_size(stub, log_id)
    t0 = time.perf_counter() + 0.5
    acc_lat, acc_time = np.empty(n), np.empty(n)
    polls: list[tuple[float, int]] = []
    running = True

    async def poller():
        while running:
            polls.append((time.perf_counter(), await tree_size(stub, log_id)))
            await asyncio.sleep(0.05)

    async def one(i):
        delay = t0 + arrivals[i] - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        sent = time.perf_counter()
        await stub.QueueLeaf(logapi.QueueLeafRequest(
            log_id=log_id, leaf=logapi.LogLeaf(leaf_value=pay[(offset + i) % len(pay)] + (offset + i).to_bytes(8, "big"))))
        acc_time[i] = time.perf_counter(); acc_lat[i] = acc_time[i] - sent

    poll_task = asyncio.create_task(poller())
    await asyncio.gather(*[one(i) for i in range(n)])
    end_wait = time.perf_counter() + 15
    while time.perf_counter() < end_wait and (not polls or polls[-1][1] < base_size + n):
        await asyncio.sleep(0.05)
    running = False
    await poll_task
    pt = np.array([p[0] for p in polls]); ps = np.array([p[1] for p in polls]) - base_size
    order = np.sort(acc_time)                      # FIFO approximation: k-th accepted leaf
    covered = np.searchsorted(ps, np.arange(1, n + 1), side="left")  # first poll with size >= k
    ok = covered < len(pt)
    integ = pt[covered[ok]] - order[ok]
    k = slice(int(0.1 * n), None)
    span = arrivals[-1] - arrivals[int(0.1 * n)]
    return {"offered_per_s": rate, "n": n, "accept_mean_s": float(acc_lat[k].mean()),
            "accept_p99_s": float(np.percentile(acc_lat[k], 99)), "integrated_fraction": float(ok.mean()),
            "integration_delay_mean_s": float(integ.mean()) if len(integ) else float("nan"),
            "integration_delay_p99_s": float(np.percentile(integ, 99)) if len(integ) else float("nan"),
            "achieved_per_s": (n - int(0.1 * n)) / span, "next_offset": offset + n}


async def main_async(args):
    import grpc
    rng = np.random.default_rng(SEED)
    pay = workload(100_000, rng)
    async with grpc.aio.insecure_channel(f"127.0.0.1:{RPC_PORT}") as ch:
        log_id, stub = await create_log(ch)
        await asyncio.sleep(2)
        off = 0
        sat, rows = [], []
        reps = 1 if args.quick else 3
        for rep in range(reps):
            s_rep = []
            for c in (16, 64, 128):
                r = await t1_saturation(stub, log_id, pay, c, 6 if args.quick else 15, off)
                off = r.pop("next_offset"); r["rep"] = rep; s_rep.append(r)
            sat += s_rep
            mu = max(r["accepted_per_s"] for r in s_rep)
            await asyncio.sleep(10)  # let the signer drain the backlog
            for u in (0.1, 0.3, 0.5, 0.7, 0.8, 0.9):
                r = await t2_open_loop(stub, log_id, pay, u * mu, 8 if args.quick else 20, rng, off)
                off = r.pop("next_offset")
                r.update(rep=rep, utilisation=u, mu_accept=mu, stable_p99_lt_100ms=r["accept_p99_s"] < 0.100)
                rows.append(r)
                await asyncio.sleep(3)
        final = await tree_size(stub, log_id)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sat).to_csv(OUT / "trillian_t1_saturation.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "trillian_t2_open_loop.csv", index=False)
    df = pd.DataFrame(rows)
    g = df.groupby("utilisation").agg(all_stable=("stable_p99_lt_100ms", "all"), n=("rep", "count"),
                                      offered=("offered_per_s", "min"),
                                      integ_p99=("integration_delay_p99_s", "max"))
    g = g[(g.n == reps) & g.all_stable]
    summary = {"backend": f"Trillian {TAG} transparency log (MySQL storage)",
               "config": {"sequencer_interval": SEQ_INTERVAL, "batch_size": SEQ_BATCH, "cpus": CPUS},
               "repetitions": reps, "quick_mode": args.quick,
               "acceptance_capacity_closed_loop_by_rep": [max(r["accepted_per_s"] for r in sat if r["rep"] == k)
                                                          for k in range(reps)],
               "sustained_capacity_events_per_s": float(g.offered.max()) if len(g) else float("nan"),
               "sustained_rule": "highest offered rate with acceptance p99 < 100 ms in every repetition",
               "integration_delay_p99_s_at_sustained": float(g.integ_p99.iloc[-1]) if len(g) else float("nan"),
               "final_tree_size": final, "open_loop": rows}
    (OUT / "trillian_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "open_loop"}, indent=2))
    print(df.round(4).to_string(index=False))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    build_stubs()
    start_stack()
    try:
        asyncio.run(main_async(args))
    finally:
        if not args.keep:
            stop_stack()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
