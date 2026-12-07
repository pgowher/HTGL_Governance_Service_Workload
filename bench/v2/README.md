# bench/v2: pre-registered benchmark campaign (Ubuntu Ryzen 9 9950X)

This folder replaces the Week 6 laptop pilot in `bench/` (`pg_bench.py`, `trillian_bench.py`,
`headroom.py`). The pilot numbers are **not** used in the paper. The step-by-step operator
instructions, including machine setup, are in the single runbook `../../../HTGL_Ryzen_Runbook.docx`
(the TSC folder).

| File | Purpose |
|---|---|
| `BENCH_PROTOCOL.json` | Pre-registered protocol: hardware pinning, load grids, repetitions, SLO tiers, tests P1–P5 |
| `protocol_digest.txt` | SHA-256 of the protocol, created and committed **before** full runs (runbook step D4) |
| `host.env` | CPU sets and memory limits for this host |
| `common.py` | Protocol loading and digest check, run IDs, workload mix, latency summaries, CPU monitor |
| `pg_bench_v2.py` | B1: PostgreSQL 16.4 hash-chained append log (closed loop, calibration, open-loop grid, batching) |
| `trillian_bench_v2.py` | B2: Trillian v1.6.0 log (acceptance latency, integration delay; main + sensitivity configs) |
| `fabric/` | B3: Fabric 2.5.16 test network, governance chaincode, Caliper 0.6.0 workload |
| `prepare_host.sh` | Governor = performance, paused auto-updates, disk and limit checks (sudo; after every reboot) |
| `capture_env.sh` | Records hardware, software and image digests of the run |
| `verify_migration.sh` | Digests, tests, v2 pipeline check, reproducibility runner |
| `run_all.sh` | Single entry point: `bash bench/v2/run_all.sh <phase>` |
| `collect_results.sh` | Packs `bench/results_v2/<RUN_ID>` into `~/htgl_results_<RUN_ID>.tar.gz` |
| `windows_repro.ps1` | Analytical reproduction on the Windows machine (no benchmarks) |

Phases of `run_all.sh`: `env`, `verify`, `smoke`, `fabric_setup`, `smoke_fabric`, `pg`, `trillian`,
`fabric`, `collect`. Full-profile phases refuse to start unless `protocol_digest.txt` matches
`BENCH_PROTOCOL.json`.

Results layout (one RUN_ID per campaign):

```
bench/results_v2/<RUN_ID>/
  env/  verify/  logs/  git/
  pg_smoke/ pg_full/            steps.csv batching.csv closed_loop.csv chain_verification.csv
                                generator_cpu.csv run_config.json samples_step*.npz
  trillian_smoke/ trillian_full/  steps.csv closed_loop.csv generator_cpu.csv run_config.json
  fabric_smoke/ fabric_full/    latencies/*.csv caliper_rep*.log report_rep*.html docker_stats.csv run_config.json
```

The analysis of these results (tests P1–P5, capacity, the headroom decision map) is done after the
results come back; no analysis script is run on the benchmark machine.
