# Demand-to-capacity benchmark: Week 6 laptop PILOT (superseded)

> **Pilot only; excluded from the paper.** The scripts and `results/` in this folder come from a laptop pilot (December 2026). They are kept only as a record. The campaign that replaces them is pre-registered and lives in [`v2/`](v2/README.md); it runs on the Ubuntu Ryzen 9 9950X. Do not cite numbers from `results/`.

Measures how much governance load real backends sustain, and compares it with the
calibrated demand from `model.py` / `uq.py`. Results are in `results/`; the analysis
and its limits are described in `../../Week6_Benchmark_Memo.md`.

| Backend | Script | What is measured |
|---|---|---|
| B1 PostgreSQL 16.4 hash-chained append log | `pg_bench.py` | Durable appends with SHA-256 chaining; sequential latency; closed-loop saturation; open-loop Poisson sweep (3 repetitions); batching 1/10/100 |
| B2 Trillian v1.6.0 transparency log | `trillian_bench.py` | `QueueLeaf` acceptance (closed and open loop, 3 repetitions); integration delay until a signed root covers the record |
| Headroom | `headroom.py` | Capacity / demand and shards needed per case, adoption and decision granularity |
| Post-hoc | `pg_analysis.py` | Records the failure of the pre-specified M/G/1 parameterisation and the M/D/1 bound |

## Reproduce

```bash
uv venv -p 3.12 .venv-bench && uv pip install --python .venv-bench/bin/python -r bench/requirements-bench.txt
.venv-bench/bin/python bench/pg_bench.py            # about 11 min
.venv-bench/bin/python bench/trillian_bench.py      # about 10 min
.venv-bench/bin/python bench/pg_analysis.py
.venv-bench/bin/python bench/headroom.py
```

- Images are pinned by digest (see `results/bench_environment.json`).
- Containers are CPU-limited (PostgreSQL 4 CPUs; Trillian DB 2 + server 1 + signer 1) and removed afterwards.
- Run one benchmark at a time.
- Absolute capacities depend on hardware and configuration. The paper reports them as a method demonstration on stated hardware, not as a ranking of backends.
