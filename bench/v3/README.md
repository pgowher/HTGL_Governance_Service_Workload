# Prospective PostgreSQL instrumentation follow-up (v3)

**Not executed, not preregistered.** This campaign is separate from historical v2
and must be reviewed and prospectively registered before any full run. It changes
the measurement boundary: explicit SQL row-lock request/return and a client
acknowledgment timestamp inside the pool context. These are timing proxies,
including server execution and network/driver overhead where applicable, not
direct observations of exact lock hold/release. Do not combine v2 and v3 data.

Use the same Ryzen host where possible, with Docker, Python, Bash, taskset,
the benchmark dependencies (install from `bench/requirements-bench.txt`), and the original
hardware/isolation configuration reviewed in `host.env`. The v3 PostgreSQL
container name and port differ from v2 (htgl-pg-v3, 55433).

From the repository root:
```bash
# Review the draft protocol, code, pinned image and host configuration first.
# Smoke run only; it is not study evidence.
HTGL_RUN_ID=pgv3_smoke_001 bash bench/v3/run_pg.sh smoke

# Prospectively register reviewed protocol BEFORE executing the full profile.
sha256sum bench/v3/BENCH_PROTOCOL.json > bench/v3/protocol_digest.txt
git add bench/v3/
git commit -m "Register prospective PostgreSQL v3 follow-up protocol"
# Archive the dated Git commit / registration independently.
HTGL_RUN_ID=pgv3_full_001 bash bench/v3/run_pg.sh full
.venv-bench/bin/python bench/v3/analyze_pg_v3.py bench/results_v3/pgv3_full_001
```

The runner captures software/hardware/image evidence and refuses reuse of an
existing run ID. Raw v3 results are under `bench/results_v3/` (excluded from Git);
preserve a separate checksummed archive. Report observed results and invalid
steps, including failed prespecified tests; do not replace historical v2
measurements without explicitly disclosing the changed protocol.
