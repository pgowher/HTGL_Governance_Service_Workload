#!/usr/bin/env python3
"""Write the Caliper benchmark configuration (JSON, which is valid YAML) for one repetition.

Usage: make_benchconfig.py --profile smoke|full --rep N --out-dir DIR --file benchconfig_repN.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import common  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=["smoke", "full"], required=True)
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--file", required=True)
    args = ap.parse_args()
    proto = common.load_protocol(allow_unregistered=(args.profile == "smoke"))
    b3 = proto["backends"]["B3_fabric_2_5_via_caliper"]
    rates, dur = (b3["rates_tps"], b3["round_s"]) if args.profile == "full" else ([100, 300], 20)
    probs, sizes, classes = common.workload_mix()
    rounds = []
    for r in rates:
        label = f"rep{args.rep}_tps{r}"
        rounds.append({
            "label": label,
            "txDuration": dur,
            "rateControl": {"type": "fixed-rate", "opts": {"tps": r}},
            "workload": {"module": "workload/recordEvent.js",
                         "arguments": {"classes": classes, "probs": probs.tolist(), "sizes": sizes.tolist(),
                                       "outDir": args.out_dir, "label": label}},
        })
    cfg = {"test": {"name": "htgl-governance", "description": "HTGL governance events, calibrated mix",
                    "workers": {"number": 8}, "rounds": rounds}}
    Path(args.file).write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"wrote {args.file}: {len(rounds)} rounds, {dur} s each")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
