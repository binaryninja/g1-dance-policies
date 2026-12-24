"""Run full 42-case stress.py perturbation suite comparing baseline vs WSP policies."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rl/evaluate"))
import stress


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=int(os.environ.get("WORKERS", "16")))
    p.add_argument("specs", nargs="+", help="MOVE:TAG:EXPORT_REL_PATH")
    args = p.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary_all = {}
    for item in args.specs:
        move, tag, exp_path = item.split(":", 2)
        res = stress.run(move, "policy", path=exp_path, name=f"wsp_{move}_{tag}", workers=args.workers, mixed=16)
        tot_ok = sum(v["completed"] for v in res["summary"].values())
        tot_n = sum(v["tested"] for v in res["summary"].values())
        summary_all[f"{move}:{tag}"] = {"passed": tot_ok, "total": tot_n, "by_family": res["summary"]}
        print(f"=== STRESS {move}:{tag} -> {tot_ok}/{tot_n} ===", flush=True)
    args.out.write_text(json.dumps(summary_all, indent=2))
    print(f"Saved stress summary -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
