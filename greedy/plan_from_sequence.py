"""plan_from_sequence.py - turn a given loading order into a plan with the greedy controller only.

This is the narrow entry point: no genetic search, no surrogate-free guessing. You supply the order in which the
ten cargo tanks are loaded (three steps each, 30 operations in all); the greedy controller decides, at every
operation, which ballast tank to move and by how much, using the surrogate's prediction of the five judged
quantities. With `--twin` the same run is judged by the digital twin instead, which is what makes a plan
certified rather than merely surrogate-safe.

Everything else goes through top3_plan.py, the single rollout engine, so this wrapper cannot drift away from it.

Order file format: a JSON list of candidates, each a list of 30 [cargo_tank_index, step_index] pairs, printed
in execution order. A single order is `[[[8,0],[2,0],...]]`; the first candidate is the one that runs.

Usage:
  python plan_from_sequence.py --order examples/order1.json --out out/plan.json
  python plan_from_sequence.py --order examples/order1.json --twin --out out/certified.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser(description="greedy plan for a given loading order")
    ap.add_argument("--order", required=True, help="order JSON: [[[tank, step], ... 30], ...]")
    ap.add_argument("--out", default="out/plan.json", help="where the plan is written")
    ap.add_argument("--tank-limit", type=int, default=4, help="ballast tanks usable per stage")
    ap.add_argument("--maxsfp-limit", type=float, default=89.7,
                    help="search-side maxsfp bound; 89.7 leaves the margin the twin needs")
    ap.add_argument("--repair", type=int, default=0,
                    help="extra actions allowed when a stage end is rejected (0 = pure greedy)")
    ap.add_argument("--twin", action="store_true", help="judge with the twin instead of the surrogate")
    ap.add_argument("--legacy-policy", action="store_true",
                    help="keep the old, un-unified policy (agency scores differ from the verified run)")
    ap.add_argument("--extra", default="", help="further top3_plan flags, space separated")
    args = ap.parse_args()

    order = Path(args.order)
    if not order.is_absolute():
        order = (Path.cwd() / order)
    if not order.exists():
        raise SystemExit(f"order file not found: {order}")

    argv = [
        "--seqs", str(order),
        "--out", args.out,
        "--tank-limit", str(args.tank_limit),
        "--mode", "stage",
        "--max-repair", str(args.repair),
        "--stage-cap", "16",
        "--stall-limit", "6",
        "--action-mode", "guidance",
        "--surrogate", "finetuned",
        "--small-dir", "models/small",
        "--small-tag", "b4x6c",
        "--maxsfp-limit", str(args.maxsfp_limit),
        "--margin-bonus", "0.5",
        "--band-penalty", "2.0",
        "--band-guidance", "1.0",
        "--verify", "1",
        "--restart-every", "0",
    ]
    if args.twin:
        argv += []
    else:
        argv += ["--mock-twin"]
    if not args.legacy_policy:
        argv += ["--unified-policy"]
    if args.extra:
        argv += args.extra.split()

    sys.path.insert(0, str(HERE))
    import top3_plan  # noqa: E402  (imported after sys.argv is prepared, on purpose)

    sys.argv = [str(HERE / "top3_plan.py")] + argv
    print("  engine flags: " + " ".join(argv), flush=True)
    return int(top3_plan.main())


if __name__ == "__main__":
    raise SystemExit(main())
