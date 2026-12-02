"""Generate every split, write scenarios/<split>.jsonl and print hashes and a summary.

Usage (from the repo root):
    python scripts/generate_scenarios.py                 # write the files, print hashes
    python scripts/generate_scenarios.py --check         # also compare with committed hashes
    python scripts/generate_scenarios.py --write-hashes  # update configs/scenario_hashes.json

Change generator_version in configs/scenarios.json whenever generation changes,
then commit the new hashes: results computed on old scenarios are invalid.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from whnav.env.scenario import SPLITS
from whnav.env.scenarios import ScenarioConfig, generate_split, summarize, write_jsonl


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=Path("configs/scenarios.json"))
    parser.add_argument("--out", type=Path, default=Path("scenarios"))
    parser.add_argument("--hashes", type=Path, default=Path("configs/scenario_hashes.json"))
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--write-hashes", action="store_true", help="update the hashes file")
    action.add_argument("--check", action="store_true", help="fail if a hash differs")
    args = parser.parse_args()

    config = ScenarioConfig.load(args.config)
    hashes: dict[str, str] = {}
    report: dict[str, dict] = {}
    for split in args.splits:
        start = time.perf_counter()
        scenarios = generate_split(config, split)
        hashes[split] = write_jsonl(scenarios, args.out / f"{split}.jsonl")
        report[split] = summarize(scenarios) | {"seconds": round(time.perf_counter() - start, 1)}
        print(f"{split:5s} {len(scenarios):6d} scenarios  sha256 {hashes[split]}", file=sys.stderr)

    print(json.dumps(report, indent=2))

    if args.check:
        committed = json.loads(args.hashes.read_text(encoding="utf-8"))
        bad = [s for s in args.splits if committed["splits"].get(s) != hashes[s]]
        if committed.get("generator_version") != config.generator_version:
            bad.append("generator_version")
        if bad:
            print(f"MISMATCH: {bad}", file=sys.stderr)
            return 1
        print("all hashes match", file=sys.stderr)
    if args.write_hashes:
        if set(args.splits) != set(SPLITS):
            parser.error("--write-hashes needs every split")
        args.hashes.write_text(
            json.dumps(
                {
                    "generator_version": config.generator_version,
                    "numpy_version": np.__version__,
                    "splits": hashes,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"wrote {args.hashes}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
