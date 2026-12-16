import argparse
import json
from pathlib import Path

from .engine import CPU, WINDOWS, baseline, controls, describe, improves, score
from .routing import fetch


def main():
    parser = argparse.ArgumentParser(description="Run CPU inference policy replays.")
    parser.add_argument("task", choices=["fetch", *CPU])
    parser.add_argument("--split", choices=WINDOWS, default="league")
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    if args.task == "fetch":
        fetch()
        print("Mooncake input checksums verified.")
        return
    base, record = baseline(args.task, args.split)
    result = dict(task=args.task, split=args.split, baseline=base, score=record)
    if args.candidate:
        trial = score(args.task, json.loads(args.candidate.read_text()), args.split)
        result.update(candidate_score=trial, improved=improves(trial, record))
    else:
        result.update(
            description=describe(args.task),
            policies=CPU[args.task].CONTROLS,
            controls=controls(args.task, args.split),
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
