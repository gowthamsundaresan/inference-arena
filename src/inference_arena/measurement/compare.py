"""Recompute repeated measurements, compare to defaults and export a task manifest."""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

from inference_arena.measurement.replay import (
    digest,
    file_digest,
    identity,
    load_reference,
    summary,
)
from inference_arena.measurement.results import plot_results
from inference_arena.workload import integer, trace


def compare(reference, folders, destination):
    spec = json.loads(reference.read_text())["identity"]
    requests = list(trace(spec["profile"], integer(spec["seed"])))
    if (
        identity(
            requests, spec["profile"], spec["seed"], spec["model"], spec["revision"]
        )
        != spec
    ):
        raise ValueError("Reference trace or protocol mismatch")
    expected = load_reference(reference, spec, requests)
    groups = defaultdict(list)
    evidence = set()
    machine = None
    for folder in folders:
        run = json.loads((folder / "run.json").read_text())
        if run["identity"] != spec or run["reference_sha256"] != digest(expected):
            raise ValueError(f"{folder} uses a different reference")
        if machine is None:
            machine = run["hardware"], run["engine"]
        if machine != (run["hardware"], run["engine"]):
            raise ValueError("Different hardware or engine")
        path = folder / "observations.jsonl"
        checksum = file_digest(path)
        if checksum in evidence or checksum != run["observations_sha256"]:
            raise ValueError(f"Duplicate or changed observations in {folder}")
        evidence.add(checksum)
        with path.open() as stream:
            rows = list(map(json.loads, stream))
        for row in rows:
            rid = integer(row["id"])
            sent = integer(row["sent_us"])
            if rid >= len(requests) or sent < requests[rid].arrival_us:
                raise ValueError("Invalid dispatch metadata")
            if row["status"] == "ok":
                if sent > row["first_us"]:
                    raise ValueError("Completion before dispatch")
                if row["quality_ok"] is not (row["output_sha256"] == expected[rid]):
                    raise ValueError(f"Incorrect token comparison in {folder}")
        result = summary(requests, rows)
        if result["missing"] or result != run["result"]:
            raise ValueError(f"Incomplete or inconsistent measurements in {folder}")
        if result["statuses"].get("error") or not result["statuses"].get("ok"):
            raise ValueError(f"Check the client, server and stream format for {folder}")
        if result["dispatch_p99_ms"] > 10:
            raise ValueError(f"Client dispatch lag exceeded 10 ms at p99 in {folder}")
        if not isinstance(run["settings"], dict):
            raise ValueError("Invalid configuration")
        groups[json.dumps(run["settings"], sort_keys=True, allow_nan=False)].append(
            (result["good"], path, checksum)
        )
    n = len(groups.get("{}", []))
    if (
        n < 3
        or n % 2 == 0
        or len(groups) < 2
        or any(len(group) != n for group in groups.values())
    ):
        raise ValueError(
            "Provide the same odd number of runs (at least three) per configuration, including defaults"
        )
    default = sorted(groups["{}"])
    if not default[0][0]:
        raise ValueError(
            "The default configuration scored zero. Check the reference and replay."
        )
    manifest = {
        "profile": spec["profile"],
        "seed": spec["seed"],
        "hardware": machine[0],
        "engine": machine[1],
        "model": spec["model"] + "@" + spec["revision"],
        "reference_sha256": digest(expected),
        "runs": [],
    }
    report = []
    for key in ["{}", *sorted(set(groups) - {"{}"})]:
        runs = sorted(groups[key])
        median, path, checksum = runs[n // 2]
        beats = runs[0][0] > default[-1][0]
        # Never publish an apparent median win whose repeat ranges overlap.
        eligible = beats or median <= default[n // 2][0]
        report.append(
            {
                "settings": json.loads(key),
                "scores": [x[0] for x in runs],
                "median": median,
                "beats_defaults": beats,
                "included": eligible,
            }
        )
        if eligible:
            manifest["runs"].append(
                {
                    "settings": json.loads(key),
                    "trace_sha256": spec["trace_sha256"],
                    "observations": os.path.relpath(path, destination),
                    "observations_sha256": checksum,
                }
            )
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (destination / "results.svg").write_text(
        plot_results(spec["profile"], len(requests), report)
    )
    if any(row["beats_defaults"] for row in report):
        (destination / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("folders", nargs="+", type=Path)
    opt = parser.parse_args()
    print(json.dumps(compare(opt.reference, opt.folders, opt.out), indent=2))
