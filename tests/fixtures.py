import hashlib
import json

from inference_arena.workload import encode


def success(r):
    first = r.arrival_us + (5_000_000 if r.input_tokens >= 8192 else 1_000_000)
    return {
        "id": r.id,
        "status": "ok",
        "first_us": first,
        "last_us": first + (r.output_tokens - 1) * 50_000,
        "quality_ok": True,
        "output_tokens": r.output_tokens,
    }


def fixture(root, rows):
    """Synthetic evidence for checking packaging only."""
    digest = hashlib.sha256(b"".join(map(encode, rows))).hexdigest()
    runs = []
    for i, name in enumerate(["default", "tuned"]):
        (root / name).write_text(
            "".join(json.dumps(success(r)) + "\n" for r in rows[: i + 1])
        )
        runs.append(
            {
                "trace_sha256": digest,
                "observations": name,
                "settings": {"max_num_seqs": 64} if i else {},
            }
        )
    manifest = root / "fixture.json"
    manifest.write_text(
        json.dumps(
            {
                "profile": "burst",
                "seed": 42,
                "model": "fixture",
                "engine": "fixture",
                "hardware": "fixture",
                "runs": runs,
            }
        )
    )
    return manifest
