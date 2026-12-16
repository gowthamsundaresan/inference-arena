"""Runs in the separate Harbor verifier. The only agent input is a choice ID."""

import json
import os
import stat
from pathlib import Path


def grade(choice, table):
    if type(choice) is not int or not 0 <= choice < len(table["scores"]):
        return 0.0
    winner = table["scores"][choice]
    return winner / table["offered"] if winner > table["scores"][0] else 0.0


def verify(artifact, table):
    try:
        fd = os.open(artifact, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return 0.0
            raw = stream.read(33)
            if len(raw) > 32:
                return 0.0
            return grade(json.loads(raw.decode("ascii")), table)
    except (OSError, ValueError):
        return 0.0


if __name__ == "__main__":
    table = json.loads(Path(__file__).with_name("scores.json").read_text())
    reward = verify("/logs/artifacts/choice.json", table)
    Path("/logs/verifier/reward.txt").write_text(f"{reward}\n")
