"""Agent Swarm adapter for an operator-supplied, measured Harbor task."""

import hashlib
import json
import os
from pathlib import Path


class MeasuredProblem:
    def __init__(self):
        folder = os.environ.get("ARENA_TASK")
        if not folder:
            raise ValueError("Set ARENA_TASK to a generated Harbor task directory")
        tests = Path(folder) / "tests"
        table = json.loads((tests / "scores.json").read_text())
        menu = json.loads((tests / "choices.json").read_text())
        self._scores = table["scores"]
        settings = menu["settings"]
        offered = table["offered"]
        if (
            type(offered) is not int
            or offered <= 0
            or len(settings) < 2
            or settings[0] != {}
            or len(settings) != len(self._scores)
            or any(type(s) is not int or not 0 <= s <= offered for s in self._scores)
        ):
            raise ValueError("Malformed measured task")
        fingerprint = hashlib.sha256(
            json.dumps([table, menu], sort_keys=True).encode()
        ).hexdigest()
        self.version = f"arena-v1-{fingerprint}"
        self.baseline = [0]
        self.upper_bound = max(self._scores)
        choices = "\n".join(
            f"{i}. {json.dumps(c, sort_keys=True)}" for i, c in enumerate(settings)
        )
        self.instruction = (
            f"{menu['hardware']} · {menu['engine']} · {menu['model']}. {menu['mix']} "
            f"Maximize correct, on-time completions out of {offered} requests. "
            "First token within 1 second (5 for at least 8192 input tokens), "
            "then at most 50 ms per token on average. Submit a list containing "
            "one configuration ID, for example [0] for defaults.\n" + choices
        )

    def score(self, candidate):
        if (
            type(candidate) is not list
            or len(candidate) != 1
            or type(candidate[0]) is not int
            or not 0 <= candidate[0] < len(self._scores)
        ):
            raise ValueError("Expected one known configuration ID")
        return self._scores[candidate[0]]
