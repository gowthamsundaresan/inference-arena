"""Run an isolated Harbor packaging test using invented timestamps only."""

import subprocess
import tempfile
from pathlib import Path

from harbor.models.task.task import Task

from inference_arena.harbor.bundle import build
from inference_arena.workload import trace
from tests.fixtures import fixture


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        requests = list(trace("burst"))
        manifest = fixture(root, requests)
        task = root / "burst"
        build(manifest, task)
        assert Task.is_valid_dir(task)
        solution = task / "solution"
        solution.mkdir()
        script = solution / "solve.sh"
        script.write_text(
            "#!/bin/sh\nset -eu\nmkdir -p /logs/artifacts\necho 1 > /logs/artifacts/choice.json\n"
        )
        script.chmod(0o755)
        jobs = root / "jobs"
        subprocess.run(
            ["harbor", "run", "-p", str(task), "-a", "oracle", "-o", str(jobs)],
            check=True,
        )
        results = list(jobs.rglob("reward.txt"))
        if len(results) != 1 or float(results[0].read_text()) != 2 / len(requests):
            for log in jobs.rglob("exception.txt"):
                print(log.read_text()[-1200:])
            raise RuntimeError(
                "The Harbor reward did not match the two synthetic successes"
            )
        print("Harbor artifact transfer and separate grading passed.")


if __name__ == "__main__":
    main()
