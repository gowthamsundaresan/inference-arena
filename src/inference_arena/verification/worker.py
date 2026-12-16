import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from ..frontier.gpu import benchmark, require_devices
from . import ptx


def run(source, folder):
    require_devices("paged-attention")
    try:
        benchmark("paged-attention", source, folder)
    except ValueError as exc:
        return dict(error=str(exc)[:1500])
    meta, data = ptx.load(folder)
    timing = folder / "timings.json"
    return dict(
        build=meta,
        ptx=data.decode(),
        timings=json.loads(timing.read_text()) if timing.exists() else None,
    )


if __name__ == "__main__":
    with os.fdopen(os.dup(1), "w") as reply, TemporaryDirectory() as tmp:
        os.dup2(2, 1)
        result = run(sys.stdin.read(), Path(tmp))
        print(json.dumps(result), file=reply)
