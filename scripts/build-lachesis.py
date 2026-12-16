import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from graphlib import TopologicalSorter
from pathlib import Path


def source(module):
    return Path(module.replace(".", "/") + ".lean")


def modules():
    graph = TopologicalSorter()
    seen = set()

    def visit(name):
        if name in seen:
            return
        seen.add(name)
        imports = re.findall(r"^import ([\w.]+)", source(name).read_text(), re.M)
        local = [dep for dep in imports if source(dep).is_file()]
        graph.add(name, *local)
        for dep in local:
            visit(dep)

    visit("Front.Prog")
    visit("Proofs.Small.K1.Theorem")
    graph.prepare()
    return graph


def main():
    out = Path(".lake", "arena", sys.argv[1]).resolve()
    graph = modules()
    os.environ["LEAN_PATH"] = str(out) + os.pathsep + os.environ["LEAN_PATH"]

    def build(name):
        path = source(name)
        obj = out / path.with_suffix(".olean")
        if not obj.exists():
            obj.parent.mkdir(parents=True, exist_ok=True)
            print(name, flush=True)
            subprocess.run(["lean", "-o", str(obj), str(path)], check=True)
        return name

    with ThreadPoolExecutor(max_workers=3) as pool:
        while graph.is_active():
            graph.done(*pool.map(build, graph.get_ready()))


if __name__ == "__main__":
    main()
