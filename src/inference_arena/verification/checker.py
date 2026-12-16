import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from . import ptx
from .indices import LAYOUT, translate

REVISION = "bff6b9f7802ff73a7f4776241f99f93f0fa5f50b"
GOALS = {
    "page": "(t pages : Nat) (ht : t < pages * 16) : t / 16 < pages ∧ t % 16 < 16",
    "head": "(h : Nat) (hh : h < 8) : h / 4 < 2",
    "offset": "(p cap off head lane : Nat) (hp : p < cap) (ho : off < 16) (hh : head < 2) (hl : lane < 64) : ((p * 16 + off) * 2 + head) * 64 + lane < cap * 16 * 2 * 64",
    "combine": "(x y a b : ℚ) (ha : a ≠ 0) (hb : b ≠ 0) : (a * (x / a) + b * (y / b)) / (a + b) = (x + y) / (a + b)",
}
TACTICS = (
    "omega",
    "simp",
    "simp_all",
    "rfl",
    "ring",
    "field_simp",
    "grind",
    "constructor",
    "assumption",
    "congr 1",
)
EXAMPLE = ("guarded_store", "defined", "not_hangs", "realizable")
SIGNATURE = """import Front.Prog
open Lachesis.Front
def arenaText : String := include_str "attention.ptx"
def arenaABI : Bool :=
  match decodeKernelText arenaText (some "attention") with
  | .ok d => d.params.map (·.size) == [8,8,8,8,8,8,4]
  | .error _ => false
theorem arena_signature : arenaABI = true := by native_decide
"""


def project():
    path = Path(os.environ.get("ARENA_LACHESIS", "runs/lachesis/Lachesis")).resolve()
    if not (path / "lakefile.toml").is_file():
        raise ValueError(
            "Run scripts/prepare-lachesis.sh or set ARENA_LACHESIS to the Lean project"
        )

    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=path, text=True, timeout=5
        ).strip()

    if git("rev-parse", "HEAD") != REVISION or git(
        "status", "--porcelain", "--untracked-files=no"
    ):
        raise ValueError("Lachesis revision or tracked files differ from the pin")
    return path


def check(code, names, data=None):
    path = project()
    env = os.environ.copy()
    cache = path / ".lake" / "arena" / REVISION
    if cache.is_dir():
        env["LEAN_PATH"] = str(cache)
    with TemporaryDirectory() as tmp:
        file = Path(tmp) / "Check.lean"
        if data is not None:
            (file.parent / "attention.ptx").write_bytes(data)
        file.write_text(code + "".join(f"#print axioms {name}\n" for name in names))
        proc = subprocess.run(
            ["lake", "env", "lean", str(file)],
            cwd=path,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        log = (proc.stdout + proc.stderr).replace(str(file), "Check.lean")
    passed = (
        proc.returncode == 0
        and "sorryAx" not in log
        and all(f"'{name}'" in log for name in names)
    )
    return dict(
        passed=passed,
        theorems=names,
        lachesis=REVISION,
        diagnostics=log[:3000],
        kernel_correctness=False,
    )


def lemma(goal, tactics):
    if (
        goal not in GOALS
        or not 1 <= len(tactics) <= 8
        or any(t not in TACTICS for t in tactics)
    ):
        raise ValueError("Choose a known goal and one to eight listed tactics")
    imports = (
        "import Mathlib.Tactic.FieldSimp\nimport Mathlib.Tactic.Ring\nimport Mathlib.Algebra.Field.Rat"
        if goal == "combine"
        else "import Std"
    )
    name = f"arena_{goal}"
    code = f"{imports}\ntheorem {name} {GOALS[goal]} := by\n" + "".join(
        f"  {t}\n" for t in tactics
    )
    return dict(check(code, [name]), scope="mathematical identity only", lean=code)


def index(expression):
    code = f"""import Std
theorem arena_index (p t h lane : Nat) (_hh : h < 8) (_hl : lane < 64) :
  {translate(expression)} = {translate(LAYOUT["formula"])} := by
  omega
"""
    return dict(
        check(code, ["arena_index"]),
        scope="index expression over natural numbers",
        lean=code,
    )


def smoke():
    return dict(
        check(
            "import Proofs.Small.K1.Theorem\n", ["Lachesis.K1." + n for n in EXAMPLE]
        ),
        scope="upstream guarded store example",
    )


def signature(folder):
    meta, data = ptx.load(folder)
    return dict(
        check(SIGNATURE, ["arena_signature"], data),
        scope="decoded PTX argument widths only",
        build=meta,
    )


def main():
    parser = argparse.ArgumentParser(prog="arena proof")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("smoke", help="Audit the upstream guarded store example")
    sub.add_parser("goals", help="Show the mathematical statements and allowed tactics")
    sub.add_parser(
        "index", help="Prove a proposed KV index formula equivalent"
    ).add_argument("expression")
    prove = sub.add_parser("lemma")
    prove.add_argument("goal", choices=GOALS)
    prove.add_argument("tactics", nargs="+", choices=TACTICS)
    build = sub.add_parser(
        "compile", help="Compile trusted local CUDA source without a GPU"
    )
    build.add_argument("source", type=Path)
    build.add_argument("--arch", required=True)
    build.add_argument("--out", required=True, type=Path)
    sub.add_parser("check", help="Check PTX argument widths").add_argument(
        "folder", type=Path
    )
    args = parser.parse_args()
    try:
        match args.action:
            case "smoke":
                result = smoke()
            case "goals":
                result = dict(goals=GOALS, tactics=TACTICS, layout=LAYOUT)
            case "index":
                result = index(args.expression)
            case "lemma":
                result = lemma(args.goal, args.tactics)
            case "compile":
                source = args.source.read_text()
                data, result = ptx.compile_ptx(source, args.arch)
                args.out.mkdir(parents=True, exist_ok=False)
                ptx.save(args.out, source, data, result)
            case "check":
                result = signature(args.folder)
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        subprocess.SubprocessError,
    ) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result.get("passed") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
