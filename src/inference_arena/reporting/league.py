import argparse
import fcntl
import re
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile

from agent_swarm.reporting import Report, Standing

from ..workload import PROFILES

START = "## Simulated results\n"
END = "\n## Run an experiment\n"
HEAD = re.compile(r"^Solution revision `([a-f0-9]{40,64})`$", re.MULTILINE)


def plot(tasks: tuple[Standing, ...]) -> str:
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="432" viewBox="0 0 1140 432" role="img" aria-labelledby="title description">',
        '<title id="title">On-time requests by workload</title>',
        '<desc id="description">Share of requests meeting both timing limits in CPU simulation. Each row compares the fixed reference with the best published configuration.</desc>',
        '<rect width="1140" height="432" rx="14" fill="#101620"/>',
        '<g font-family="system-ui,sans-serif" fill="#f3f5fa">',
        '<text x="34" y="46" font-weight="700" font-size="24">On-time requests</text>',
        '<text x="1106" y="44" text-anchor="end" font-size="15" fill="#b3c2d3">CPU simulation · BLIS · one hour</text>',
        '<g fill="#b3c2d3" font-size="14"><text x="34" y="94">Workload</text>',
        '<text x="870" y="94" text-anchor="end">Baseline</text><text x="990" y="94" text-anchor="end">Best</text><text x="1106" y="94" text-anchor="end">Lift</text>',
    ]
    for pct in range(0, 101, 25):
        x = 206 + 5.4 * pct
        out.append(
            f'<path d="M{x} 109V375" stroke="#293443"/><text x="{x}" y="94" text-anchor="middle">{pct}%</text>'
        )
    out.append("</g>")
    for i, t in enumerate(tasks):
        if (
            t.baseline_value is None
            or t.current_value is None
            or not 0 <= t.baseline_value <= t.current_value <= 100
        ):
            raise ValueError("Invalid on-time percentage")
        y = 137 + 53 * i
        base, best = t.baseline_value * 5.4, t.current_value * 5.4
        out.extend(
            [
                f'<text x="34" y="{y + 5}" font-size="16" font-weight="600">{escape(t.title)}</text>',
                f'<rect x="206" y="{y - 6}" width="540" height="12" rx="4" fill="#263142"/>',
                f'<rect x="206" y="{y - 6}" width="{best:.3f}" height="12" rx="4" fill="#99edb3"/>',
                f'<rect x="206" y="{y - 6}" width="{base:.3f}" height="12" rx="4" fill="#8dbafa"/>',
                f'<g text-anchor="end" font-size="15" font-variant-numeric="tabular-nums"><text x="870" y="{y + 5}" fill="#b7cfee">{escape(t.baseline)}</text><text x="990" y="{y + 5}">{escape(t.current)}</text><text x="1106" y="{y + 5}" fill="#99edb3">{escape(t.lift or "—")}</text></g>',
            ]
        )
    out.append(
        '<text x="34" y="407" fill="#b3c2d3" font-size="14">Lift is the gain over the baseline in percentage points. A dash means no swarm improvement has been published.</text></g></svg>'
    )
    return "\n".join(out) + "\n"


def results(report: Report, *, local=False) -> str:
    lines = [
        "![Baseline and best simulated on-time rate for each workload](docs/assets/results.svg)",
        "",
    ]
    if not report.merges:
        lines.append(
            "The baseline still holds on all five workloads. No swarm improvements have been published."
        )
    else:
        lines += [
            "| Workload | Winning team | Baseline | Best | Lift |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        for task in report.tasks:
            lines.append(
                f"| [{task.title}](tasks/{task.key}) | {task.team or '—'} | {task.baseline} | {task.current} | {task.lift or '—'} |"
            )
        lines += ["", f"Solution revision `{report.revision}`"]
    n = len(report.merges)
    lines += [
        "",
        f"[Merge log](docs/merges.md) · {n} verified {'improvement' if n == 1 else 'improvements'}",
    ]
    text = "\n".join(lines)
    if local:
        text = text.replace("docs/assets/results.svg", "results.svg").replace(
            "docs/merges.md", "merges.md"
        )
        text = re.sub(r"\[([^\]]+)\]\(tasks/[^)]+\)", r"\1", text)
    return text


def merge_log(report: Report) -> str:
    lines = [
        "# Verified improvements",
        "",
        "[Current results](../README.md#simulated-results) · CPU simulation · newest first",
        "",
        "Each row records a published change to the best configuration for one workload. Lift is measured against its previous best in percentage points (pp). Commit IDs refer to the league’s solution repository.",
        "",
    ]
    if not report.merges:
        lines.append("No swarm improvements have been published yet.")
    else:
        lines += [
            "| Time (UTC) | Workload | Team | Change | On time | Lift | Commit |",
            "| --- | --- | --- | --- | ---: | ---: | --- |",
        ]
        for m in reversed(report.merges):
            stamp = datetime.fromtimestamp(m.at, UTC).strftime("%Y-%m-%d %H:%M")
            lines.append(
                f"| {stamp} | {m.task} | {m.team} | {m.change} | {m.before} → {m.after} | {m.lift} | `{m.revision[:10]}` |"
            )
    return "\n".join(lines) + "\n"


def replace(path: Path, text: str):
    if path.exists() and path.read_text() == text:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", dir=path.parent, delete=False, encoding="utf-8"
    ) as output:
        output.write(text)
    temp = Path(output.name)
    try:
        temp.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o644)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def export_run(directory: Path, report: Report):
    directory.mkdir(parents=True, exist_ok=True)
    replace(directory / "results.svg", plot(report.tasks))
    replace(
        directory / "merges.md",
        merge_log(report).replace("../README.md#simulated-results", "README.md"),
    )
    replace(
        directory / "README.md",
        "# Simulated results\n\n" + results(report, local=True) + "\n",
    )
    replace(directory / "report.json", report.model_dump_json(indent=2) + "\n")


def export(root: Path, report: Report, *, replace_history=False):
    if [t.key for t in report.tasks] != list(PROFILES):
        raise ValueError("Expected the five Arena workloads")
    readme = root / "README.md"
    with (root / ".arena-report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        text = readme.read_text()
        if (
            text.count(START) != 1
            or text.count(END) != 1
            or text.index(START) > text.index(END)
        ):
            raise ValueError("Missing or ambiguous Arena results section")
        before, _, rest = text.partition(START)
        old, _, after = rest.partition(END)
        previous = HEAD.search(old)
        if (
            not replace_history
            and previous
            and previous[1] not in {m.revision for m in report.merges}
        ):
            raise ValueError(
                "Refusing to overwrite results from a newer or different history"
            )
        updated = before + START + "\n" + results(report) + "\n" + END + after
        replace(root / "docs/assets/results.svg", plot(report.tasks))
        replace(root / "docs/merges.md", merge_log(report))
        replace(readme, updated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Copy one run's latest standings to the public README and chart."
    )
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--replace", action="store_true", help="Replace a snapshot from another run"
    )
    args = parser.parse_args()
    report = Report.model_validate_json((args.run / "report/report.json").read_bytes())
    export(Path.cwd(), report, replace_history=args.replace)
