"""Render the spread of measured scores without implying a significance test."""

import json
from html import escape
from textwrap import wrap


def plot_results(profile, offered, report):
    labels = [
        wrap(
            json.dumps(row["settings"], sort_keys=True)
            if row["settings"]
            else "Engine defaults",
            width=42,
        )
        for row in report
    ]
    heights = [max(66, len(lines) * 18 + 24) for lines in labels]
    height = 154 + sum(heights)

    def x(count):
        return 390 + count / offered * 564

    title = escape(profile)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="{height}" viewBox="0 0 1120 {height}">',
        f"<title>Measured success fractions for {title}</title>",
        '<rect width="100%" height="100%" rx="14" fill="#101620"/>',
        '<g font-family="system-ui,sans-serif" fill="#f3f5fa">',
        f'<text x="30" y="40" font-weight="700" font-size="22">Inference Arena · {title}</text>',
        f'<text x="30" y="67" fill="#b3c2d3" font-size="15">{offered:,} requests per run · Range and median of {len(report[0]["scores"])} repeats · Green clears every default run</text>',
    ]
    for pct in range(0, 101, 25):
        pos = x(offered * pct / 100)
        parts.append(
            f'<text x="{pos}" y="102" text-anchor="middle" fill="#b3c2d3" font-size="13">{pct}%</text>'
        )
        parts.append(f'<path d="M{pos} 111 V{height - 28}" stroke="#2b3848"/>')
    baseline = x(report[0]["median"])
    parts.append(
        f'<path d="M{baseline} 111 V{height - 28}" stroke="#8dbafa" stroke-dasharray="4 4"/>'
    )
    y = 116
    for i, (row, lines, h) in enumerate(zip(report, labels, heights, strict=True)):
        mid = y + h / 2
        color = (
            "#8dbafa" if i == 0 else "#9be9b3" if row["beats_defaults"] else "#bdc5d0"
        )
        for j, line in enumerate(lines):
            parts.append(
                f'<text x="30" y="{mid + 5 + (j - (len(lines) - 1) / 2) * 18}" font-size="14">{escape(line)}</text>'
            )
        lo, hi = x(min(row["scores"])), x(max(row["scores"]))
        parts.append(
            f'<path d="M{lo} {mid} H{hi}" stroke="{color}" stroke-width="5" stroke-linecap="round"/>'
        )
        parts.append(
            f'<circle cx="{x(row["median"])}" cy="{mid}" r="6" fill="{color}"/>'
        )
        parts.append(
            f'<text x="1090" y="{mid + 5}" font-size="15" text-anchor="end" fill="{color}">{row["median"] / offered:.2%}</text>'
        )
        y += h
    return "\n".join([*parts, "</g></svg>"]) + "\n"
