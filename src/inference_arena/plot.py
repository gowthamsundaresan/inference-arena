"""Draw the actual seed-42 arrivals and token volumes in one-minute bins."""

from pathlib import Path

from inference_arena.workload import PROFILES, trace


def plot():
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="570" viewBox="0 0 1140 570">',
        "<title>Inference Arena, five one-hour input traces</title>",
        '<rect width="1140" height="570" rx="14" fill="#101620"/>',
        '<g font-family="system-ui,sans-serif" fill="#f3f5fa">',
        '<text x="32" y="46" font-weight="700" font-size="24">Inference Arena</text>',
        '<text x="1106" y="44" text-anchor="end" font-size="15" fill="#b3c2d3">Offered load · 60 minutes · seed 42</text>',
    ]
    colors = ["#9be9b3", "#8dbafa", "#f7b981"]
    for column, title in enumerate(
        ["Requests / min", "Input tokens / min", "Output tokens / min"]
    ):
        out.append(
            f'<text x="{200 + column * 310}" y="90" fill="{colors[column]}" font-size="16">{title}</text>'
        )
    for i, key in enumerate(PROFILES):
        y = 172 + 85 * i
        bins = [[0] * 60 for _ in range(3)]
        for r in trace(key):
            minute = r.arrival_us // 60_000_000
            for values, value in zip(
                bins, [1, r.input_tokens, r.output_tokens], strict=True
            ):
                values[minute] += value
        print(key, sum(bins[0]), "requests")
        out.append(
            f'<text x="32" y="{y - 27}" font-size="16" font-weight="600">{key}</text>'
        )
        out.append(
            f'<text x="32" y="{y - 6}" font-size="13" fill="#b3c2d3">{sum(bins[0]):,} requests</text>'
        )
        for j, values in enumerate(bins):
            x = 200 + j * 310
            peak = max(values)
            out.append(
                f'<rect x="{x}" y="{y - 65}" width="287" height="66" rx="3" fill="#192330"/>'
            )
            bars = " ".join(
                f"M{x + 2.4 + k * 4.8:.1f} {y}v-{v * 48 / peak:.2f}"
                for k, v in enumerate(values)
                if v
            )
            out.append(f'<path d="{bars}" stroke="{colors[j]}" stroke-width="3.7"/>')
            out.append(
                f'<text x="{x + 6}" y="{y - 51}" fill="#b3c2d3" font-size="12">Peak {peak:,}</text>'
            )
    out.append(
        '<text x="32" y="550" fill="#b3c2d3" font-size="14">Each panel spans the same hour and uses its own vertical scale. Peaks show the busiest minute.</text></g></svg>'
    )
    Path("docs/assets/traffic.svg").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    plot()
