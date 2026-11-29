import csv
import math
import sys
import statistics
from pathlib import Path

d = Path(sys.argv[1])
f = Path(sys.argv[2])

def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))

rows = read(d / "summary.csv")
bw = statistics.median(
    float(r["GBps"])
    for r in read(d / "gpu_bandwidth.csv")
)
fp64 = statistics.median(
    float(r["GFLOPS"])
    for r in read(f / "fp64.csv")
)

sizes = [int(r["N"]) for r in rows]

def plot(filename, title, series, logarithmic=False, reference=None):
    w, h = 1000, 620
    left, right, top, bottom = 100, 960, 80, 470

    transform = math.log10 if logarithmic else lambda x: x

    values = [
        transform(float(r[key]))
        for key, _, _ in series
        for r in rows
    ]

    lo = math.floor(min(values)) if logarithmic else 0
    hi = math.ceil(max(values)) if logarithmic else max(values) * 1.1

    if reference is not None:
        hi = max(hi, reference * 1.05)

    def x(i):
        return left + i * (right-left) / (len(rows)-1)

    def y(v):
        return bottom - (transform(v)-lo)/(hi-lo)*(bottom-top)

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="500" y="35" text-anchor="middle" '
        f'font-size="23" font-family="Arial">{title}</text>'
    ]

    for i in range(6):
        value = lo + (hi-lo)*i/5
        actual = 10**value if logarithmic else value
        yy = y(actual)
        svg.append(
            f'<line x1="{left}" y1="{yy}" x2="{right}" '
            f'y2="{yy}" stroke="#dddddd"/>'
        )
        svg.append(
            f'<text x="{left-12}" y="{yy+5}" text-anchor="end" '
            f'font-family="Arial" font-size="13">{actual:.3g}</text>'
        )

    for i, n in enumerate(sizes):
        svg.append(
            f'<text x="{x(i)}" y="{bottom+25}" text-anchor="middle" '
            f'font-family="Arial" font-size="14">{n}</text>'
        )

    if reference is not None:
        yy = y(reference)
        svg.append(
            f'<line x1="{left}" y1="{yy}" x2="{right}" '
            f'y2="{yy}" stroke="#777" stroke-dasharray="6 4"/>'
        )

    for j, (key, label, color) in enumerate(series):
        points = [
            (x(i), y(float(r[key])))
            for i, r in enumerate(rows)
        ]

        coords = " ".join(f"{xx},{yy}" for xx, yy in points)

        svg.append(
            f'<polyline points="{coords}" fill="none" '
            f'stroke="{color}" stroke-width="3"/>'
        )

        for xx, yy in points:
            svg.append(
                f'<circle cx="{xx}" cy="{yy}" '
                f'r="5" fill="{color}"/>'
            )

        lx = 140 + j*285

        svg.append(
            f'<line x1="{lx}" y1="565" x2="{lx+32}" '
            f'y2="565" stroke="{color}" stroke-width="4"/>'
        )
        svg.append(
            f'<text x="{lx+42}" y="570" font-family="Arial" '
            f'font-size="14">{label}</text>'
        )

    svg.append(
        '<text x="530" y="525" text-anchor="middle" '
        'font-family="Arial" font-size="16">Grid resolution N</text>'
    )
    svg.append('</svg>')

    (f / filename).write_text("\n".join(svg))

plot("runtime.svg", "CPU and GPU runtime (seconds, logarithmic)",
     [
         ("cpu_total", "Serial CPU", "#64748b"),
         ("global_total", "GPU global", "#2563eb"),
         ("shared_total", "GPU shared", "#16a34a")
     ], logarithmic=True)

plot("speedup.svg", "GPU speedup relative to serial CPU",
     [
         ("global_speedup", "GPU global", "#2563eb"),
         ("shared_speedup", "GPU shared", "#16a34a")
     ], reference=1)

plot("tiling_gain.svg", "Shared-memory kernel speedup",
     [
         ("tiling_kernel_gain", "Shared vs global", "#2563eb")
     ], reference=1)

large = rows[-1]
effective_bw = float(large["global_effective_GBps_16B"])
effective_fp64 = float(large["global_GFLOPS_6"])

summary = (
    f"GPU copy bandwidth: {bw:.3f} GB/s\n"
    f"Measured FP64 microbenchmark: {fp64:.3f} GFLOPS\n"
    f"N=8192 nominal stencil bandwidth: {effective_bw:.3f} GB/s\n"
    f"N=8192 nominal stencil throughput: {effective_fp64:.3f} GFLOPS\n"
    f"Nominal bandwidth / copy benchmark: {100*effective_bw/bw:.2f}%\n"
    f"Nominal arithmetic / FP64 benchmark: {100*effective_fp64/fp64:.2f}%\n"
    f"Best global GPU speedup: "
    f"{max(float(r['global_speedup']) for r in rows):.3f}x\n"
    "PLOTS GENERATED: 3/3\n"
)

(f / "hardware_analysis.txt").write_text(summary)
print(summary)
