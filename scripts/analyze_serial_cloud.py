#!/usr/bin/env python3

import csv
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "results/raw"

OUT = ROOT / "results/analysis/cloud_serial"

SIZES = [512, 1024, 2048, 4096, 8192]

DIRECTORIES = {
    "master": "cloud_serial_master_20261129T140144167638Z",
    "worker1": "cloud_serial_worker1_20261129T140635407277Z",
    "worker2": "cloud_serial_worker2_20261129T141107505954Z"
}


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


historical = {
    (r["machine"], int(r["N"])): r
    for r in read_csv(
        ROOT / "results/analysis/baseline/serial_summary.csv"
    )
}

assert len(historical) == 15

results = []
total = 0

for machine, directory in DIRECTORIES.items():

    path = RAW / directory

    rows = read_csv(path / "measurements.csv")

    summary = {
        int(r["N"]): r
        for r in read_csv(path / "summary.csv")
    }

    assert len(rows) == 15
    assert set(summary) == set(SIZES)

    assert {
        (int(r["N"]), int(r["repetition"]))
        for r in rows
    } == {
        (N, rep)
        for N in SIZES
        for rep in range(1, 4)
    }

    assert all(r["machine"] == machine for r in rows)
    assert all(int(r["steps"]) == 500 for r in rows)
    assert all(
        math.isclose(float(r["r"]), 0.24)
        for r in rows
    )

    print(f"\n===== {machine.upper()} =====")

    for N in SIZES:

        times = [
            float(r["t_total"])
            for r in rows
            if int(r["N"]) == N
        ]

        assert len(times) == 3
        assert all(math.isfinite(t) and t > 0 for t in times)

        median = statistics.median(times)

        updates = 500 * (N - 1)**2
        gamma = median / updates

        spread = 100 * (max(times) - min(times)) / median

        assert math.isclose(
            median,
            float(summary[N]["median_seconds"]),
            rel_tol=1e-9
        )

        assert math.isclose(
            gamma,
            float(summary[N]["median_seconds_per_update"]),
            rel_tol=1e-9
        )

        old = historical[(machine, N)]
        original = float(old["median_seconds"])

        assert math.isfinite(original) and original > 0

        results.append({
            "machine": machine,
            "N": N,
            "repetitions": 3,
            "steps": 500,
            "r": 0.24,
            "median_seconds": median,
            "min_seconds": min(times),
            "max_seconds": max(times),
            "spread_percent": spread,
            "median_seconds_per_update": gamma,
            "gamma_ns": gamma * 1e9,
            "median_updates_per_second": updates / median,
            "original_seconds": original,
            "original_gamma_ns": original / updates * 1e9,
            "speedup_vs_original": original / median
        })

        print(
            f"N={N:5d} "
            f"median={median:9.4f}s "
            f"gamma={gamma*1e9:.4f}ns "
            f"spread={spread:.2f}% "
            f"vs_original={original/median:.3f}x"
        )

    total += len(rows)

assert total == 45
assert len(results) == 15

OUT.mkdir(parents=True, exist_ok=False)

with (OUT / "serial_summary.csv").open("w", newline="") as f:

    writer = csv.DictWriter(
        f, fieldnames=list(results[0])
    )

    writer.writeheader()
    writer.writerows(results)

metrics = [
    (
        "median_seconds",
        "Execution time (s)",
        "serial_execution_time.png",
        True
    ),
    (
        "gamma_ns",
        "Time per update (ns)",
        "computation_coefficient.png",
        False
    ),
    (
        "speedup_vs_original",
        "Speedup relative to original",
        "serial_architecture_comparison.png",
        False
    ),
    (
        "spread_percent",
        "Measurement spread (%)",
        "serial_variability.png",
        False
    )
]

for key, ylabel, filename, logscale in metrics:

    fig, ax = plt.subplots(
        figsize=(10, 6),
        constrained_layout=True
    )

    for machine in DIRECTORIES:

        selected = [
            r for r in results
            if r["machine"] == machine
        ]

        ax.plot(
            SIZES,
            [r[key] for r in selected],
            marker="o",
            label=machine
        )

    if logscale:
        ax.set_yscale("log")

    if key == "speedup_vs_original":
        ax.axhline(1, color="gray", linestyle="--")

    ax.set_xscale("log", base=2)
    ax.set_xticks(SIZES)
    ax.set_xticklabels(SIZES)
    ax.set_xlabel("Grid resolution N")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    ax.legend()

    fig.savefig(OUT / filename, dpi=200)
    plt.close(fig)

print("\nVALIDATED MEASUREMENTS: 45/45")
print("SUMMARY ROWS: 15/15")
print("GENERATED PLOTS: 4")
print("SERIAL COMPUTATION ANALYSIS: PASS")
