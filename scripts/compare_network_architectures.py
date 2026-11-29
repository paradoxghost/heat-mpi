#!/usr/bin/env python3

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()

parser.add_argument("original", type=Path)
parser.add_argument("cloud", type=Path)
parser.add_argument("output", type=Path)

args = parser.parse_args()

PAIRS = [
    "master_master",
    "worker1_worker1",
    "worker2_worker2",
    "master_worker1",
    "master_worker2",
    "worker1_worker2"
]


def load_model(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 6

    data = {row["pair"]: row for row in rows}

    assert set(data) == set(PAIRS)

    for row in rows:
        assert int(row["repetitions"]) == 3

        for key in [
            "latency_us",
            "ns_per_byte",
            "bandwidth_MB_per_second"
        ]:
            value = float(row[key])
            assert math.isfinite(value) and value > 0

    return data


original = load_model(args.original)
cloud = load_model(args.cloud)

args.output.mkdir(parents=True, exist_ok=False)

results = []

for pair in PAIRS:

    old = original[pair]
    new = cloud[pair]

    old_latency = float(old["latency_us"])
    new_latency = float(new["latency_us"])

    old_bandwidth = float(
        old["bandwidth_MB_per_second"]
    )

    new_bandwidth = float(
        new["bandwidth_MB_per_second"]
    )

    results.append({
        "pair": pair,
        "original_latency_us": old_latency,
        "cloud_latency_us": new_latency,
        "latency_improvement_factor":
            old_latency / new_latency,
        "latency_reduction_percent":
            100 * (1 - new_latency / old_latency),
        "original_bandwidth_MBps": old_bandwidth,
        "cloud_bandwidth_MBps": new_bandwidth,
        "bandwidth_improvement_factor":
            new_bandwidth / old_bandwidth,
        "original_halo_mape_percent":
            float(old["halo_model_mape_percent"]),
        "cloud_halo_mape_percent":
            float(new["halo_model_mape_percent"])
    })

    print(
        f"{pair:20s} "
        f"latency improvement="
        f"{old_latency / new_latency:9.3f}x "
        f"bandwidth improvement="
        f"{new_bandwidth / old_bandwidth:9.3f}x"
    )

with (
    args.output / "architecture_comparison.csv"
).open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)

labels = [
    pair.replace("_", " - ")
    for pair in PAIRS
]

x = np.arange(len(PAIRS))
width = 0.36

metrics = [
    (
        "original_latency_us",
        "cloud_latency_us",
        "Startup latency (us)",
        "MPI startup latency comparison",
        "latency_comparison.png"
    ),
    (
        "original_bandwidth_MBps",
        "cloud_bandwidth_MBps",
        "Fitted bandwidth (MB/s)",
        "MPI bandwidth comparison",
        "bandwidth_comparison.png"
    ),
    (
        "original_halo_mape_percent",
        "cloud_halo_mape_percent",
        "Halo MAPE (%)",
        "Communication model prediction error",
        "halo_mape_comparison.png"
    )
]

for old_key, new_key, ylabel, title, filename in metrics:

    fig, ax = plt.subplots(
        figsize=(12, 6),
        constrained_layout=True
    )

    ax.bar(
        x - width / 2,
        [row[old_key] for row in results],
        width,
        label="Laptop-based cluster"
    )

    ax.bar(
        x + width / 2,
        [row[new_key] for row in results],
        width,
        label="All-cloud cluster"
    )

    if old_key in [
        "original_latency_us",
        "original_bandwidth_MBps"
    ]:
        ax.set_yscale("log")

    ax.set_xticks(x)
    ax.set_xticklabels(
        labels, rotation=25, ha="right"
    )

    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.savefig(
        args.output / filename,
        dpi=200
    )

    plt.close(fig)

print("\nARCHITECTURE COMPARISON: PASS")
print(f"Connections compared: {len(results)}/6")
print(f"Output directory: {args.output}")
