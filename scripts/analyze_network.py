#!/usr/bin/env python3

import argparse
import csv
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path)
args = parser.parse_args()

directory = args.directory

PAIRS = [
    "master_master",
    "worker1_worker1",
    "worker2_worker2",
    "master_worker1",
    "master_worker2",
    "worker1_worker2"
]

EXPECTED_SIZES = np.array([
    2 ** power for power in range(3, 25)
])

summary = []
all_measurements = []

fig, axes = plt.subplots(
    2, 3,
    figsize=(16, 9),
    constrained_layout=True
)

for pair, ax in zip(PAIRS, axes.flat):

    repetitions = []

    for rep in range(1, 4):

        path = directory / f"{pair}_rep{rep}.csv"

        with path.open() as f:
            rows = list(csv.DictReader(f))

        sizes = np.array([
            int(row["bytes"]) for row in rows
        ])

        times = np.array([
            float(row["oneway_seconds"])
            for row in rows
        ])

        assert np.array_equal(
            sizes, EXPECTED_SIZES
        )

        assert np.all(np.isfinite(times))
        assert np.all(times > 0)

        repetitions.append(times)

    data = np.array(repetitions)

    median = np.median(data, axis=0)
    minimum = np.min(data, axis=0)
    maximum = np.max(data, axis=0)

    # Estimate startup latency from small messages.
    small = sizes <= 64
    ts = float(np.median(median[small]))

    # Estimate transfer cost from large messages.
    large = sizes >= 1024 ** 2

    x = sizes[large].astype(float)
    y = median[large]

    # Least squares with fixed startup latency.
    tw = float(
        np.dot(x, y - ts) / np.dot(x, x)
    )

    if tw <= 0:
        raise RuntimeError(
            f"Nonpositive transfer coefficient: {pair}"
        )

    predicted = ts + sizes * tw

    bandwidth = 1.0 / tw

    relative_error = (
        np.abs(predicted - median) / median
    )

    # Relevant range for most heat-solver halos.
    halo = (sizes >= 1024) & (sizes <= 131072)

    halo_mape = float(
        100 * np.mean(relative_error[halo])
    )

    summary.append({
        "pair": pair,
        "repetitions": 3,
        "latency_seconds": ts,
        "latency_us": ts * 1e6,
        "seconds_per_byte": tw,
        "ns_per_byte": tw * 1e9,
        "bandwidth_bytes_per_second": bandwidth,
        "bandwidth_MB_per_second": bandwidth / 1e6,
        "bandwidth_MiB_per_second":
            bandwidth / 1024 ** 2,
        "halo_model_mape_percent": halo_mape
    })

    for i, size in enumerate(sizes):

        all_measurements.append({
            "pair": pair,
            "bytes": int(size),
            "median_seconds": median[i],
            "min_seconds": minimum[i],
            "max_seconds": maximum[i],
            "predicted_seconds": predicted[i],
            "relative_error_percent":
                100 * relative_error[i]
        })

    ax.loglog(
        sizes,
        median,
        "o-",
        markersize=3,
        label="Measured median"
    )

    ax.fill_between(
        sizes,
        minimum,
        maximum,
        alpha=0.18,
        label="Min-max range"
    )

    ax.loglog(
        sizes,
        predicted,
        "--",
        label="Analytical model"
    )

    ax.set_title(pair.replace("_", " - "))
    ax.set_xlabel("Message size (bytes)")
    ax.set_ylabel("One-way time (s)")
    ax.grid(True, which="both", alpha=0.2)
    ax.legend(fontsize=8)

    print(
        f"{pair:20s} "
        f"ts={ts * 1e6:12.3f} us "
        f"tw={tw * 1e9:10.4f} ns/B "
        f"BW={bandwidth / 1e6:10.3f} MB/s "
        f"halo_MAPE={halo_mape:.2f}%"
    )


def save_csv(path, rows):

    with path.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


save_csv(
    directory / "network_model.csv",
    summary
)

save_csv(
    directory / "network_measurement_summary.csv",
    all_measurements
)

fig.suptitle(
    "MPI communication: measured vs predicted",
    fontsize=16
)

fig.savefig(
    directory / "network_model_fit.png",
    dpi=200
)

plt.close(fig)

print("\n===== ANALYSIS COMPLETE =====")
print(f"Connections fitted: {len(summary)}/6")
print(f"Message-size summaries: {len(all_measurements)}/132")
print(f"Results directory: {directory}")
