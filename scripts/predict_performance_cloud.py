#!/usr/bin/env python3

import csv
import math
import re
import subprocess

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

NETWORK = (
    ROOT / "results/raw/"
    "cloud_network_20261129T134852588384Z/"
    "network_model.csv"
)

OUTPUT = ROOT / "results/predictions_cloud"
assert subprocess.check_output(
    ["hostname"], text=True
).strip() == "heat-master"

assert subprocess.check_output(
    ["git", "branch", "--show-current"],
    cwd=ROOT,
    text=True
).strip() == "optimization/cloud-cluster"

OUTPUT.mkdir(parents=True, exist_ok=False)

STEPS = 500

GRIDS = [512, 2048, 8192]

SERIAL_DIRS = {
    "master": "cloud_serial_master_20261129T140144167638Z",
    "worker1": "cloud_serial_worker1_20261129T140635407277Z",
    "worker2": "cloud_serial_worker2_20261129T141107505954Z"
}

HOST_NAMES = {
    "heat-master": "master",
    "heat-worker-1": "worker1",
    "heat-worker-2": "worker2"
}

# ==========================================
# Load measured communication coefficients
# ==========================================

network = {}

with NETWORK.open() as f:
    for row in csv.DictReader(f):

        pair = tuple(sorted(row["pair"].split("_")))

        network[pair] = (
            float(row["latency_seconds"]),
            float(row["seconds_per_byte"])
        )

# ==========================================
# Load measured computational coefficients
# ==========================================

compute = {}
serial = {}

for machine, directory in SERIAL_DIRS.items():

    path = ROOT / "results/raw" / directory / "summary.csv"

    with path.open() as f:
        for row in csv.DictReader(f):

            N = int(row["N"])

            compute[machine, N] = float(
                row["median_seconds_per_update"]
            )

            if machine == "master":
                serial[N] = float(row["median_seconds"])

# ==========================================
# Determine actual MPI rank placement
# ==========================================

MPI_ARGS = [
    "mpirun",
    "--hostfile", str(ROOT / "hosts.cloud"),
    "--nooversubscribe",
    "--bind-to", "none",
    "--mca", "oob_tcp_if_include", "tailscale0",
    "--mca", "btl_tcp_if_include", "tailscale0",
    "--mca", "btl", "tcp,self",
    "--wdir", str(Path.home() / "heat-mpi-cloud-builds")
]

placements = {}

with (OUTPUT / "rank_placement.txt").open("w") as log:

    for placement in ["node", "slot"]:

        for P in range(1, 11):

            result = subprocess.check_output(
                [
                    *MPI_ARGS,
                    "--map-by", placement,
                    "-np", str(P),
                    "--tag-output",
                    "hostname"
                ],
                text=True,
                timeout=60
            )

            mapping = {}

            for line in result.splitlines():

                match = re.search(
                    r"\[\d+,(\d+)\]<stdout>:(\S+)",
                    line
                )

                if match:
                    rank = int(match.group(1))
                    host = match.group(2)

                    mapping[rank] = HOST_NAMES[host]

            assert sorted(mapping) == list(range(P))

            placements[placement, P] = mapping

            log.write(
                f"\nplacement={placement} P={P}\n"
            )
            log.write(result)

            print(
                f"Placement {placement} P={P}: {mapping}",
                flush=True
            )

# ==========================================
# Balanced decomposition helpers
# ==========================================

def local_size(interior, partitions, coordinate):

    base, remainder = divmod(interior, partitions)

    return base + int(coordinate < remainder)


def block_dimensions(P):

    # Matches the expected MPI_Dims_create
    # factor ordering for P = 1 through 10.
    px = math.isqrt(P)

    while P % px != 0:
        px -= 1

    py = P // px

    return px, py


def message_cost(first, second, byte_count):

    ts, tw = network[tuple(sorted([first, second]))]

    return ts + byte_count * tw


def neighbor_cost(mapping, rank, neighbor, byte_count):

    if neighbor is None:
        return 0.0

    return message_cost(
        mapping[rank],
        mapping[neighbor],
        byte_count
    )

# ==========================================
# Predict one simulation
# ==========================================

def predict(N, P, decomp, mapping):

    interior = N - 1

    if decomp == "strips":
        px, py = 1, P
    else:
        px, py = block_dimensions(P)

    rank_results = []

    for rank in range(P):

        cx = rank % px
        cy = rank // px

        nx = local_size(interior, px, cx)
        ny = local_size(interior, py, cy)

        machine = mapping[rank]

        t_comp = compute[machine, N] * nx * ny

        south = rank - px if cy > 0 else None

        north = (
            rank + px if cy + 1 < py else None
        )

        west = rank - 1 if cx > 0 else None

        east = (
            rank + 1 if cx + 1 < px else None
        )

        # Strips transmit complete rows,
        # including the two fixed side boundaries.
        row_bytes = (
            8 * (N + 1)
            if decomp == "strips"
            else 8 * nx
        )

        col_bytes = 8 * ny

        south_cost = neighbor_cost(
            mapping, rank, south, row_bytes
        )

        north_cost = neighbor_cost(
            mapping, rank, north, row_bytes
        )

        west_cost = neighbor_cost(
            mapping, rank, west, col_bytes
        )

        east_cost = neighbor_cost(
            mapping, rank, east, col_bytes
        )

        # Approximate two directional Sendrecv calls.
        # Within each call, sending and receiving
        # may proceed concurrently.
        t_comm = 2 * max(south_cost, north_cost)

        if decomp == "blocks":
            t_comm += 2 * max(west_cost, east_cost)

        rank_results.append((
            t_comp + t_comm,
            t_comp,
            t_comm,
            rank
        ))

    total, comp, comm, bottleneck = max(rank_results)

    return {
        "px": px,
        "py": py,
        "predicted_total": total * STEPS,
        "predicted_comp": comp * STEPS,
        "predicted_comm": comm * STEPS,
        "predicted_comm_share": 100 * comm / total,
        "predicted_bottleneck_rank": bottleneck,
        "predicted_bottleneck_machine": mapping[bottleneck],
        "predicted_speedup": serial[N] / (total * STEPS),
        "predicted_efficiency":
            serial[N] / (total * STEPS * P)
    }


# ==========================================
# Generate complete strong-scaling predictions
# ==========================================

rows = []

for N in GRIDS:

    for P in range(1, 11):

        for placement in ["node", "slot"]:

            mapping = placements[placement, P]

            for decomp in ["strips", "blocks"]:

                row = {
                    "N": N,
                    "P": P,
                    "placement": placement,
                    "decomp": decomp,
                    "steps": STEPS,
                    **predict(N, P, decomp, mapping)
                }

                rows.append(row)

path = OUTPUT / "strong_scaling_predictions.csv"

with path.open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(rows[0])
    )

    writer.writeheader()
    writer.writerows(rows)

assert len(rows) == 120

# ==========================================
# Required Part 3 comparisons
# ==========================================

print("\n===== REQUIRED STRIP VS BLOCK PREDICTIONS =====")

comparisons = []

for N in GRIDS:

    for P in [4, 8]:

        for placement in ["node", "slot"]:

            selected = {
                row["decomp"]: row["predicted_total"]
                for row in rows
                if row["N"] == N
                and row["P"] == P
                and row["placement"] == placement
            }

            strips = selected["strips"]
            blocks = selected["blocks"]

            winner = (
                "strips" if strips < blocks else "blocks"
            )

            comparisons.append({
                "N": N,
                "P": P,
                "placement": placement,
                "strips_seconds": strips,
                "blocks_seconds": blocks,
                "predicted_winner": winner
            })

            print(
                f"N={N:5d} P={P:2d} "
                f"placement={placement:4s} "
                f"strips={strips:9.4f}s "
                f"blocks={blocks:9.4f}s "
                f"winner={winner}"
            )

with (OUTPUT / "strip_block_comparison.csv").open(
    "w", newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(comparisons[0])
    )

    writer.writeheader()
    writer.writerows(comparisons)

print(f"\nTOTAL PREDICTIONS: {len(rows)}/120")
print(f"REQUIRED COMPARISONS: {len(comparisons)}/12")
print(f"Results directory: {OUTPUT}")
