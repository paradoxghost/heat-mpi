#!/usr/bin/env python3

import argparse
import hashlib
import socket
import csv
import math
import re
import subprocess

from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BUILD_ROOT = Path.home() / "heat-mpi-cloud-builds"
HEAT = BUILD_ROOT / "baseline-build" / "heat"

OUTPUT = ROOT / "results/raw/cloud_weak_scaling_500steps"

PREDICTIONS = ROOT / "results/predictions_cloud"

STEPS = 500
R = 0.24
CASE = "2"
REPEATS = 3

LOCAL_SIDE = 1024
PROCESSES = [1, 4, 8, 10]

PLACEMENTS = ["node", "slot"]
DECOMPOSITIONS = ["strips", "blocks"]

HOST_NAMES = {
    "heat-master": "master",
    "heat-worker-1": "worker1",
    "heat-worker-2": "worker2"
}

parser = argparse.ArgumentParser()

parser.add_argument(
    "--rep",
    type=int,
    nargs="+",
    choices=range(1, REPEATS + 1),
    default=list(range(1, REPEATS + 1))
)

parser.add_argument(
    "--P",
    type=int,
    nargs="+",
    choices=PROCESSES,
    default=PROCESSES
)

args = parser.parse_args()

# ==========================================
# Verify source version
# ==========================================

assert __debug__, "Do not disable Python assertions"
assert socket.gethostname() == "heat-master"
assert subprocess.check_output(
    ["git", "branch", "--show-current"], cwd=ROOT, text=True
).strip() == "optimization/cloud-cluster"

assert HEAT.is_file()
expected_binary_hash = (
    "33ac882fbc028282c4a79a661754dd20a"
    "086deef0fa19ab9cb29fc85615f31f5"
)
assert hashlib.sha256(HEAT.read_bytes()).hexdigest() == expected_binary_hash

subprocess.run(
    ["sha256sum", "-c", str(PREDICTIONS / "input-sha256.txt")],
    cwd=ROOT, check=True
)
subprocess.run(
    ["git", "diff", "--exit-code", "3c5b571", "--", "results/predictions_cloud/"],
    cwd=ROOT, check=True
)

for worker in ["100.92.162.8", "100.67.132.85"]:
    remote_hash = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
         "-o", "ConnectTimeout=10", f"kassisvito@{worker}",
         f"sha256sum {HEAT}"],
        text=True, timeout=30
    ).split()[0]
    assert remote_hash == expected_binary_hash

print("ALL BASELINE EXECUTABLES VERIFIED", flush=True)

# ==========================================
# Load reference process-grid dimensions
# ==========================================

# Reuse process-grid dimensions only, not strong-scaling time predictions.
topologies = {}
with (PREDICTIONS / "strong_scaling_predictions.csv").open() as f:
    for row in csv.DictReader(f):
        if int(row["N"]) == 512:
            key = (int(row["P"]), row["placement"], row["decomp"])
            assert key not in topologies
            topologies[key] = (int(row["px"]), int(row["py"]))

assert len(topologies) == 40

# ==========================================
# Load expected MPI rank placement
# ==========================================

expected_mappings = {}
current_key = None

placement_text = (
    PREDICTIONS / "rank_placement.txt"
).read_text()

for line in placement_text.splitlines():

    header = re.fullmatch(
        r"placement=(node|slot) P=(\d+)",
        line.strip()
    )

    if header:

        current_key = (
            header.group(1),
            int(header.group(2))
        )

        expected_mappings[current_key] = {}
        continue

    rank_match = re.search(
        r"\[\d+,(\d+)\]<stdout>:(\S+)",
        line
    )

    if rank_match and current_key is not None:

        rank = int(rank_match.group(1))
        host = rank_match.group(2)

        expected_mappings[current_key][rank] = (
            HOST_NAMES[host]
        )

assert len(expected_mappings) == 20

# ==========================================
# MPI execution settings
# ==========================================

MPI_ARGS = [
    "mpirun",
    "--hostfile", str(ROOT / "hosts.cloud"),
    "--nooversubscribe",
    "--bind-to", "none",
    "--mca", "oob_tcp_if_include", "tailscale0",
    "--mca", "btl_tcp_if_include", "tailscale0",
    "--mca", "btl", "tcp,self",
    "--wdir", str(BUILD_ROOT),
    "--tag-output",
    "--display-map"
]

# Print the actual host of every rank,
# then replace the shell with the solver.
WRAPPER = (
    'printf "BENCH_RANK=%s BENCH_HOST=%s\\n" '
    '"$OMPI_COMM_WORLD_RANK" "$(hostname)"; '
    'exec "$@"'
)

# ==========================================
# Benchmark file naming
# ==========================================

def log_path(N, P, placement, decomp, rep):

    return OUTPUT / (
        f"N{N}_P{P:02d}_{placement}_"
        f"{decomp}_rep{rep}.txt"
    )


# ==========================================
# Validate and parse individual results
# ==========================================

def parse_result(
    path, N, P, placement, decomp, rep
):

    content = path.read_text()

    mapping = {}

    for match in re.finditer(
        r"BENCH_RANK=(\d+)\s+BENCH_HOST=(\S+)",
        content
    ):

        rank = int(match.group(1))
        host = match.group(2)

        assert rank not in mapping

        mapping[rank] = HOST_NAMES[host]

    assert mapping == expected_mappings[
        placement, P
    ], f"Unexpected rank placement: {mapping}"

    solver_lines = []

    for line in content.splitlines():

        match = re.search(
            r"\bdecomp=(strips|blocks)\b",
            line
        )

        if match:
            solver_lines.append(
                line[match.start():]
            )

    assert len(solver_lines) == 1

    fields = dict(
        token.split("=", 1)
        for token in solver_lines[0].split()
        if "=" in token
    )

    assert fields["decomp"] == decomp
    assert fields["case"] == CASE
    assert int(fields["N"]) == N
    assert int(fields["P"]) == P
    assert int(fields["steps"]) == STEPS
    assert math.isclose(float(fields["r"]), R)
    assert int(fields["gathered"]) == 0

    total = float(fields["t_total"])
    comp = float(fields["t_comp"])
    comm = float(fields["t_comm"])

    comp_slowest = float(
        fields["t_comp_slowest"]
    )

    comm_slowest = float(
        fields["t_comm_slowest"]
    )

    slowest_rank = int(fields["slowest_rank"])

    assert 0 <= slowest_rank < P

    assert all(
        math.isfinite(t) and t >= 0
        for t in [
            total,
            comp,
            comm,
            comp_slowest,
            comm_slowest
        ]
    )

    assert total > 0

    assert comp_slowest + comm_slowest <= (
        total + max(1e-9, total * 1e-9)
    )

    px = int(fields.get("px", 1))
    py = int(fields.get("py", P))

    assert px * py == P
    assert (px, py) == topologies[P, placement, decomp]
    assert N == 1 + round(LOCAL_SIDE * math.sqrt(P))

    interior = N - 1
    average_work = interior ** 2 / P
    min_work = (interior // px) * (interior // py)
    max_work = ((interior + px - 1) // px) * (
        (interior + py - 1) // py
    )

    return {
        "N": N,
        "P": P,
        "placement": placement,
        "decomp": decomp,
        "repetition": rep,
        "case": CASE,
        "steps": STEPS,
        "r": R,
        "px": px,
        "py": py,
        "t_total": total,
        "t_comp": comp,
        "t_comm": comm,
        "slowest_rank": slowest_rank,
        "slowest_machine": mapping[slowest_rank],
        "t_comp_slowest": comp_slowest,
        "t_comm_slowest": comm_slowest,
        "communication_percent":
            100 * comm_slowest / total,
        "target_nodes_per_rank": LOCAL_SIDE ** 2,
        "mean_nodes_per_rank": average_work,
        "min_nodes_per_rank": min_work,
        "max_nodes_per_rank": max_work,
        "rank_mapping": ";".join(
            mapping[rank] for rank in range(P)
        )
    }


# ==========================================
# Enumerate all required experiments
# ==========================================

def configurations(processes, repetitions=range(1, REPEATS + 1)):
    for rep in repetitions:
        for P in processes:
            N = 1 + round(LOCAL_SIDE * math.sqrt(P))
            for placement in PLACEMENTS:
                for decomp in DECOMPOSITIONS:
                    yield N, P, placement, decomp, rep


# ==========================================
# Rebuild consolidated measurements
# ==========================================

def save_measurements():

    rows = []

    for config in configurations(
        PROCESSES
    ):

        path = log_path(*config)

        if path.exists():

            rows.append(
                parse_result(path, *config)
            )

    if not rows:
        return 0

    temporary = OUTPUT / "measurements.csv.tmp"

    with temporary.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    temporary.replace(
        OUTPUT / "measurements.csv"
    )

    return len(rows)


# ==========================================
# Execute the requested benchmark batch
# ==========================================

OUTPUT.mkdir(parents=True, exist_ok=True)

selected = list(
    configurations(
        sorted(set(args.P)),
        sorted(set(args.rep))
    )
)

completed = 0

for config in selected:

    N, P, placement, decomp, rep = config

    path = log_path(*config)

    if path.exists():

        parse_result(path, *config)

        completed += 1

        print(
            f"SKIP [{completed}/{len(selected)}] "
            f"{path.name}",
            flush=True
        )

        continue

    print(
        f"RUN N={N} P={P} "
        f"placement={placement} "
        f"decomp={decomp} rep={rep}",
        flush=True
    )

    command = [
        *MPI_ARGS,
        "--map-by", placement,
        "-np", str(P),
        "bash", "-c", WRAPPER, "_",
        str(HEAT),
        "--case", CASE,
        "--N", str(N),
        "--r", str(R),
        "--steps", str(STEPS),
        "--decomp", decomp
    ]

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S%fZ")

    temporary = path.with_name(
        path.name + "." + timestamp + ".partial"
    )

    with temporary.open("w") as log:

        subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=600,
            cwd=ROOT
        )

    result = parse_result(
        temporary, *config
    )

    # Mark the run complete only after validation.
    temporary.replace(path)

    completed += 1

    saved = save_measurements()

    print(
        f"PASS [{completed}/{len(selected)}] "
        f"runtime={result['t_total']:.6f}s "
        f"comm={result['communication_percent']:.2f}% "
        f"saved={saved}/48",
        flush=True
    )

saved = save_measurements()

print("\n===== CLOUD WEAK SCALING SUMMARY =====")
print(f"SELECTED BATCH: {completed}/{len(selected)}")
print(f"TOTAL SAVED: {saved}/48")
print(f"Results directory: {OUTPUT}")

assert completed == len(selected)
