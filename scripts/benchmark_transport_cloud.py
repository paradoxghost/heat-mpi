#!/usr/bin/env python3

import argparse
import csv
import math
import hashlib
import json
import fcntl
import re
import subprocess
import socket
import shlex

from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BUILD_ROOT = Path.home() / "heat-mpi-cloud-builds"
SOURCE_ROOT = BUILD_ROOT / "halo-src"
HEAT = BUILD_ROOT / "halo-build" / "heat"
HOSTFILE = ROOT / "hosts.cloud"

OUTPUT = ROOT / "results/raw/cloud_transport_500steps"
CORRECTNESS = ROOT / "results/verification/cloud_shared_memory_correctness"

PREDICTIONS = ROOT / "results/predictions_cloud"

STEPS = 500
R = 0.24
CASE = "2"
REPEATS = 3

MODES = ("blocking", "overlap")
TRANSPORTS = {"tcp": "tcp,self", "shared": "vader,tcp,self"}
BASE_CONFIGS = [
    (2048, 4, placement, decomp)
    for placement in ("slot", "node")
    for decomp in ("strips", "blocks")
] + [(8192, 4, "slot", "blocks")] + [
    (8192, 10, "slot", decomp) for decomp in ("strips", "blocks")
]
TOTAL = len(BASE_CONFIGS) * len(MODES) * len(TRANSPORTS) * REPEATS

HOST_NAMES = {
    "heat-master": "master",
    "heat-worker-1": "worker1",
    "heat-worker-2": "worker2"
}

parser = argparse.ArgumentParser(description="Controlled cloud MPI transport comparison")
parser.add_argument("--pilot", action="store_true", help="Run eight first-repetition measurements: N2048 P4 blocks, both placements, both modes, both transports")
parser.add_argument("--source-commit", required=True, help="Verified optimization commit")
args = parser.parse_args()

# Record and guard the exact source and binaries used in all repetitions.
def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

assert __debug__, "Do not disable assertions"
assert socket.gethostname() == "heat-master"
assert git("branch", "--show-current") == "optimization/cloud-cluster"
commit = git("rev-parse", args.source_commit + "^{commit}")
assert commit == "59e75235a10796fa58f10f96888d3df05e6a45bb"
subprocess.run(["git", "diff", "--exit-code", commit, "--", "CMakeLists.txt", "src/"], cwd=ROOT, check=True)
subprocess.run(["git", "diff", "--exit-code"], cwd=ROOT, check=True)
subprocess.run(["git", "diff", "--cached", "--exit-code"], cwd=ROOT, check=True)
assert git("ls-files", "--error-unmatch", str(Path(__file__).relative_to(ROOT)))
subprocess.run(["sha256sum", "-c", str(PREDICTIONS / "input-sha256.txt")], cwd=ROOT, check=True)
subprocess.run(["git", "diff", "--exit-code", "3c5b571", "--", "results/predictions_cloud/"], cwd=ROOT, check=True)
for study in ("cloud_strong_scaling", "cloud_weak_scaling", "cloud_halo_modes"):
    subprocess.run(["sha256sum", "-c", f"results/verification/{study}/sha256.txt"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)

subprocess.run(["sha256sum", "-c", str(CORRECTNESS / "sha256.txt")], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)

source_hashes = {
    "CMakeLists.txt": "4620d65bb4d8a56b7a6ee3ddfb45f3c781d4e6bea350425a8db4168cf58397b7",
    "src/heat.cpp": "6dd9a36a9c5617d06b6fdd4d0bddd1278e5b6d8895fb5c702707c17c665cb094",
    "src/blocks.hpp": "8d7fdcc97c828eb35702eb4667f71eb5b53152c87967fcb9dc3d2f8409a4e778",
    "src/strips.hpp": "a3fe52b209d37b793dab2ccf6d5159eee605cdd08d543622e4c0e8d50713d89e",
}
expected_binary = "f091736103a68d98728e6cc8710f8e04d79ce395eedaaaadd741434a7780a6ef"
expected_hostfile = "23a21eed4989c256dd2235473c71c10590f32a8d580e2842c09c1145c0580108"
for path, expected in source_hashes.items():
    assert hashlib.sha256((SOURCE_ROOT / path).read_bytes()).hexdigest() == expected, path
    assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected, path
assert hashlib.sha256(HEAT.read_bytes()).hexdigest() == expected_binary
assert hashlib.sha256(HOSTFILE.read_bytes()).hexdigest() == expected_hostfile
remote_hashes = {}
paths = [SOURCE_ROOT / path for path in source_hashes] + [HEAT]
expected_hashes = list(source_hashes.values()) + [expected_binary]
for host in ("100.92.162.8", "100.67.132.85"):
    result = subprocess.check_output([
        "ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
        "-o", "ConnectTimeout=10", "kassisvito@" + host,
        "sha256sum " + " ".join(shlex.quote(str(path)) for path in paths)
    ], text=True, timeout=30)
    assert [line.split()[0] for line in result.splitlines()] == expected_hashes, host
    remote_hashes[host] = expected_binary
print("ALL OPTIMIZED SOURCES AND BINARIES VERIFIED", flush=True)
metadata = {
    "source_commit": commit,
    "benchmark_commit": git("rev-parse", "HEAD"),
    "source_hashes": source_hashes,
    "local_binary_sha256": expected_binary,
    "remote_binary_sha256": remote_hashes,
    "hostfile_sha256": expected_hostfile,
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "prediction_hashes": {name: hashlib.sha256((PREDICTIONS / name).read_bytes()).hexdigest()
                          for name in ("input-sha256.txt", "rank_placement.txt", "strong_scaling_predictions.csv")},
    "transports": TRANSPORTS,
    "pml": "ob1",
    "correctness_manifest_sha256": hashlib.sha256((CORRECTNESS / "sha256.txt").read_bytes()).hexdigest(),
    "base_configs": [list(config) for config in BASE_CONFIGS],
    "steps": STEPS, "r": R, "case": CASE, "repetitions": REPEATS,
}
lock = (BUILD_ROOT / "cloud-transport-benchmark.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
OUTPUT.mkdir(parents=True, exist_ok=True)
meta_path = OUTPUT / "experiment_metadata.json"
if meta_path.exists():
    assert json.loads(meta_path.read_text()) == metadata, "Benchmark provenance changed; do not mix results"
else:
    assert not list(OUTPUT.glob("N*.txt")), "Existing logs without metadata"
    tmp = meta_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(metadata, indent=2) + "\n")
    tmp.replace(meta_path)

# ==========================================
# Load predicted configurations
# ==========================================

predictions = {}

with (
    PREDICTIONS / "strong_scaling_predictions.csv"
).open() as f:

    for row in csv.DictReader(f):

        key = (
            int(row["N"]),
            int(row["P"]),
            row["placement"],
            row["decomp"]
        )

        predictions[key] = row

assert len(predictions) == 120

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
    "--hostfile", str(HOSTFILE),
    "--nooversubscribe",
    "--bind-to", "none",
    "--mca", "oob_tcp_if_include", "tailscale0",
    "--mca", "btl_tcp_if_include", "tailscale0",
    "--mca", "pml", "ob1",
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

def log_path(N, P, placement, decomp, mode, transport, rep):

    return OUTPUT / (
        f"N{N}_P{P:02d}_{placement}_"
        f"{decomp}_{mode}_{transport}_rep{rep}.txt"
    )


# ==========================================
# Validate and parse individual results
# ==========================================

def parse_result(
    path, N, P, placement, decomp, mode, transport, rep
):

    content = path.read_text()
    first = content.splitlines()[0]
    assert first.startswith("BENCH_COMMAND="), path
    assert json.loads(first.removeprefix("BENCH_COMMAND=")) == command_for(N, P, placement, decomp, mode, transport, rep), path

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
    assert fields["halo"] == mode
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

    predicted = predictions[
        N, P, placement, decomp
    ]

    assert px * py == P
    assert px == int(predicted["px"])
    assert py == int(predicted["py"])

    return {
        "N": N,
        "P": P,
        "placement": placement,
        "decomp": decomp,
        "halo": mode,
        "transport": transport,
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
        "rank_mapping": ";".join(
            mapping[rank] for rank in range(P)
        )
    }


# ==========================================
# Enumerate all required experiments
# ==========================================

def configurations(pilot=False):
    # Pair transports within each mode; alternate which runs first.
    for rep in range(1, REPEATS + 1):
        for i, (N, P, placement, decomp) in enumerate(BASE_CONFIGS):
            if pilot and (rep != 1 or N != 2048 or decomp != "blocks"):
                continue
            modes = MODES if (rep + i) % 2 else MODES[::-1]
            for mode in modes:
                transports = tuple(TRANSPORTS)
                if (rep + i + MODES.index(mode)) % 2 == 0:
                    transports = transports[::-1]
                for transport in transports:
                    yield N, P, placement, decomp, mode, transport, rep


def command_for(N, P, placement, decomp, mode, transport, rep):
    return [
        *MPI_ARGS, "--mca", "btl", TRANSPORTS[transport],
        "--map-by", placement, "-np", str(P),
        "bash", "-c", WRAPPER, "_", str(HEAT),
        "--case", CASE, "--N", str(N), "--r", str(R),
        "--steps", str(STEPS), "--decomp", decomp, "--halo", mode
    ]


# ==========================================
# Rebuild consolidated measurements
# ==========================================

def save_measurements():

    rows = []

    for config in configurations():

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

selected = list(configurations(args.pilot))

completed = 0

for config in selected:

    N, P, placement, decomp, mode, transport, rep = config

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
        f"decomp={decomp} halo={mode} transport={transport} rep={rep}",
        flush=True
    )

    command = command_for(*config)

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S%fZ")

    temporary = path.with_name(
        path.name + "." + timestamp + ".partial"
    )

    with temporary.open("w") as log:
        log.write("BENCH_COMMAND=" + json.dumps(command) + "\n")
        log.flush()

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
        f"saved={saved}/{TOTAL}",
        flush=True
    )

saved = save_measurements()

print("\n===== CLOUD TRANSPORT BENCHMARK SUMMARY =====")
print(f"SELECTED BATCH: {completed}/{len(selected)}")
print(f"TOTAL SAVED: {saved}/{TOTAL}")
print(f"Results directory: {OUTPUT}")

assert completed == len(selected)

assert saved == TOTAL if not args.pilot else saved >= len(selected)
