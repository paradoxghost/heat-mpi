#!/usr/bin/env python3

import argparse
import csv
import math
import hashlib
import json
import fcntl
import re
import subprocess

from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HEAT = ROOT / "build/halo-opt/heat"

OUTPUT = ROOT / "results/raw/halo_modes_500steps"
OUTPUT.mkdir(parents=True, exist_ok=True)
lock = (OUTPUT / ".benchmark.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

PREDICTIONS = ROOT / "results/predictions"

STEPS = 500
R = 0.24
CASE = "2"
REPEATS = 3

MODES = ("blocking", "nonblocking", "overlap")
BASE_CONFIGS = [
    (N, 4, placement, decomp)
    for N in (2048, 8192)
    for placement in ("slot", "node")
    for decomp in ("strips", "blocks")
] + [(8192, 8, placement, "blocks") for placement in ("node", "slot")] + [
    (8192, 10, "slot", decomp) for decomp in ("strips", "blocks")
]
TOTAL = len(BASE_CONFIGS) * len(MODES) * REPEATS

HOST_NAMES = {
    "Vito": "master",
    "heat-worker-1": "worker1",
    "heat-worker-2": "worker2"
}

parser = argparse.ArgumentParser(description="Compare three MPI halo modes")
parser.add_argument("--pilot", action="store_true", help="Run six local first-repetition measurements")
parser.add_argument("--source-commit", required=True, help="Verified optimization commit")
args = parser.parse_args()

# Record and guard the exact source and binaries used in all repetitions.
def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

commit = git("rev-parse", args.source_commit + "^{commit}")
subprocess.run(["git", "diff", "--exit-code", commit, "--", "CMakeLists.txt", "src/"], cwd=ROOT, check=True)
assert HEAT.is_file()
source_paths = ["CMakeLists.txt"] + sorted(str(x.relative_to(ROOT)) for x in (ROOT / "src").glob("*.cpp")) + sorted(str(x.relative_to(ROOT)) for x in (ROOT / "src").glob("*.hpp"))
sha_args = ["sha256sum", *source_paths]
local_sources = subprocess.check_output(sha_args, cwd=ROOT, text=True)
remote_hashes = {}
for host in ("100.92.162.8", "100.67.132.85"):
    remote_sources = subprocess.check_output(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "kassisvito@" + host, "cd ~/heat-mpi/build/halo-opt-src && " + " ".join(sha_args)], text=True, timeout=30)
    assert remote_sources == local_sources, f"Source mismatch on {host}"
    remote_hashes[host] = subprocess.check_output(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "kassisvito@" + host, "sha256sum ~/heat-mpi/build/halo-opt/heat"], text=True, timeout=30).split()[0]
metadata = {"source_commit": commit, "source_hashes": local_sources, "local_binary_sha256": hashlib.sha256(HEAT.read_bytes()).hexdigest(), "remote_binary_sha256": remote_hashes, "hostfile_sha256": hashlib.sha256((ROOT / "hosts").read_bytes()).hexdigest(), "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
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
    "--hostfile", str(ROOT / "hosts"),
    "--nooversubscribe",
    "--bind-to", "none",
    "--mca", "oob_tcp_if_include", "tailscale0",
    "--mca", "btl_tcp_if_include", "tailscale0",
    "--mca", "btl", "tcp,self",
    "--wdir", str(ROOT),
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

def log_path(N, P, placement, decomp, mode, rep):

    return OUTPUT / (
        f"N{N}_P{P:02d}_{placement}_"
        f"{decomp}_{mode}_rep{rep}.txt"
    )


# ==========================================
# Validate and parse individual results
# ==========================================

def parse_result(
    path, N, P, placement, decomp, mode, rep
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
    # Rotate mode order between repetitions to reduce systematic ordering bias.
    for rep in range(1, REPEATS + 1):
        for N, P, placement, decomp in BASE_CONFIGS:
            if pilot and (rep != 1 or N != 2048 or placement != "slot"):
                continue
            for mode in MODES[rep-1:] + MODES[:rep-1]:
                yield N, P, placement, decomp, mode, rep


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

    N, P, placement, decomp, mode, rep = config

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
        f"decomp={decomp} halo={mode} rep={rep}",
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
        "--decomp", decomp,
        "--halo", mode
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
        f"saved={saved}/{TOTAL}",
        flush=True
    )

saved = save_measurements()

print("\n===== HALO MODE BENCHMARK SUMMARY =====")
print(f"SELECTED BATCH: {completed}/{len(selected)}")
print(f"TOTAL SAVED: {saved}/{TOTAL}")
print(f"Results directory: {OUTPUT}")

assert completed == len(selected)
