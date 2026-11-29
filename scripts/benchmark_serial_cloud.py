#!/usr/bin/env python3

import argparse
import csv
import hashlib
import math
import socket
import statistics
import subprocess

from datetime import datetime, timezone
from pathlib import Path


BUILD_ROOT = Path.home() / "heat-mpi-cloud-builds"

SOURCE_ROOT = BUILD_ROOT / "baseline-src"

HEAT = BUILD_ROOT / "baseline-build" / "heat"

OUTPUT_ROOT = BUILD_ROOT / "serial-calibration"

EXPECTED_HOSTNAMES = {
    "master": "heat-master",
    "worker1": "heat-worker-1",
    "worker2": "heat-worker-2"
}

EXPECTED_BINARY_HASH = (
    "33ac882fbc028282c4a79a661754dd20a"
    "086deef0fa19ab9cb29fc85615f31f5"
)

GRID_SIZES = [512, 1024, 2048, 4096, 8192]
STEPS = 500
R = 0.24
CASE = "2"
REPEATS = 3

parser = argparse.ArgumentParser()

parser.add_argument(
    "--machine",
    required=True,
    choices=["master", "worker1", "worker2"]
)

parser.add_argument(
    "--source-commit",
    required=True
)

args = parser.parse_args()

assert socket.gethostname() == EXPECTED_HOSTNAMES[args.machine]

assert HEAT.is_file()

assert hashlib.sha256(
    HEAT.read_bytes()
).hexdigest() == EXPECTED_BINARY_HASH

assert (SOURCE_ROOT / "CMakeLists.txt").is_file()

assert not Path("/var/run/reboot-required").exists()

print("MACHINE AND BASELINE EXECUTABLE: PASS", flush=True)

timestamp = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S%fZ"
)

output_dir = (
    OUTPUT_ROOT /
    f"cloud_serial_{args.machine}_{timestamp}"
)

output_dir.mkdir(parents=True, exist_ok=False)

if not HEAT.is_file():
    raise SystemExit(f"Error: {HEAT} does not exist")


# ==========================================
# Record experimental environment
# ==========================================

with (output_dir / "environment.txt").open("w") as f:

    f.write("Architecture: all-cloud Frankfurt cluster\n")
    f.write(f"Machine: {args.machine}\n")
    f.write(f"Executable: {HEAT}\n")
    f.write(f"Benchmark script SHA256: "
            f"{hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}\n")
    f.write(f"Hostname: {socket.gethostname()}\n")
    f.write(f"Source commit: {args.source_commit}\n")
    f.write(f"Timestamp UTC: {timestamp}\n")
    f.write(f"Case: {CASE}\n")
    f.write(f"Steps: {STEPS}\n")
    f.write(f"r: {R}\n")
    f.write(f"Repetitions: {REPEATS}\n")

    f.write("\n===== SOURCE CHECKSUMS =====\n")

    source_files = [
        SOURCE_ROOT / "CMakeLists.txt",
        *sorted((SOURCE_ROOT / "src").glob("*.cpp")),
        *sorted((SOURCE_ROOT / "src").glob("*.hpp")),
        HEAT
    ]

    for path in source_files:
        with path.open("rb") as source:
            digest = hashlib.file_digest(
                source, "sha256"
            ).hexdigest()

        f.write(
            f"{digest}  {path.relative_to(BUILD_ROOT)}\n"
        )

    for command in [
        ["uname", "-a"],
        ["lscpu"],
        ["free", "-h"],
        ["g++", "--version"],
        ["mpirun", "--version"],
        ["uptime", "-s"],
        ["dpkg-query", "-W", "libc6"]
    ]:
        f.write("\n===== " + " ".join(command) + " =====\n")

        f.write(
            subprocess.check_output(
                command, text=True
            )
        )


# ==========================================
# Collect individual measurements
# ==========================================

columns = [
    "machine",
    "N",
    "repetition",
    "steps",
    "r",
    "t_total",
    "t_step",
    "seconds_per_grid_node",
    "seconds_per_update",
    "updates_per_second"
]

measurements = {
    N: [] for N in GRID_SIZES
}

completed = 0
expected = len(GRID_SIZES) * REPEATS

with (output_dir / "measurements.csv").open(
    "w", newline=""
) as csv_file:

    writer = csv.DictWriter(
        csv_file, fieldnames=columns
    )

    writer.writeheader()
    csv_file.flush()

    for repetition in range(1, REPEATS + 1):

        for N in GRID_SIZES:

            print(
                f"Running {args.machine}: "
                f"N={N}, repetition={repetition}/{REPEATS}",
                flush=True
            )

            command = [
                str(HEAT),
                "--case", CASE,
                "--N", str(N),
                "--r", str(R),
                "--steps", str(STEPS),
                "--decomp", "serial"
            ]

            log_path = output_dir / (
                f"N{N}_rep{repetition}.txt"
            )

            with log_path.open("w") as log:
                subprocess.run(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=1800,
                    check=True
                )

            result = log_path.read_text().strip()

            fields = dict(
                token.split("=", 1)
                for token in result.split()
                if "=" in token
            )

            assert fields["decomp"] == "serial"
            assert fields["case"] == CASE
            assert int(fields["P"]) == 1
            assert int(fields["N"]) == N
            assert int(fields["steps"]) == STEPS
            assert math.isclose(float(fields["r"]), R)

            total = float(fields["t_total"])

            assert math.isfinite(total)
            assert total > 0

            updates = STEPS * (N - 1) ** 2

            row = {
                "machine": args.machine,
                "N": N,
                "repetition": repetition,
                "steps": STEPS,
                "r": R,
                "t_total": total,
                "t_step": total / STEPS,
                "seconds_per_grid_node":
                    total / (STEPS * (N + 1) ** 2),
                "seconds_per_update": total / updates,
                "updates_per_second": updates / total
            }

            writer.writerow(row)
            csv_file.flush()

            measurements[N].append(total)

            completed += 1

            print(
                f"PASS [{completed}/{expected}] "
                f"N={N} t_total={total:.9f} s",
                flush=True
            )


# ==========================================
# Calculate statistical summaries
# ==========================================

summary_columns = [
    "machine",
    "N",
    "repetitions",
    "steps",
    "r",
    "median_seconds",
    "min_seconds",
    "max_seconds",
    "spread_seconds",
    "spread_percent",
    "median_seconds_per_step",
    "median_seconds_per_grid_node",
    "median_seconds_per_update",
    "median_updates_per_second"
]

with (output_dir / "summary.csv").open(
    "w", newline=""
) as csv_file:

    writer = csv.DictWriter(
        csv_file,
        fieldnames=summary_columns
    )

    writer.writeheader()

    print("\n===== SERIAL BENCHMARK SUMMARY =====")

    for N in GRID_SIZES:

        times = measurements[N]

        assert len(times) == REPEATS

        median = statistics.median(times)
        minimum = min(times)
        maximum = max(times)
        spread = maximum - minimum

        updates = STEPS * (N - 1) ** 2

        writer.writerow({
            "machine": args.machine,
            "N": N,
            "repetitions": REPEATS,
            "steps": STEPS,
            "r": R,
            "median_seconds": median,
            "min_seconds": minimum,
            "max_seconds": maximum,
            "spread_seconds": spread,
            "spread_percent": 100 * spread / median,
            "median_seconds_per_step": median / STEPS,
            "median_seconds_per_grid_node":
                median / (STEPS * (N + 1) ** 2),
            "median_seconds_per_update":
                median / updates,
            "median_updates_per_second":
                updates / median
        })

        print(
            f"N={N:5d} "
            f"median={median:.9f}s "
            f"min={minimum:.9f}s "
            f"max={maximum:.9f}s "
            f"spread={100 * spread / median:.2f}%"
        )

assert completed == expected

print(f"\nTOTAL COMPLETED: {completed}/{expected}")
print(f"Results directory: {output_dir}")
