#!/usr/bin/env python3

import csv
import math
import subprocess
import hashlib

from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINGPONG = ROOT / "build" / "pingpong"

REPEATS = 3

HOSTS = {
    "master": "localhost",
    "worker1": "100.92.162.8",
    "worker2": "100.67.132.85"
}

PAIRS = [
    ("master", "master"),
    ("worker1", "worker1"),
    ("worker2", "worker2"),
    ("master", "worker1"),
    ("master", "worker2"),
    ("worker1", "worker2")
]

timestamp = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S%fZ"
)

output_dir = (
    ROOT / "results" / "raw" /
    f"network_{timestamp}"
)

output_dir.mkdir(parents=True, exist_ok=False)

MPI_ARGS = [
    "mpirun",
    "--map-by", "slot",
    "--nooversubscribe",
    "--bind-to", "none",
    "--mca", "oob_tcp_if_include", "tailscale0",
    "--mca", "btl_tcp_if_include", "tailscale0",
    "--mca", "btl", "tcp,self",
    "--wdir", str(ROOT)
]

expected_sizes = [
    2 ** power for power in range(3, 25)
]

completed = 0
expected = len(PAIRS) * REPEATS

metadata = output_dir / "environment.txt"

metadata.write_text(
    f"Timestamp UTC: {timestamp}\n"
    f"Repetitions: {REPEATS}\n"
    f"Transport: tcp,self via tailscale0\n"
    f"Binding: none\n"
    f"Source SHA256: "
    f"{hashlib.sha256((ROOT / 'pingpong.cpp').read_bytes()).hexdigest()}\n"
    f"MPI arguments: {' '.join(MPI_ARGS)}\n"
)

for first, second in PAIRS:

    pair = f"{first}_{second}"

    print(f"\n===== {pair} =====", flush=True)

    hostfile = output_dir / f"{pair}.hosts"

    if first == second:

        hostfile.write_text(
            f"{HOSTS[first]} slots=2\n"
        )

    else:

        hostfile.write_text(
            f"{HOSTS[first]} slots=1\n"
            f"{HOSTS[second]} slots=1\n"
        )

    command = [
        *MPI_ARGS,
        "--hostfile", str(hostfile),
        "-np", "2"
    ]

    # Verify and record rank placement.
    placement = subprocess.check_output(
        [
            *command,
            "--tag-output",
            "hostname"
        ],
        text=True,
        timeout=60
    )

    (output_dir / f"{pair}_placement.txt").write_text(
        placement
    )

    print(placement, end="", flush=True)

    for repetition in range(1, REPEATS + 1):

        print(
            f"Running {pair}: "
            f"repetition {repetition}/{REPEATS}",
            flush=True
        )

        csv_path = output_dir / (
            f"{pair}_rep{repetition}.csv"
        )

        stderr_path = output_dir / (
            f"{pair}_rep{repetition}.stderr.txt"
        )

        with csv_path.open("w") as out:
            with stderr_path.open("w") as err:

                subprocess.run(
                    [*command, str(PINGPONG)],
                    stdout=out,
                    stderr=err,
                    timeout=1800,
                    check=True
                )

        with csv_path.open() as f:

            reader = csv.DictReader(f)

            assert reader.fieldnames == [
                "bytes", "oneway_seconds"
            ]

            rows = list(reader)

        sizes = [
            int(row["bytes"]) for row in rows
        ]

        assert sizes == expected_sizes

        times = [
            float(row["oneway_seconds"])
            for row in rows
        ]

        assert all(
            math.isfinite(t) and t > 0
            for t in times
        )

        completed += 1

        print(
            f"PASS [{completed}/{expected}] "
            f"{pair} rep={repetition} "
            f"measurements={len(rows)} "
            f"8B_latency={times[0] * 1e6:.3f} us",
            flush=True
        )

assert completed == expected

print("\n===== NETWORK BENCHMARK COMPLETE =====")
print(f"TOTAL SWEEPS: {completed}/{expected}")
print(f"TOTAL MEASUREMENTS: {completed * len(expected_sizes)}")
print(f"Results directory: {output_dir}")
