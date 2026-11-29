import csv
import hashlib
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CPU = ROOT / "build-cpu" / "heat"
GPU = ROOT / "build-gpu" / "heat"

stamp = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S%fZ"
)

OUT = ROOT / "results" / "cuda_correctness" / stamp
OUT.mkdir(parents=True, exist_ok=False)

rows = []
convergence = []

def digest(data):
    return hashlib.sha256(data).hexdigest()

def run(executable, args, gpu=False):
    command = [str(executable)] + args

    if gpu:
        command += ["--device", "gpu"]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    with (OUT / "execution.log").open("a") as log:
        log.write("$ " + " ".join(command) + "\n")
        log.write(result.stdout)
        log.write(result.stderr)
        log.write(f"exit_code={result.returncode}\n\n")

    if result.returncode != 0:
        raise RuntimeError(
            result.stdout + result.stderr
        )

    return dict(
        token.split("=", 1)
        for token in result.stdout.split()
        if "=" in token
    )

def compare(problem, n, r, mode, value):
    label = (
        f"case{problem}_N{n}_r{r}_"
        f"{mode}{value}"
    )

    cpu_file = OUT / f"{label}_cpu.bin"
    gpu_file = OUT / f"{label}_gpu.bin"

    args = [
        "--case", problem,
        "--N", str(n),
        "--r", str(r),
        f"--{mode}", str(value),
        "--decomp", "serial"
    ]

    cpu = run(
        CPU,
        args + ["--out", str(cpu_file)]
    )

    gpu = run(
        GPU,
        args + ["--out", str(gpu_file)],
        gpu=True
    )

    cpu_data = cpu_file.read_bytes()
    gpu_data = gpu_file.read_bytes()

    expected_bytes = (n + 1)**2 * 8

    assert len(cpu_data) == expected_bytes
    assert len(gpu_data) == expected_bytes

    assert cpu["steps"] == gpu["steps"]
    assert cpu["r"] == gpu["r"]
    assert cpu["t_final"] == gpu["t_final"]

    identical = cpu_data == gpu_data

    row = {
        "case": problem,
        "N": n,
        "requested_r": r,
        "mode": mode,
        "value": value,
        "steps": gpu["steps"],
        "effective_r": gpu["r"],
        "t_final": gpu["t_final"],
        "bytes": expected_bytes,
        "cpu_sha256": digest(cpu_data),
        "gpu_sha256": digest(gpu_data),
        "bitwise_equal": identical,
        "cpu_seconds": cpu["t_total"],
        "gpu_seconds": gpu["t_total"],
        "kernel_seconds": gpu["t_kernel"],
        "err_inf": gpu.get("err_inf", ""),
        "err_l2_h": gpu.get("err_l2_h", "")
    }

    rows.append(row)

    print(
        f"{label}: "
        f"{'PASS' if identical else 'FAIL'}",
        flush=True
    )

    if not identical:
        raise RuntimeError(
            "CPU/GPU mismatch: " + label
        )

    return row

try:
    print("===== FIXED-STEP CORRECTNESS =====")

    for problem in ("1", "2", "V"):
        for n in (2, 3, 15, 16, 17, 64, 127):
            for r, steps in ((0.2, 1), (0.25, 50)):
                compare(
                    problem, n, r,
                    "steps", steps
                )

    print("\n===== CONVERGENCE =====")

    previous = None

    for n in (16, 32, 64, 128):
        row = compare("V", n, 0.2, "T", 0.05)

        e_inf = float(row["err_inf"])
        e_l2 = float(row["err_l2_h"])

        p_inf = None
        p_l2 = None

        if previous is not None:
            p_inf = math.log2(
                previous["err_inf"] / e_inf
            )

            p_l2 = math.log2(
                previous["err_l2_h"] / e_l2
            )

        entry = {
            "N": n,
            "steps": row["steps"],
            "err_inf": e_inf,
            "err_l2_h": e_l2,
            "order_inf": p_inf,
            "order_l2": p_l2
        }

        convergence.append(entry)

        print(
            f"N={n} "
            f"err_inf={e_inf:.12e} "
            f"err_l2={e_l2:.12e} "
            f"p_inf={p_inf} "
            f"p_l2={p_l2}"
        )

        previous = entry

    assert len(rows) == 46
    assert all(row["bitwise_equal"] for row in rows)

    assert 1.9 <= convergence[-1]["order_inf"] <= 2.1
    assert 1.9 <= convergence[-1]["order_l2"] <= 2.1

    print("\nBITWISE VALIDATION: 46/46 PASS")
    print("SECOND-ORDER CONVERGENCE: PASS")

finally:
    for name, records in (
        ("correctness.csv", rows),
        ("convergence.csv", convergence)
    ):
        if records:
            with (OUT / name).open(
                "w", newline=""
            ) as f:
                writer = csv.DictWriter(
                    f, fieldnames=records[0].keys()
                )
                writer.writeheader()
                writer.writerows(records)

    print(f"\nEvidence directory: {OUT}")
