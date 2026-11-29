import csv
import hashlib
import os
import statistics
import subprocess
import tempfile

from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CPU = ROOT / "build-cpu" / "heat"
GPU = ROOT / "build-gpu-tuning" / "heat"

SHAPES = (
    "8x8",
    "16x8",
    "16x16",
    "32x8",
    "32x16",
    "32x32"
)

SIZES = (512, 2048, 8192)
REPETITIONS = 3

STAMP = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S%fZ"
)

OUT = ROOT / "results" / "cuda_blocks" / STAMP
OUT.mkdir(parents=True, exist_ok=False)

correctness = []
performance = []
summary = []


def save_csv(name, rows):
    if not rows:
        return

    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(rows)


def run(problem, n, steps, shape=None, output=None):
    executable = CPU if shape is None else GPU

    env = os.environ.copy()
    env.pop("HEAT_CUDA_BLOCK", None)

    command = [
        str(executable),
        "--case", problem,
        "--N", str(n),
        "--r", "0.24",
        "--steps", str(steps),
        "--decomp", "serial"
    ]

    if shape is not None:
        env["HEAT_CUDA_BLOCK"] = shape
        command += ["--device", "gpu"]

    if output is not None:
        command += ["--out", str(output)]

    result = subprocess.run(
        command,
        env=env,
        capture_output=True,
        text=True
    )

    with (OUT / "execution.log").open("a") as f:
        f.write(f"HEAT_CUDA_BLOCK={shape}\n")
        f.write("$ " + " ".join(command) + "\n")
        f.write(result.stdout)
        f.write(result.stderr)
        f.write(f"exit_code={result.returncode}\n\n")

    if result.returncode != 0:
        raise RuntimeError(
            result.stdout + result.stderr
        )

    fields = dict(
        token.split("=", 1)
        for token in result.stdout.split()
        if "=" in token
    )

    if shape is not None:
        actual = (
            fields["block_x"] + "x" +
            fields["block_y"]
        )
        assert actual == shape

    return fields


def snapshot(name):
    result = subprocess.run(
        ["nvidia-smi"],
        capture_output=True,
        text=True
    )

    (OUT / name).write_text(
        result.stdout + result.stderr
    )


try:
    snapshot("gpu_before.txt")

    print("===== BLOCK CORRECTNESS =====")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        cpu_file = tmp / "cpu.bin"
        gpu_file = tmp / "gpu.bin"

        for problem in ("1", "2", "V"):
            for n in (2, 17, 127):

                run(
                    problem, n, 51,
                    output=cpu_file
                )

                reference = cpu_file.read_bytes()
                assert len(reference) == (n+1)**2 * 8

                for shape in SHAPES:
                    run(
                        problem, n, 51,
                        shape=shape,
                        output=gpu_file
                    )

                    data = gpu_file.read_bytes()

                    identical = data == reference

                    correctness.append({
                        "case": problem,
                        "N": n,
                        "steps": 51,
                        "r": 0.24,
                        "block": shape,
                        "cpu_sha256":
                            hashlib.sha256(
                                reference
                            ).hexdigest(),
                        "gpu_sha256":
                            hashlib.sha256(
                                data
                            ).hexdigest(),
                        "bitwise_equal": identical
                    })

                    if not identical:
                        raise RuntimeError(
                            f"Mismatch: {problem} "
                            f"N={n} block={shape}"
                        )

                    print(
                        f"case={problem} N={n} "
                        f"block={shape}: PASS",
                        flush=True
                    )

    assert len(correctness) == 54

    save_csv("correctness.csv", correctness)

    print("\nBLOCK CORRECTNESS: 54/54 PASS")

    print("\n===== PERFORMANCE CAMPAIGN =====")

    for n in SIZES:

        # Preliminary warm-up executions.
        # These are excluded from recorded medians.
        for shape in SHAPES:
            run("2", n, 50, shape=shape)

        for rep in range(REPETITIONS):

            # Rotate ordering to reduce ordering bias.
            offset = rep * 2

            order = (
                SHAPES[offset:] + SHAPES[:offset]
            )

            for shape in order:

                data = run(
                    "2", n, 500,
                    shape=shape
                )

                kernel = float(data["t_kernel"])
                total = float(data["t_total"])

                updates = (n-1)**2 * 500

                performance.append({
                    "N": n,
                    "steps": 500,
                    "r": 0.24,
                    "block": shape,
                    "repetition": rep + 1,
                    "t_kernel": kernel,
                    "t_total": total,
                    "t_h2d": float(data["t_h2d"]),
                    "t_d2d": float(data["t_d2d"]),
                    "t_d2h": float(data["t_d2h"]),
                    "kernel_ms_per_step":
                        kernel * 1000 / 500,
                    "gupdates_per_second":
                        updates / kernel / 1e9,
                    "effective_GBps_16B":
                        updates * 16 / kernel / 1e9
                })

                save_csv(
                    "performance.csv",
                    performance
                )

                print(
                    f"N={n} block={shape} "
                    f"rep={rep+1} "
                    f"kernel={kernel:.6f}s "
                    f"total={total:.6f}s",
                    flush=True
                )

    assert len(performance) == 54

    print("\n===== PERFORMANCE SUMMARY =====")

    for n in SIZES:

        baseline = statistics.median(
            row["t_kernel"]
            for row in performance
            if row["N"] == n
            and row["block"] == "16x16"
        )

        for shape in SHAPES:

            rows = [
                row for row in performance
                if row["N"] == n
                and row["block"] == shape
            ]

            assert len(rows) == REPETITIONS

            times = [
                row["t_kernel"] for row in rows
            ]

            median = statistics.median(times)

            summary.append({
                "N": n,
                "block": shape,
                "kernel_median": median,
                "kernel_min": min(times),
                "kernel_max": max(times),
                "total_median": statistics.median(
                    row["t_total"] for row in rows
                ),
                "speedup_vs_16x16":
                    baseline / median,
                "effective_GBps_16B":
                    (n-1)**2 * 500 * 16
                    / median / 1e9
            })

        ranked = sorted(
            (
                row for row in summary
                if row["N"] == n
            ),
            key=lambda row: row["kernel_median"]
        )

        print(f"\nN={n}")

        for rank, row in enumerate(ranked, 1):
            print(
                f"{rank}. {row['block']:6s} "
                f"kernel={row['kernel_median']:.6f}s "
                f"speedup="
                f"{row['speedup_vs_16x16']:.4f}x "
                f"BW="
                f"{row['effective_GBps_16B']:.2f}GB/s"
            )

    assert len(summary) == 18

    print("\nTHREAD-BLOCK CAMPAIGN: PASS")

finally:
    save_csv("correctness.csv", correctness)
    save_csv("performance.csv", performance)
    save_csv("summary.csv", summary)

    snapshot("gpu_after.txt")

    print(f"\nEvidence directory: {OUT}")
