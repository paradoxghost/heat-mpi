import csv
import hashlib
import math
import statistics
import subprocess
import tempfile
from array import array
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EXE = {
    "off": ROOT / "build-gpu" / "heat",
    "on": ROOT / "build-gpu-fma" / "heat"
}

STAMP = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%S%fZ"
)

OUT = ROOT / "results" / "cuda_fma" / STAMP
OUT.mkdir(parents=True, exist_ok=False)

numerical = []
performance = []
summary = []

TOLERANCE = 1e-12


def save_csv(name, rows):
    if not rows:
        return

    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(rows)


def run(fma, problem, n, steps, output=None):
    command = [
        str(EXE[fma]),
        "--case", problem,
        "--N", str(n),
        "--r", "0.24",
        "--steps", str(steps),
        "--decomp", "serial",
        "--device", "gpu"
    ]

    if output is not None:
        command += ["--out", str(output)]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    with (OUT / "execution.log").open("a") as log:
        log.write("$ " + " ".join(command) + "\n")
        log.write(result.stdout)
        log.write(result.stderr)
        log.write(
            f"exit_code={result.returncode}\n\n"
        )

    if result.returncode != 0:
        raise RuntimeError(
            result.stdout + result.stderr
        )

    return dict(
        token.split("=", 1)
        for token in result.stdout.split()
        if "=" in token
    )


def read_grid(path):
    raw = path.read_bytes()
    values = array("d")
    values.frombytes(raw)

    return raw, values


def compare(problem, n):
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)

        off_file = folder / "off.bin"
        on_file = folder / "on.bin"

        run("off", problem, n, 100, off_file)
        run("on", problem, n, 100, on_file)

        raw_off, a = read_grid(off_file)
        raw_on, b = read_grid(on_file)

        assert len(a) == len(b) == (n + 1)**2

        differences = [
            abs(x - y)
            for x, y in zip(a, b)
        ]

        assert all(
            math.isfinite(x)
            for x in differences
        )

        max_abs = max(differences)

        rms = math.sqrt(
            math.fsum(d*d for d in differences)
            / len(differences)
        )

        changed = sum(
            d != 0.0 for d in differences
        )

        row = {
            "case": problem,
            "N": n,
            "steps": 100,
            "r": 0.24,
            "bitwise_equal": raw_off == raw_on,
            "changed_values": changed,
            "total_values": len(a),
            "max_abs_difference": max_abs,
            "rms_difference": rms,
            "sha256_fma_off":
                hashlib.sha256(raw_off).hexdigest(),
            "sha256_fma_on":
                hashlib.sha256(raw_on).hexdigest(),
            "tolerance": TOLERANCE,
            "pass": max_abs <= TOLERANCE
        }

        numerical.append(row)

        print(
            f"case={problem} N={n} "
            f"bitwise_equal={row['bitwise_equal']} "
            f"changed={changed}/{len(a)} "
            f"max_abs={max_abs:.6e} "
            f"rms={rms:.6e}",
            flush=True
        )

        assert max_abs <= TOLERANCE


try:
    print("===== FMA NUMERICAL COMPARISON =====")

    for problem in ("1", "2", "V"):
        for n in (64, 257, 512):
            compare(problem, n)

    print("\nNUMERICAL COMPARISON: 9/9 PASS")

    print("\n===== FMA PERFORMANCE =====")

    for n in (512, 2048, 8192):

        # Unrecorded warm-up runs.
        for fma in ("off", "on"):
            run(fma, "2", n, 50)

        for repetition in range(1, 4):

            order = (
                ("off", "on")
                if repetition % 2
                else ("on", "off")
            )

            for fma in order:
                result = run(
                    fma, "2", n, 500
                )

                row = {
                    "N": n,
                    "steps": 500,
                    "r": 0.24,
                    "fma": fma,
                    "repetition": repetition,
                    "t_total":
                        float(result["t_total"]),
                    "t_kernel":
                        float(result["t_kernel"]),
                    "t_h2d":
                        float(result["t_h2d"]),
                    "t_d2d":
                        float(result["t_d2d"]),
                    "t_d2h":
                        float(result["t_d2h"])
                }

                performance.append(row)

                print(
                    f"N={n} FMA={fma} "
                    f"rep={repetition} "
                    f"kernel={row['t_kernel']:.6f}s "
                    f"total={row['t_total']:.6f}s",
                    flush=True
                )

        off = [
            row for row in performance
            if row["N"] == n
            and row["fma"] == "off"
        ]

        on = [
            row for row in performance
            if row["N"] == n
            and row["fma"] == "on"
        ]

        off_kernel = statistics.median(
            row["t_kernel"] for row in off
        )

        on_kernel = statistics.median(
            row["t_kernel"] for row in on
        )

        off_total = statistics.median(
            row["t_total"] for row in off
        )

        on_total = statistics.median(
            row["t_total"] for row in on
        )

        summary.append({
            "N": n,
            "fma_off_kernel_median": off_kernel,
            "fma_on_kernel_median": on_kernel,
            "kernel_speedup":
                off_kernel / on_kernel,
            "fma_off_total_median": off_total,
            "fma_on_total_median": on_total,
            "total_speedup":
                off_total / on_total
        })

    assert len(numerical) == 9
    assert len(performance) == 18

    print("\n===== FMA SUMMARY =====")

    for row in summary:
        print(
            f"N={row['N']} "
            f"kernel_speedup="
            f"{row['kernel_speedup']:.4f}x "
            f"total_speedup="
            f"{row['total_speedup']:.4f}x"
        )

    print("\nFMA EXPERIMENT: PASS")

finally:
    save_csv("numerical_comparison.csv", numerical)
    save_csv("performance.csv", performance)
    save_csv("summary.csv", summary)

    print(f"\nEvidence directory: {OUT}")
