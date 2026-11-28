import csv
import math
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
exe = root / "build" / "heat"
raw = root / "results" / "raw"
plots = root / "plots"
raw.mkdir(parents=True, exist_ok=True)
plots.mkdir(parents=True, exist_ok=True)

rows = []
previous_error = None

for N in [16, 32, 64, 128, 256]:
    command = [
        str(exe), "--case", "V",
        "--N", str(N), "--r", "0.2",
        "--T", "0.05", "--decomp", "serial"
    ]

    result = subprocess.run(
        command, check=True, capture_output=True, text=True
    )

    (raw / f"convergence_N{N}.txt").write_text(result.stdout)

    values = dict(
        item.split("=", 1)
        for item in result.stdout.split()
        if "=" in item
    )

    h = 1.0 / N
    err_inf = float(values["err_inf"])
    err_l2 = float(values["err_l2_h"])
    steps = int(values["steps"])

    assert math.isfinite(err_inf) and err_inf > 0
    assert math.isfinite(err_l2) and err_l2 > 0

    order = (
        math.log2(previous_error / err_l2)
        if previous_error is not None else None
    )

    rows.append({
        "N": N,
        "h": h,
        "steps": steps,
        "err_inf": err_inf,
        "err_l2_h": err_l2,
        "p_obs": order,
    })

    previous_error = err_l2

output = root / "results" / "convergence.csv"

with output.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"{'N':>5} {'h':>10} {'steps':>8} "
      f"{'L_inf':>14} {'L2_h':>14} {'p_obs':>8}")

for row in rows:
    order = "-" if row["p_obs"] is None else f"{row['p_obs']:.4f}"
    print(f"{row['N']:5d} {row['h']:10.6f} "
          f"{row['steps']:8d} {row['err_inf']:14.7e} "
          f"{row['err_l2_h']:14.7e} {order:>8}")

h_values = [r["h"] for r in rows]
errors = [r["err_l2_h"] for r in rows]
reference = [
    errors[0] * (h / h_values[0]) ** 2
    for h in h_values
]

plt.figure(figsize=(8, 5))
plt.loglog(h_values, errors, "o-", label="Measured L2 error")
plt.loglog(h_values, reference, "--", label="Reference O(h²)")
plt.xlabel("Grid spacing h")
plt.ylabel("Discrete L2 error")
plt.title("2D Heat Equation — Convergence Study")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(plots / "convergence.png", dpi=250)

print("\nSaved convergence table and plot.")
