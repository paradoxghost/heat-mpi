import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

root = Path(__file__).resolve().parents[1]
folder = root / "results" / "instability"
steps = [150, 300, 450, 600]
N = 64

fig, axes = plt.subplots(2, 4, figsize=(14, 7))

for col, step in enumerate(steps):
    stable = np.fromfile(
        folder / f"stable_{step}.bin", dtype="<f8"
    ).reshape(N + 1, N + 1)

    unstable = np.fromfile(
        folder / f"unsafe_{step}.bin", dtype="<f8"
    ).reshape(N + 1, N + 1)

    assert np.isfinite(stable).all()
    assert np.isfinite(unstable).all()

    axes[0, col].imshow(
        stable, origin="lower", cmap="inferno",
        vmin=0, vmax=1
    )

    scale = max(1.0, float(np.max(np.abs(unstable))))
    axes[1, col].imshow(
        unstable, origin="lower", cmap="coolwarm",
        vmin=-scale, vmax=scale
    )

    axes[0, col].set_title(f"Stable: {step} steps")
    axes[1, col].set_title(
    f"Unstable: {step} steps\n"
    f"max |u| = {np.max(np.abs(unstable)):.2e}"
)
    print(
        f"steps={step} "
        f"stable=[{stable.min():.4g},{stable.max():.4g}] "
        f"unstable=[{unstable.min():.4g},{unstable.max():.4g}]"
    )

    for row in range(2):
        axes[row, col].set_xticks([])
        axes[row, col].set_yticks([])

fig.suptitle("2D Heat Diffusion: Stable vs Unstable Time Step")
fig.tight_layout()

output = root / "plots" / "instability_comparison.png"
fig.savefig(output, dpi=250)
print(f"Saved: {output}")
