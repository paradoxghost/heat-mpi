import os
import re
import csv
import math
import shutil
import hashlib
import statistics
import subprocess
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path.cwd()
STAMP = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
OUT = ROOT / "results" / "cuda_final" / STAMP
OUT.mkdir(parents=True)

CPU = ROOT / "build-cpu/heat"
GLOBAL = ROOT / "build-gpu/heat"
SOURCE = OUT / "source"
BUILD = OUT / "build"
TILED = BUILD / "heat"

ENV = os.environ.copy()
ENV["HEAT_CUDA_BLOCK"] = "16x16"

def run(cmd):
    cmd = list(map(str, cmd))
    p = subprocess.run(
        cmd, capture_output=True, text=True, env=ENV
    )
    with (OUT / "execution.log").open("a") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.write(p.stdout + p.stderr)
        f.write(f"\nexit_code={p.returncode}\n\n")
    if p.returncode:
        raise RuntimeError(p.stdout + p.stderr)
    return p.stdout

def save(name, row):
    path = OUT / name
    exists = path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            w.writeheader()
        w.writerow(row)

def fields(text):
    return dict(
        token.split("=", 1)
        for token in text.split()
        if "=" in token
    )

def solver(exe, gpu, case, n, r, stop, output=None):
    cmd = [
        exe, "--case", case, "--N", n,
        "--r", r, "--decomp", "serial", *stop
    ]
    if gpu:
        cmd += ["--device", "gpu"]
    if output is not None:
        cmd += ["--out", output]
    return fields(run(cmd))

print("===== 1. PREFLIGHT =====", flush=True)

assert CPU.is_file(), "Missing original CPU executable"
assert GLOBAL.is_file(), "Missing original CUDA executable"
assert (ROOT / "src/heat_cuda.cu").is_file()

(OUT / "gpu_before.txt").write_text(run(["nvidia-smi"]))

print("===== 2. SHARED MEMORY IMPLEMENTATION =====", flush=True)

SOURCE.mkdir()
shutil.copytree(ROOT / "src", SOURCE / "src")
shutil.copy2(ROOT / "CMakeLists.txt", SOURCE)

cuda = SOURCE / "src/heat_cuda.cu"
original = cuda.read_text()

kernel = r'''
__global__ void heat_step_shared(
    const double* current,
    double* next,
    int N,
    std::size_t width,
    double r
) {
    extern __shared__ double tile[];

    const int bx = blockDim.x;
    const int by = blockDim.y;
    const int pitch = bx + 2;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const int base_x = blockIdx.x * bx;
    const int base_y = blockIdx.y * by;

    const int tid = ty * bx + tx;
    const int count = bx * by;
    const int tile_size = (bx + 2) * (by + 2);

    // Cooperatively load the tile and its halo.
    for (int p = tid; p < tile_size; p += count) {
        const int gx = base_x + p % pitch;
        const int gy = base_y + p / pitch;

        tile[p] = (gx <= N && gy <= N)
            ? current[static_cast<std::size_t>(gy) * width + gx]
            : 0.0;
    }

    __syncthreads();

    const int i = base_x + tx + 1;
    const int j = base_y + ty + 1;

    // Return only after synchronization.
    if (i >= N || j >= N)
        return;

    const int s = (ty + 1) * pitch + tx + 1;
    const std::size_t k =
        static_cast<std::size_t>(j) * width + i;

    const double neighbors =
        tile[s - 1] +
        tile[s + 1] +
        tile[s - pitch] +
        tile[s + pitch];

    next[k] =
        (1.0 - 4.0 * r) * tile[s] +
        r * neighbors;
}

'''

pattern = r"heat_step\s*<<<\s*grid\s*,\s*block\s*>>>"

assert len(re.findall(pattern, original)) == 1, (
    "Unexpected live kernel launch. No original source modified."
)

marker = "__global__ void heat_step("
assert original.count(marker) == 1, (
    "Unexpected kernel declaration. No original source modified."
)

modified = original.replace(marker, kernel + marker, 1)

modified = re.sub(
    pattern,
    "heat_step_shared<<<grid, block, "
    "(block.x + 2) * (block.y + 2) * sizeof(double)>>>",
    modified
)

cuda.write_text(modified)

print("Shared-memory kernel created in isolated source copy.")

run([
    "cmake", "-S", SOURCE, "-B", BUILD,
    "-DCMAKE_BUILD_TYPE=Release",
    "-DHEAT_ENABLE_CUDA=ON",
    "-DHEAT_CUDA_FMAD=OFF",
    "-DCMAKE_CUDA_ARCHITECTURES=89"
])

run(["cmake", "--build", BUILD, "-j4"])

assert TILED.is_file()
print("SHARED MEMORY BUILD: PASS", flush=True)

print("===== 3. CORRECTNESS AND CONVERGENCE =====", flush=True)

reference_dir = (
    ROOT / "results/cuda_correctness/20261129T203326282499Z"
)

references = sorted(reference_dir.glob("*_cpu.bin"))

assert len(references) == 46, (
    f"Expected 46 archived CPU references, found {len(references)}"
)

convergence = []
passed = 0
temporary = OUT / "validation.bin"

for reference in references:

    m = re.fullmatch(
        r"case(1|2|V)_N(\d+)_r([\d.]+)_(steps|T)([\d.]+)_cpu.bin",
        reference.name
    )
    assert m, reference.name

    case, n, r, stop_type, stop_value = m.groups()
    n = int(n)

    result = solver(
        TILED, True, case, n, r,
        ["--" + stop_type, stop_value],
        temporary
    )

    expected = reference.read_bytes()
    actual = temporary.read_bytes()

    identical = (
        len(expected) == (n + 1)**2 * 8
        and expected == actual
    )

    save("correctness.csv", {
        "case": case,
        "N": n,
        "r": r,
        "stop_type": stop_type,
        "stop_value": stop_value,
        "bitwise_equal": identical,
        "cpu_sha256": hashlib.sha256(expected).hexdigest(),
        "gpu_sha256": hashlib.sha256(actual).hexdigest()
    })

    if not identical:
        raise RuntimeError(f"BITWISE MISMATCH: {reference.name}")

    passed += 1

    if case == "V" and stop_type == "T":
        convergence.append({
            "N": n,
            "err_inf": float(result["err_inf"]),
            "err_l2_h": float(result["err_l2_h"])
        })

    print(f"{passed}/46 PASS: {reference.name}", flush=True)

temporary.unlink()

previous = None

for row in sorted(convergence, key=lambda x: x["N"]):

    row["order_inf"] = (
        math.log2(previous["err_inf"] / row["err_inf"])
        if previous else ""
    )

    row["order_l2"] = (
        math.log2(previous["err_l2_h"] / row["err_l2_h"])
        if previous else ""
    )

    save("convergence.csv", row)
    previous = row

assert len(convergence) == 4
assert 1.95 < previous["order_inf"] < 2.05
assert 1.95 < previous["order_l2"] < 2.05

print("SHARED MEMORY CORRECTNESS: 46/46 PASS")
print("CONVERGENCE ORDER:", previous["order_inf"], flush=True)

print("===== 4. GPU MEMORY BANDWIDTH =====", flush=True)

micro = OUT / "gpu_bandwidth.cu"

micro.write_text(r'''
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { \
    cudaError_t e = (x); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "%s\n", cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

int main() {
    const size_t bytes = 256ULL * 1024 * 1024;
    const int iterations = 30;

    void *a, *b;
    CHECK(cudaMalloc(&a, bytes));
    CHECK(cudaMalloc(&b, bytes));
    CHECK(cudaMemset(a, 7, bytes));
    CHECK(cudaMemset(b, 0, bytes));

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    for (int i = 0; i < 5; ++i)
        CHECK(cudaMemcpy(b, a, bytes,
                         cudaMemcpyDeviceToDevice));

    CHECK(cudaDeviceSynchronize());

    for (int rep = 0; rep < 3; ++rep) {

        CHECK(cudaEventRecord(start));

        for (int i = 0; i < iterations; ++i)
            CHECK(cudaMemcpyAsync(
                b, a, bytes, cudaMemcpyDeviceToDevice
            ));

        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));

        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, stop));

        double seconds = ms / 1000.0;
        double gbps = 2.0 * bytes * iterations
                      / seconds / 1e9;

        printf("rep=%d seconds=%.9f GBps=%.6f\n",
               rep + 1, seconds, gbps);
    }

    unsigned char value = 0;
    CHECK(cudaMemcpy(&value, b, 1, cudaMemcpyDeviceToHost));

    if (value != 7)
        return 2;

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaFree(a));
    CHECK(cudaFree(b));
}
''')

micro_exe = OUT / "gpu_bandwidth"

run([
    "nvcc", "-O3", "-arch=sm_89",
    micro, "-o", micro_exe
])

bandwidth = []

for line in run([micro_exe]).splitlines():
    d = fields(line)
    if "GBps" in d:
        bandwidth.append(float(d["GBps"]))
        save("gpu_bandwidth.csv", d)

assert len(bandwidth) == 3
bw = statistics.median(bandwidth)

print(f"GPU DEVICE COPY BANDWIDTH: {bw:.2f} GB/s")
print("GPU BANDWIDTH BENCHMARK: PASS", flush=True)

print("===== 5. CPU/GPU PERFORMANCE CAMPAIGN =====", flush=True)

sizes = (64, 128, 256, 512, 1024, 2048, 4096, 8192)

variants = [
    ("cpu", CPU, False),
    ("global", GLOBAL, True),
    ("shared", TILED, True)
]

summaries = []

for n in sizes:

    samples = {name: [] for name, _, _ in variants}

    # Separate warm-up executions.
    for name, exe, gpu in variants:
        solver(exe, gpu, "2", n, "0.24", ["--steps", "20"])

    # Rotate execution order to reduce ordering bias.
    for rep in range(3):

        order = variants[rep:] + variants[:rep]

        for name, exe, gpu in order:

            d = solver(
                exe, gpu, "2", n, "0.24",
                ["--steps", "500"]
            )

            total = float(d["t_total"])
            kernel_time = float(d.get("t_kernel", total))

            assert total > 0 and kernel_time > 0

            row = {
                "N": n,
                "variant": name,
                "rep": rep + 1,
                "steps": 500,
                "t_total": total,
                "t_kernel": kernel_time,
                "t_h2d": float(d.get("t_h2d", 0)),
                "t_d2d": float(d.get("t_d2d", 0)),
                "t_d2h": float(d.get("t_d2h", 0))
            }

            samples[name].append(row)
            save("performance.csv", row)

            print(
                f"N={n} {name} rep={rep+1} "
                f"total={total:.6f}s",
                flush=True
            )

    def med(name, key):
        return statistics.median(
            x[key] for x in samples[name]
        )

    cpu = med("cpu", "t_total")
    global_total = med("global", "t_total")
    shared_total = med("shared", "t_total")
    global_kernel = med("global", "t_kernel")
    shared_kernel = med("shared", "t_kernel")

    updates = (n - 1)**2 * 500

    summary = {
        "N": n,
        "cpu_total": cpu,
        "global_total": global_total,
        "shared_total": shared_total,
        "global_kernel": global_kernel,
        "shared_kernel": shared_kernel,
        "global_speedup": cpu / global_total,
        "shared_speedup": cpu / shared_total,
        "tiling_kernel_gain": global_kernel / shared_kernel,
        "tiling_total_gain": global_total / shared_total,
        "global_effective_GBps_16B":
            16 * updates / global_kernel / 1e9,
        "shared_effective_GBps_16B":
            16 * updates / shared_kernel / 1e9,
        "memory_reference_seconds":
            16 * updates / (bw * 1e9),
        "global_GFLOPS_6":
            6 * updates / global_kernel / 1e9,
        "shared_GFLOPS_6":
            6 * updates / shared_kernel / 1e9,
        "cpu_min": min(x["t_total"] for x in samples["cpu"]),
        "cpu_max": max(x["t_total"] for x in samples["cpu"]),
        "global_min": min(x["t_total"] for x in samples["global"]),
        "global_max": max(x["t_total"] for x in samples["global"]),
        "shared_min": min(x["t_total"] for x in samples["shared"]),
        "shared_max": max(x["t_total"] for x in samples["shared"])
    }

    summaries.append(summary)
    save("summary.csv", summary)

    print(
        f"SUMMARY N={n}: "
        f"global={summary['global_speedup']:.3f}x "
        f"shared={summary['shared_speedup']:.3f}x "
        f"tiling_gain={summary['tiling_kernel_gain']:.3f}x",
        flush=True
    )

print("===== 6. GENERATE PLOTS =====", flush=True)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for filename, ylabel, columns in [
        ("runtime.png", "Runtime (seconds)", [
            ("cpu_total", "CPU"),
            ("global_total", "GPU global"),
            ("shared_total", "GPU shared")
        ]),
        ("speedup.png", "Speedup vs same-machine CPU", [
            ("global_speedup", "GPU global"),
            ("shared_speedup", "GPU shared")
        ]),
        ("tiling_gain.png", "Kernel speedup from tiling", [
            ("tiling_kernel_gain", "Shared vs global")
        ])
    ]:

        plt.figure(figsize=(9, 5))

        for key, label in columns:
            plt.plot(
                sizes,
                [s[key] for s in summaries],
                marker="o",
                label=label
            )

        plt.xscale("log", base=2)
        plt.xticks(sizes, sizes)
        plt.xlabel("Grid resolution N")
        plt.ylabel(ylabel)
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT / filename, dpi=200)
        plt.close()

    print("PLOTS: PASS")

except Exception as exc:
    print("PLOTS NOT GENERATED:", exc)
    print("Raw CSV results are preserved.")

print("===== FINAL SUMMARY =====")

for s in summaries:
    print(
        f"N={s['N']:5d} "
        f"CPU={s['cpu_total']:.6f}s "
        f"Global={s['global_total']:.6f}s "
        f"Shared={s['shared_total']:.6f}s "
        f"GlobalSpeedup={s['global_speedup']:.3f}x "
        f"SharedSpeedup={s['shared_speedup']:.3f}x "
        f"TilingGain={s['tiling_kernel_gain']:.3f}x"
    )

large = summaries[-1]
gpu_best = min(large["global_total"], large["shared_total"])

# Historical matched-workload CPU/MPI reference:
# Case 2, N=8192, r=0.24, 500 steps.
cluster = 12.969

print("\n===== GPU VS HISTORICAL MPI CLUSTER =====")
print(f"CPU/MPI cluster: {cluster:.6f}s")
print(f"Best tested GPU: {gpu_best:.6f}s")
print(f"Cluster/GPU ratio: {cluster/gpu_best:.3f}x")

for name in ("global", "shared"):
    faster = [
        s["N"] for s in summaries
        if s[f"{name}_speedup"] > 1
    ]

    print(
        f"First tested {name} GPU advantage:",
        faster[0] if faster else "None"
    )

(OUT / "gpu_after.txt").write_text(run(["nvidia-smi"]))

print("\nSINGLE-GPU FINAL CAMPAIGN: PASS")
print("Evidence directory:", OUT)

