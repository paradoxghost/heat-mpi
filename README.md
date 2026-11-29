# Parallel 2D Heat Diffusion with MPI over Tailscale

A C++17 / Open MPI implementation of explicit two-dimensional heat diffusion on a distributed-memory cluster. This project investigates numerical accuracy, bitwise reproducibility, strong and weak scaling, and the circumstances under which distributing a stencil computation over a real network is worthwhile.

The mandatory study uses a laptop running WSL2 in Lebanon and two Google Cloud VMs in Frankfurt. A separate three-VM Frankfurt extension investigates lower-latency networking, nonblocking halo exchange, computation–communication overlap, intra-node shared-memory transport and resource contention.

**Status:** mandatory Parts 0–4 and all recorded CPU/MPI experiments completed. CUDA is optional and has not been implemented. The submission documents and complete LLM transcripts are being finalized separately.

## 1. Experimental provenance

| Branch | Frozen checkpoint | Scope |
| --- | --- | --- |
| `main` | [`ef7a9c3`](https://github.com/paradoxghost/heat-mpi/commit/ef7a9c335a9697021f9cc2e1609c3aa491c6b968) | Mandatory baseline implementation and full scaling matrix |
| `optimization/mpi-halo` | [`59e7523`](https://github.com/paradoxghost/heat-mpi/commit/59e75235a10796fa58f10f96888d3df05e6a45bb) | Original network, nonblocking and overlap experiments |
| `optimization/cloud-cluster` | [`f403478`](https://github.com/paradoxghost/heat-mpi/commit/f4034780c77686b129b33d85b9e268608c7871ac) | All-cloud extension and refined models |

This README describes the complete experimental snapshot at `f4034780c77686b129b33d85b9e268608c7871ac`. Documentation changes are separate from the frozen experiments. The original and all-cloud datasets are retained independently; cloud results do not replace the mandatory laptop-based measurements.

## 2. Cluster and network setup

| Node | Original study | Cloud extension | MPI slots | Memory |
| --- | --- | --- | ---: | --- |
| Master | Intel Core i7-12700H, 14 cores / 20 logical threads, WSL2 Ubuntu 24.04.2 | Frankfurt GCP VM, 4 vCPUs, Intel Xeon 2.20 GHz reported | 4 | Original: 16 GB physical, ~7.6 GiB WSL; cloud: 16 GB |
| Worker 1 | Frankfurt GCP e2-standard-2, 2 vCPUs | Same worker | 2 | 8 GB |
| Worker 2 | Frankfurt GCP e2-standard-4, 4 vCPUs | Same worker | 4 | 16 GB |

The cloud nodes ran Ubuntu 24.04.5 LTS. The original laptop has a reported RTX 4070 laptop GPU (8 GB); no GPU was used for the recorded solver experiments. The cloud experiments used CPUs. A supplementary STREAM v5.10 campaign characterizes sustainable CPU memory bandwidth independently of the frozen MPI experiments. Network bandwidth, stencil throughput and DRAM bandwidth are distinct quantities.

### Measured CPU memory bandwidth

The supplementary campaign comprises 33 validated executions across 11 node/thread configurations, producing 132 bandwidth measurements. Each configuration was repeated three times; the separate pilot is excluded.

| Node | Threads | Copy (GB/s) | Triad (GB/s) | Estimated N=8192 step time |
| --- | ---: | ---: | ---: | ---: |
| Vito | 4 | 41.60 | 38.35 | 25.81 ms |
| Cloud master | 4 | 19.44 | 20.81 | 55.23 ms |
| Worker 1 | 2 | 10.70 | 12.50 | 100.34 ms |
| Worker 2 | 4 | 21.16 | 24.64 | 50.73 ms |

The step-time estimates use an optimistic memory-traffic assumption of 16 bytes per interior update and the measured median Copy bandwidth. They are not guaranteed execution-time bounds.

The cloud master and worker 2 exhibit diminishing bandwidth gains beyond two threads, consistent with the earlier resource contention observations without establishing a unique causal mechanism.

![Measured memory bandwidth](results/analysis/memory_bandwidth/plots/bandwidth_by_node.png)

![Memory bandwidth thread scaling](results/analysis/memory_bandwidth/plots/bandwidth_thread_scaling.png)

See the [complete memory bandwidth analysis](results/analysis/memory_bandwidth/README.md), [bandwidth summary](results/analysis/memory_bandwidth/bandwidth_summary.csv), and [step-time predictions](results/analysis/memory_bandwidth/memory_step_predictions.csv).

This supplementary campaign does not alter the 1,956 frozen network and solver observations at `f403478`. No GPU memory bandwidth measurement was performed.


Each launcher has four configured MPI slots and the workers provide two and four, for ten slots total. Open MPI 4.1.6, GCC 13.3.0, CMake 3.28.3 and Python 3.12.3 were recorded in the experimental environment. Machines communicate through Tailscale using passwordless SSH and TCP. The original control explicitly uses `tcp,self`, including for ranks on the same host; the separate transport study compares it with `vader,tcp,self` under `ob1`.

```mermaid
flowchart LR
  subgraph O[Original: Lebanon–Frankfurt]
    A[Laptop / WSL2 · 4 slots] --- B[Worker 1 · 2 slots]
    A --- C[Worker 2 · 4 slots]
    B --- C
  end
  subgraph F[Cloud extension: Frankfurt]
    D[Cloud master · 4 slots] --- E[Worker 1 · 2 slots]
    D --- G[Worker 2 · 4 slots]
    E --- G
  end
```

### Measured MPI link calibration

The ping-pong experiment estimates one-way time as half the round-trip time. The model is `t_msg = t_s + m*t_w`, with message size `m` in bytes, startup `t_s` in seconds and bandwidth `1/t_w`. The startup estimate uses the small-message medians; the per-byte coefficient is fit with fixed intercept to the large-message data. Each of six pairs has three sweeps over 22 powers-of-two sizes (8 bytes to 16 MiB).

| Pair | Original startup (µs) | Original fitted MB/s | Cloud startup (µs) | Cloud fitted MB/s |
| --- | ---: | ---: | ---: | ---: |
| Master–master | 4.47 | 5827.76 | 12.64 | 2658.14 |
| Worker 1–worker 1 | 37.91 | 1527.40 | 24.25 | 1943.14 |
| Worker 2–worker 2 | 11.92 | 2935.24 | 12.84 | 3046.66 |
| Master–worker 1 | 29298.70 | 25.53 | 383.38 | 101.88 |
| Master–worker 2 | 28686.32 | 24.27 | 322.73 | 234.55 |
| Worker 1–worker 2 | 331.68 | 96.62 | 291.57 | 102.08 |

Source: [network architecture comparison](results/analysis/cloud_network/architecture_comparison.csv). These are fitted application-level MPI coefficients, not physical link ratings. Routing (direct or relay), protocol effects and resource conditions can vary. The architecture change also changes master CPU hardware, so observed end-to-end gains cannot be attributed solely to networking.

## 3. Scientific model and implementation

The heat equation on the unit square is

$$\partial_t u=\alpha(\partial_{xx}u+\partial_{yy}u),\qquad \alpha=1.$$

There are `N` intervals per axis, `N+1` grid points per axis and `(N-1)^2` interior unknowns. With `h=1/N` and `r=alpha*dt/h^2`, the forward Euler, centered five-point finite-difference update is

$$u_{i,j}^{n+1}=(1-4r)u_{i,j}^{n}+r(u_{i-1,j}^{n}+u_{i+1,j}^{n}+u_{i,j-1}^{n}+u_{i,j+1}^{n}).$$

Von Neumann analysis yields `G = 1 - 4r + 2r*cos(theta_x) + 2r*cos(theta_y)`, hence the stability limit `0 < r <= 1/4`. The scheme is first order in time and second order in space; at fixed `r`, `dt` scales as `h^2`, giving second-order convergence for the smooth verification solution. The production solver rejects unstable inputs. A separate unsafe demonstration exists in `experiments/`.

| Case | Initial and boundary conditions |
| --- | --- |
| `1` | Cold interior; all four edges and corners fixed at 1 |
| `2` | Cold interior; top/bottom including corners fixed at 1; remaining left/right edge points fixed at 0 |
| `V` | Zero boundary; initial `sin(pi*x)*sin(pi*y)`; exact solution `sin(pi*x)*sin(pi*y)*exp(-2*pi^2*t)` |

### Parallel design

- **Serial:** two buffers, compute interior points from the old field, preserve physical boundaries and swap buffers.
- **Strips:** balance the `N-1` interior rows by quotient and remainder; each rank has full-width rows and two ghost rows. Neighbor exchanges are contiguous.
- **Blocks:** `MPI_Dims_create`, nonperiodic `MPI_Cart_create` and `MPI_Cart_shift` define a two-dimensional rank grid. Local interior dimensions are balanced independently; a ghost layer surrounds each block. Row messages are contiguous and column messages use `MPI_Type_vector`.
- **Blocking halos:** `MPI_Sendrecv` exchanges matched neighbors without relying on eager buffering to prevent the circular wait possible with send-first exchanges.
- **Nonblocking halos:** post receives and sends, then wait for completion before computing.
- **Overlap:** post receives and sends, compute the independent strict interior, wait, then compute boundary-adjacent interior points exactly once. Communication progress during computation is not guaranteed.

Corner ghosts are unnecessary for the five-point stencil, which accesses only axial neighbors. A nine-point stencil with diagonal terms would require corners. Rank 0 reconstructs the global field when output or verification requires it. The parallel and serial implementations retain the same floating-point update order, with contraction disabled by `-ffp-contract=off`.

Source: [`src/heat.cpp`](src/heat.cpp), [`src/strips.hpp`](src/strips.hpp), [`src/blocks.hpp`](src/blocks.hpp).

## 4. Build and run

### Prerequisites

Ubuntu with a C++17 compiler, CMake >= 3.16 and Open MPI development libraries. Run as an ordinary user, not root. Example Ubuntu dependency installation on each intended execution node:

```bash
sudo apt update
sudo apt install -y build-essential cmake openmpi-bin libopenmpi-dev python3 python3-venv git
```

Clone using an authorized GitHub account if access is restricted, then select the complete experimental checkpoint (or the documentation branch containing it):

```bash
git clone https://github.com/paradoxghost/heat-mpi.git
cd heat-mpi
git switch --detach f403478
```

Build with one shell command:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j 4
```

The executable is `build/heat`. CMake links `MPI::MPI_CXX` and uses `-O3 -ffp-contract=off -Wall -Wextra -Wpedantic`. The node-discovery and network-calibration utilities are built separately:

```bash
mpicxx -std=c++17 -O3 hello.cpp -o build/hello
mpicxx -std=c++17 -O3 pingpong.cpp -o build/pingpong
```

For Python analysis, from the repository root:

```bash
python3 -m venv ~/heat-mpi-analysis-venv
source ~/heat-mpi-analysis-venv/bin/activate
python -m pip install -r results/analysis/baseline/requirements.txt
```

The requirements file lists NumPy, pandas and Matplotlib without pinned versions. Recorded cloud analysis versions were NumPy 1.26.4, pandas 2.1.4 and Matplotlib 3.6.3; identical plot bytes across different library versions are not guaranteed.

### Solver command-line reference

| Option | Accepted values | Purpose / default |
| --- | --- | --- |
| `--case` | `1`, `2`, `V` | Required; initial/boundary conditions |
| `--N` | Integer >= 2, within implementation limits | Required; grid intervals |
| `--r` | Finite real number in `(0, 0.25]` | Required; diffusion ratio |
| `--steps` | Positive integer | Number of iterations; exclusive with `--T` |
| `--T` | Positive finite real number | Requested physical final time; exclusive with `--steps` |
| `--decomp` | `serial`, `strips`, `blocks` | Default `serial` |
| `--halo` | `blocking`, `nonblocking`, `overlap` | Default `blocking`; nonblocking modes require MPI decomposition |
| `--out` | File path | Optional; full final temperature field |

With `--T`, the solver chooses a ceiling number of steps and adjusts the effective `r` downward as needed to reach the requested final time. Parallel decompositions require nonempty subdomains; invalid process-grid configurations are rejected. There is no CUDA CLI or standalone `--help` flag at this checkpoint. The original baseline branch predates `--halo`.

### Small local reproducibility check

Run on one machine with at least four available MPI slots. These are **new reproduction commands**, not additional recorded experimental results. They write only to a fresh temporary directory and leave archived evidence unchanged.

```bash
out=$(mktemp -d)
./build/heat --case V --N 64 --r 0.2 --T 0.05 --decomp serial --out "$out/serial.bin"
mpirun -np 4 --nooversubscribe --bind-to none ./build/heat \
  --case V --N 64 --r 0.2 --T 0.05 --decomp strips --out "$out/strips.bin"
mpirun -np 4 --nooversubscribe --bind-to none ./build/heat \
  --case V --N 64 --r 0.2 --T 0.05 --decomp blocks --out "$out/blocks.bin"
cmp "$out/serial.bin" "$out/strips.bin" && cmp "$out/serial.bin" "$out/blocks.bin" && echo 'Bitwise comparison: PASS'
```

A successful `cmp` prints nothing. Output is a headerless row-major `(N+1) x (N+1)` array of IEEE-754 binary64 values (little-endian on the tested x86-64 machines); the `i` coordinate varies fastest and row 0 is the bottom boundary. Example visualization using the analysis environment:

```bash
python - "$out/blocks.bin" <<'PY'
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
p = Path(sys.argv[1])
u = np.fromfile(p, dtype='<f8').reshape(65, 65)
plt.imshow(u, origin='lower', extent=(0,1,0,1), cmap='inferno')
plt.colorbar(label='Temperature')
plt.savefig(p.with_suffix('.png'), dpi=150, bbox_inches='tight')
PY
```

### Distributed execution over Tailscale

Set up three authorized Ubuntu nodes with compatible Open MPI versions, identical source/build paths and working SSH authentication. Follow your organization's Tailscale access policy. Keep private keys and authentication tokens outside the repository. Verify hostname, SSH host fingerprints, Tailscale connectivity and per-node CPU capacity before launching MPI.

On the intended launcher, create a local hostfile from [`hosts.example`](hosts.example), replacing the worker placeholders with authorized Tailscale addresses. Use `hosts` for the original launcher or `hosts.cloud` for the cloud launcher. Do not replace an existing validated hostfile. Both use four local slots, two worker-1 slots and four worker-2 slots.

For a fresh deployment with the same absolute checkout path and a newly compiled solver on each machine, launch from that checkout (example `hosts`; use `hosts.cloud` only on the cloud master):

```bash
mpirun --hostfile hosts --map-by node --nooversubscribe --bind-to none \
  --mca oob_tcp_if_include tailscale0 --mca btl_tcp_if_include tailscale0 \
  --mca btl tcp,self --wdir "$PWD" -np 3 "$PWD/build/hello"

mpirun --hostfile hosts --map-by node --nooversubscribe --bind-to none \
  --mca oob_tcp_if_include tailscale0 --mca btl_tcp_if_include tailscale0 \
  --mca btl tcp,self --wdir "$PWD" -np 3 "$PWD/build/heat" \
  --case 2 --N 64 --r 0.24 --steps 500 --decomp blocks --halo overlap
```

`--map-by slot` fills slots on a host before moving to the next; `--map-by node` spreads ranks across hosts subject to capacity. Use `--nooversubscribe`. The example is for functional reproduction on a fresh setup, not a reproduction of the original blocking baseline timing. The historic cloud benchmarks use isolated executables in `~/heat-mpi-cloud-builds/{baseline-build,halo-build,network-build}` and the original benchmarks use `~/heat-mpi/build/heat` or `build/halo-opt/heat`. Preserve those paths, revisions and transport controls when interpreting recorded results.

For a new two-rank ping-pong calibration (select a hostfile/placement that actually maps ranks onto the desired pair; local rank pairs and cross-host pairs are different):

```bash
mpirun --hostfile hosts --map-by node --nooversubscribe --bind-to none \
  --mca oob_tcp_if_include tailscale0 --mca btl_tcp_if_include tailscale0 \
  --mca btl tcp,self --wdir "$PWD" -np 2 "$PWD/build/pingpong" > /tmp/heat-mpi-pingpong.csv
```

Use a fresh output path if the example already exists. The full pairwise calibration is implemented in the network benchmark scripts below; the example is not the full experiment matrix.

## 5. Numerical correctness

The archived verification case uses `r=0.2` and physical time `T=0.05`. Its infinity norm and discrete L2 norm are compared to the analytic solution. Observed order is `log2(E_h/E_(h/2))` using infinity-norm errors.

| N | Steps | Infinity norm error | Discrete L2 error | Observed order |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 64 | 1.66337050329e-3 | 8.31685251643e-4 | — |
| 32 | 256 | 4.14182426710e-4 | 2.07091213711e-4 | 2.00577 |
| 64 | 1024 | 1.03442487814e-4 | 5.17212439070e-5 | 2.00144 |
| 128 | 4096 | 2.58541870065e-5 | 1.29270935042e-5 | 2.00036 |
| 256 | 16384 | 6.46314472103e-6 | 3.23157236442e-6 | 2.00009 |

![Archived convergence plot](plots/convergence.png)

Source: [convergence CSV](results/convergence.csv). The nearly fourfold reduction of error upon halving the grid spacing agrees with second-order convergence. The archived [instability comparison](plots/instability_comparison.png) separately contrasts stable `r=0.25` with unsafe `r=0.2625` in the dedicated demonstration; the production solver never runs the unstable configuration.

Existing tests verify bit-identical serial and parallel field files on the tested x86-64 systems. Representative evidence:

| Campaign | Recorded evidence |
| --- | --- |
| Strips | [48 automated cases](tests/strips_test_results.txt), [edge cases](tests/strips_edge_test_results.txt), [distributed checks](tests/distributed_test_results.txt) |
| Cartesian blocks | [Comprehensive local checks](tests/blocks_full_results.txt), [distributed checks](tests/blocks_distributed_results.txt), [edge cases](tests/blocks_edge_results.txt), [topology](tests/block_topology_results.txt), [ghost cells](tests/block_halo_results.txt), [invalid grids](tests/blocks_invalid_grid_results.txt) |
| Halo modes | [Local evidence](tests/halo_modes_local_results.txt), [distributed evidence](tests/halo_modes_distributed_results.txt); 189 reported checks across the original campaign |
| All-cloud verification | [Initial smoke/regression evidence](results/verification/cloud_initial/), [post-restart evidence](results/verification/cloud_post_restart/); 116 distributed comparisons across these stages |
| Shared-memory transport | [Correctness evidence](results/verification/cloud_shared_memory_correctness/); 18 additional distributed comparisons |

Some earlier verification campaigns overlap; their counts should not be added as unique tests. The evidence includes uneven and thin subdomains, physical boundaries, `--T`, topology, invalid configurations, and all supported halo modes. Bitwise equality is established for the recorded tests, not claimed for arbitrary hardware/compiler combinations.

The small local comparison in Section 4 is a portable serial/strips/blocks example. `bash tests/check_strips.sh` runs the original 48-case local strips suite on a suitable machine. Other scripts in `tests/` can require specific historical source revisions, build paths or distributed setup; review their guards before running. Execute them only in a disposable reproduction checkout, not on the frozen evidence checkout.

## 6. Performance methodology and results

The formal baseline uses Case 2, `r=0.24`, 500 time steps, no field output, and three repetitions per configuration. Original strong scaling varies `N=512,2048,8192`, `P=1..10`, both decompositions and both placement policies. The cloud extension focuses on `P=1,4,8,10`. Weak scaling uses approximately constant interior work per rank with `N=1+round(1024*sqrt(P))`. Fixed-step results do not correspond to a fixed physical final time across grid sizes.

| Campaign | Original | Cloud | Total |
| --- | ---: | ---: | ---: |
| Network size/sweep observations | 396 | 396 | 792 |
| Serial calibration executions | 45 | 45 | 90 |
| Strong scaling executions | 360 | 144 | 504 |
| Weak scaling executions | 120 | 48 | 168 |
| Halo mode executions | 108 | 108 | 216 |
| Transport executions | 0 | 84 | 84 |
| Contention executions | 0 | 102 | 102 |
| **Total** | **1029** | **927** | **1956** |

The total counts performance observations and solver executions, not 1956 individual solver launches. Network rows are message-size/sweep values; the 102 contention jobs form 48 batches. Correctness checks are excluded from this total.

Strong speedup is `S(P)=T_serial/T_P` and efficiency is `S(P)/P`, using the true serial reference on the corresponding architecture. Weak efficiency uses the matching MPI-P1 reference. Runtime is the median of three repetitions; spread is `(max-min)/median`, not a confidence interval. The independent maxima `t_comp` and `t_comm` are not additive; use the matching slowest-rank values from the same median-runtime repetition for timing breakdowns.

### Original mandatory study: best distributed baseline at each tested grid

| N | P / placement / decomposition | Serial (s) | Measured median (s) | Measured speedup | Predicted speedup | Communication share of median run |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 8 / slot / strips | 0.07124 | 28.74502 | 0.00248x | 0.00242x | 99.74% |
| 2048 | 9 / slot / strips | 2.20169 | 29.40834 | 0.07486x | 0.0724x | 96.56% |
| 8192 | 10 / slot / blocks | 36.30704 | 35.86667 | 1.01228x | 0.9724x | 66.93% |

Source: [original baseline analysis](results/analysis/baseline/README.md) and [crossover data](results/analysis/baseline/distributed_crossover.csv). The largest tested grid exhibits a marginal distributed median advantage over serial, with overlapping observed ranges; the exact crossover is not established. The best local MPI result remains faster than distributed baseline for every tested N. For the required strips-versus-blocks comparisons at P=4,8 and all three N, see the [comparison table](results/analysis/baseline/strip_block_comparison.csv) (model winner agreement 7/12).

![Original N8192 strong scaling and predictions](plots/performance_baseline/strong_8192_model_overlay.png)

### Cloud extension and optimization

For `N=8192, P=10, slot, blocks`, baseline runtime falls from 35.86667 s in the original cluster to 15.02061 s on the all-cloud cluster, with cloud speedup approximately 4.68x against its own serial reference. The median-run communication share falls from 66.93% to 18.46%. The master CPU is different, so this is an architecture comparison, not an isolated network treatment.

- Original overlap campaign: maximum gain 10.715x at N=8192/P=8/node/blocks relative to blocking in that campaign.
- Cloud halo campaign: maximum gain 1.658x at N=2048/P=4/node/blocks; overlap improves 11 of 12 configurations and is fastest in 9 of 12.
- Fastest recorded cloud N=8192 median across the controlled transport study: approximately 12.969 s (P=10/slot/blocks, TCP overlap).
- Resource contention: maximum measured job slowdown factor 1.760827 at N=1024 with four concurrent jobs on the cloud master. Independent serial jobs approximate, but do not exactly reproduce, MPI rank contention.

See [cloud strong scaling](results/analysis/cloud_strong_scaling/), [cloud weak scaling](results/analysis/cloud_weak_scaling/), [halo modes](results/analysis/cloud_halo_modes/), [transport](results/analysis/cloud_transport/) and [contention](results/analysis/cloud_contention/) for all configurations, medians, ranges and comparisons. Shared-memory transport is evaluated as a separate controlled treatment; it is not silently enabled for the historical TCP baseline.

### Theoretical model

For K steps, the original estimate is `T_pred = K * max_q(gamma_q(N)*nx_q*ny_q + C_q)` where `gamma` is a calibrated serial time per update and `C_q` is the modeled halo exchange time. In the blocking model, each communicating axis contributes twice the maximum opposing-neighbor message cost (`t_s + bytes*t_w`). Strips exchange full rows; blocks exchange local edge lengths. The estimate uses actual rank placement and per-pair coefficients, not a uniform cluster assumption.

M1 multiplies each rank's compute term by a machine/concurrency-specific contention factor; M2 interpolates that factor using the equivalent square subdomain size, clamping outside the measured range. Communication terms remain unchanged. Neither refinement is fitted to the measured strong-scaling runtimes themselves.

| Cloud matched strong configurations (48) | Mean absolute relative error |
| --- | ---: |
| M0: initial model | 40.52% |
| M1: contention-adjusted | 29.69% |
| M2: size-dependent contention | 29.56% |

Both refinements improve 33 of 48 configurations, with 15 unchanged and none worse. Underprediction remains; the improvement supports a role for contention without proving a single causal mechanism. Scheduling, synchronization, MPI progress, network variability, cache behavior and bandwidth sharing remain limitations. See [model comparison](results/analysis/cloud_contention/model_comparison.csv) and [error summary](results/analysis/cloud_contention/model_error_summary.csv).

The original hypothetical 1 µs startup scenario holds bandwidth, computation rates and mapping fixed: best predicted distributed speedups are 0.720x, 2.913x and 4.536x at N=512, 2048 and 8192, respectively. This is a sensitivity analysis, not a measured hardware result. Prefer local execution on high-latency links for small problems, minimize expensive inter-node boundaries and measure actual link conditions before distributing.

## 7. Repository layout and evidence

```text
src/                      Solver and MPI decomposition implementations
experiments/              Separate unsafe numerical demonstration
scripts/                  Calibration, benchmark, prediction and analysis scripts
tests/                    Verification scripts, source and recorded outputs
results/raw/              Original and cloud observations and logs
results/predictions/      Original theoretical predictions
results/predictions_cloud/ Cloud theoretical predictions
results/analysis/         Derived reports, tables and plots
results/verification/     Recorded verification logs and checksum manifests
plots/                    Convergence, instability and original performance plots
hello.cpp                 MPI rank/host connectivity utility
pingpong.cpp              Two-rank latency/bandwidth calibration
hosts.example             Hostfile template
CMakeLists.txt            Solver build configuration
```

Final academic documents, mathematical solutions and verbatim LLM logs are separate submission deliverables, to be added after review. No claim is made here that they are already tracked or complete.

### Recorded scripts and their purpose

All paths are relative to the repository root. Historical benchmark scripts are retained to document the precise methodology. They can enforce hostname, source revision, executable checksums, absolute paths and output-directory constraints. **Do not run them against the frozen dataset.** For a full reproduction, use a separate checkout and a separately configured cluster, inspect each script's guards and output locations, and record any intentional environment differences. The original benchmark scripts belong to the laptop architecture; cloud scripts belong to the cloud master except per-host serial calibration. Never bypass a provenance guard merely to make a command run.

| Campaign | Original script(s) | Cloud script(s) |
| --- | --- | --- |
| Network | `benchmark_network.py` | `benchmark_network_cloud.py` |
| Serial | `benchmark_serial.py --machine ROLE --source-commit SHA` | `benchmark_serial_cloud.py --machine ROLE --source-commit SHA` |
| Strong | `benchmark_strong.py --N 512 2048 8192 --P 1 2 3 4 5 6 7 8 9 10` | `benchmark_strong_cloud.py --N 512 2048 8192 --P 1 4 8 10` |
| Weak | `benchmark_weak.py --rep 1 2 3 --P 1 2 3 4 5 6 7 8 9 10` | `benchmark_weak_cloud.py --rep 1 2 3 --P 1 4 8 10` |
| Predictions | `predict_performance.py` | `predict_performance_cloud.py` |
| Halo modes | `benchmark_halo_modes.py --source-commit SHA` | `benchmark_halo_modes_cloud.py --source-commit SHA` |
| Transport | — | `benchmark_transport_cloud.py --source-commit SHA` |
| Contention | — | `benchmark_contention_cloud.py` |

Invoke Python scripts as `python3 scripts/<script and arguments>`. `ROLE` is `master`, `worker1` or `worker2`; `SHA` is the actual verified source revision of the respective build, not the final analysis checkpoint. Historical baseline solver source is `72f7586`; optimized source is `59e7523` (same C++ solver as `2f6d896`). Exact experiment metadata takes precedence over this summary. Some scripts support `--pilot`; a pilot is a new execution, not a way to verify old evidence. The table documents invocation shapes, not a request to rerun completed work.

### Offline evidence verification and analysis

From the full frozen checkout, verify archived cloud checksums without launching MPI:

```bash
for study in cloud_strong_scaling cloud_weak_scaling cloud_halo_modes cloud_transport cloud_contention; do
  sha256sum -c "results/verification/$study/sha256.txt" || exit 1
  sha256sum -c "results/analysis/$study/input-sha256.txt" || exit 1
done
sha256sum -c results/verification/cloud_shared_memory_correctness/sha256.txt
```

Run checksum commands from the root. The predictions input manifest additionally refers to the untracked historical `hosts.cloud`; its exact original contents are needed for that manifest. The verification above checks committed evidence, not current cluster availability or an independent repeat of the solver experiments.

To reproduce derived analyses, create a disposable checkout of `f403478`, activate the Python environment, and inspect the output-directory behavior of each script before invocation. Scripts may overwrite derived outputs or reject an existing output directory; retain the frozen originals. The original baseline analysis can be reproduced with:

```bash
python3 scripts/analyze_performance.py
```

Other analysis/plotting entry points include `analyze_network.py DIRECTORY`, `compare_network_architectures.py ORIGINAL_DIRECTORY CLOUD_DIRECTORY OUTPUT_DIRECTORY`, `analyze_serial_cloud.py`, `analyze_strong_cloud.py`, `analyze_weak_cloud.py`, `analyze_halo_modes.py`, `analyze_halo_modes_cloud.py`, `analyze_transport_cloud.py`, `analyze_contention_cloud.py`, and `instability_plot.py`. The convergence script (`convergence.py`) is different: it executes the solver to regenerate the convergence evidence. The archived plots and CSVs can be viewed without executing any script.

## 8. Submission and limitations

This project is coursework in parallel programming. The original assignment and numerical background notes are the primary requirements for the scientific implementation and deliverables. The original setup uses WSL2 rather than a conventional standalone master VM; its measured architecture is described as it was actually used. The all-cloud experiment is an extension, not a retroactive replacement. No formal course grade or instructor approval is asserted here.

Pending documentation includes the academic report, short summary, three-slide presentation, team identification/contributions, complete LLM interaction logs (including unused suggestions and available agentic transcripts), and final demonstration/submission checks. CUDA is deferred. Keep access to infrastructure details and private transcripts restricted to authorized recipients; do not commit credentials, keys, tokens or unrelated private conversations.


## CUDA extension

See [CUDA results and reproducibility](CUDA_RESULTS.md).
