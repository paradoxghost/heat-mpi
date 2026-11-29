# Memory bandwidth characterization — 29 November 2026

Supplementary study for the professor's infrastructure requirement. It does not replace or change the 1,956 frozen network/solver observations at `f4034780c77686b129b33d85b9e268608c7871ac`.

## Provenance and protocol

Raw directory: `results/raw/memory_bandwidth_20261129T193155687311951Z`. Original uploaded tar.gz SHA-256: `e5694e815422bd72931d841295b2f07d7959e6c08f33ae0d2f266f17e03af0df`. All 44 manifest entries and the exact 33-run matrix were independently checked offline; all formal runs and the separate pilot passed numerical validation. No new solver or STREAM executions were performed in the analysis environment.

STREAM v5.10 source (John D. McCalpin and Joe R. Zagar; original license retained) was obtained by the student from https://www.cs.virginia.edu/stream/FTP/Code/stream.c. Source SHA-256 `a52bae5e175bea3f7832112af9c085adab47117f7d2ce219165379849231692b`. These are local measurements based on STREAM v5.10, not certified or submitted STREAM results. Each run used three 40,000,000-element double arrays, 960 MB total (915.5 MiB), 20 iterations per kernel, GCC 13.3, `-O3 -march=native -fopenmp`, `OMP_DYNAMIC=false`, `OMP_PROC_BIND=spread`, `OMP_PLACES=threads`. Per-node build hashes and environments are preserved. Actual physical cache topology and placement are not independently verified inside the guests. Machines were run sequentially by the recorded orchestration; uncontrolled background activity is possible. Each configuration was repeated three times. The pilot is excluded. Median of each run's best rate (first iteration excluded by STREAM) is reported; min/max describe variation among three runs, not confidence intervals. MB/s and GB/s use decimal units.

## Findings

| Node | Threads | Copy GB/s | Triad GB/s | Triad gain vs 1 thread |
|---|---:|---:|---:|---:|
| Vito | 4 | 41.60 | 38.35 | 1.78x |
| heat-master | 4 | 19.44 | 20.81 | 1.82x |
| heat-worker-1 | 2 | 10.70 | 12.50 | 1.10x |
| heat-worker-2 | 4 | 21.16 | 24.64 | 2.04x |

On the cloud master, Triad rises from 20.73 to 20.81 GB/s between two and four threads; on worker 2 it rises from 23.48 to 24.64 GB/s. Worker 1 obtains only about 10% Triad gain from its second logical CPU. This is consistent with diminishing resource scaling and the earlier independent serial-job contention experiment, not proof of a single cause. OpenMP streaming kernels and concurrent serial stencil jobs are different workloads; SMT, VM scheduling, cache behavior and shared bandwidth may all contribute.

## Step-time estimate

For a large grid with effective reuse, nominal minimum traffic is 16 bytes per interior update (one read and one write), ignoring write-allocate traffic, boundary operations and synchronization. With measured Copy rate B in GB/s, the optimistic memory-throughput proxy is `T_step = 16*(N-1)^2/(B*1e9)` seconds. At N=8192, configured-slot estimates are 25.81, 55.23, 100.34 and 50.73 ms for Vito, master, worker 1 and worker 2 respectively. Single-thread estimates are 32.08, 107.27, 111.29 and 105.02 ms. Corresponding historical single-thread serial medians (original Vito, cloud other nodes) are 72.61, 140.56, 133.22 and 121.16 ms. This comparison uses different measurement dates and different kernels; it is a heuristic, not a guaranteed lower bound. Small grids can reside in cache and can beat the DRAM-based proxy; Copy is not measured stencil traffic. Thread counts are configured MPI slot budgets, not absolute hardware maxima. No GPU memory bandwidth measurement was made.

The existing blocking MPI model and observed baseline strong-scaling data show communication dominance for the best distributed configuration at all three tested sizes in the original WAN architecture (measured communication fractions 99.74%, 96.56%, 66.93%). In the cloud extension the corresponding fractions are 85.84%, 56.25%, 18.46%; the large case is computation dominated. Fractions use computation and communication from the slowest rank of the median-runtime repetition, not independent maxima. Predictions use the frozen M0 model; this STREAM characterization does not refit M0/M1/M2. Crossover versus serial and versus best local MPI are separate comparisons. The original best distributed baseline only narrowly beats serial at N=8192 and does not beat best local MPI at the tested sizes. The cloud best distributed baseline beats serial at N=2048 and narrowly beats the best tested local MPI median at N=2048 (3.851 vs 3.904 ms), with a clearer advantage at N=8192 (30.041 vs 66.126 ms); this does not establish a precise crossover threshold or statistical significance.

## Reproduce offline

From the repository root (requires Python 3.10+ and matplotlib; no MPI or cloud access required):

```bash
python3 scripts/analyze_memory_bandwidth.py --repo . \
  --raw results/raw/memory_bandwidth_20261129T193155687311951Z \
  --out /tmp/heat-memory-analysis-new
```

Use a fresh empty output directory. The script validates the raw manifest, parses runs, cross-checks reported bandwidth against rounded minimum times, and reads historical frozen CSVs. It generates seven CSVs, three PNGs and an input checksum record. Compare generated CSVs to the committed tables; PNG bytes may vary across matplotlib versions. `input_SHA256SUMS.txt` identifies the historical inputs and raw manifest used (the `raw/` label denotes the supplied raw directory). `baseline_bottleneck_comparison.csv` selects the lowest median-runtime configuration per architecture, N and scope and reports the model prediction for that same configuration (not the independently best predicted configuration). `contention_comparison.csv` is descriptive, not a regression or causal test.

The original run script and per-node evidence are stored alongside the STREAM source. No rerun is required for the academic presentation. For new live runs, use a separate directory and the documented protocol rather than overwriting this evidence.
