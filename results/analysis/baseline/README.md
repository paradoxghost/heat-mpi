# Mandatory baseline performance analysis

Source archive: `heat-mpi-performance.zip`, Git commit `e6b439ad631b3c35addebf92ced28394ab4f38f0`. Analysis performed offline; no MPI runs, raw-data edits, or solver changes.

## Reproduce

From the repository root, with Python 3, pandas, NumPy and Matplotlib installed:

```bash
python3 scripts/analyze_performance.py
```

The script independently checks experiment keys, counts, runtime fields, weak workload, log presence, serial medians and network sweep sizes, and reproduces all 120 original analytical predictions. It does not independently re-parse every raw MPI log or refit the six network coefficients; those are the previously validated inputs. Derived tables are in `results/analysis/baseline/`; 37 figures are in `plots/performance_baseline/`. Original inputs are read-only. Run with `--root /path/to/heat-mpi` if needed. Min/max error bars show three-repetition spread, not confidence intervals. Speedup bounds use a fixed reference median. Communication share is the median of per-run shares; stacked timing breakdowns use the actual median-runtime repetition so components are additive.

## Results

All 45 serial, 396 network, 360 strong and 120 weak measurements were present. Strong and weak solver-loop time totals are 16580.257 s and 3372.405 s respectively. Each strong configuration has three repeats, as does each weak configuration. Weak average work per rank varies by at most 0.04286% from 1,048,576 interior nodes.

Strong speedup uses the master serial median at the same N, S=Tserial/TP; E=S/P. The tables also retain same-decomposition/placement MPI-P1 speedup. Weak efficiency uses each placement/decomposition's MPI-P1 median divided by its TP. Fixed 500 steps intentionally do not represent the same physical final time at different N.

| N | Best local median (s) | P / method | Best distributed median (s) | P / method | Serial (s) |
|---:|---:|---|---:|---|---:|
|512|0.044319|3 slot blocks|28.745017|8 slot strips|0.071240366|
|2048|1.134969|4 slot blocks|29.408344|9 slot strips|2.20169|
|8192|18.928556|4 slot blocks|35.866666|10 slot blocks|36.30704|

The only distributed median faster than the master serial reference is N=8192/P=10/slot/blocks (1.01228x). Its runtime range [35.577644,36.256059] s overlaps the serial range [35.230547,36.679528] s, so this is a marginal observed crossover, not a statistically established gain. No node-placement distributed configuration beat serial. Local blocks remain considerably faster than all distributed configurations at every measured grid size.

The prescribed P=4,8 comparisons are in `strip_block_comparison.csv`. Model winner agreement: 7/12. Node strips beat node blocks at each required comparison; at P=4 slot blocks beat strips for all sizes. At P=8 slot strips beat blocks for N=512/2048 by small median differences, while blocks beat strips substantially for N=8192. Do not equate a small median difference with a reliable winner.

Weak scaling: at P=10 node strips/blocks take 31.825/59.383 s, compared with slot strips/blocks at 30.643/30.902 s. Corresponding efficiencies are 1.91%/0.67% and 1.91%/1.32%. Communication accounts for approximately 92–96% of median time shares at P=10. Slot placement incurs a major jump at P=5 as ranks first leave the four-slot master. Single-rank variations are retained; they may reflect CPU scheduling/cache/thermal effects but are not diagnosed by the available measurements.

## Model and interpretation

Original model: K times max across ranks of (measured seconds per interior update times local nodes + modeled halo costs). For strips the communication term is twice the maximum of the two vertical neighbor-message costs; blocks add the analogous horizontal term. Each message cost is ts + bytes*tw. Original predictions are reproduced exactly within numerical tolerance. Model errors use |predicted-measured|/measured; signed errors are (predicted-measured)/measured. The model does not include bandwidth contention, scheduling and synchronization cascades, cache changes, or MPI protocol thresholds.

| N | Local MAPE | Distributed MAPE | Distributed median absolute error |
|---:|---:|---:|---:|
|512|37.32%|4.56%|1.33%|
|2048|28.30%|5.32%|1.97%|
|8192|27.48%|50.71%|57.12%|

Overall MAPE 22.91%. For N=8192/P=4/node, the median-run blocks computation is 17.953 s and halo/waiting time is 164.915 s; predicted total 77.940 s vs measured 182.868 s. Strips measured 106.369 s vs predicted 48.644 s. Large halo messages, protocol transitions, contention, blocking dependencies and hardware imbalance are plausible contributors, not separately measured causal effects. The N=512 and 2048 node/P=9/blocks cases are substantial overprediction exceptions; the rest of the low-grid distributed model is typically close. Local scaling is overoptimistic in many cases because per-rank single-process compute coefficients do not capture concurrent bandwidth contention.

Original model predicts no distributed median crossover in the tested sizes: its best distributed N=8192 case is 37.339 s (P=10 slot blocks) versus 36.307 s serial. Measured median 35.867 s is close to that prediction but on the other side of the threshold. The experiment does not establish a precise continuous crossover N.

Hypothetical 1-microsecond scenario: replace every pair's startup latency with 1 us, hold original measured per-byte coefficients, processor rates, mappings and decomposition model fixed. Best modeled distributed results are 0.098894 s (N=512, P=10 slot blocks), 0.755714 s (N=2048, P=9 node blocks) and 8.004342 s (N=8192, P=10 slot blocks), or 0.720x, 2.913x and 4.536x. This sensitivity analysis is not a prediction of a particular commercial cluster or the planned Frankfurt cloud master; a real interconnect also changes bandwidth and contention. It suggests that reduced startup cost can move the crossover to smaller tested grids, with bandwidth still limiting the smallest workload.

## Advice and next work

Prefer local parallelism for the tested plate sizes on the current WAN; use slot placement to minimize long-distance halo traffic; benchmark actual link conditions before distributing, and avoid extrapolating the small-grid model to large messages without validation. Preserve the mandatory baseline and evaluate changes separately. Nonblocking overlap, transport and placement improvements and a fully cloud-based three-machine comparison remain future experiments; no extension result is claimed here. New master's serial and network baselines are required to distinguish CPU and network effects. Report actual physical link type and team contributions from student records, not inferred from benchmark timings.
