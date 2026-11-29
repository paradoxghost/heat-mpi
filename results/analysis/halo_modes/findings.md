# Halo optimization analysis: original Lebanon–Frankfurt cluster

Case 2, 500 steps, r=0.24; three repetitions per mode/configuration. The fresh blocking mode is the optimization control. Historical serial is a secondary cross-session reference.

Maximum overlap speedup: 10.7151x (N=8192, P=8, node, blocks); reduction 90.67%.
Fastest N=8192 configuration: 16.008259s, P=10, slot, blocks, overlap; historical serial speedup 2.2680x.
Overlap median faster than blocking in 12/12 configurations; non-overlapping min–max ranges in 9/12.
Nonblocking median faster than blocking in 11/12.
Aggregate measured stepping runtime: 3965.14s; blocking: 2332.60s, nonblocking: 909.84s, overlap: 722.71s.

Interpretation: concurrent exchanges reduce sequential communication dependencies; interior work can hide some waiting. This is consistent with the timings, not a direct MPI trace. Exposed communication includes posting/waiting in overlap mode, not the entire lifetime of requests. It includes synchronization delay and is not a measure of bytes sent or pure network transfer. Median timing components need not sum to median total. Three runs support descriptive comparisons, not formal statistical significance. Hardware, rank placement, and network conditions may change the gains. No new MPI runs were executed by this offline analysis. Recorded binary and source fingerprints were checked for internal consistency only; live binaries/source files were not independently rehashed here.
