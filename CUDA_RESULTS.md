# CUDA Extension — Final Single-GPU Results

## Environment

- NVIDIA GeForce RTX 4090
- CUDA 13.0
- Double precision (FP64)
- Default thread block: 16 x 16
- FMA disabled for bitwise reproducibility

## Correctness

- Global-memory kernel: 46/46 bitwise checks.
- Shared-memory kernel: 46/46 bitwise checks.
- Second-order convergence verified.
- FMA-enabled arithmetic: 9/9 tolerance checks.

## Performance

Case 2, r=0.24, 500 steps, median of three runs.

| N | CPU (s) | Global GPU (s) | Shared GPU (s) | Global speedup | Shared speedup |
|---:|---:|---:|---:|---:|---:|
| 64 | 0.001599 | 0.001835 | 0.001874 | 0.872x | 0.853x |
| 128 | 0.006753 | 0.001873 | 0.001899 | 3.606x | 3.555x |
| 256 | 0.026462 | 0.002086 | 0.002102 | 12.683x | 12.586x |
| 512 | 0.083794 | 0.003554 | 0.003865 | 23.578x | 21.682x |
| 1024 | 0.393982 | 0.010595 | 0.010887 | 37.186x | 36.187x |
| 2048 | 1.950774 | 0.039485 | 0.040511 | 49.405x | 48.155x |
| 4096 | 7.780170 | 0.171283 | 0.177471 | 45.423x | 43.839x |
| 8192 | 33.855830 | 0.695135 | 0.687234 | 48.704x | 49.264x |

## Hardware microbenchmarks

```text
GPU copy bandwidth: 918.997 GB/s
Measured FP64 microbenchmark: 1083.729 GFLOPS
N=8192 nominal stencil bandwidth: 923.791 GB/s
N=8192 nominal stencil throughput: 346.422 GFLOPS
Nominal bandwidth / copy benchmark: 100.52%
Nominal arithmetic / FP64 benchmark: 31.97%
Best global GPU speedup: 49.405x
PLOTS GENERATED: 3/3
```

## Conclusions

- First tested GPU advantage: N=128.
- The crossover is bracketed by N=64 and N=128.
- Maximum measured global-memory GPU speedup: 49.405x.
- Best N=8192 GPU runtime: 0.687234 seconds.
- Historical matched-workload MPI runtime: 12.969 seconds.
- Historical MPI/GPU runtime ratio: approximately 18.87x.
- Shared-memory tiling did not demonstrate a clear kernel speedup.
- Global memory remains the default implementation.

## Reproduce the global-memory build

```bash
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release \
  -DHEAT_ENABLE_CUDA=ON -DHEAT_CUDA_FMAD=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-gpu -j4
```

## Reproduce the tested shared-memory build

The exact experimental source snapshot is preserved separately.

```bash
cmake -S results/cuda_final/20261129T230459Z/source -B build-gpu-shared \
  -DCMAKE_BUILD_TYPE=Release \
  -DHEAT_ENABLE_CUDA=ON -DHEAT_CUDA_FMAD=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-gpu-shared -j4
```

## Limitations

- GPU timing excludes allocation and certain setup costs.
- MPI comparison uses historical results on different hardware.
- Nominal stencil bandwidth is not measured DRAM traffic.
- FP64 throughput is a synthetic microbenchmark result.
- Multi-GPU MPI and pinned halo transfer studies were not performed.
- GPU bottleneck attribution remains an interpretation, not profiling proof.
