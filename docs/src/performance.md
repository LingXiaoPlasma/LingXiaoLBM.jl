# Computational Performance & Roof-Line Audit

Because standard explicit pull-stream-collide LBM performs low arithmetic intensity per lattice cell relative to memory traffic, kernel throughput is governed primarily by DRAM bandwidth utilization and buffer traffic per lattice update (**Bytes/LU**). All baseline measurements below were recorded with `benchmark/` on an Intel Core Ultra (`arrowlake-s`), NVIDIA GeForce RTX 5070 (`672.0 GB/s` theoretical peak DRAM bandwidth), and Microsoft MPI on Windows 11 / Julia `v1.13.3`.

## 1. Roof-Line Memory Traffic Model (`Float32` / `Float64`)

An ideal single-pass double-buffered update reads and writes every active population buffer once ($2 \times Q_{\text{total}} \times \text{sizeof}(FT)$ bytes/cell):

| 3D3C Configuration | Populations ($Q_{\text{total}}$) | Ideal Bytes/LU (`Float32` / `Float64`) |
| :--- | :---: | :---: |
| Isothermal Hydro (`D3Q19`) | $19$ | $152\text{ B} / 304\text{ B}$ |
| Isothermal MHD (`D3Q19` + `D3Q7×3`) | $19 + 21 = 40$ | $320\text{ B} / 640\text{ B}$ |
| Compressible MHD + GLM (`D3Q27×2` + `D3Q7×4`) | $54 + 28 = 82$ | $656\text{ B} / 1312\text{ B}$ |

## 2. Host CPU Throughput & Thread Scaling (`benchmark/cpu_kernels.jl`)

Measured in `Float64` with **`0 B` heap allocations** across all `Polyester` configurations:

| Case (`Float64`, `Polyester`) | 1 Thread (MLUPS) | 4 Threads (MLUPS) | 4T Speedup | Eff. Bandwidth (1T / 4T) |
| :--- | :---: | :---: | :---: | :---: |
| `1D1C HRR (N = 16384)` | $24.85$ | $94.43$ | $3.80\times$ | $1.19 / 4.53\text{ GB/s}$ |
| `1D3C MHD HRR (N = 16384)` | $9.87$ | $42.85$ | $4.34\times$ | $2.84 / 12.34\text{ GB/s}$ |
| `2D2C HRR (256 × 256)` | $5.46$ | $21.15$ | $3.87\times$ | $0.79 / 3.05\text{ GB/s}$ |
| `2D3C MHD HRR (256 × 256)` | $3.16$ | $12.04$ | $3.81\times$ | $1.47 / 5.59\text{ GB/s}$ |
| `3D3C Iso Hydro D3Q19 BGK (48³)` | $3.76$ | $14.77$ | $3.93\times$ | $1.14 / 4.49\text{ GB/s}$ |
| `3D3C Iso MHD D3Q19+Q7×3 (48³)` | $2.08$ | $10.20$ | $4.90\times$ | $1.33 / 6.53\text{ GB/s}$ |
| `3D3C Comp Hydro D3Q27×2 HRR (48³)` | $0.48$ | $1.82$ | $3.79\times$ | $0.41 / 1.57\text{ GB/s}$ |
| `3D3C Comp MHD+GLM D3Q27×2+Q7×4 (48³)` | $0.41$ | $1.57$ | $3.83\times$ | $0.54 / 2.06\text{ GB/s}$ |

Collision operator comparison at `2D2C 256 × 256` (`1T` / `4T` MLUPS): `BGK` $13.60 / 57.87$, `TRT` $13.63 / 39.74$, `MRT` $11.44 / 37.70$, `HRR` $5.46 / 20.63$.

## 3. GPU Speedup & Multi-Pass Roof-Line (`benchmark/gpu_kernels.jl`)

Measured on NVIDIA GeForce RTX 5070 (`N = 96 × 96 × 96` vs `48³` CPU 4-thread reference on host, `CUDA.allowscalar(false)`):

| 3D3C Physics (`N = 96³`) | `Float32` MLUPS (Speedup vs CPU 4T) | `Float64` MLUPS (Speedup vs CPU 4T) | `Float32` GB/s (Ideal / Multi-pass) |
| :--- | :---: | :---: | :---: |
| Isothermal Hydro (`D3Q19 BGK`) | $1732.43$ ($22.6\times$) | $396.52$ ($6.3\times$) | $263.3\text{ GB/s}$ ($39.2\%$ peak) |
| Isothermal Hydro (`D3Q19 HRR`) | $876.26$ ($52.0\times$) | $119.53$ ($8.2\times$) | $133.2\text{ GB/s}$ ($19.8\%$ peak) |
| Isothermal MHD (`D3Q19+Q7×3 BGK`) | $521.06$ ($12.0\times$) | $254.80$ ($7.7\times$) | $166.7\text{ GB/s}$ ($24.8\%$ peak) |
| Compressible MHD+GLM (`D3Q27×2+Q7×4`) | $151.86$ ($41.4\times$) | $27.02$ ($7.8\times$) | $99.6 / 168.9\text{ GB/s}$ |

Production CUDA kernels use warp-coalesced `KernelAbstractions` workgroups, compact `Int8` device `VelocitySet` descriptors, zero intra-step host-device synchronizations, fused single-pass isothermal HRR with register finite-difference gradients, streaming compressible pull and split collision kernels (`0 B` local-memory spills and `0` device-call branches), and split `Float64` MHD kernels.

## 4. Distributed MS-MPI Scaling (`benchmark/mpi_scaling.jl`)

Measured under `mpiexec -n 1/2/4` running full `CompMHD+GLM`:

| Scaling Mode (`CompMHD+GLM`) | `n = 1` MLUPS | `n = 2` MLUPS (Eff. / Halo%) | `n = 4` MLUPS (Eff. / Halo%) |
| :--- | :---: | :---: | :---: |
| Strong `2D2C (256 × 256)` | $2.17$ | $4.30$ ($102.4\%$ / $4.82\%$) | $7.99$ ($93.6\%$ / $7.66\%$) |
| Strong `3D3C (48 × 32 × 32)` | $0.56$ | $1.05$ ($94.0\%$ / $6.73\%$) | $1.97$ ($86.5\%$ / $10.23\%$) |
| Weak `2D2C (128² / rank)` | $2.21$ | $4.11$ ($89.8\%$ / $5.57\%$) | $7.66$ ($89.8\%$ / $8.02\%$) |
| Weak `3D3C (24³ / rank)` | $0.56$ | $1.08$ ($93.2\%$ / $6.81\%$) | $1.99$ ($89.8\%$ / $9.77\%$) |

![CPU, RTX 5070 GPU, and MS-MPI Scaling Summary](assets/figures/fig_mpi_performance_summary.png)

## 5. Vectorial Boris/Hall, M–I Coupling & Static `2:1` Nested Refinement (`benchmark/nested_mi_benchmarks.jl`)

Measured in `Float64` on the same `arrowlake-s` host (Julia `v1.13.3`) with **`0 B` heap allocations** and **`0` positivity floor hits** across all configurations:

| Single-Level 3D3C Case (`32³`, `Float64`) | 1 Thread (`ms/step` / MLUPS) | 4 Threads (`ms/step` / MLUPS) | 4T Speedup | Alloc (B) |
| :--- | :---: | :---: | :---: | :---: |
| `Vectorial Boris-MHD + GLM` | $29.40$ / $1.11$ | $5.69$ / $5.76$ | $5.17\times$ | `0` |
| `Vectorial Boris + Hall MHD + GLM` | $26.96$ / $1.22$ | $5.67$ / $5.78$ | $4.75\times$ | `0` |
| `Vectorial 30° Dipole + M–I (Corot + Aur)` | $30.86$ / $1.06$ | $6.57$ / $4.99$ | $4.70\times$ | `0` |

| Static `2:1` Nested Refinement Case (`Float64`) | Total Cells | 1T (`ms/coarse step`) | 4T (`ms/coarse step`) | Reflux | Alloc (B) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `2D2C 1-level uniform (64²)` | $4{,}096$ | $1.10$ | $0.32$ | `n/a` | `0` |
| `2D2C 2-level nested (64² + 64²)` | $8{,}192$ | $3.73$ | $1.18$ | `off` | `0` |
| `2D2C 2-level nested (64² + 64²)` | $8{,}192$ | $3.57$ | $1.17$ | `on` | `0` |
| `2D2C 3-level nested (64² × 3)` | $12{,}288$ | $8.26$ | $2.91$ | `on` | `0` |
| `3D3C 1-level M–I (24³)` | $13{,}824$ | $12.89$ | $2.52$ | `n/a` | `0` |
| `3D3C 2-level nested M–I (24³ + 24³)` | $27{,}648$ | $41.78$ | $12.73$ | `off` | `0` |
| `3D3C 2-level nested M–I (24³ + 24³)` | $27{,}648$ | $43.03$ | $12.59$ | `on` | `0` |

Conservative Berger–Colella flux refluxing (`reflux = true`) adds $\le 3\%$ wall-clock overhead on 3D3C nested M–I steps while preserving `0 B` CPU steady-state allocations. Compared to a uniform fine 3D mesh at the same inner resolution ($48^3 = 110{,}592$ cells requiring $2$ fine steps per coarse step, i.e., $8\times$ more fine-grid updates), the 2-level `24³ + 24³` telescopic grid reduces both memory footprint ($4\times$) and compute cost while concentrating resolution around the planetary dipole and inner shell.
