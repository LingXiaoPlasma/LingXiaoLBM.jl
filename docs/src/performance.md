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

Measured on NVIDIA GeForce RTX 5070 (`N = 96 × 96 × 96`, `CUDA.allowscalar(false)`):

| 3D3C Physics (`N = 96³`) | `Float32` MLUPS (Speedup vs CPU 4T) | `Float64` MLUPS (Speedup vs CPU 4T) | `Float32` GB/s (Ideal / Multi-pass) |
| :--- | :---: | :---: | :---: |
| Isothermal Hydro (`D3Q19 BGK`) | $58.45$ ($4.5\times$) | $25.08$ ($1.7\times$) | $8.9\text{ GB/s}$ |
| Isothermal MHD (`D3Q19+Q7×3 BGK`) | $34.83$ ($3.9\times$) | $16.98$ ($1.7\times$) | $11.1\text{ GB/s}$ |
| Compressible MHD+GLM (`D3Q27×2+Q7×4`) | $10.83$ ($5.9\times$) | $5.91$ ($3.8\times$) | $7.1 / 16.2\text{ GB/s}$ |

**Diagnostic note:** An isolated single-pass SoA `SlimLat` KA kernel prototype with explicit `workgroupsize = (64, 2, 1)` reaches $256\text{ GB/s}$ on the same RTX 5070 hardware. Current production `KA` kernels prioritize multi-pass generality and register reuse across all `VelocitySet` variants, leaving single-pass kernel specialization and explicit workgroup tuning as high-impact future optimization targets.

## 4. Distributed MS-MPI Scaling (`benchmark/mpi_scaling.jl`)

Measured under `mpiexec -n 1/2/4` running full `CompMHD+GLM`:

| Scaling Mode (`CompMHD+GLM`) | `n = 1` MLUPS | `n = 2` MLUPS (Eff. / Halo%) | `n = 4` MLUPS (Eff. / Halo%) |
| :--- | :---: | :---: | :---: |
| Strong `2D2C (256 × 256)` | $2.17$ | $4.30$ ($102.4\%$ / $4.82\%$) | $7.99$ ($93.6\%$ / $7.66\%$) |
| Strong `3D3C (48 × 32 × 32)` | $0.56$ | $1.05$ ($94.0\%$ / $6.73\%$) | $1.97$ ($86.5\%$ / $10.23\%$) |
| Weak `2D2C (128² / rank)` | $2.21$ | $4.11$ ($89.8\%$ / $5.57\%$) | $7.66$ ($89.8\%$ / $8.02\%$) |
| Weak `3D3C (24³ / rank)` | $0.56$ | $1.08$ ($93.2\%$ / $6.81\%$) | $1.99$ ($89.8\%$ / $9.77\%$) |

![CPU, RTX 5070 GPU, and MS-MPI Scaling Summary](assets/figures/fig_mpi_performance_summary.png)
