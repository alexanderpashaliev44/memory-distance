<h1><img src="./assets/icon.png" alt="memory-distance icon" width="40" align="absmiddle" /> <code>memory-distance</code> — Universal GPU Memory-Hierarchy &amp; Roofline Profiler</h1>

A zero-hardcoding GPU microbenchmark suite that measures dependent pointer-chasing latency, automatic cache/TLB cliff boundaries, sustained bandwidth, and empirical roofline ceilings across **any DirectX 11 (`cs_5_0`) GPU** (`NVIDIA Fermi → Blackwell`, `AMD GCN → RDNA4`, `Intel HD/UHD/Iris/Arc`).

**Execution Backend:** Native Windows DirectCompute (`D3D11` Compute Shaders `cs_5_0`) via `ctypes` + Self-Validating GPU Hardware Timestamps (`D3D11_QUERY_TIMESTAMP` / two-point differential `D3D11_QUERY_EVENT`)  
**Dynamic Spec Discovery:** Auto-enumerates all DXGI adapters (`--list`, `--gpu <idx>`), queries live silicon topology via `nvcuda.dll` when running on NVIDIA (zero CUDA Toolkit needed), or anchors against empirical FMA / STREAM asymptotes on AMD & Intel GPUs.

---

## Core Thesis

> *"Memory proximity buys BANDWIDTH and ENERGY-PER-BIT; parallelism hides LATENCY."*

---

## What `memory-distance` v2.0 Does

1. **Zero-Hardcoding Multi-GPU Discovery & Dynamic Scaling:** Automatically picks the discrete hardware GPU (bypassing software WARP adapters and low-VRAM laptop iGPUs by default) and scales pointer-chasing & STREAM working sets dynamically with physical VRAM (`up to 256 MB+` so modern `32–96 MB` L2 / Infinity Cache GPUs spill cleanly into off-chip GDDR6).
2. **Latency Ladder & Automatic Cache-Cliff Detection:** Sends a single thread through a cache-line-jumping Hamiltonian pointer ring (`p = buf[p]`) and runs step-change detection to auto-discover **Registers** $\rightarrow$ **On-Chip Shared SRAM** $\rightarrow$ **L1 Cache** $\rightarrow$ **L2 / LLC** $\rightarrow$ **TLB Reach** $\rightarrow$ **Off-Chip VRAM**.
3. **Bandwidth Ladder (STREAM Triad & PCIe):** Measures sustained bandwidth (`GB/s`) across Shared SRAM, auto-sized On-Die Cache, Off-Chip VRAM, and PCIe Host$\leftrightarrow$GPU staging transfers.
4. **Empirical Distance-Roofline & Multi-GPU Overlay (`--compare`):** Sweeps Arithmetic Intensity (`0.38` to `64.12 FLOP/Byte`), exports [`gpu_profile.json`](./gpu_profile.json), [`memory_distance.xlsx`](./memory_distance.xlsx), and auto-scaled vector SVGs ([`./charts/*.svg`](./charts/)), and overlays multiple GPUs via `memory-distance --compare a.json b.json`.

---

## Sample Live Silicon Verification (`NVIDIA Quadro 2000`, `GF106` `sm_21` — Auto-Probed)

Probed dynamically via DXGI + `nvcuda.dll` (`4 SMs × 48 cores = 192 cores @ 1.251 GHz`, `256 KB L2`, `128-bit GDDR5`, `480.4 GFLOPS` / `41.73 GB/s` driver spec peaks):

### 1. Pointer-Chasing Latency Ladder & Auto-Detected Cliffs

<p align="center">
  <img src="./charts/latency_ladder.svg" alt="Pointer-Chasing Latency Ladder" width="85%" />
</p>

| Auto-Detected Tier / Regime | Footprint | `MEASURED` GPU Latency | `MEASURED` Cycles (`@1.251 GHz`) |
| :--- | :--- | :---: | :---: |
| **GPU Register / ALU** | Scalar Registers | **14.00 ns** | 17.5 cyc |
| **GPU Shared SRAM** | `16 KB` (`groupshared`) | **40.56 ns** | 50.7 cyc |
| **L1 Cache (`<= 48 KB`)** | `4 KB – 48 KB` | **54.26 – 55.84 ns** | 67.9 – 69.9 cyc |
| **L2 Cache (`<= 256 KB`)** | `64 KB – 256 KB` | **85.89 – 261.97 ns** | 107.4 – 327.7 cyc |
| **VRAM (`TLB Reach <= 1024 KB`)** | `384 KB – 1024 KB` | **364.36 – 373.61 ns** | 455.8 – 467.4 cyc |
| **Off-Chip VRAM (`TLB Miss`)** | `2 MB – 64 MB` | **495.49 – 530.81 ns** | 619.9 – 664.0 cyc |

### 2. Memory Proximity Bandwidth Ladder

<p align="center">
  <img src="./charts/bandwidth_ladder.svg" alt="Memory Proximity Bandwidth Ladder" width="85%" />
</p>

| Memory Tier | `MEASURED` Bandwidth | Driver Spec Peak | Efficiency |
| :--- | :---: | :---: | :---: |
| **GPU Shared SRAM (`48 KB/Block`)** | **126.23 GB/s** | 160.13 GB/s | **78.8%** |
| **GPU On-Die Cache (`192 KB WS / ~256 KB`)** | **45.18 GB/s** | 80.10 GB/s | **56.4%** |
| **GPU Off-Chip VRAM (`128-bit`)** | **35.90 GB/s** | 41.73 GB/s | **86.0%** |
| **PCIe Host$\leftrightarrow$GPU Interconnect** | **6.38 GB/s** | 8.00 GB/s | **79.8%** |

### 3. Empirical Distance-Roofline

<p align="center">
  <img src="./charts/roofline_model.svg" alt="Empirical Distance-Roofline" width="85%" />
</p>

| Arithmetic Intensity (`FLOP/Byte`) | `MEASURED` GFLOPS | Driver Roofline | Sustained VRAM BW | Efficiency | Regime |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **0.38** | **13.21** | 15.65 | 35.23 GB/s | 84.4% | Memory-Bound |
| **0.62** | **21.50** | 26.08 | 34.40 GB/s | 82.4% | Memory-Bound |
| **1.12** | **38.78** | 46.95 | 34.47 GB/s | 82.6% | Memory-Bound |
| **4.12** | **143.01** | 172.14 | 34.67 GB/s | 83.1% | Memory-Bound |
| **8.12** | **287.19** | 339.06 | 35.35 GB/s | 84.7% | Memory-Bound |
| **16.12** | **360.68** | 480.38 | 22.37 GB/s | 75.1% | Compute-Bound |
| **64.12** | **384.95** | 480.38 | 6.00 GB/s | **80.1%** | Compute-Bound |

---

## Installation & CLI Usage

```powershell
# Install package & CLI entrypoint
pip install .

# 1. List all detected DXGI GPUs on your machine
memory-distance --list

# 2. Run full memory-hierarchy & roofline profiler (auto-picks discrete GPU, or pass --gpu <idx>)
memory-distance
memory-distance --gpu 0 --out-dir ./my_gpu_run

# 3. Overlay & compare 2+ saved gpu_profile.json fingerprints
memory-distance --compare fermi_q2000.json rtx_profile.json
```

## References

* X. Mei and X. Chu, *"Dissecting GPU Memory Hierarchy through Microbenchmarking,"* IEEE TPDS, 2017.
* M. Horowitz, *"Computing's Energy Problem (and what we can do about it),"* IEEE ISSCC, 2014.
* S. Williams, A. Waterman, and D. Patterson, *"Roofline: An Insightful Visual Performance Model for Multicore Architectures,"* CACM, 2009.
