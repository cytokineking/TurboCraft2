# Benchmarks, Numerical Parity & Methodology

TurboCraft2 accelerates AlphaFold 2 sequence design and structure validation across NVIDIA CUDA (12 & 13) GPUs and Apple Silicon (Metal) while remaining compatible with the upstream [BindCraft2](https://github.com/PacesaLab/BindCraft2) (`b972681`) workflow, presets, and CLI.

![TurboCraft2 end-to-end throughput and peak GPU memory across NVIDIA GPUs](../.assets/turbocraft2_hero_light.svg)

---

## 1. Multi-Platform Summary

### NVIDIA CUDA 13 (Clean Upstream `b972681` vs. TurboCraft2)

- **Workloads & padding:** Fixed-work design gradient steps use `model_1_multimer_v3` (1 recycle, `dropout=False`, padded gradient lengths `179 / 483 / 643`). Fixed-work 3-recycle validation uses `model_4_multimer_v3` (padded validation lengths `192 / 480 / 640`).
- **Subbatch policy:** All TurboCraft2 CUDA runs executed unchunked (`selected_subbatch_size=None`; automatic unchunked ceiling `1024` on 80–96 GB GPUs and `768` on L40S 48 GB). Upstream BindCraft2 ran with upstream's automatic `subbatch_size="auto"` policy (effective per-shard gradient value not recorded by upstream `RunModel`; upstream automatic validation uses `subbatch_size=256` at padded lengths `480 / 640`).
- **Memory measurement:** For Small, Medium, and Large rows, `Peak GPU VRAM` is JAX's device allocator high-water mark (`peak_bytes_in_use`) read across the benchmark pass (design + validation). The separate `L40S 48GB` `768 aa` capacity test is gradient-only (`model_1_multimer_v3`).
- **Runtime packages:** Across all four CUDA 13 GPUs (`H100 80GB`, `RTX PRO 6000 Blackwell`, `A100 80GB`, `L40S 48GB`), TurboCraft2 virtualenvs ran `jax 0.11.2`, `cuequivariance-jax 0.14.0`, `cuequivariance-ops-cu13 0.14.0`, and `cuequivariance-ops-jax-cu13 0.14.0`, while clean upstream `b972681` virtualenvs installed upstream's pinned `jax 0.11.2`, `cuequivariance-jax 0.11.1`, and `cuequivariance-ops-cu13 0.11.1` (upstream defaults `use_cueq=false`, so cuEquivariance kernels were inactive in the upstream arm).

| GPU (`Arch`, Driver) | Workload (`N`, Grad Pad) | Warm Grad Step | Warm 3-Recycle Val | Warm E2E Cycle (`IL-2R`, Traj/Hr) | Cold+Warm E2E Wall | Peak GPU VRAM |
| --- | --- | --- | --- | --- | --- | --- |
| **H100 80GB HBM3** (`SM 9.0`, `580.178.04`) | Small (`179`, pad `179`) | `344.68 → 238.39 ms` (**`1.45×`**) | `282.66 → 212.74 ms` (**`1.33×`**) | — | — | `1.624 → 1.247 GiB` (**`-23.2%`**) |
| **H100 80GB HBM3** (`SM 9.0`) | Medium (`457`, pad `483`) | `2,321.06 → 1,567.73 ms` (**`1.48×`**) | `1,595.13 → 1,112.37 ms` (**`1.43×`**) | `118.90 → 82.27 s` (**`1.45×`** · **`30.3 → 43.8 /hr`**) | `583.01 → 470.31 s` (`1.24×`) | `9.744 → 6.427 GiB` (**`-34.0%`**) |
| **H100 80GB HBM3** (`SM 9.0`) | Large (`617`, pad `643`) | `4,318.01 → 3,056.33 ms` (**`1.41×`**) | `3,613.40 → 2,199.63 ms` (**`1.64×`**) | — | — | `18.508 → 11.083 GiB` (**`-40.1%`**) |
| **RTX PRO 6000 Blackwell** (`96 GiB`, `SM 12.0`, `580.105.08`) | Small (`179`, pad `179`) | `346.16 → 223.06 ms` (**`1.55×`**) | `318.64 → 199.65 ms` (**`1.60×`**) | `38.91 → 25.96 s` (**`1.50×`** · `92.5 → 138.7 /hr`, `pdl1`) | `315.03 → 262.74 s` (`1.20×`, 3 trajs) | `1.624 → 1.243 GiB` (**`-23.5%`**) |
| **RTX PRO 6000 Blackwell** (`SM 12.0`) | Medium (`457`, pad `483`) | `3,312.08 → 1,789.48 ms` (**`1.85×`**) | `2,110.16 → 1,210.22 ms` (**`1.74×`**) | `166.43 → 92.49 s` (**`1.80×`** · **`21.6 → 38.9 /hr`**) | `547.80 → 381.03 s` (`1.44×`) | `9.630 → 6.383 GiB` (**`-33.7%`**) |
| **RTX PRO 6000 Blackwell** (`SM 12.0`) | Large (`617`, pad `643`) | `6,573.01 → 3,620.49 ms` (**`1.82×`**) | `4,846.05 → 2,464.14 ms` (**`1.97×`**) | — | — | `18.195 → 10.998 GiB` (**`-39.6%`**) |
| **A100 SXM4 80GB** (`SM 8.0`, `580.178.04`) | Small (`179`, pad `179`) | `617.93 → 403.56 ms` (**`1.53×`**) | `530.77 → 370.83 ms` (**`1.43×`**) | — | — | `1.624 → 1.241 GiB` (**`-23.6%`**) |
| **A100 SXM4 80GB** (`SM 8.0`) | Medium (`457`, pad `483`) | `5,152.04 → 2,961.95 ms` (**`1.74×`**) | `3,374.36 → 2,166.63 ms` (**`1.56×`**) | `256.50 → 152.21 s` (**`1.69×`** · **`14.0 → 23.7 /hr`**) | `801.06 → 567.70 s` (`1.41×`) | `9.850 → 6.604 GiB` (**`-33.0%`**) |
| **A100 SXM4 80GB** (`SM 8.0`) | Large (`617`, pad `643`) | `9,061.58 → 5,719.30 ms` (**`1.58×`**) | `7,290.33 → 4,089.13 ms` (**`1.78×`**) | — | — | `18.783 → 11.394 GiB` (**`-39.3%`**) |
| **L40S 48GB** (`SM 8.9`, `580.178.04`) | Small (`179`, pad `179`) | `557.91 → 319.16 ms` (**`1.75×`**) | `472.62 → 286.94 ms` (**`1.65×`**) | — | — | `1.624 → 1.250 GiB` (**`-23.0%`**) |
| **L40S 48GB** (`SM 8.9`) | Medium (`457`, pad `483`) | `6,175.98 → 3,563.64 ms` (**`1.73×`**) | `4,414.88 → 2,673.64 ms` (**`1.65×`**) | `308.03 → 182.05 s` (**`1.69×`** · **`11.7 → 19.8 /hr`**) | `978.27 → 692.92 s` (`1.41×`) | `9.855 → 6.663 GiB` (**`-32.4%`**) |
| **L40S 48GB** (`SM 8.9`) | Large (`617`, pad `643`) | `12,063.38 → 7,038.54 ms` (**`1.71×`**) | `9,278.10 → 5,562.03 ms` (**`1.67×`**) | — | — | `18.889 → 11.499 GiB` (**`-39.1%`**) |
| **L40S 48GB** (`SM 8.9`) | **XL Unchunked (`768`, grad-only)** | **Upstream OOM** (`32.54 GiB` failed) → **`10,628.43 ms`** | — | — | — | **OOM** → **`16.378 GiB`** |

![Per-step AlphaFold 2 design and validation speedups across H100, RTX PRO 6000, A100, and L40S](../.assets/turbocraft2_cuda_scaling_light.svg)

- **768-residue unchunked fit (`L40S 48GB`, `subbatch_size=None`, gradient-only):** Clean upstream `b972681` fails with `JaxRuntimeError: RESOURCE_EXHAUSTED: Out of memory while trying to allocate 32.54GiB with allocator GPU_0_bfc on device 0`. TurboCraft2 completes cleanly unchunked at **`16.378 GiB`** peak VRAM (`10.63 s/step` warm median, `101.71 s` cold grad + first execution).
- **Cold compile + first-call execution across NVIDIA GPUs:** TurboCraft2 reduces cold validation (compile + first call) by **`3.3%–23.2%`** across all sizes (`65.4→63.2 s` A100 Small up to `106.5→81.9 s` L40S Large) and reduces Large cold gradient compile + first call by **`6.4%–14.1%`** (`102.1 → 91.0 s` H100; `72.7 → 62.5 s` Blackwell; `93.3 → 84.6 s` A100; `121.6 → 113.8 s` L40S).
- **CUDA 12 spot check (`RTX PRO 6000 Blackwell`, `jax[cuda12] 0.11.2`, `cueq-cu12 0.14.0`):** Warm grad medians were `236.31 ms` Small (`+5.9%` vs. CUDA 13 `223.06 ms`; val `217.48 ms`; VRAM `1.243 GiB`) and `1,882.22 ms` Medium (`+5.2%` vs. CUDA 13 `1,789.48 ms`; val `1,381.15 ms`; VRAM `6.383 GiB`). No Large CUDA 12 row was captured in that spot check.

### Apple Silicon M5 Max (128 GiB Unified, Metal `metaljax 0.11.9+fbc4`, `caps=0x1f`)

Measured on the same Apple M5 Max and `metaljax 0.11.9+fbc4` build, comparing an archived `fast_kernels=false` baseline (stock portable Metal path, `unchunked_max_len=384`) against current-tree `fast_kernels=true` (M5 NAX Flash Triangle Attention + 1-dispatch Metal LayerNorm + PG4 TriMul + Metal Threefry + `unchunked_max_len=1024`, `selected_subbatch_size=None`). Metal compatibility helpers remain active in both arms, and `Peak Unified Mem` measures allocator peak across the design + validation pass.

![TurboCraft2 Apple Silicon M5 Max Metal step latencies and speedups](../.assets/turbocraft2_apple_silicon_light.svg)

| Workload (`N`, Grad Pad) | Warm Grad Step (`fk=off → fk=on`) | Warm 3-Recycle Val (`fk=off → fk=on`) | Peak Unified Mem | First-Call Cold+Exec (Grad / Val) |
| --- | --- | --- | --- | --- |
| **Small** (`179`, pad `179`) | `2,040.50 → 820.36 ms` (**`2.49×`**) | `1,907.93 → 828.94 ms` (**`2.30×`**) | `3.357 → 4.135 GiB` (`+23.2%`) | `5.59 → 3.95 s` / `3.58 → 2.00 s` |
| **Medium** (`457`, pad `483`) | `31.25 → 7.31 s` (**`4.28×`**) | `18.30 → 6.11 s` (**`2.99×`**) | `12.461 → 12.274 GiB` (`-1.5%`) | `35.00 → 10.43 s` / `20.42 → 7.47 s` |
| **Large** (`617`, pad `643`) | `138.62 → 14.57 s` (**`9.51×`**) | `127.26 → 10.97 s` (**`11.60×`**) | `24.722 → 15.509 GiB` (**`-37.3%`**) | `135.31 → 17.49 s` / `128.83 → 11.90 s` |

*Note:* Medium and Large Metal speedups combine M5 NAX kernels with raising the automatic unchunked ceiling from `384` to `1024` (gated on verified NAX capabilities; M1–M4 Macs without NAX stay at `384`).

---

## 2. Paired End-to-End Campaigns (`--core benchmark`)

Every arm ran in a fresh isolated subprocess (`PYTHONNOUSERSITE=1`, cleared `PYTHONPATH`/`XLA_FLAGS`) with fixed binder lengths (`[70, 70]` for `il2_receptor`, `[64, 64]` for `pdl1`), fixed candidate counts, and relaxed stage/final filter overrides (e.g., confidence minimums set to `0`, clash/error/RMSD ceilings set to `999` or `1.0`, and `min_receptor_chains_contacted_final=null`) so every arm executed identical work with **zero early exits**, **1:1 paired `design_hash` values** (`['ca8567228d3ac731', '4d803e770598bd10']` for `il2_receptor`; `['8cb7eeb7a6330814', 'acc37c2383169b62', '285663107973e0f8']` for `pdl1`), and identical refolded/accepted candidate counts (`4/4` Medium, `12/12` Small).

### Medium E2E (`examples/il2_receptor.json`, `N=457`, pad `483`, 2 trajectories, 2 MPNN candidates/traj)

| GPU | Arm | Cold+Warm Wall (2 trajs) | Warm Design (`Traj 2`) | Warm Repred (`Traj 2`) | Warm Full Cycle (`Traj 2`) | Warm Throughput (`Traj/Hr`) | Warm Speedup vs. Upstream |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **H100 80GB** | Upstream `b972681` | `583.01 s` | `111.29 s` | `4.63 s` | `118.90 s` | `30.28 /hr` | `1.00×` |
| **H100 80GB** | **TurboCraft2 `fk=on`** | **`470.31 s`** (`1.24×`) | **`76.17 s`** (`1.46×`) | **`3.36 s`** (`1.38×`) | **`82.27 s`** | **`43.76 /hr`** | **`1.45×`** |
| **RTX PRO 6000** | Upstream `b972681` | `547.80 s` | `157.04 s` | `5.44 s` | `166.43 s` | `21.63 /hr` | `1.00×` |
| **RTX PRO 6000** | TurboCraft2 `fk=off` | `548.90 s` | `155.23 s` | `5.33 s` | `163.91 s` | `21.96 /hr` | `1.02×` *(baseline parity)* |
| **RTX PRO 6000** | **TurboCraft2 `fk=on`** | **`381.03 s`** (`1.44×`) | **`86.19 s`** (`1.82×`) | **`3.35 s`** (`1.62×`) | **`92.49 s`** | **`38.92 /hr`** | **`1.80×`** (`1.77×` vs. `fk=off`) |
| **A100 80GB** | Upstream `b972681` | `801.06 s` | `244.01 s` | `8.40 s` | `256.50 s` | `14.04 /hr` | `1.00×` |
| **A100 80GB** | **TurboCraft2 `fk=on`** | **`567.70 s`** (`1.41×`) | **`142.96 s`** (`1.71×`) | **`5.66 s`** (`1.48×`) | **`152.21 s`** | **`23.65 /hr`** | **`1.69×`** |
| **L40S 48GB** | Upstream `b972681` | `978.27 s` | `293.45 s` | `10.22 s` | `308.03 s` | `11.69 /hr` | `1.00×` |
| **L40S 48GB** | **TurboCraft2 `fk=on`** | **`692.92 s`** (`1.41×`) | **`171.80 s`** (`1.71×`) | **`6.37 s`** (`1.60×`) | **`182.05 s`** | **`19.77 /hr`** | **`1.69×`** |

### Small E2E (`examples/pdl1.json`, `N=179`, 3 trajectories, 4 MPNN candidates/traj, RTX PRO 6000 Blackwell)

- **Upstream `b972681`:** `315.03 s` cold+warm wall; warm avg (Traj 2+3) `34.08 s` design / `38.91 s` full cycle (`92.5 traj/hr`).
- **TurboCraft2 `fk=off`:** `312.81 s` cold+warm wall; warm avg `33.46 s` design / `38.06 s` full cycle (`1.02×`).
- **TurboCraft2 `fk=on`:** **`262.74 s`** cold+warm wall (`1.20×`); warm avg **`22.34 s`** design (`1.53×`) / **`25.96 s`** full cycle (**`1.50×`**, `138.7 traj/hr`).

---

## 3. Multi-Worker GPU Saturation

Barrier-synchronized multi-worker sweeps (`overlap_fraction >= 0.9992`, shared pre-warmed XLA cache) show that a single TurboCraft2 worker already saturates GPU compute on both Hopper (`132 SMs`) and Blackwell (`188 SMs`) even at Small `N=179`:

| GPU | Workload | Workers (`k`) | Overlap | Aggregate Throughput | Scaling vs. `k=1` | Per-Worker Median Step | Peak VRAM (`nvidia-smi`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **H100 80GB** | Small (`179 aa`, 15 s) | `k=1` | `100.00%` | **`4.285 steps/s`** (`65` steps) | **`1.00×`** | `233.3 ms` | — |
| **H100 80GB** | Small (`179 aa`, 15 s) | `k=2` | `99.94%` | `4.242 steps/s` (`64` steps) | `0.99×` | `470.5 / 469.9 ms` | — |
| **RTX PRO 6000** | Small (`179 aa`, 30 s) | `k=1` | `100.00%` | **`4.657 steps/s`** (`140` steps) | **`1.00×`** | `214.4 ms` | **`2.26 GiB`** |
| **RTX PRO 6000** | Small (`179 aa`, 30 s) | `k=2` | `99.92%` | `4.639 steps/s` (`140` steps) | `1.00×` | `432.8 ms` | `4.51 GiB` (`2.0×`) |
| **RTX PRO 6000** | Small (`179 aa`, 30 s) | `k=4` | `99.96%` | `4.645 steps/s` (`140` steps) | `1.00×` | `861.3 ms` | `9.02 GiB` (`4.0×`) |
| **RTX PRO 6000** | Medium (`457 aa`, 30 s) | `k=1` | `100.00%` | **`0.559 steps/s`** (`17` steps) | **`1.00×`** | `1,787.5 ms` | **`9.55 GiB`** |
| **RTX PRO 6000** | Medium (`457 aa`, 30 s) | `k=2` | `99.94%` | `0.513 steps/s` (`16` steps) | `0.92×` (`-8%`) | `3,894.9 ms` | `19.10 GiB` (`2.0×`) |

Accordingly, `workers_per_gpu="auto"` defaults to **`1`** when `fast_kernels=true` (`7` when `fast_kernels=false`; explicit `--set workers_per_gpu=N` overrides within memory and ceiling caps).

---

## 4. Architecture & Compiler Ablations (CUDA 13, RTX PRO 6000 Blackwell)

- **XLA Triton-GEMM:** Enabling `--xla_gpu_enable_triton_gemm=true` added `+98 s` to `+103 s` of cold gradient compilation per shape (`58.57 → 156.50 s` Medium; `61.31 → 164.61 s` Large) for `0.0%` warm Large gradient gain (`3,617.02 → 3,617.78 ms`) and mixed `±1.9%` at Medium → upstream's `--xla_gpu_enable_triton_gemm=false` default is kept.
- **TriangleMultiplication (`PG4` vs. `cuEq 0.14 + triton`):** PG4 wins design gradient steps (`1,787.3` vs. `1,864.1 ms` Medium `+4.3%`; `3,617.8` vs. `3,951.8 ms` Large `+9.2%`), compiles `15–16 s` faster (`57.3` vs. `73.5 s` Medium; `61.0` vs. `76.3 s` Large), and requires no `triton` wheel dependency. Native `cuEq` TriMul reduced 3-recycle validation latency by `10.0%` at Medium (`1,079.7` vs. `1,199.1 ms`) and `11.1%` at Large (`2,189.4` vs. `2,462.5 ms`) with `-5.7%` to `-6.2%` lower peak VRAM (`6.02` vs. `6.38 GiB` Medium; `10.32` vs. `11.00 GiB` Large). Because campaigns spend ~95% of GPU time in design gradient steps, PG4 is the default (`BC2_CUDA_TRI_MUL_IMPL=cueq` is retained as opt-in).
- **`use_remat=False`:** Rejected unconditionally (`288.63 ms` vs. `223.06 ms`, `0.77×` slower and `35.67 GiB` vs. `1.24 GiB` = `28.7×` VRAM at Small `N=179`; OOM at Medium and Large).

---

## 5. Cross-Architecture Numerical Parity & `bf16_chunked(256)` Guard

Across all four NVIDIA architectures (`SM 8.0 / 8.9 / 9.0 / 12.0`, CUDA 13 / `jax 0.11.2`), upstream's query-chunked BF16 fallback (`_attend_chunked` at `N > 256`) exhibited `19%–24%` single-representation error and `0.54–0.82` gradient cosine similarity against a full 48-layer FP32 Evoformer oracle at the tested `N=275` length (and `N=276` on Blackwell). TurboCraft2's default `cuEquivariance` Flash Triangle Attention avoids query splitting up to the GPU's automatic unchunked ceiling (`768` on 48 GB GPUs, `1024` on 80–96 GB GPUs) and achieved the highest FP32 gradient cosine similarity on every tested GPU:

| Platform (`Arch`) | `bf16_stock` (`single_rel` / `gcos vs. FP32`) | Upstream `bf16_chunked(256)` (`single_rel` / `gcos vs. FP32`) | **TurboCraft2 `cuEq` Flash** (`single_rel` / `gcos vs. FP32`) |
| --- | --- | --- | --- |
| **A100 80GB** (`SM 8.0`) | `0.00990` / `0.99391` | `0.18993` / **`0.82465`** | **`0.00953` / `0.99456`** |
| **L40S 48GB** (`SM 8.9`) | `0.00993` / `0.99450` | `0.23983` / **`0.54426`** | **`0.00956` / `0.99498`** |
| **H100 80GB** (`SM 9.0`) | `0.01665` / `0.99170` | `0.19088` / **`0.81368`** | **`0.01626` / `0.99288`** |
| **RTX PRO 6000** (`SM 12.0`) | `0.01678` / `0.99249` | `0.24148` / **`0.54612`** | **`0.01683` / `0.99311`** |
| **Apple M5 Max Metal** *(vs. `bf16_stock`, not FP32 oracle)* | `0.00000` / `1.00000` (ref) | `0.00000` / `0.99975` (close agreement) | NAX Flash (unchunked `N <= 1024`) |

Because `_attend_chunked` diverges silently on CUDA BF16 whenever per-state `query_count > 256`, TurboCraft2 refuses silent fallback into CUDA BF16 query-chunked attention (both on failed automatic cuDNN probe and during compile/runtime OOM recovery) unless explicitly opted in via `BC2_ALLOW_CUDA_CHUNKED_ATTENTION=1` or `--set attention_backend=chunked` (emitting a one-time `RuntimeWarning`).

### Automated Test Suite Coverage
- **Apple M5 Max Metal:** `python -m bindcraft.selfcheck metal --shipped-only --check-backend` PASS + full local `pytest` suite (`71 passed, 0 failed` including simulated CUDA guard, single-worker `gpu_ids` pinning, and Metal governor ceiling tests).
- **NVIDIA RTX PRO 6000 Blackwell (CUDA 13):** `python -m bindcraft.selfcheck cuda13 --shipped-only` PASS + `61 passed, 7 Metal-only skipped, 0 failed` (recorded prior to adding the 3 local guard/pinning/governor unit tests verified in the 71-test run above; covers 48-layer padded gradient parity with both `dropout=False` and `dropout=True`, live non-zero `extra_msa`, and Blackwell `pad_kv8=True` forward/backward dead-row cotangent parity).
- **NVIDIA A100 80GB, L40S 48GB, H100 80GB (CUDA 13):** Targeted GPU parity smoke suite (`10 passed, 0 failed` on every card).

---

## 6. Switching Kernels & Runtime Provenance

To compare TurboCraft2's accelerated kernels against baseline execution on the same machine, toggle `fast_kernels` with a CLI flag or environment variable:

```bash
# Example: accelerated default (fast_kernels=true)
turbocraft2 design examples/il2_receptor.json --core benchmark --set 'project_folder=results/il2r_fast'

# Example: baseline kernels & legacy worker policy (fast_kernels=false)
turbocraft2 design examples/il2_receptor.json --core benchmark --set fast_kernels=false --set 'project_folder=results/il2r_base'
# Equivalent environment variable: BC2_FAST_KERNELS=0
```

*(Note: matched end-to-end throughput runs in Section 2 additionally pinned `binder_lengths`, fixed candidate counts, and relaxed stage/final filters so every arm completed identical work with zero early exits.)*

- On Apple Silicon Macs, Metal backend compatibility helpers remain active when `fast_kernels=false`.
- `design_hash` stays canonical across `fast_kernels=true|false` so `--core benchmark` A/B runs and `resume: true` campaigns pair 1:1, while startup kernel/device provenance is recorded in `campaign_metadata.json`.
- For additional GPU worker and memory settings, see [GPU and memory controls](installation.md#gpu-and-memory-controls).
