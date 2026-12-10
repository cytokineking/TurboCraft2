# Benchmarks, Numerical Parity & Methodology

TurboCraft2 accelerates AlphaFold 2 sequence design, compilation/startup, ProteinMPNN redesign, and structure validation across NVIDIA CUDA (12 & 13) GPUs and Apple Silicon (Metal) while remaining compatible with the upstream [BindCraft2](https://github.com/PacesaLab/BindCraft2) (`b972681`) workflow, presets, and CLI.

![TurboCraft2 v1.0.1 vs. upstream BindCraft2 (b972681): variable-length campaign speedup, cold-to-cold release progression, and real campaign peak VRAM](../.assets/turbocraft2_hero_light.svg)

---

## 1. Frozen Stack-Epoch Ledger & Split-Canary Standard

Beginning with `v1.0.1`, all official benchmarks are executed by [`benchmarks/suite.py`](https://github.com/cytokineking/TurboCraft2/blob/v1.0.1/benchmarks/suite.py), persisted as raw JSON provenance under [`benchmarks/ledger/`](https://github.com/cytokineking/TurboCraft2/tree/v1.0.1/benchmarks/ledger), and rendered directly to SVG by [`benchmarks/plot.py`](https://github.com/cytokineking/TurboCraft2/blob/v1.0.1/benchmarks/plot.py):

- **Locked Epoch-1 Runtime Stacks:**
  - **NVIDIA CUDA 13 (`cuda13-jax0.11.2-cueq0.14.0-e1`):** One non-editable, dependencies-only Python 3.12 virtualenv shared across detached git worktrees (`b972681`, `v1.0.0`, `v1.0.1`), enforcing exact versions `jax==0.11.2`, `jaxlib==0.11.2`, `jax-cuda13-plugin==0.11.2`, `jax-cuda13-pjrt==0.11.2`, `cuequivariance==0.14.0`, `cuequivariance-jax==0.14.0`, `cuequivariance-ops-cu13==0.14.0`, and `cuequivariance-ops-jax-cu13==0.14.0` on native NVIDIA R580+ CUDA 13 drivers.
  - **Apple Silicon Metal (`metal-jax0.11.2-metaljax0.11.9-e1`):** `jax==0.11.2`, `jaxlib==0.11.2`, `metaljax==0.11.9+fbc4` on Apple M5 Max (128 GiB Unified, macOS arm64).
- **4-Cache Hermetic Isolation:** Every cold invocation runs inside a fresh temporary isolation root pinning separate `XDG_CACHE_HOME`, `JAX_COMPILATION_CACHE_DIR`, `TRITON_CACHE_DIR`, and `CUDA_CACHE_PATH` directories, stripping `BC2_*`, `XLA_FLAGS`, `JAX_*`, `PYTHONOPTIMIZE`, and editable import finders.
- **Split-Canary Host Qualification:** Future releases do not need to re-benchmark `b972681` or `v1.0.0` from scratch. Each benchmark host runs a 6-metric Canary probe against the frozen `v1.0.0` (`2ddb1e2`) anchor (`small_179` grad/val + `medium_457` grad, GPU latency & compile time; `GREEN` within `±3%` GPU / `±5%` compile, `AMBER` within `±8.3%` GPU / `±16.2%` compile, `RED` abort beyond). Across Phase 1 → Phase 2 fresh cloud VMs in this release:
  - **RTX PRO 6000, A100 PCIe, L40:** `v1.0.0` and `v1.0.1` ran paired on the same Phase 2 host (`canary_gate.status="uncalibrated"` as seed runs), and retrospective Phase 1 → Phase 2 `b972681`→`v1.0.0` ratios were all `GREEN` (`RTX PRO 6000`: `1.0003× / 1.0027× / 0.9853×`; `A100`: `0.9947× / 0.9999× / 1.0001×`; `L40`: `1.0038× / 1.0070× / 1.0008×`).
  - **H100 80GB PCIe:** `v1.0.0` ran on Phase 1 and `v1.0.1` ran gated against it on Phase 2, recording `AMBER` (`1.0105×` small grad, `1.0035×` small val, `1.0350×` medium grad, `0.9061×` small grad compile; within AMBER limits).
- **Strict 1:1 Campaign Pairing & 140-Round Integrity:** Every Tier 2 campaign runs `--core benchmark` (`workers_per_gpu=1` except `pdl1_auto_workers`, relaxed filters so zero trajectories exit early, fixed seeds) for the full **140 optimization rounds** (`50 screen / 25 refine / 45 anneal / 5 harden / 15 mutate`) verified against `1_Trajectories/<design>/losses.csv` (`1..N` integer round sequences per phase), exact `2_Refolded/!_Refolded.csv` candidate counts, and identical `design_hash` sequences across `b972681`, `v1.0.0`, and `v1.0.1`. Real GPU memory is tracked externally via `pynvml` per-PID peak VRAM (`nvml_peak_vram_gib`) alongside JAX allocator peak (`jax_peak_vram_gib`).

---

## 2. Version Progression & Full 140-Round Campaigns (`b972681 → v1.0.0 → v1.0.1`)

![Cold vs. warm speedup trajectory across releases and NVIDIA GPUs](../.assets/turbocraft2_cold_warm_pareto_light.svg)

`v1.0.0` delivered the core CUDA fused-kernel speedup (`cuEquivariance` Flash Triangle Attention + PG4 TriMul + compiled loops). `v1.0.1` adds **rolled-recycle `jax.lax.scan` validation compilation** (`2.8×–3.2×` faster validation compiles), **background validation precompilation**, **asynchronous gradient-step execution** (eliminating per-step host readback stalls), **compiled mutate/KD-tree paths**, **shared filter caches**, and **`turbocraft2 warmup`** — cutting empty-cache time-to-first-design (TTFD) by **2.21×–2.43×**, variable-length 4-trajectory wall time (`--core benchmark`, `sc=2`) by **1.86×–2.22×**, warm-cache TTFD by **1.59×–1.78×** vs. warm-cache upstream, and real `nvidia-smi` campaign VRAM by **60%–62%** on `IL-2R`.

![Measured external wall-clock cold-start breakdown on RTX PRO 6000 Blackwell](../.assets/turbocraft2_cold_breakdown_light.svg)

### Primary Campaign Matrix (All 4 NVIDIA CUDA 13 GPUs)

| GPU SKU | Case (`--core benchmark`, 140 rounds) | Arm | Cold TTFD (`s`) | Total Wall (`s`) | Warm Cycle (`s`) | Warm Throughput (`traj/hr`) | Real NVML Peak (`GiB`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **RTX PRO 6000 Blackwell** (`96 GB`, `600 W`) | `PD-L1 Fixed` (`179 aa`, 3t, `sc=10`) | `b972681` | `257.9 s` | `373.7 s` | `56.8 s` | `63.4 /hr` | `8.80 GiB` |
| | | `v1.0.0` | `225.3 s` (`1.14×`) | `303.2 s` (`1.23×`) | `38.0 s` | `94.8 /hr` (`1.50×`) | `8.81 GiB` |
| | | **`v1.0.1`** | **`105.9 s`** (**`2.43×`**) | **`176.1 s`** (**`2.12×`**) | **`34.2 s`** | **`105.2 /hr`** (**`1.66×`**) | **`4.81 GiB`** (**`-45.4%`**) |
| **RTX PRO 6000 Blackwell** | `PD-L1 Varlen` (`[60,100]`, 4t, `sc=2`) | `b972681` | `280.2 s` | `663.6 s` | `126.5 s` | `28.5 /hr` | `8.85 GiB` |
| | | `v1.0.0` | `285.1 s` (`0.98×`) | `582.0 s` (`1.14×`) | `97.8 s` | `36.8 /hr` (`1.29×`) | `8.85 GiB` |
| | | **`v1.0.1`** | **`118.3 s`** (**`2.37×`**) | **`299.2 s`** (**`2.22×`**) | **`59.5 s`** | **`60.5 /hr`** (**`2.13×`**) | **`4.83 GiB`** (**`-45.4%`**) |
| **RTX PRO 6000 Blackwell** | `IL-2R Medium` (`457 aa`, 2t, `sc=2`) | `b972681` | `665.5 s` | `1,112.8 s` | `445.1 s` | `8.1 /hr` | `32.81 GiB` |
| | | `v1.0.0` | `437.9 s` (`1.52×`) | `683.9 s` (`1.63×`) | `244.1 s` | `14.8 /hr` (`1.82×`) | `21.10 GiB` (`-35.7%`) |
| | | **`v1.0.1`** | **`315.3 s`** (**`2.11×`**) | **`559.5 s`** (**`1.99×`**) | **`242.5 s`** | **`14.8 /hr`** (**`1.84×`**) | **`13.10 GiB`** (**`-60.1%`**) |
| **H100 80GB PCIe** (`350 W` active) | `PD-L1 Fixed` (`179 aa`, 3t, `sc=10`) | `b972681` | `268.4 s` | `413.3 s` | `71.2 s` | `50.5 /hr` | `8.71 GiB` |
| | | `v1.0.0` | `236.7 s` (`1.13×`) | `336.7 s` (`1.23×`) | `48.7 s` | `73.9 /hr` (`1.46×`) | `8.71 GiB` |
| | | **`v1.0.1`** | **`121.5 s`** (**`2.21×`**) | **`221.0 s`** (**`1.87×`**) | **`48.7 s`** | **`73.9 /hr`** (**`1.46×`**) | **`4.72 GiB`** (**`-45.9%`**) |
| **H100 80GB PCIe** | `PD-L1 Varlen` (`[60,100]`, 4t, `sc=2`) | `b972681` | `273.5 s` | `673.1 s` | `131.5 s` | `27.4 /hr` | `8.76 GiB` |
| | | `v1.0.0` | `243.3 s` (`1.12×`) | `574.8 s` (`1.17×`) | `108.9 s` | `33.0 /hr` (`1.21×`) | `8.76 GiB` |
| | | **`v1.0.1`** | **`141.5 s`** (**`1.93×`**) | **`361.7 s`** (**`1.86×`**) | **`72.3 s`** | **`49.8 /hr`** (**`1.82×`**) | **`4.74 GiB`** (**`-45.9%`**) |
| **H100 80GB PCIe** | `IL-2R Medium` (`457 aa`, 2t, `sc=2`) | `b972681` | `659.3 s` | `1,095.9 s` | `433.8 s` | `8.3 /hr` | `32.72 GiB` |
| | | `v1.0.0` | `493.3 s` (`1.34×`) | `795.6 s` (`1.38×`) | `299.5 s` | `12.0 /hr` (`1.45×`) | `20.71 GiB` (`-36.7%`) |
| | | **`v1.0.1`** | **`395.3 s`** (**`1.67×`**) | **`722.7 s`** (**`1.52×`**) | `325.6 s` | **`11.1 /hr`** (**`1.33×`**) | **`12.72 GiB`** (**`-61.1%`**) |
| **A100 80GB PCIe** (`300 W`) | `PD-L1 Fixed` (`179 aa`, 3t, `sc=10`) | `b972681` | `285.7 s` | `473.4 s` | `92.6 s` | `38.9 /hr` | `8.54 GiB` |
| | | `v1.0.0` | `252.3 s` (`1.13×`) | `381.1 s` (`1.24×`) | `63.1 s` | `57.1 /hr` (`1.47×`) | `8.53 GiB` |
| | | **`v1.0.1`** | **`129.6 s`** (**`2.21×`**) | **`259.0 s`** (**`1.83×`**) | **`63.3 s`** | **`56.8 /hr`** (**`1.46×`**) | **`4.53 GiB`** (**`-47.0%`**) |
| **A100 80GB PCIe** | `PD-L1 Varlen` (`[60,100]`, 4t, `sc=2`) | `b972681` | `302.0 s` | `783.6 s` | `158.7 s` | `22.7 /hr` | `8.59 GiB` |
| | | `v1.0.0` | `260.1 s` (`1.16×`) | `633.4 s` (`1.24×`) | `122.6 s` | `29.4 /hr` (`1.29×`) | `8.57 GiB` |
| | | **`v1.0.1`** | **`155.8 s`** (**`1.94×`**) | **`422.3 s`** (**`1.86×`**) | **`87.7 s`** | **`41.0 /hr`** (**`1.81×`**) | `8.55 GiB` |
| **A100 80GB PCIe** | `IL-2R Medium` (`457 aa`, 2t, `sc=2`) | `b972681` | `911.7 s` | `1,621.1 s` | `705.6 s` | `5.1 /hr` | `32.55 GiB` |
| | | `v1.0.0` | `617.8 s` (`1.48×`) | `1,045.0 s` (`1.55×`) | `423.6 s` | `8.5 /hr` (`1.67×`) | `20.53 GiB` (`-36.9%`) |
| | | **`v1.0.1`** | **`489.9 s`** (**`1.86×`**) | **`913.5 s`** (**`1.77×`**) | **`421.6 s`** | **`8.5 /hr`** (**`1.67×`**) | **`12.53 GiB`** (**`-61.5%`**) |
| **L40 48GB** (`300 W`) | `PD-L1 Fixed` (`179 aa`, 3t, `sc=10`) | `b972681` | `353.2 s` | `545.0 s` | `94.4 s` | `38.1 /hr` | `8.55 GiB` |
| | | `v1.0.0` | `300.6 s` (`1.17×`) | `418.7 s` (`1.30×`) | `57.6 s` | `62.5 /hr` (`1.64×`) | `8.54 GiB` |
| | | **`v1.0.1`** | **`145.1 s`** (**`2.43×`**) | **`259.7 s`** (**`2.10×`**) | **`56.1 s`** | **`64.1 /hr`** (**`1.68×`**) | **`4.54 GiB`** (**`-47.0%`**) |
| **L40 48GB** | `PD-L1 Varlen` (`[60,100]`, 4t, `sc=2`) | `b972681` | `365.0 s` | `910.8 s` | `179.6 s` | `20.0 /hr` | `8.59 GiB` |
| | | `v1.0.0` | `315.3 s` (`1.16×`) | `743.2 s` (`1.23×`) | `139.7 s` | `25.8 /hr` (`1.29×`) | `8.58 GiB` |
| | | **`v1.0.1`** | **`176.0 s`** (**`2.07×`**) | **`451.0 s`** (**`2.02×`**) | **`90.6 s`** | **`39.7 /hr`** (**`1.98×`**) | `8.56 GiB` |
| **L40 48GB** | `IL-2R Medium` (`457 aa`, 2t, `sc=2`) | `b972681` | `1,287.0 s` | `2,291.7 s` | `1,000.5 s` | `3.6 /hr` | `33.21 GiB` |
| | | `v1.0.0` | `840.5 s` (`1.53×`) | `1,426.2 s` (`1.61×`) | `582.3 s` | `6.2 /hr` (`1.72×`) | `21.20 GiB` (`-36.2%`) |
| | | **`v1.0.1`** | **`671.1 s`** (**`1.92×`**) | **`1,255.9 s`** (**`1.82×`**) | **`582.8 s`** | **`6.2 /hr`** (**`1.72×`**) | **`13.19 GiB`** (**`-60.3%`**) |

*(Note: on H100 PCIe, `v1.0.0` ran on the Phase 1 VM and `v1.0.1` ran on a Phase 2 VM whose Canary recorded `AMBER` `+3.5%` medium gradient latency / `-9.4%` small compile; `IL-2R` warm throughput was `-8.0%` lower vs. `v1.0.0` while cold TTFD improved `1.34× → 1.67×` and real NVML VRAM fell `20.7 → 12.7 GiB`.)*

### Persistent XLA Cache & `turbocraft2 warmup` (`PD-L1 Fixed`, Fresh Subprocess 1-Traj)

`turbocraft2 warmup <settings.json>` (new in `v1.0.1`) pre-compiles a campaign's AF2 design, ProteinMPNN, and AF2 validation graphs into JAX's persistent on-disk cache (`105–137 s` one-time cost per GPU architecture and shape bucket). Starting from an empty cache, `warmup` + 1st design (`107 + 55 = 162 s` on RTX PRO 6000) takes longer than a single cold run (`105.9 s`), so `warmup` is designed for container builds, shared cluster caches, and repeated launches. Because JAX's persistent disk cache also accelerates repeat launches on upstream `b972681` and `v1.0.0`, the table below reports **both** apples-to-apples warm-cache TTFD (**Run B**) and `v1.0.1` post-`warmup` TTFD (**Run C**). Every Run B and Run C invocation was verified via `jax.monitoring` to create **0 new ≥1 MiB XLA executables** (`436–718` hits in Run B; `393–395` hits plus `~43` sub-1-MiB helper misses totaling `~0.15 MiB` in Run C, accounting for the `1.5–3.0 s` delta vs. Run B):

| GPU SKU | `b972681` Cold TTFD | `b972681` Warm-Cache (Run B) | `v1.0.1` Warm-Cache (Run B) | Warm-vs-Warm (`v1.0.1` vs `b972681`) | `v1.0.1` `warmup` Cost | **`v1.0.1` Post-Warmup (Run C)** |
| --- | --- | --- | --- | --- | --- | --- |
| **RTX PRO 6000 Blackwell** | `257.9 s` | `90.1 s` (`718` hits) | **`52.0 s`** (`438` hits) | **`1.73×`** | `107.0 s` | **`55.0 s`** (`393` hits · **`1.64×`** vs. cached / `4.69×` vs. cold) |
| **H100 80GB PCIe** | `268.4 s` | `121.1 s` (`718` hits) | **`75.2 s`** (`438` hits) | **`1.61×`** | `105.2 s` | **`77.2 s`** (`395` hits · **`1.57×`** vs. cached / `3.47×` vs. cold) |
| **A100 80GB PCIe** | `285.7 s` | `142.4 s` (`718` hits) | **`89.8 s`** (`438` hits) | **`1.59×`** | `104.7 s` | **`91.3 s`** (`395` hits · **`1.56×`** vs. cached / `3.13×` vs. cold) |
| **L40 48GB** | `353.2 s` | `159.1 s` (`718` hits) | **`89.4 s`** (`436` hits) | **`1.78×`** | `136.8 s` | **`91.7 s`** (`395` hits · **`1.74×`** vs. cached / `3.85×` vs. cold) |

### Hero GPU Supplemental & Antibody Campaigns (`RTX PRO 6000 Blackwell`)

![Antibody VHH and scFv paired campaign speedups and real peak VRAM reductions on RTX PRO 6000 Blackwell](../.assets/turbocraft2_antibody_light.svg)

| Supplemental Case (`--core benchmark`, 140 rounds) | `b972681` | `v1.0.0` | **`v1.0.1`** | Key Takeaway |
| --- | --- | --- | --- | --- |
| **`PD-L1 + VHH`** (`~244 aa`, 2t, `sc=4`) | TTFD `307.6 s` · Warm `18.8 /hr` · `8.83 GiB` | TTFD `271.0 s` · Warm `26.5 /hr` · `9.50 GiB` | **TTFD `141.6 s` (`2.17×`) · Warm `35.0 /hr` (`1.86×`) · `5.48 GiB`** | **2.17× faster VHH cold start & 1.86× warm throughput** (`-38%` VRAM) |
| **`PD-L1 + scFv`** (`~345 aa`, 2-chain H+L, 2t, `sc=4`)* | TTFD `449.4 s` · Wall `757.1 s` · Warm `11.8 /hr` · `16.82 GiB` | — | **TTFD `219.4 s` (`2.05×`) · Wall `366.8 s` (`2.06×`) · Warm `24.8 /hr` (`2.09×`) · `8.81 GiB`** | **2.09× warm scFv throughput**, `8.8×` faster T1 post-design & **`-48%` VRAM** |
| **`IL-2R + VHH`** (`~520 aa`, receptor+VHH, 2t, `sc=4`)* | TTFD `719.7 s` · Wall `1,375.2 s` · Warm `5.5 /hr` · `21.64 GiB` | — | **TTFD `378.5 s` (`1.90×`) · Wall `728.7 s` (`1.89×`) · Warm `10.3 /hr` (`1.87×`) · `13.61 GiB`** | **1.89× faster end-to-end**, `5.2×` faster T1 post-design & **`-37%` VRAM** |
| **`PD-L1 Auto Workers`** (`workers_per_gpu="auto"`, 6t) | `436.0 s` wall · `49.5 /hr` · `37.17 GiB` NVML | `378.8 s` wall · `57.0 /hr` · `8.81 GiB` NVML | **`258.7 s` wall (`1.69×`) · `83.5 /hr` · `4.81 GiB` NVML** | Single-worker `v1.0.1` beats upstream 6-worker default by **`1.69×`** at **`7.7×` lower VRAM** |
| **`PD-L1 Kill Switch`** (`fast_kernels=false`, 1t, `sc=2`) | *(10-refold `pdl1_fixed` ref: `257.9 s` · `8.80 GiB`)* | TTFD `248.0 s` · `8.79 GiB` | **TTFD `246.8 s` · `8.79 GiB`** | Validates `fast_kernels=false` fallback path & canonical `design_hash` match |

*\*Three completed 1:1 paired antibody campaigns (`pdl1_vhh`, `pdl1_scfv`, `il2r_vhh`; raw JSON in [`benchmarks/ledger/supplemental/antibody_rtx_pro_6000.json`](https://github.com/cytokineking/TurboCraft2/blob/v1.0.1/benchmarks/ledger/supplemental/antibody_rtx_pro_6000.json); a fourth `IL-2R + scFv` ~620 aa case completed `b972681` at `34.7 min` / `37.81 GiB` before the 110-minute session watchdog terminated `v1.0.1` mid-T1). On the fresh RTX PRO 6000 host, `pdl1_vhh` reproduced Epoch-1 within `~2–3%` (`141.6 → 145.3 s` TTFD, `2.15×` TTFD, `2.00×` wall, `1.82×` warm, `-37.9%` VRAM).*

---

## 3. Per-Step AlphaFold 2 Microbenchmarks & Compile Speedups (Tier 1)

![Per-step AlphaFold 2 warm design, warm validation, and cold 3-recycle compile speedups across RTX PRO 6000, H100, A100, and L40](../.assets/turbocraft2_cuda_scaling_light.svg)

Fixed-work isolated subprocess probes (`model_1_multimer_v3` 1-recycle gradient step, `dropout=False`, padded `179 / 483 / 643`; `model_4_multimer_v3` 3-recycle validation, padded `192 / 480 / 640`). In `v1.0.1`, rolling the 3-recycle validation loop into `jax.lax.scan` cuts cold validation compilation by **2.8×–3.2×** across all four GPUs while maintaining identical warm kernel speedups (`1.31×–1.97×`) and JAX allocator peak reductions (`-23%` to `-40%`):

| GPU SKU | Size (`N`) | Warm Grad (`b972681 → v1.0.1`) | Cold Grad Compile (`b972681 → v1.0.1`) | Warm 3-Rec Val (`b972681 → v1.0.1`) | Cold Val Compile (`b972681 → v1.0.1`) | JAX Peak VRAM (`Grad`) |
| --- | --- | --- | --- | --- | --- | --- |
| **RTX PRO 6000** | Small (`179`) | `348.5 → 225.3 ms` (**`1.55×`**) | `50.1 → 40.9 s` (`1.22×`) | `314.4 → 184.8 ms` (**`1.70×`**) | `48.6 → 16.8 s` (**`2.89×`**) | `1.62 → 1.25 GiB` (`-23%`) |
| **RTX PRO 6000** | Medium (`457`) | `3,337.7 → 1,802.5 ms` (**`1.85×`**) | `55.0 → 44.0 s` (`1.25×`) | `2,109.7 → 1,210.6 ms` (**`1.74×`**) | `52.7 → 18.0 s` (**`2.92×`**) | `9.54 → 6.38 GiB` (`-33%`) |
| **RTX PRO 6000** | Large (`617`) | `6,561.9 → 3,632.2 ms` (**`1.81×`**) | `62.0 → 44.0 s` (`1.41×`) | `4,836.9 → 2,458.5 ms` (**`1.97×`**) | `56.7 → 18.8 s` (**`3.02×`**) | `18.10 → 11.00 GiB` (`-39%`) |
| **H100 80GB PCIe** | Small (`179`) | `431.8 → 312.6 ms` (**`1.38×`**) | `49.7 → 39.1 s` (`1.27×`) | `390.3 → 277.9 ms` (**`1.40×`**) | `47.3 → 15.9 s` (**`2.98×`**) | `1.62 → 1.25 GiB` (`-23%`) |
| **H100 80GB PCIe** | Medium (`457`) | `3,150.7 → 2,270.4 ms` (**`1.39×`**) | `54.3 → 39.7 s` (`1.37×`) | `2,325.1 → 1,607.4 ms` (**`1.45×`**) | `49.8 → 16.0 s` (**`3.12×`**) | `9.43 → 6.43 GiB` (`-32%`) |
| **H100 80GB PCIe** | Large (`617`) | `5,926.6 → 4,532.5 ms` (**`1.31×`**) | `56.0 → 39.8 s` (`1.41×`) | `5,144.4 → 3,240.3 ms` (**`1.59×`**) | `53.0 → 17.1 s` (**`3.09×`**) | `18.41 → 11.08 GiB` (`-40%`) |
| **A100 80GB PCIe** | Small (`179`) | `595.7 → 414.3 ms` (**`1.44×`**) | `46.2 → 39.0 s` (`1.19×`) | `515.1 → 379.1 ms` (**`1.36×`**) | `46.8 → 16.4 s` (**`2.86×`**) | `1.62 → 1.24 GiB` (`-23%`) |
| **A100 80GB PCIe** | Medium (`457`) | `5,204.7 → 3,095.6 ms` (**`1.68×`**) | `50.7 → 42.4 s` (`1.20×`) | `3,465.0 → 2,258.5 ms` (**`1.53×`**) | `50.5 → 15.8 s` (**`3.20×`**) | `9.76 → 6.61 GiB` (`-32%`) |
| **A100 80GB PCIe** | Large (`617`) | `9,291.6 → 6,029.4 ms` (**`1.54×`**) | `56.9 → 42.2 s` (`1.35×`) | `7,508.6 → 4,291.6 ms` (**`1.75×`**) | `55.0 → 17.2 s` (**`3.20×`**) | `18.68 → 11.39 GiB` (`-39%`) |
| **L40 48GB** | Small (`179`) | `588.1 → 359.4 ms` (**`1.64×`**) | `63.9 → 48.0 s` (`1.33×`) | `538.3 → 319.4 ms` (**`1.69×`**) | `58.3 → 20.6 s` (**`2.84×`**) | `1.62 → 1.25 GiB` (`-23%`) |
| **L40 48GB** | Medium (`457`) | `7,388.5 → 4,182.8 ms` (**`1.77×`**) | `69.6 → 57.4 s` (`1.21×`) | `5,325.3 → 3,199.6 ms` (**`1.66×`**) | `66.4 → 22.6 s` (**`2.94×`**) | `9.76 → 6.66 GiB` (`-32%`) |
| **L40 48GB** | Large (`617`) | `14,271.5 → 8,186.0 ms` (**`1.74×`**) | `77.6 → 59.5 s` (`1.31×`) | `10,968.5 → 6,577.7 ms` (**`1.67×`**) | `72.4 → 23.0 s` (**`3.15×`**) | `18.79 → 11.50 GiB` (`-39%`) |

---

## 4. Unchunked Capacity & OOM Frontier (Tier 3)

![Unchunked memory scaling and OOM frontier across H100 80GB and L40 48GB](../.assets/turbocraft2_capacity_light.svg)

Isolated gradient-step ladder (`subbatch_size=None` forced unchunked, `model_1_multimer_v3`, `N ∈ {179, 457, 617, 768, 896, 1024, 1152, 1280}`). Peak JAX allocator VRAM (`GiB`) is reported for passing unchunked rungs:

| GPU SKU (Usable VRAM) | Arm | `N=617` | `N=768` | `N=896` | `N=1024` | `N=1152` | `N=1280` | Max Unchunked OK |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **RTX PRO 6000** (`95.6 GiB`) | `b972681` | `18.10` | `28.07` | `41.09` | **OOM** (`64.7 GiB` req) | — | — | `896 aa` |
| **RTX PRO 6000** (`95.6 GiB`) | **`v1.0.0` / `v1.0.1`** | `11.00` | `15.63` | `21.11` | **`27.42`** | **`34.57`** | **`42.55`** | **`1,280 aa`** |
| **H100 80GB PCIe** (`79.7 GiB`) | `b972681` | `18.41` | `28.51` | `41.69` | **OOM** (`68.0 GiB` req) | — | — | `896 aa` |
| **H100 80GB PCIe** (`79.7 GiB`) | `v1.0.0` | `11.00` | `15.63` | `21.27` | **`27.64`** | **`34.84`** | **`42.90`** | **`1,280 aa`** |
| **H100 80GB PCIe** (`79.7 GiB`) | **`v1.0.1`** | `11.08` | `15.76` | `21.27` | **`27.64`** | **`34.84`** | **`42.90`** | **`1,280 aa`** |
| **A100 80GB PCIe** (`80.0 GiB`) | `b972681` | `18.68` | `28.91` | `42.24` | **OOM** (`60.8 GiB` req) | — | — | `896 aa` |
| **A100 80GB PCIe** (`80.0 GiB`) | **`v1.0.0` / `v1.0.1`** | `11.39` | `16.20` | `21.88` | **`28.42`** | **`35.84`** | Guard refusal | **`1,152 aa`** |
| **L40 48GB** (`45.0 GiB`) | `b972681` | `18.79` | **OOM** (`30.8 GiB` req) | — | — | — | — | `617 aa` |
| **L40 48GB** (`45.0 GiB`) | `v1.0.0` | `11.50` | **`16.38`** | **`21.88`** | Guard refusal | — | — | **`896 aa`** |
| **L40 48GB** (`45.0 GiB`) | **`v1.0.1`** | `11.50` | **`16.38`** | Graph err* | Guard refusal | — | — | **`768 aa`** |

*\*L40 48GB `N=896` note:* When forced unchunked (`subbatch_size=None`) near L40's 45.0 GiB ceiling (`33.77 GiB` NVML), `v1.0.1`'s compiled gradient XLA CUDA-graph launch (`jit_sequence_design_loss`, where `scan_recycles=False`) returned `CUDA_ERROR_UNKNOWN` at `N=896`, whereas `v1.0.0` passed (`21.88 GiB` JAX). Default campaigns use `subbatch_size="auto"`, which automatically selects chunking above `768` residues on 48 GB GPUs (`auto_unchunked_eligible=False` at `N=896`).

---

## 5. Apple Silicon M5 Max Metal (`128 GiB Unified`, `metaljax 0.11.9+fbc4`)

Measured on an Apple M5 Max (`128 GiB` unified memory) comparing `v1.0.1` (`fast_kernels=true`: M5 NAX Flash Triangle Attention + 1-dispatch Metal LayerNorm + PG4 TriMul + Metal Threefry + `unchunked_max_len=1024`) against matched same-commit `fast_kernels=false` portable Metal (`unchunked_max_len=384`). Metal compatibility helpers remain active in both arms.

![TurboCraft2 v1.0.1 Apple Silicon M5 Max Metal speedups, end-to-end campaign throughput, and unified memory capacity](../.assets/turbocraft2_apple_silicon_light.svg)

### Tier 1 Per-Step Microbenchmarks (Apple M5 Max Metal)

| Workload (`N`, Grad Pad) | Warm Grad (`fk=off → fk=on`) | Warm 3-Recycle Val (`fk=off → fk=on`) | JAX Peak Unified Mem | First-Call Cold+Exec (`fk=on`, Grad / Val) |
| --- | --- | --- | --- | --- |
| **Small** (`179`, pad `179`) | `2.07 → 0.82 s` (**`2.53×`**) | `1.91 → 0.76 s` (**`2.53×`**) | `7.24 → 4.13 GiB` (**`-43%`**) | `3.91 s` / `1.95 s` |
| **Medium** (`457`, pad `483`) | `27.42 → 7.53 s` (**`3.64×`**) | `16.26 → 5.96 s` (**`2.73×`**) | `14.40 → 12.27 GiB` (**`-15%`**) | `10.62 s` / `6.31 s` |
| **Large** (`617`, pad `643`) | Unmeasured (`fk=off` omitted)* → **`15.14 s`** | Unmeasured (`fk=off` omitted)* → **`11.09 s`** | **`15.51 GiB`** (unchunked) | `17.27 s` / `11.54 s` |

*\*`v1.0.1_metal_fk_off` canonical ledger records `small_179` and `medium_457` only (`large_617` exceeded the 600 s per-step timeout in exploratory `fk=off` testing).*

### Tier 2 140-Round Campaigns & Tier 3 Unchunked Capacity (`v1.0.1` Metal NAX)

| Benchmark (`Apple M5 Max`, `fast_kernels=true`) | Cold TTFD | Total Wall | Warm Cycle | Warm Throughput | Peak Memory |
| --- | --- | --- | --- | --- | --- |
| **`PD-L1 Fixed`** (`179 aa`, 3t, `sc=10`, 140 rounds) | `153.2 s` | `422.0 s` | `134.2 s` | **`26.8 traj/hr`** | — |
| **`PD-L1 Varlen`** (`[60,100]`, 4t, `sc=2`, 140 rounds) | `185.7 s` | `647.4 s` | `153.8 s` | **`23.4 traj/hr`** | — |
| **`IL-2R Medium`** (`457 aa`, 2t, `sc=2`, 140 rounds) | `1,084.3 s` | `2,137.4 s` | `1,052.7 s` | **`3.4 traj/hr`** | — |
| **Unchunked Capacity (`179 → 1,024 aa`)** | — | — | `0.92 s` (`179`) → `56.8 s` (`1024`) | **`≤ 1,024 aa` unchunked** | **`33.65 GiB`** / `128 GiB` |

---

## 6. Multi-Worker Saturation, Ablations, Numerical Parity & Verification

### Multi-Worker GPU Saturation (`v1.0.0` Historical Barrier-Synchronized Sweeps)

Barrier-synchronized multi-worker sweeps measured on `v1.0.0` (`overlap_fraction >= 0.9992`, shared pre-warmed XLA cache; note Hopper below was `H100 SXM5 80GB`, distinct from Epoch-1's `H100 PCIe`) confirm that a single TurboCraft2 worker already saturates GPU compute on both Hopper (`132 SMs`) and Blackwell (`188 SMs`) even at Small `N=179`:

| GPU | Workload | Workers (`k`) | Overlap | Aggregate Throughput | Scaling vs. `k=1` | Per-Worker Median Step | Peak VRAM (`nvidia-smi`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **H100 SXM5 80GB** | Small (`179 aa`, 15 s) | `k=1` | `100.00%` | **`4.285 steps/s`** (`65` steps) | **`1.00×`** | `233.3 ms` | — |
| **H100 SXM5 80GB** | Small (`179 aa`, 15 s) | `k=2` | `99.94%` | `4.242 steps/s` (`64` steps) | `0.99×` | `470.5 / 469.9 ms` | — |
| **RTX PRO 6000** | Small (`179 aa`, 30 s) | `k=1` | `100.00%` | **`4.657 steps/s`** (`140` steps) | **`1.00×`** | `214.4 ms` | **`2.26 GiB`** |
| **RTX PRO 6000** | Small (`179 aa`, 30 s) | `k=2` | `99.92%` | `4.639 steps/s` (`140` steps) | `1.00×` | `432.8 ms` | `4.51 GiB` (`2.0×`) |
| **RTX PRO 6000** | Small (`179 aa`, 30 s) | `k=4` | `99.96%` | `4.645 steps/s` (`140` steps) | `1.00×` | `861.3 ms` | `9.02 GiB` (`4.0×`) |
| **RTX PRO 6000** | Medium (`457 aa`, 30 s) | `k=1` | `100.00%` | **`0.559 steps/s`** (`17` steps) | **`1.00×`** | `1,787.5 ms` | **`9.55 GiB`** |
| **RTX PRO 6000** | Medium (`457 aa`, 30 s) | `k=2` | `99.94%` | `0.513 steps/s` (`16` steps) | `0.92×` (`-8%`) | `3,894.9 ms` | `19.10 GiB` (`2.0×`) |

Accordingly, `workers_per_gpu="auto"` defaults to **`1`** when `fast_kernels=true` (`7` when `fast_kernels=false`; explicit `--set workers_per_gpu=N` overrides within memory and ceiling caps). As verified in Section 2 (`pdl1_auto_workers`), a single `v1.0.1` worker delivers **`83.5 traj/hr` at `4.81 GiB`** vs. upstream multi-worker's **`49.5 traj/hr` at `37.17 GiB`**.

### Architecture & Compiler Ablations (`v1.0.0` / `v1.0.1`, CUDA 13, RTX PRO 6000 Blackwell)

- **XLA Triton-GEMM:** Enabling `--xla_gpu_enable_triton_gemm=true` added `+98 s` to `+103 s` of cold gradient compilation per shape for `0.0%` warm Large gradient gain → upstream's `--xla_gpu_enable_triton_gemm=false` default is kept.
- **TriangleMultiplication (`PG4` vs. `cuEq 0.14 + triton`):** PG4 wins design gradient steps (`+4.3%` Medium, `+9.2%` Large), compiles `15–16 s` faster, and requires no `triton` dependency. Native `cuEq` TriMul is retained as an explicit opt-in (`BC2_CUDA_TRI_MUL_IMPL=cueq`, or validation-only **`BC2_CUDA_TRI_MUL_IMPL=val_cueq`**).
- **`use_remat=False`:** Rejected unconditionally (`0.77×` slower and `28.7×` VRAM at Small `N=179`; OOM at Medium and Large).
- **Fixed-batch ProteinMPNN redesign (`v1.0.1`):** ProteinMPNN samples candidates in fixed-size vectorized `jax.vmap` batches (`sequence_candidates`) and deduplicates unique sequences; if duplicates appear in a batch, an additional full batch draw is issued rather than compiling smaller variable-size tails.

### Cross-Architecture Numerical Parity & `bf16_chunked(256)` Guard (`v1.0.0` Historical FP32 Oracle)

Across all four NVIDIA architectures (`SM 8.0 / 8.9 / 9.0 / 12.0`, CUDA 13 / `jax 0.11.2`; note `L40S 48GB` `SM 8.9` below is distinct from Epoch-1's `L40 48GB` `SM 8.9`), upstream's query-chunked BF16 fallback (`_attend_chunked` at `N > 256`) exhibited `19%–24%` single-representation error and `0.54–0.82` gradient cosine similarity against a full 48-layer FP32 Evoformer oracle at `N=275` (`N=276` on Blackwell). TurboCraft2's default `cuEquivariance` Flash Triangle Attention avoids query splitting up to the GPU's automatic unchunked ceiling (`768` on 48 GB GPUs, `1024` on 80–96 GB GPUs) and achieved the highest FP32 gradient cosine similarity on every tested GPU:

| Platform (`Arch`) | `bf16_stock` (`single_rel` / `gcos vs. FP32`) | Upstream `bf16_chunked(256)` (`single_rel` / `gcos vs. FP32`) | **TurboCraft2 `cuEq` Flash** (`single_rel` / `gcos vs. FP32`) |
| --- | --- | --- | --- |
| **A100 80GB** (`SM 8.0`) | `0.00990` / `0.99391` | `0.18993` / **`0.82465`** | **`0.00953` / `0.99456`** |
| **L40S 48GB** (`SM 8.9`) | `0.00993` / `0.99450` | `0.23983` / **`0.54426`** | **`0.00956` / `0.99498`** |
| **H100 80GB** (`SM 9.0`) | `0.01665` / `0.99170` | `0.19088` / **`0.81368`** | **`0.01626` / `0.99288`** |
| **RTX PRO 6000** (`SM 12.0`) | `0.01678` / `0.99249` | `0.24148` / **`0.54612`** | **`0.01683` / `0.99311`** |
| **Apple M5 Max Metal** *(vs. `bf16_stock`, not FP32 oracle)* | `0.00000` / `1.00000` (ref) | `0.00000` / `0.99975` (close agreement) | NAX Flash (unchunked `N <= 1024`) |

Because `_attend_chunked` diverges silently on CUDA BF16 whenever per-state `query_count > 256`, TurboCraft2 refuses silent fallback into CUDA BF16 query-chunked attention unless explicitly opted in via `BC2_ALLOW_CUDA_CHUNKED_ATTENTION=1` or `--set attention_backend=chunked` (emitting a one-time `RuntimeWarning`).

### Automated Test & Qualification Coverage (`v1.0.1`)

- **NVIDIA RTX PRO 6000 Blackwell (CUDA 13):** `bindcraft.selfcheck.report('cuda13', shipped_only=True, check_backend=True)` PASS + `--qualify-cuda` PASS + full CUDA `pytest` suite (**93 passed, 8 Metal-only skipped, 0 failed**, including 48-layer padded gradient parity with `dropout=False|True`, live non-zero `extra_msa`, Blackwell `pad_kv8=True` cotangent parity, and all `v1.0.1` rolled-recycle/async/KD-tree/cache unit tests).
- **NVIDIA H100 80GB PCIe, A100 80GB PCIe, L40 48GB (CUDA 13):** `bindcraft.selfcheck` + `--qualify-cuda` PASS on every card.
- **Apple M5 Max Metal (`metaljax 0.11.9+fbc4`):** `python -m bindcraft.selfcheck metal --shipped-only --check-backend` PASS + full local `pytest` suite (**87 passed, 14 skipped** [13 skipped without `BINDCRAFT_AF2_PARAMS`, 1 float64-only], **0 failed**).

---

## 7. Reproducing Benchmarks & Switching Kernels

### Reproducing the Official Epoch-Ledger Suite

```bash
# Run the core Epoch-1 tiers for v1.0.1 on any NVIDIA CUDA 13 GPU
# (writes to a separate ledger dir so shipped canonical JSONs stay untouched; add --hero-extras for VHH/auto-workers/kill-switch)
python -m benchmarks.suite \
  --arms v1.0.1=v1.0.1 \
  --tiers canary,micro,campaign,capacity \
  --abort-on-red \
  --qualify-cuda \
  --ledger-dir /tmp/tc2_repro_ledger \
  --params-dir /path/to/alphafold_params

# Regenerate all 14 light/dark SVGs and Markdown summary from benchmarks/ledger/
python -m benchmarks.plot --ledger-dir benchmarks/ledger --out-dir docs/.assets --emit-markdown
```

### Toggling `fast_kernels` & Pre-Compiling with `warmup`

```bash
# Pre-compile a campaign's XLA graphs into the persistent cache
turbocraft2 warmup examples/pdl1.json

# Accelerated default (fast_kernels=true)
turbocraft2 design examples/il2_receptor.json --core benchmark --set 'project_folder=results/il2r_fast'

# Baseline kernels & legacy worker policy (fast_kernels=false)
turbocraft2 design examples/il2_receptor.json --core benchmark --set fast_kernels=false --set 'project_folder=results/il2r_base'
# Equivalent environment variable: BC2_FAST_KERNELS=0
```

- On Apple Silicon Macs, Metal backend compatibility helpers remain active when `fast_kernels=false`.
- `design_hash` stays canonical across `fast_kernels=true|false` so `--core benchmark` A/B runs and `resume: true` campaigns pair 1:1, while startup kernel/device provenance is recorded in `campaign_metadata.json`.
- For additional GPU worker and memory settings, see [GPU and memory controls](installation.md#gpu-and-memory-controls).
