# Benchmarks, Methodology & Technical Notes

We timed complete binder-design runs from launch to exit on NVIDIA CUDA 13 GPUs and Apple Silicon (Metal). In the variable-length `PD-L1` comparison, each version designed the same four binder lengths (`74`, `63`, `70`, and `94` residues drawn from `[60, 100]`), completed all **140 optimization rounds** per trajectory, and refolded eight candidates. Across four NVIDIA GPUs, **TurboCraft2 `v1.0.2`** finished the campaign **2.26×–2.75× as fast as upstream BindCraft2 (`b972681`)** and cut wall time **17.9%–20.9%** relative to `v1.0.1`. The tables below report time to complete the first trajectory, total wall time, later-trajectory throughput (`traj/hr`, averaged over trajectories after the first), and sampled process peak GPU memory separately.

![TurboCraft2 v1.0.2 vs. upstream BindCraft2 (b972681): paired campaign matrix on RTX PRO 6000, longest tested unchunked complexes across 4 NVIDIA GPUs, and memory and step-speed scaling](../.assets/turbocraft2_hero_light.svg)

---

## 1. Complete 140-Round Binder Campaigns (`b972681 → v1.0.0 → v1.0.1 → v1.0.2`)

![First-launch vs. later-trajectory speedup across releases and NVIDIA GPUs](../.assets/turbocraft2_cold_warm_pareto_light.svg)

All runs below used `--core benchmark` (`workers_per_gpu=1`, fixed seeds, relaxed acceptance filters so zero trajectories exit early, and verified 1:1 `design_hash` pairing across versions). Each entry is a single timed launch per configuration; because relaxed filters hold compute work constant rather than measuring production acceptance yield or wet-lab binding success, these numbers strictly measure computational speed and memory footprint.

### Primary Campaign Matrix (All 4 NVIDIA CUDA 13 GPUs)

| GPU SKU | Campaign (`140 rounds`) | Release | First Trajectory (`s`) | Total Wall (`s`) | Later-Traj Cycle (`s`) | Warm Throughput (`traj/hr`) | Peak GPU Memory (`GiB`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **RTX PRO 6000** (`96 GB`, `600 W`) | `PD-L1 Fixed` (`179 aa`, 3t, `sc=10`) | `b972681` | `257.9 s` | `373.7 s` | `56.8 s` | `63.4 /hr` | `8.80 GiB` |
| | | `v1.0.0` | `225.3 s` (`1.14×`) | `303.2 s` (`1.23×`) | `38.0 s` | `94.8 /hr` (`1.50×`) | `8.81 GiB` |
| | | `v1.0.1` | `105.9 s` (`2.43×`) | `176.1 s` (`2.12×`) | `34.2 s` | `105.2 /hr` (`1.66×`) | `4.81 GiB` (`-45.4%`) |
| | | **`v1.0.2`** | **`95.5 s`** (**`2.70×`**) | **`166.3 s`** (**`2.25×`**) | **`34.3 s`** | **`104.9 /hr`** (**`1.65×`**) | **`4.79 GiB`** (**`-45.5%`**) |
| **RTX PRO 6000** | `PD-L1 Varlen` (`[60,100]`, 4t, `sc=2`) | `b972681` | `280.2 s` | `663.6 s` | `126.5 s` | `28.5 /hr` | `8.85 GiB` |
| | | `v1.0.0` | `285.1 s` (`0.98×`) | `582.0 s` (`1.14×`) | `97.8 s` | `36.8 /hr` (`1.29×`) | `8.85 GiB` |
| | | `v1.0.1` | `118.3 s` (`2.37×`) | `299.2 s` (`2.22×`) | `59.5 s` | `60.5 /hr` (`2.13×`) | `4.83 GiB` (`-45.4%`) |
| | | **`v1.0.2`** | **`91.5 s`** (**`3.06×`**) | **`241.1 s`** (**`2.75×`**) | **`48.9 s`** | **`73.7 /hr`** (**`2.59×`**) | **`4.82 GiB`** (**`-45.6%`**) |
| **RTX PRO 6000** | `IL-2R Receptor` (`457 aa`, 2t, `sc=2`) | `b972681` | `665.5 s` | `1,112.8 s` | `445.1 s` | `8.1 /hr` | `32.81 GiB` |
| | | `v1.0.0` | `437.9 s` (`1.52×`) | `683.9 s` (`1.63×`) | `244.1 s` | `14.8 /hr` (`1.82×`) | `21.10 GiB` (`-35.7%`) |
| | | `v1.0.1` | `315.3 s` (`2.11×`) | `559.5 s` (`1.99×`) | `242.5 s` | `14.8 /hr` (`1.84×`) | `13.10 GiB` (`-60.1%`) |
| | | **`v1.0.2`** | **`248.7 s`** (**`2.68×`**) | **`440.4 s`** (**`2.53×`**) | **`189.5 s`** | **`19.0 /hr`** (**`2.35×`**) | **`12.79 GiB`** (**`-61.0%`**) |
| **H100 80GB PCIe** (`350 W` active) | `PD-L1 Fixed` (`179 aa`, 3t, `sc=10`) | `b972681` | `268.4 s` | `413.3 s` | `71.2 s` | `50.5 /hr` | `8.71 GiB` |
| | | `v1.0.0` | `236.7 s` (`1.13×`) | `336.7 s` (`1.23×`) | `48.7 s` | `73.9 /hr` (`1.46×`) | `8.71 GiB` |
| | | `v1.0.1` | `121.5 s` (`2.21×`) | `221.0 s` (`1.87×`) | `48.7 s` | `73.9 /hr` (`1.46×`) | `4.72 GiB` (`-45.9%`) |
| | | **`v1.0.2`** | **`113.2 s`** (**`2.37×`**) | **`211.5 s`** (**`1.95×`**) | **`48.2 s`** | **`74.7 /hr`** (**`1.48×`**) | **`4.70 GiB`** (**`-46.1%`**) |
| **H100 80GB PCIe** | `PD-L1 Varlen` (`[60,100]`, 4t, `sc=2`) | `b972681` | `273.5 s` | `673.1 s` | `131.5 s` | `27.4 /hr` | `8.76 GiB` |
| | | `v1.0.0` | `243.3 s` (`1.12×`) | `574.8 s` (`1.17×`) | `108.9 s` | `33.0 /hr` (`1.21×`) | `8.76 GiB` |
| | | `v1.0.1` | `141.5 s` (`1.93×`) | `361.7 s` (`1.86×`) | `72.3 s` | `49.8 /hr` (`1.82×`) | `4.74 GiB` (`-45.9%`) |
| | | **`v1.0.2`** | **`108.9 s`** (**`2.51×`**) | **`296.9 s`** (**`2.27×`**) | **`61.6 s`** | **`58.4 /hr`** (**`2.13×`**) | `8.72 GiB` |
| **H100 80GB PCIe** | `IL-2R Receptor` (`457 aa`, 2t, `sc=2`) | `b972681` | `659.3 s` | `1,095.9 s` | `433.8 s` | `8.3 /hr` | `32.72 GiB` |
| | | `v1.0.0` | `493.3 s` (`1.34×`) | `795.6 s` (`1.38×`) | `299.5 s` | `12.0 /hr` (`1.45×`) | `20.71 GiB` (`-36.7%`) |
| | | `v1.0.1` | `395.3 s` (`1.67×`) | `722.7 s` (`1.52×`) | `325.6 s` | `11.1 /hr` (`1.33×`) | `12.72 GiB` (`-61.1%`) |
| | | **`v1.0.2`** | **`333.3 s`** (**`1.98×`**) | **`605.7 s`** (**`1.81×`**) | **`270.3 s`** | **`13.3 /hr`** (**`1.60×`**) | **`12.70 GiB`** (**`-61.2%`**) |
| **A100 80GB PCIe** (`300 W`) | `PD-L1 Fixed` (`179 aa`, 3t, `sc=10`) | `b972681` | `285.7 s` | `473.4 s` | `92.6 s` | `38.9 /hr` | `8.54 GiB` |
| | | `v1.0.0` | `252.3 s` (`1.13×`) | `381.1 s` (`1.24×`) | `63.1 s` | `57.1 /hr` (`1.47×`) | `8.53 GiB` |
| | | `v1.0.1` | `129.6 s` (`2.21×`) | `259.0 s` (`1.83×`) | `63.3 s` | `56.8 /hr` (`1.46×`) | `4.53 GiB` (`-47.0%`) |
| | | **`v1.0.2`** | **`124.5 s`** (**`2.30×`**) | **`255.9 s`** (**`1.85×`**) | **`64.3 s`** | **`56.0 /hr`** (**`1.44×`**) | **`4.51 GiB`** (**`-47.1%`**) |
| **A100 80GB PCIe** | `PD-L1 Varlen` (`[60,100]`, 4t, `sc=2`) | `b972681` | `302.0 s` | `783.6 s` | `158.7 s` | `22.7 /hr` | `8.59 GiB` |
| | | `v1.0.0` | `260.1 s` (`1.16×`) | `633.4 s` (`1.24×`) | `122.6 s` | `29.4 /hr` (`1.29×`) | `8.57 GiB` |
| | | `v1.0.1` | `155.8 s` (`1.94×`) | `422.3 s` (`1.86×`) | `87.7 s` | `41.0 /hr` (`1.81×`) | `8.55 GiB` |
| | | **`v1.0.2`** | **`116.0 s`** (**`2.60×`**) | **`346.5 s`** (**`2.26×`**) | **`75.8 s`** | **`47.5 /hr`** (**`2.09×`**) | **`4.53 GiB`** (**`-47.3%`**) |
| **A100 80GB PCIe** | `IL-2R Receptor` (`457 aa`, 2t, `sc=2`) | `b972681` | `911.7 s` | `1,621.1 s` | `705.6 s` | `5.1 /hr` | `32.55 GiB` |
| | | `v1.0.0` | `617.8 s` (`1.48×`) | `1,045.0 s` (`1.55×`) | `423.6 s` | `8.5 /hr` (`1.67×`) | `20.53 GiB` (`-36.9%`) |
| | | `v1.0.1` | `489.9 s` (`1.86×`) | `913.5 s` (`1.77×`) | `421.6 s` | `8.5 /hr` (`1.67×`) | `12.53 GiB` (`-61.5%`) |
| | | **`v1.0.2`** | **`422.3 s`** (**`2.16×`**) | **`788.4 s`** (**`2.06×`**) | **`364.2 s`** | **`9.9 /hr`** (**`1.94×`**) | **`12.51 GiB`** (**`-61.5%`**) |
| **L40 48GB** (`300 W`) | `PD-L1 Fixed` (`179 aa`, 3t, `sc=10`) | `b972681` | `353.2 s` | `545.0 s` | `94.4 s` | `38.1 /hr` | `8.55 GiB` |
| | | `v1.0.0` | `300.6 s` (`1.17×`) | `418.7 s` (`1.30×`) | `57.6 s` | `62.5 /hr` (`1.64×`) | `8.54 GiB` |
| | | `v1.0.1` | `145.1 s` (`2.43×`) | `259.7 s` (`2.10×`) | `56.1 s` | `64.1 /hr` (`1.68×`) | `4.54 GiB` (`-47.0%`) |
| | | **`v1.0.2`** | **`135.7 s`** (**`2.60×`**) | **`250.8 s`** (**`2.17×`**) | **`56.6 s`** | **`63.6 /hr`** (**`1.67×`**) | **`4.52 GiB`** (**`-47.1%`**) |
| **L40 48GB** | `PD-L1 Varlen` (`[60,100]`, 4t, `sc=2`) | `b972681` | `365.0 s` | `910.8 s` | `179.6 s` | `20.0 /hr` | `8.59 GiB` |
| | | `v1.0.0` | `315.3 s` (`1.16×`) | `743.2 s` (`1.23×`) | `139.7 s` | `25.8 /hr` (`1.29×`) | `8.58 GiB` |
| | | `v1.0.1` | `176.0 s` (`2.07×`) | `451.0 s` (`2.02×`) | `90.6 s` | `39.7 /hr` (`1.98×`) | `8.56 GiB` |
| | | **`v1.0.2`** | **`131.2 s`** (**`2.78×`**) | **`356.6 s`** (**`2.55×`**) | **`74.0 s`** | **`48.7 /hr`** (**`2.43×`**) | `8.54 GiB` |
| **L40 48GB** | `IL-2R Receptor` (`457 aa`, 2t, `sc=2`) | `b972681` | `1,287.0 s` | `2,291.7 s` | `1,000.5 s` | `3.6 /hr` | `33.21 GiB` |
| | | `v1.0.0` | `840.5 s` (`1.53×`) | `1,426.2 s` (`1.61×`) | `582.3 s` | `6.2 /hr` (`1.72×`) | `21.20 GiB` (`-36.2%`) |
| | | `v1.0.1` | `671.1 s` (`1.92×`) | `1,255.9 s` (`1.82×`) | `582.8 s` | `6.2 /hr` (`1.72×`) | `13.19 GiB` (`-60.3%`) |
| | | **`v1.0.2`** | **`552.2 s`** (**`2.33×`**) | **`1,029.4 s`** (**`2.23×`**) | **`474.9 s`** | **`7.6 /hr`** (**`2.11×`**) | **`13.52 GiB`** (**`-59.3%`**) |

*(Notes: On H100 PCIe, `v1.0.2` recovered `IL-2R` warm throughput to `13.3 /hr`, `+20%` over `v1.0.1` and `+11%` over `v1.0.0`. On two-trajectory `IL-2R` runs, warm throughput reflects the single second trajectory; on four-trajectory variable-length `PD-L1` runs, the three warm trajectories have different binder lengths (`63`, `70`, `94` aa) with within-run cycle spreads of `17.8%–36.1%`.)*

### Release-to-Release Nuances (`v1.0.1 → v1.0.2`)

While `v1.0.2` delivers large gains over `v1.0.1` on variable-length campaigns (`-17.9%` to `-20.9%` wall time), `IL-2R` (`+16%` to `+28%` warm rate), antibody runs (`+11%` to `+66%` warm rate), and one-time `warmup` (`-16%` to `-26%`), not every metric moved strictly down relative to `v1.0.1`:

| Observation (`v1.0.1 → v1.0.2`) | Detail |
| --- | --- |
| **Fixed `PD-L1` warm rate** | Nearly flat across the four cards (`105.2 → 104.9 /hr` RTX, `73.9 → 74.7` H100, `56.8 → 56.0` A100, `64.1 → 63.6` L40) even though cold first-trajectory time fell on all four. |
| **Post-`warmup` first trajectory (Run C)** | One-time `warmup` dropped `16%–26%` on all four cards, while the subsequent cached 1-trajectory launch was flat or `0.1–2.8 s` longer on three cards (`55.0 → 56.7 s` RTX, `77.2 → 76.7 s` H100, `91.3 → 91.5 s` A100, `91.7 → 94.5 s` L40). |
| **Variable-length `PD-L1` peak memory** | `H100` process peak rose `4.74 → 8.72 GiB` (`+84%`, matching upstream's `8.76 GiB`), while `A100` moved in the opposite direction (`8.55 → 4.53 GiB`); `L40` stayed near `8.54 GiB` and `RTX PRO 6000` near `4.82 GiB`. |
| **Small `179 aa` design-step allocator peak** | Rose `1.24–1.25 → 1.38 GiB` (`+10%–11%`) across all four cards in Tier 1/3 probes (still `-15%` below upstream's `1.62 GiB`). |
| **Small peak-memory upticks vs. `v1.0.1`** | `L40` `IL-2R` rose `13.19 → 13.52 GiB` (`-59.3%` vs. upstream `33.21 GiB`), and `RTX PRO 6000` `IL-2R + VHH` rose `13.61 → 13.84 GiB` (`-36.0%` vs. upstream `21.64 GiB`). |

---

## 2. Antibody (`VHH` & `scFv`) & Hero-GPU Supplemental Campaigns (`RTX PRO 6000`)

![Antibody VHH and scFv paired campaign speedups and peak GPU memory reductions on RTX PRO 6000](../.assets/turbocraft2_antibody_light.svg)

All three antibody rows below come strictly from the paired supplemental antibody ledger ([`benchmarks/ledger/supplemental/antibody_rtx_pro_6000.json`](https://github.com/cytokineking/TurboCraft2/blob/v1.0.2/benchmarks/ledger/supplemental/antibody_rtx_pro_6000.json)): `b972681` and `v1.0.1` were measured together in the earlier supplemental session on the same RTX PRO 6000 hardware class, and `v1.0.2` ran on the Split-Canary-qualified `v1.0.2` RTX PRO 6000 host with 3/3 verified 1:1 `design_hash` pairing (`pdl1_vhh` `v1.0.2` is the same run stored in both the primary and supplemental ledgers). Validation runs two multimer checkpoints on both the target-bound complex and binder-alone states. Because each antibody launch runs two trajectories, the warm rate reflects the second trajectory (`PD-L1 + VHH` full two-trajectory throughput is `38.6 /hr`, up from `14.2 /hr` upstream).

| Supplemental Case (`140 rounds`, RTX PRO 6000) | `b972681` | `v1.0.1` | **`v1.0.2`** | Key Takeaway |
| --- | --- | --- | --- | --- |
| **`PD-L1 + VHH`** (`242/244 aa`, 2t, `sc=4`) | 1st `311.8 s` · Wall `505.5 s` · 2nd `18.9 /hr` · `8.83 GiB` | 1st `145.3 s` · Wall `252.6 s` · 2nd `34.3 /hr` · `5.48 GiB` | **1st `121.6 s` (`2.56×`) · Wall `186.6 s` (`2.71×`) · 2nd `57.0 /hr` (`3.02×`) · `5.42 GiB`** | **`2.71×` end-to-end wall & `3.02×` 2nd-traj rate** (`+66%` over `v1.0.1`), `9.8×` shorter T1 post-design interval & **`-39%` peak memory** |
| **`PD-L1 + scFv`** (`338/342 aa`, 2-chain H+L, 2t, `sc=4`) | 1st `449.4 s` · Wall `757.1 s` · 2nd `11.8 /hr` · `16.82 GiB` | 1st `219.4 s` · Wall `366.8 s` · 2nd `24.8 /hr` · `8.81 GiB` | **1st `193.5 s` (`2.32×`) · Wall `326.8 s` (`2.32×`) · 2nd `27.5 /hr` (`2.32×`) · `8.79 GiB`** | **`2.32×` wall & 2nd-traj speedup**, `7.4×` shorter T1 post-design interval vs. upstream (`13.6 → 16.0 s` vs. `v1.0.1`) & **`-48%` peak memory** |
| **`IL-2R + VHH`** (`514/516 aa`, receptor+VHH, 2t, `sc=4`) | 1st `719.7 s` · Wall `1,375.2 s` · 2nd `5.5 /hr` · `21.64 GiB` | 1st `378.5 s` · Wall `728.7 s` · 2nd `10.3 /hr` · `13.61 GiB` | **1st `326.4 s` (`2.20×`) · Wall `603.2 s` (`2.28×`) · 2nd `13.1 /hr` (`2.37×`) · `13.84 GiB`** | **`2.28×` wall & `2.37×` 2nd-traj rate** (`+27%` over `v1.0.1`), `6.1×` shorter T1 post-design interval & **`-36%` peak memory** |
| **`PD-L1 Default Workers`** (`workers_per_gpu="auto"`, 6t, `sc=2`) | `436.0 s` wall (`6` workers) · `49.5 /hr` · `37.17 GiB` | `258.7 s` wall (`1` worker, `1.69×`) · `83.5 /hr` · `4.81 GiB` | **`233.8 s` wall (`1` worker, `1.87×`) · `92.4 /hr` · `4.79 GiB`** | Single-worker `v1.0.2` beats upstream's 6-worker default by **`1.87×`** at **`87.1%` (`7.8×`) lower peak memory** |
| **`PD-L1 Fallback Check`** (`fast_kernels=false`, 1t, `sc=2`) | *(Not matched — `pdl1_fixed` uses 3t, `sc=10`)* | 1st `246.8 s` · `8.79 GiB` | **1st `246.2 s` · `8.79 GiB`** | Functional fallback verification (confirms `fast_kernels=false` path & canonical `design_hash` match; not a speedup comparison) |

---

## 3. Startup, Persistent Cache & `turbocraft2 warmup`

![Launch-to-exit wall-clock cold-start and warm-cache breakdown on RTX PRO 6000](../.assets/turbocraft2_cold_breakdown_light.svg)

`turbocraft2 warmup <settings.json>` pre-compiles a campaign's design, ProteinMPNN, and validation executables into JAX's persistent on-disk cache. In **`v1.0.2`**, one-time `warmup` takes **16%–26% less time** than in `v1.0.1` (`78.7–108.3 s` vs. `104.7–136.8 s`).

Because JAX's persistent disk cache also accelerates repeat launches on upstream `b972681`, the table below keeps the two repeat-launch paths separate:
- **Run B (repeat launch after a previous design):** `v1.0.2` finishes its first trajectory in **`52.1–89.4 s`** (**`1.60×–1.78×`** vs. cached upstream).
- **Run C (repeat launch after explicit `turbocraft2 warmup`, excluding upfront warmup cost):** `v1.0.2` finishes its first trajectory in **`56.7–94.5 s`** (**`1.56×–1.68×`** vs. cached upstream).

Across every Run B and Run C invocation, monitoring confirmed a **net change of `0` cache files `≥ 1 MiB`** (`484–486` cache hits in Run B; `412` cache hits and `74` small misses in Run C, vs. `718` hits in cached upstream).

| GPU SKU (`PD-L1 Fixed`, 1-Traj Subprocess) | `b972681` Empty Cache | `b972681` Repeat (Run B) | `v1.0.2` Repeat After Design (Run B) | Run B vs. Cached `b972681` | One-Time `v1.0.2` `warmup` (`vs. v1.0.1`) | **`v1.0.2` After `warmup` (Run C, excl. warmup)** |
| --- | --- | --- | --- | --- | --- | --- |
| **RTX PRO 6000** | `257.9 s` | `90.1 s` (`718` hits) | **`52.1 s`** (`486` hits) | **`1.73×`** | **`78.7 s`** (`-26%`) | **`56.7 s`** (`412` hits · **`1.59×`** vs. cached) |
| **H100 80GB PCIe** | `268.4 s` | `121.1 s` (`718` hits) | **`73.4 s`** (`484` hits) | **`1.65×`** | **`84.8 s`** (`-19%`) | **`76.7 s`** (`412` hits · **`1.58×`** vs. cached) |
| **A100 80GB PCIe** | `285.7 s` | `142.4 s` (`718` hits) | **`88.9 s`** (`486` hits) | **`1.60×`** | **`87.7 s`** (`-16%`) | **`91.5 s`** (`412` hits · **`1.56×`** vs. cached) |
| **L40 48GB** | `353.2 s` | `159.1 s` (`718` hits) | **`89.4 s`** (`486` hits) | **`1.78×`** | **`108.3 s`** (`-21%`) | **`94.5 s`** (`412` hits · **`1.68×`** vs. cached) |

---

## 4. Largest Tested Unchunked Complexes (Single Design Step)

![Unchunked memory scaling and tested size frontier across RTX PRO 6000, H100 PCIe, A100 PCIe, and L40 48GB](../.assets/turbocraft2_capacity_light.svg)

To measure physical single-step headroom without attention chunking, Tier 3 probes one forced-unchunked design gradient step (`subbatch_size=None`, `model_1_multimer_v3`) across total complex lengths `N ∈ {179, 457, 617, 768, 896, 1024, 1152, 1280}` (target + binder residues). Note that `1,280 aa` was the highest rung tested on the three 80–96 GB cards (passing rungs establish a lower bound; unattempted higher rungs were not measured).

- **`A100 80GB PCIe` gained `1,152 → 1,280 aa`** in `v1.0.2` (`40.24 GiB` JAX allocator / `59.91 GiB` sampled process peak; `32.11 s/step`).
- **`L40 48GB` restored `896 aa`** in `v1.0.2` (`21.06 GiB` JAX / `33.78 GiB` process peak; `14.64 s/step`, matching upstream's `14.26 s/step` at `617 aa`), recovering from `v1.0.1`'s CUDA-graph launch error at `896 aa`; `1,024 aa` stops at the software memory guard.
- **`RTX PRO 6000` runs `1,280 aa` at `13.24 s/step`** (`42.59 GiB` JAX / `71.99 GiB` process peak) — faster than upstream `b972681` ran `896 aa` (`14.89 s/step` at `41.09 GiB` JAX).

| GPU SKU (Usable VRAM) | Release | `N=617` | `N=768` | `N=896` | `N=1024` | `N=1152` | `N=1280` | Longest Tested OK (Step Time · Process Peak) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **RTX PRO 6000** (`95.59 GiB`) | `b972681` | `18.10` | `28.07` | `41.09` | **OOM** (`64.7 GiB` req) | — | — | `896 aa` (`14.89 s` · `72.96 GiB`) |
| **RTX PRO 6000** (`95.59 GiB`) | `v1.0.1` | `11.00` | `15.63` | `21.11` | `27.42` | `34.57` | `42.55` | `1,280 aa*` (`18.60 s` · `72.01 GiB`) |
| **RTX PRO 6000** (`95.59 GiB`) | **`v1.0.2`** | `10.98` | `15.61` | `21.10` | **`27.42`** | **`34.58`** | **`42.59`** | **`1,280 aa*`** (**`13.24 s`** · `71.99 GiB`) |
| **H100 80GB PCIe** (`79.65 GiB`) | `b972681` | `18.41` | `28.51` | `41.69` | **OOM** (`68.0 GiB` req) | — | — | `896 aa` (`13.60 s` · `70.50 GiB`) |
| **H100 80GB PCIe** (`79.65 GiB`) | `v1.0.1` | `11.08` | `15.76` | `21.27` | `27.64` | `34.84` | `42.90` | `1,280 aa*` (`27.72 s` · `60.06 GiB`) |
| **H100 80GB PCIe** (`79.65 GiB`) | **`v1.0.2`** | `10.98` | `15.63` | `21.11` | **`27.44`** | **`34.60`** | **`42.59`** | **`1,280 aa*`** (**`22.90 s`** · `60.06 GiB`) |
| **A100 80GB PCIe** (`80.00 GiB`) | `b972681` | `18.68` | `28.91` | `42.24` | **OOM** (`60.8 GiB` req) | — | — | `896 aa` (`20.72 s` · `60.41 GiB`) |
| **A100 80GB PCIe** (`80.00 GiB`) | `v1.0.1` | `11.39` | `16.20` | `21.88` | `28.42` | `35.84` | Guard refusal | `1,152 aa` (`26.56 s` · `59.91 GiB`) |
| **A100 80GB PCIe** (`80.00 GiB`) | **`v1.0.2`** | `10.35` | `14.74` | `19.91` | **`25.89`** | **`32.67`** | **`40.24`** | **`1,280 aa*`** (**`32.11 s`** · `59.91 GiB`) |
| **L40 48GB** (`44.99 GiB`) | `b972681` | `18.79` | **OOM** (`30.8 GiB` req) | — | — | — | — | `617 aa` (`14.26 s` · `34.46 GiB`) |
| **L40 48GB** (`44.99 GiB`) | `v1.0.1` | `11.50` | `16.38` | Graph err* | Guard refusal | — | — | `768 aa` (`12.38 s` · `20.49 GiB`) |
| **L40 48GB** (`44.99 GiB`) | **`v1.0.2`** | `10.94` | **`15.59`** | **`21.06`** | Guard refusal | — | — | **`896 aa`** (**`14.64 s`** · `33.78 GiB`) |

*Values in the `N=617..1280` columns are JAX allocator peak (`GiB`); the rightmost column lists warm single-step time and sampled process peak (`NVML`, which includes CUDA workspaces and framework overhead). Default campaigns use `subbatch_size="auto"`, which selects chunked attention above `768` padded residues on 48 GB GPUs (`1,024` on 80–96 GB GPUs).*

---

## 5. Per-Step AlphaFold 2 Microbenchmarks & First-Use Compile Overhead (Tier 1)

![Per-step AlphaFold 2 warm design, warm candidate refold, and first-use validation compile speedups across RTX PRO 6000, H100, A100, and L40](../.assets/turbocraft2_cuda_scaling_light.svg)

Isolated subprocess probes measure one warm design step (`model_1_multimer_v3`, 1 recycle, `dropout=False`), one warm candidate refold (`model_4_multimer_v3`, 3 recycles), and estimated first-use compile overhead (`cold first call − warm median`). In `v1.0.2`, `pad_design_chains` pads total complex length to a multiple of `32` (`192 / 480 / 640` for `179 / 457 / 617 aa` inputs, whereas earlier releases padded the binder chain separately to `179 / 483 / 643`; validation uses `192 / 480 / 640` across all versions). Across all four NVIDIA GPUs, `v1.0.2` accelerates warm design steps **`1.46×–2.39×`**, warm 3-recycle refolds **`1.66×–2.32×`**, first-use design compile **`1.53×–2.05×`**, and first-use 3-recycle validation compile **`3.94×–4.79×`**:

| GPU SKU | Complex Size (`N`) | Warm Design Step (`b972681 → v1.0.2`) | Design Compile Est. (`b972681 → v1.0.2`) | Warm 3-Rec Refold (`b972681 → v1.0.2`) | Val Compile Est. (`b972681 → v1.0.2`) | Design Step JAX Peak |
| --- | --- | --- | --- | --- | --- | --- |
| **RTX PRO 6000** | Small (`179 aa`) | `348.5 → 214.8 ms` (**`1.62×`**) | `50.1 → 27.9 s` (**`1.79×`**) | `314.4 → 150.5 ms` (**`2.09×`**) | `48.6 → 10.8 s` (**`4.51×`**) | `1.62 → 1.38 GiB` (`-15%`) |
| **RTX PRO 6000** | Medium (`457 aa`) | `3,337.7 → 1,400.4 ms` (**`2.38×`**) | `55.0 → 28.3 s` (**`1.94×`**) | `2,109.7 → 1,050.4 ms` (**`2.01×`**) | `52.7 → 11.6 s` (**`4.53×`**) | `9.54 → 6.34 GiB` (`-34%`) |
| **RTX PRO 6000** | Large (`617 aa`) | `6,561.9 → 2,744.2 ms` (**`2.39×`**) | `62.0 → 30.2 s` (**`2.05×`**) | `4,836.9 → 2,086.3 ms` (**`2.32×`**) | `56.7 → 11.8 s` (**`4.79×`**) | `18.10 → 10.98 GiB` (`-39%`) |
| **H100 80GB PCIe** | Small (`179 aa`) | `431.8 → 295.5 ms` (**`1.46×`**) | `49.7 → 30.7 s` (**`1.62×`**) | `390.3 → 220.2 ms` (**`1.77×`**) | `47.3 → 11.4 s` (**`4.14×`**) | `1.62 → 1.38 GiB` (`-15%`) |
| **H100 80GB PCIe** | Medium (`457 aa`) | `3,150.7 → 1,993.5 ms` (**`1.58×`**) | `54.3 → 29.8 s` (**`1.82×`**) | `2,325.1 → 1,403.7 ms` (**`1.66×`**) | `49.8 → 11.8 s` (**`4.22×`**) | `9.43 → 6.34 GiB` (`-33%`) |
| **H100 80GB PCIe** | Large (`617 aa`) | `5,926.6 → 3,715.0 ms` (**`1.60×`**) | `56.0 → 30.4 s` (**`1.84×`**) | `5,144.4 → 2,609.5 ms` (**`1.97×`**) | `53.0 → 11.7 s` (**`4.55×`**) | `18.41 → 10.98 GiB` (`-40%`) |
| **A100 80GB PCIe** | Small (`179 aa`) | `595.7 → 394.8 ms` (**`1.51×`**) | `46.2 → 29.8 s` (**`1.55×`**) | `515.1 → 308.8 ms` (**`1.67×`**) | `46.8 → 11.0 s` (**`4.25×`**) | `1.62 → 1.38 GiB` (`-15%`) |
| **A100 80GB PCIe** | Medium (`457 aa`) | `5,204.7 → 2,660.3 ms` (**`1.96×`**) | `50.7 → 28.8 s` (**`1.76×`**) | `3,465.0 → 1,964.4 ms` (**`1.76×`**) | `50.5 → 11.5 s` (**`4.39×`**) | `9.76 → 6.06 GiB` (`-38%`) |
| **A100 80GB PCIe** | Large (`617 aa`) | `9,291.6 → 5,016.1 ms` (**`1.85×`**) | `56.9 → 30.3 s` (**`1.88×`**) | `7,508.6 → 3,628.5 ms` (**`2.07×`**) | `55.0 → 12.0 s` (**`4.60×`**) | `18.68 → 10.36 GiB` (`-45%`) |
| **L40 48GB** | Small (`179 aa`) | `588.1 → 357.0 ms` (**`1.65×`**) | `63.9 → 41.9 s` (**`1.53×`**) | `538.3 → 250.4 ms` (**`2.15×`**) | `58.3 → 14.8 s` (**`3.94×`**) | `1.62 → 1.38 GiB` (`-15%`) |
| **L40 48GB** | Medium (`457 aa`) | `7,388.5 → 3,501.6 ms` (**`2.11×`**) | `69.6 → 44.7 s` (**`1.56×`**) | `5,325.3 → 2,660.2 ms` (**`2.00×`**) | `66.4 → 16.7 s` (**`3.99×`**) | `9.76 → 6.33 GiB` (`-35%`) |
| **L40 48GB** | Large (`617 aa`) | `14,271.5 → 6,754.1 ms` (**`2.11×`**) | `77.6 → 47.3 s` (**`1.64×`**) | `10,968.5 → 5,179.0 ms` (**`2.12×`**) | `72.4 → 16.3 s` (**`4.45×`**) | `18.79 → 10.94 GiB` (`-42%`) |

---

## 6. Apple Silicon M5 Max Metal (`128 GB Unified`, `v1.0.1` Ledger)

Because `v1.0.2` changes target NVIDIA CUDA, Apple Silicon numbers below come from the `v1.0.1` Metal Epoch-1 ledger (`metal-jax0.11.2-metaljax0.11.9-e1`, `metaljax==0.11.9+fbc4`), comparing `fast_kernels=true` (M5 NAX Flash Triangle Attention + 1-dispatch Metal LayerNorm + PG4 TriMul + Metal Threefry + `unchunked_max_len=1024`) against matched same-commit `fast_kernels=false` portable Metal (`unchunked_max_len=384`; Metal compatibility helpers remain active in both arms).

![TurboCraft2 v1.0.1 Apple Silicon M5 Max Metal speedups, end-to-end campaign throughput, and unified memory capacity](../.assets/turbocraft2_apple_silicon_light.svg)

### Tier 1 Per-Step Microbenchmarks (Apple M5 Max Metal, `v1.0.1`)

| Workload (`N`, Grad Pad) | Warm Design Step (`fk=off → fk=on`) | Warm 3-Rec Refold (`fk=off → fk=on`) | JAX Peak Unified Mem | First-Call Cold+Exec (`fk=on`, Grad / Val) |
| --- | --- | --- | --- | --- |
| **Small** (`179`, pad `179`) | `2.07 → 0.82 s` (**`2.53×`**) | `1.91 → 0.76 s` (**`2.53×`**) | `7.24 → 4.13 GiB` (**`-43%`**) | `3.91 s` / `1.95 s` |
| **Medium** (`457`, pad `483`) | `27.42 → 7.53 s` (**`3.64×`**) | `16.26 → 5.96 s` (**`2.73×`**) | `14.40 → 12.27 GiB` (**`-15%`**) | `10.62 s` / `6.31 s` |
| **Large** (`617`, pad `643`) | Unmeasured (`fk=off` omitted)* → **`15.14 s`** | Unmeasured (`fk=off` omitted)* → **`11.09 s`** | **`15.51 GiB`** (unchunked) | `17.27 s` / `11.54 s` |

*\*The canonical `v1.0.1_metal_fk_off` ledger records `small_179` and `medium_457` only (`large_617` was omitted from the `fk=off` arm).*

### Tier 2 Campaigns & Tier 3 Unchunked Capacity (`v1.0.1` Metal NAX)

| Benchmark (`Apple M5 Max`, `fast_kernels=true`) | First Trajectory | Total Wall | Later-Traj Cycle | Warm Throughput | Peak Unified Memory |
| --- | --- | --- | --- | --- | --- |
| **`PD-L1 Fixed`** (`179 aa`, 3t, `sc=10`, 140 rounds) | `153.2 s` | `422.0 s` | `134.2 s` | **`26.8 traj/hr`** | — |
| **`PD-L1 Varlen`** (`[60,100]`, 4t, `sc=2`, 140 rounds) | `185.7 s` | `647.4 s` | `153.8 s` | **`23.4 traj/hr`** | — |
| **`IL-2R Receptor`** (`457 aa`, 2t, `sc=2`, 140 rounds) | `1,084.3 s` | `2,137.4 s` | `1,052.7 s` | **`3.4 traj/hr`** | — |
| **Longest Tested Unchunked Step (`179 → 1,024 aa`)** | — | — | `0.92 s` (`179`) → `56.8 s` (`1024`) | **`≤ 1,024 aa` single step** | **`33.65 GiB`** JAX / `128 GB` |

---

## 7. Methodology, Implementation Notes & Historical Studies

### Frozen Stack-Epoch Standard & Split-Canary Host Qualification

All official benchmarks are executed by [`benchmarks/suite.py`](https://github.com/cytokineking/TurboCraft2/blob/v1.0.2/benchmarks/suite.py), persisted as raw JSON provenance under [`benchmarks/ledger/`](https://github.com/cytokineking/TurboCraft2/tree/v1.0.2/benchmarks/ledger), and rendered directly to SVG by [`benchmarks/plot.py`](https://github.com/cytokineking/TurboCraft2/blob/v1.0.2/benchmarks/plot.py):

- **Locked CUDA 13 Runtime Stack (`cuda13-jax0.11.2-cueq0.14.0-e1`):** One non-editable, dependencies-only Python 3.12 virtualenv shared across detached git worktrees (`b972681`, `v1.0.0`, `v1.0.1`, `v1.0.2`), enforcing exact versions `jax==0.11.2`, `jaxlib==0.11.2`, `jax-cuda13-plugin==0.11.2`, `jax-cuda13-pjrt==0.11.2`, `cuequivariance==0.14.0`, `cuequivariance-jax==0.14.0`, `cuequivariance-ops-cu13==0.14.0`, and `cuequivariance-ops-jax-cu13==0.14.0` on NVIDIA R580+ CUDA 13 drivers.
- **4-Cache Hermetic Isolation:** Every cold invocation runs inside a fresh temporary isolation root pinning separate `XDG_CACHE_HOME`, `JAX_COMPILATION_CACHE_DIR`, `TRITON_CACHE_DIR`, and `CUDA_CACHE_PATH` directories and stripping `BC2_*`, `JAX_*`, `XLA_FLAGS`, `PYTHONOPTIMIZE`, and editable import finders.
- **Operational Timing Definitions:** "First trajectory" (`ttfd_s`) is measured on a monotonic wall clock from subprocess launch to the trajectory-2 header marker (or campaign-done marker on 1-trajectory runs). "Warm throughput" averages the remaining cycles (`T2..TN`). Campaign peak GPU memory is sampled externally at 50 ms intervals across the process tree via `pynvml`; capacity curves report JAX allocator peak alongside sampled process peak. On `H100 PCIe`, the SKU bucket filename contains `300w` from the initial classification bucket while hardware telemetry recorded `310 W` default and `350 W` active power limit identically across all four arms.
- **Split-Canary Host Qualification:** Each `v1.0.2` host ran a 6-metric Canary probe against the frozen `v1.0.0` (`2ddb1e2`) anchor (`small_179` grad/val + `medium_457` grad, GPU latency & compile time; `GREEN` within `|ln ratio| ≤ 0.03` GPU / `≤ 0.05` compile, `AMBER` within `|ln ratio| ≤ 0.08` GPU (`-7.7%` to `+8.3%`) / `≤ 0.15` compile (`-13.9%` to `+16.2%`), `RED` abort beyond):
  - **`v1.0.2` (Single-Arm Split-Canary):** All four NVIDIA GPUs qualified `AMBER` overall with **12/12 GPU latency probes `GREEN`** (`≤ 2.5%` max drift: `RTX PRO 6000` `0.9943× / 0.9986× / 1.0007×`; `H100 PCIe` `1.0050× / 1.0048× / 1.0072×`; `A100 PCIe` `1.0117× / 1.0098× / 1.0252×`; `L40` `1.0002× / 1.0014× / 0.9948×`) and a single compile probe in the AMBER band per card (`0.9425×–1.0919×`).
  - **`v1.0.1`:** `RTX PRO 6000`, `A100 PCIe`, and `L40` paired `v1.0.0`/`v1.0.1` on the same host (retrospective GPU ratios `0.9853×–1.0070×`, all six metrics `0.9543×–1.0421×`); `H100 PCIe` gated `AMBER` (`1.0035×–1.0350×` GPU, `0.9061×` small grad compile).
- **140-Round Integrity & Derived Metadata Note:** Every campaign verifies `1_Trajectories/<design>/losses.csv` (`50 screen / 25 refine / 45 anneal / 5 harden / 15 mutate`, strict `1..N` integer round indices), exact `2_Refolded/!_Refolded.csv` candidate counts, and ordered `design_hash` sequences across versions. Note that the stored `v1.0.2` JSONs recorded derived `grad_padded_len` and `auto_unchunked_eligible` metadata using the pre-`v1.0.2` binder-only formula (`179 / 483 / 643 / 771 / 1027`), whereas `v1.0.2`'s runtime `pad_design_chains` actually padded those complexes to `192 / 480 / 640 / 768 / 1024`; the collector in `benchmarks/suite.py` has been updated for future runs, while all recorded timings, peak memory readings, and passing rung lengths stand directly as measured.

### What Each Release Changed (Implementation Summary)

- **`v1.0.0`:** Core NVIDIA CUDA fused-kernel acceleration (`cuEquivariance` Flash Triangle Attention, PG4 Triangle Multiplication, compiled inner loops) and `workers_per_gpu="auto"` defaulting to `1` when `fast_kernels=true`.
- **`v1.0.1`:** Rolled-recycle `jax.lax.scan` on CUDA validation (`num_recycle >= 2`; design gradient path keeps `scan_recycles=False`), background validation precompilation, fixed-batch `jax.vmap` ProteinMPNN sampling, asynchronous gradient steps, and `turbocraft2 warmup`.
- **`v1.0.2` (NVIDIA CUDA):**
  - **Fused Pallas Triton BF16 LayerNorm (`bindcraft/_pallas_cuda.py`):** Single-pass FP32 centered-variance forward kernel for power-of-2 channel widths (`64 / 128 / 256 / 512`), saving `(mean, rstd)` on differentiable calls, paired with a Pallas Triton `dx` backward kernel and split pure-JAX FP32 parameter reductions (`dscale`/`doffset`) that XLA dead-code-eliminates when differentiating sequence inputs only. Controlled via **`BC2_CUDA_LN_IMPL=pallas|stock`** (default `pallas`; `BC2_CUDA_FUSED_LN=0` also falls back to stock).
  - **Complex-Aligned Padding & Layout (`bindcraft/af2.py`, `bindcraft/_accel_cuda.py`):** `pad_design_chains` aligns total complex length to `length_bucket_size` (`32`), improving `N % 8` alignment for `cuEquivariance` Flash Triangle Attention and sharing buckets across variable binder lengths.
  - **No-Remat Intermediate Recycles (`bindcraft/af2.py`):** Disables checkpoint rematerialization (`effective_remat = False`) on no-grad intermediate recycle passes (`intermediate_recycle=True`) while keeping outer Evoformer checkpointing on the final gradient pass.
  - **Dead-Dropout Bypass & Post-Transpose TriMul Bias:** Statically skips inactive `ThreeFry` dropout RNG when dropout is disabled (`BC2_SKIP_DEAD_DROPOUT`, default on), and folds PG4 TriMul bias after transpose (`BC2_CUDA_TRIMUL_POST_BIAS`, default on).
  - **State-Cascaded Early-Exit Validation (`bindcraft/MPNN_stage.py`):** Under multi-state production filters, evaluates the primary state first and exits early when mandatory filters or provable ensemble bounds fail before folding secondary states (inactive under relaxed benchmark filters).
  - **TriMul & GEMM defaults kept from prior engineering ablations:** `--xla_gpu_enable_triton_gemm=false` remains default; PG4 TriMul remains default (`BC2_CUDA_TRI_MUL_IMPL=pg4`, with `cueq` and validation-only `val_cueq` available as opt-ins).

### Historical `v1.0.0` Engineering Studies (Pre-Epoch Archive, Outside `benchmarks/ledger/`)

The two reference tables below come from historical `v1.0.0` engineering studies on separate hosts (`H100 SXM5` and `L40S 48GB`, distinct from Epoch-1's `H100 PCIe` and `L40 48GB`) and are retained here as design rationale for the `workers_per_gpu=1` default and the CUDA BF16 query-chunking safety guard:

#### Multi-Worker GPU Saturation (`v1.0.0` Barrier-Synchronized Sweeps)

| GPU (Historical `v1.0.0`) | Workload | Workers (`k`) | Overlap | Aggregate Throughput | Scaling vs. `k=1` | Per-Worker Median Step | Peak VRAM (`nvidia-smi`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **H100 SXM5 80GB** | Small (`179 aa`, 15 s) | `k=1` | `100.00%` | **`4.285 steps/s`** (`65` steps) | **`1.00×`** | `233.3 ms` | — |
| **H100 SXM5 80GB** | Small (`179 aa`, 15 s) | `k=2` | `99.94%` | `4.242 steps/s` (`64` steps) | `0.99×` | `470.5 / 469.9 ms` | — |
| **RTX PRO 6000** | Small (`179 aa`, 30 s) | `k=1` | `100.00%` | **`4.657 steps/s`** (`140` steps) | **`1.00×`** | `214.4 ms` | **`2.26 GiB`** |
| **RTX PRO 6000** | Small (`179 aa`, 30 s) | `k=2` | `99.92%` | `4.639 steps/s` (`140` steps) | `1.00×` | `432.8 ms` | `4.51 GiB` (`2.0×`) |
| **RTX PRO 6000** | Small (`179 aa`, 30 s) | `k=4` | `99.96%` | `4.645 steps/s` (`140` steps) | `1.00×` | `861.3 ms` | `9.02 GiB` (`4.0×`) |
| **RTX PRO 6000** | Medium (`457 aa`, 30 s) | `k=1` | `100.00%` | **`0.559 steps/s`** (`17` steps) | **`1.00×`** | `1,787.5 ms` | **`9.55 GiB`** |
| **RTX PRO 6000** | Medium (`457 aa`, 30 s) | `k=2` | `99.94%` | `0.513 steps/s` (`16` steps) | `0.92×` (`-8%`) | `3,894.9 ms` | `19.10 GiB` (`2.0×`) |

Accordingly, `workers_per_gpu="auto"` defaults to **`1`** when `fast_kernels=true` (`7` when `fast_kernels=false`), delivering **`92.4 traj/hr` at `4.79 GiB`** vs. upstream 6-worker's **`49.5 traj/hr` at `37.17 GiB`** on the paired `PD-L1` default-worker benchmark in Section 2.

#### Cross-Architecture FP32 Oracle & `bf16_chunked(256)` Guard (`v1.0.0`, `N=275/276`)

On a 48-layer FP32 Evoformer oracle at `N=275` (`N=276` on Blackwell), upstream's query-chunked BF16 fallback (`_attend_chunked`, chunk size `256`) showed `19%–24%` single-representation error and `0.54–0.82` gradient cosine similarity across all four CUDA architectures, while `cuEquivariance` Flash Triangle Attention stayed at `0.993–0.995` cosine:

| Platform (`Arch`, Historical `v1.0.0`) | `bf16_stock` (`single_rel` / `gcos vs. FP32`) | Upstream `bf16_chunked(256)` (`single_rel` / `gcos vs. FP32`) | **TurboCraft2 `cuEq` Flash** (`single_rel` / `gcos vs. FP32`) |
| --- | --- | --- | --- |
| **A100 80GB** (`SM 8.0`) | `0.00990` / `0.99391` | `0.18993` / **`0.82465`** | **`0.00953` / `0.99456`** |
| **L40S 48GB** (`SM 8.9`) | `0.00993` / `0.99450` | `0.23983` / **`0.54426`** | **`0.00956` / `0.99498`** |
| **H100 80GB** (`SM 9.0`) | `0.01665` / `0.99170` | `0.19088` / **`0.81368`** | **`0.01626` / `0.99288`** |
| **RTX PRO 6000** (`SM 12.0`) | `0.01678` / `0.99249` | `0.24148` / **`0.54612`** | **`0.01683` / `0.99311`** |
| **Apple M5 Max Metal** *(vs. `bf16_stock`, not FP32 oracle)* | `0.00000` / `1.00000` (ref) | `0.00000` / `0.99975` (close agreement) | NAX Flash (unchunked `N <= 1024`) |

Accordingly, TurboCraft2 refuses silent fallback into CUDA BF16 query-chunked attention above `256` residues unless explicitly opted in via `BC2_ALLOW_CUDA_CHUNKED_ATTENTION=1` or `--set attention_backend=chunked` (emitting a one-time `RuntimeWarning`).

### Automated Verification Coverage (`v1.0.2`)

- **All 4 NVIDIA CUDA 13 GPUs (`RTX PRO 6000`, `H100 PCIe`, `A100 PCIe`, `L40 48GB`):** `bindcraft.selfcheck.report('cuda13', shipped_only=True, check_backend=True)` PASS and `--qualify-cuda` (cuEq attention + default PG4 selftest) PASS recorded in every canonical `v1.0.2` ledger JSON.
- **CPU Unit & Regression Test Suite:** `210 passed, 20 skipped, 0 failed` (`JAX_PLATFORMS=cpu pytest`).

---

## 8. Reproducing Benchmarks & Switching Kernels

### Reproducing the Official Epoch-Ledger Suite

To preserve Split-Canary host qualification and 1:1 `design_hash` pairing in a scratch directory, copy the frozen `b972681` and `v1.0.0` reference ledgers into the scratch directory before running a single-arm reproduction:

```bash
# 1. Seed a scratch ledger with the frozen upstream (b972681) and Canary anchor (v1.0.0) JSONs
EPOCH="cuda13-jax0.11.2-cueq0.14.0-e1"
mkdir -p "/tmp/tc2_repro_ledger/epochs/${EPOCH}"
cp -R "benchmarks/ledger/epochs/${EPOCH}/b972681" "/tmp/tc2_repro_ledger/epochs/${EPOCH}/"
cp -R "benchmarks/ledger/epochs/${EPOCH}/v1.0.0"  "/tmp/tc2_repro_ledger/epochs/${EPOCH}/"

# 2. Run the core Epoch-1 tiers for v1.0.2 (add --hero-extras for pdl1_vhh, pdl1_auto_workers, and pdl1_fast_off;
#    pdl1_scfv and il2r_vhh live in the supplemental antibody script/ledger)
python -m benchmarks.suite \
  --arms v1.0.2=v1.0.2 \
  --tiers canary,micro,campaign,capacity \
  --abort-on-red \
  --qualify-cuda \
  --ledger-dir /tmp/tc2_repro_ledger \
  --params-dir /path/to/alphafold_params

# 3. Regenerate all 14 light/dark SVGs and Markdown summary from benchmarks/ledger/
python -m benchmarks.plot --ledger-dir benchmarks/ledger --out-dir docs/.assets --emit-markdown
```

### Toggling Accelerated Kernels & Pre-Compiling with `warmup`

```bash
# Pre-compile a campaign's executables once into the persistent cache
turbocraft2 warmup examples/pdl1.json

# Accelerated default (fast_kernels=true)
turbocraft2 design examples/il2_receptor.json --core benchmark --set 'project_folder=results/il2r_fast'

# Baseline kernels & legacy worker policy (fast_kernels=false)
turbocraft2 design examples/il2_receptor.json --core benchmark --set fast_kernels=false --set 'project_folder=results/il2r_base'
# Equivalent environment variable: BC2_FAST_KERNELS=0

# Optional CUDA LayerNorm fallback (default: pallas)
BC2_CUDA_LN_IMPL=stock turbocraft2 design examples/pdl1.json
```

- On Apple Silicon Macs, Metal backend compatibility helpers remain active when `fast_kernels=false`.
- `design_hash` stays canonical across `fast_kernels=true|false` so `--core benchmark` A/B runs and `resume: true` campaigns pair 1:1, while startup kernel/device provenance is recorded in `campaign_metadata.json`.
- For additional GPU worker and memory settings, see [GPU and memory controls](installation.md#gpu-and-memory-controls).
