# Benchmarks, Methodology & Technical Notes

We timed complete 140-round binder-design runs from launch to exit across **5 NVIDIA CUDA 13 server GPUs** (`RTX PRO 6000 96 GB`, `H100 SXM5 80 GB`, `H100 PCIe 80 GB`, `A100 PCIe 80 GB`, `L40S 48 GB`), **3 physical NVIDIA CUDA 13 consumer GPUs** (`RTX 5090 32 GB`, `RTX 5080 16 GB`, `RTX 4090 24 GB`), **3 Google Cloud TPU generations** (`v5e-1` Colab 16 GB, `v6e-1`/`v6e-4` Trillium 32 GB, `v5p-1`/`v5p-8` Megacore 95.7 GiB), and **Apple Silicon** (`M5 Max 128 GB` via `metaljax 0.11.9+fbc7`). In **`v1.4.0`**, we re-benchmarked both flagship FoldJet CUDA architectures live with zero environment overrides (**`RTX PRO 6000` Blackwell `sm_120a`** at `f601e3f`, **`H100 SXM5 700 W` Hopper `sm_90a`** at `b7b1659`, plus consumer **`RTX 5090`** at `f601e3f`), projected the two secondary same-architecture SKUs (`H100 PCIe*` from `H100 SXM5`; `RTX 5080*` from `RTX PRO 6000`), and carried forward verified `v1.3.0` baselines verbatim for architectures where FoldJet defaults OFF (`A100`, `L40S`, `RTX 4090`) or kernels are unchanged (Cloud TPU, Apple Silicon).

Across NVIDIA CUDA GPUs, every benchmark pairs against unmodified upstream **BindCraft2 (`b972681`)** under `--core benchmark` (`early_exit="off"`, `workers_per_gpu=1`, identical seeds, verified 1:1 `design_hash` input/seed parity and full 140-round execution — same-host paired on `v1.3.0`, same-SKU paired on `v1.4.0`). Because real campaigns run hundreds to thousands of trajectories after the initial 1–4 compile trajectories, headline tables lead with **warm steady-state throughput (`traj/hr`)**, alongside modeled effective throughput with `--early-exit safe` / `balanced` from calibrated accepted-design replay. **TurboCraft2 `v1.4.0`** delivers **`7.49×`** modeled warm `PD-L1 + VHH` throughput on `RTX PRO 6000` (**`6.07×`** pure kernels, **`3.00×`** cold-to-cold / **`6.47×`** cached-vs-cold 2-traj wall; **`115.1 → 141.9 traj/hr`**), **`4.91×`** `scFv` (`52.2 → 58.6 /hr`), **`4.78×`** `IL-2R` (`34.5 → 38.8 /hr`, `-47%` NVML / `-42%` design JAX VRAM at `457 aa` vs. `v1.3.0`), **`4.05×`** `PD-L1 Varlen` (`102.8 → 115.7 /hr`), **`170.6 → 192.1 traj/hr`** `PD-L1 Fixed` (**`2.64×–2.97×`**), **`157.9 → 177.8 traj/hr`** on consumer `RTX 5090`, **`5.03×`** warm VHH & **`3.42×`** `IL-2R` on `H100 SXM5`, and **2×–5× larger unchunked complexes** (`1,920 aa` on 96 GB, `1,792 aa` on 80 GB, `1,280 aa` on 48 GB, `896 aa` on 24 GB, `768 aa` on 16 GB). On Cloud TPU, default-on Pallas LayerNorm + `save_pallas` remat scale cleanly across 4-chip VFIO hosts to **`259.0 → 291.6 traj/hr`** `PD-L1` and **`170.9 → 210.7 traj/hr`** `VHH`, with native TPU Mol-1 matching CUDA at **`100%` (8/8) exact rank agreement** and **`0.002` median `|Δi_pTM|`** across the 7 CUDA-passing designs.

![TurboCraft2 v1.4.0 vs. same-SKU paired BindCraft2 (b972681): 7.49x faster VHH throughput (6.07x pure kernels, 3.00x cold 2t wall), 4.91x scFv, 4.78x IL-2R, 4.05x PD-L1 campaigns, early-exit accepted and elite i_pTM >= 0.80 gains across 7 modalities, and unchunked memory and step-speed scaling to 1,920 aa](../.assets/turbocraft2_hero_light.svg)

---

## 1. Cross-Hardware Summary: `traj/hr` & Max Complex Size (`v1.4.0`)

To make cost-efficacy decisions straightforward across clouds, workstations, and laptops, the table below compares every tested accelerator on the same common `traj/hr` metrics (`PD-L1 Fixed 179 aa`, `PD-L1 + VHH 244 aa`, and `IL-2R 457 aa`) plus **maximum complex size (`aa`)**. Both **pure kernel speed (`--core benchmark`, `early_exit="off"`)** and **`--early-exit safe` / `balanced`** rates are shown (`+4.53% / +12.59%` on `PD-L1`/`IL-2R`, `+16.60% / +23.34%` on `VHH`). Upstream `b972681` speedups are reported on NVIDIA CUDA GPUs, where unmodified `b972681` runs on the same physical GPU class.

![TurboCraft2 v1.4.0 cross-hardware throughput (PD-L1 Fixed and PD-L1 + VHH trajectories per hour) and maximum complex size across Cloud TPU, NVIDIA Server and Consumer GPUs, and Apple Silicon](../.assets/turbocraft2_hardware_overview_light.svg)

| Platform / SKU | PD-L1 Fixed Warm (`traj/hr`; `+safe/+bal`) | PD-L1 8-hr Amort. | PD-L1 + VHH Warm (`traj/hr`; `+safe/+bal`) | IL-2R `457 aa` Warm (`traj/hr`) | Max Unchunked Complex (`aa`) |
| --- | --- | --- | --- | --- | --- |
| **Cloud TPU v6e-4** (`4×32 GB`, 4-chip VFIO) | **`259.0`** (`270.8–291.6`) · `3.04×` 4-chip | `257.6 /hr` | **`170.9`** (`199.2–210.7`) · `3.23×` 4-chip | **`54.9`** (`3.69×` 4-chip) | `896 aa` / chip |
| **Cloud TPU v5p-8** (`4×95.7 GiB`, 4-chip VFIO) | **`255.3`** (`266.8–287.4`) · `3.24×` 4-chip | `254.0 /hr` | **`165.9`** (`193.4–204.6`) · `3.37×` 4-chip | **`75.5`** (`3.65×` 4-chip) | `1,280 aa` HBM / chip |
| **RTX PRO 6000** (`96 GB`, `600 W`, `v1.4.0`) | `64.6 →` **`170.6`** (**`2.64×`**; `178.4–192.1`) | `170.1 /hr` | `19.0 →` **`115.1`** (**`6.07×`**; **`134.2–141.9` / `7.08–7.49×`**) | `8.1 →` **`34.5`** (**`4.25×`**, `-47%` NVML) | `896 →` **`1,920`** (**`2.14×`**) |
| **RTX 5090** (`32 GB`, `500 W`, `v1.4.0`) | **`157.9`** (`165.0–177.8`) · *measured* | — | **`91.9`** (`107.1–113.3`) · *measured cold 2t* | **`29.9\*`** (`33.7\*` bal; *step-proj.*) | — |
| **H100 SXM5** (`80 GB`, `700 W`, `v1.4.0`) | `68.0 →` **`135.2`** (**`1.99×`**; `141.3–152.2`) | `134.6 /hr` | `21.3 →` **`87.0`** (**`4.08×`**; **`101.4–107.3` / `4.76–5.03×`**) | `11.5 →` **`35.1`** (**`3.04×`**, `-39%` NVML) | `896 →` **`1,792`** (**`2.00×`**) |
| **RTX 5080\*** (`16 GB`, `360 W`, `v1.4.0` proj.) | `38.2 →` **`104.6\*`** (`2.74×\*`; `109.3–117.7\*`) | — | `11.3 →` **`55.8\*`** (`4.95×\*`; `65.1–68.8\*` / `5.77–6.10×\*`) | **`OOM → 16.3\* PASS`** *(v1.3 pass, v1.4 proj.)* | `179 →` **`768`** (**`4.29×`**) |
| **H100 PCIe\*** (`80 GB`, `350 W`, `v1.4.0` proj.) | `46.3 →` **`97.8\*`** (`2.11×\*`; `102.2–110.1\*`) | — | `14.8 →` **`54.5\*`** (`3.68×\*`; `63.5–67.2\*` / `4.29–4.54×\*`) | `7.9 →` **`23.1\*`** (`2.94×\*`) | `896 →` **`1,792`** (**`2.00×`**) |
| **Cloud TPU v6e-1** (`32 GB` HBM, 1 chip) | **`85.1`** (`1.35×` vs. `fk=off`; `89.0–95.8`) | `84.8 /hr` | **`52.8`** (`61.6–65.1`) | **`14.9`** | **`896 aa`** (`8.3 s`) |
| **Cloud TPU v5p-1** (`95.7 GiB` Megacore) | **`78.7`** (`1.23×` vs. `fk=off`; `82.3–88.6`) | `78.5 /hr` | **`49.2`** (`57.4–60.7`) | **`20.7`** | **`1,280 aa`** HBM (`1,664` spill) |
| **RTX 4090** (`24 GB`, `450 W`, `v1.3.0`†) | `45.2 →` **`75.4`** (`1.67×`; `78.8–84.9`) | `75.2 /hr` | `13.7 →` **`39.8`** (**`2.92×`**; `46.4–49.1` / `3.40–3.60×`) | **`OOM → 9.7 PASS`** (`15.3 GiB`) | `179 →` **`896`** (**`5.01×`**) |
| **L40S** (`48 GB`, `350 W`, `v1.3.0`†) | `35.5 →` **`66.1`** (`1.86×`; `69.0–74.4`) | `65.8 /hr` | `10.6 →` **`33.1`** (**`3.13×`**; `38.6–40.8` / `3.65–3.86×`) | `3.6 →` **`8.1`** (`2.23×`, `-53%` VRAM) | `617 →` **`1,280`** (**`2.07×`**) |
| **Cloud TPU v5e-1** (`16 GB` Colab TPU) | **`64.2`** (`1.53×` vs. `fk=off`; `67.1–72.3`) | `63.9 /hr` | **`37.5`** (`43.7–46.3`) | **`7.9`** | **`617 aa`** (`640 aa` auto) |
| **A100 PCIe** (`80 GB`, `300 W`, `v1.3.0`†) | `39.5 →` **`62.5`** (`1.58×`; `65.3–70.4`) | `62.3 /hr` | `12.4 →` **`35.8`** (`2.89×`; `41.8–44.2` / `3.37–3.56×`) | `5.5 →` **`11.2`** (`2.05×`, `-58%` VRAM) | `896 →` **`1,792`** (**`2.00×`**) |
| **Apple M5 Max** (`128 GB`, Metal `fbc7`) | **`28.8`** (`2×T=4`; `30.1–32.4`) | `28.8 /hr` | **`17.0`** (`19.8–21.0`) | **`4.65`** (`1.36×` vs. `v1.0.1`) | **`1,536 aa`** (`1,664 aa` auto) |

*\* Secondary same-architecture `v1.4.0` projections derived in [`benchmarks/ledger/supplemental/cuda_v140_extras.json`](https://github.com/cytokineking/TurboCraft2/blob/main/benchmarks/ledger/supplemental/cuda_v140_extras.json): `H100 PCIe*` scales measured `v1.3.0` rates by measured `H100 SXM5` `v1.4.0/v1.3.0` ratios (`1.321×` PD-L1, `1.492×` warm VHH, `1.614×` IL-2R); `RTX 5080*` scales measured `v1.3.0` rates by measured `RTX PRO 6000` `v1.4.0/v1.3.0` ratios (`1.352×` PD-L1, `1.411×` cold VHH, `1.673×` IL-2R); `RTX 5090` `IL-2R*` scales `RTX PRO 6000` `IL-2R` (`34.5/hr`) by the measured `457 aa` step ratio (`777.0 / 896.2 ms`). `RTX PRO 6000` (`115.1 /hr`, `94.1 /hr` cold) and `H100 SXM5` (`87.0 /hr`, `66.6 /hr` cold) VHH rows report warm-cache steady-state throughput. † FoldJet defaults OFF on `sm_80`/`sm_89` (`A100`, `L40S`, `RTX 4090`), and Cloud TPU / Apple Silicon kernels are unchanged in `v1.4.0`, so verified `v1.3.0` baselines are carried forward verbatim.*

---

## 2. NVIDIA CUDA Server Campaigns (`b972681 → v1.4.0`)

![First-launch vs. later-trajectory speedup across releases and NVIDIA GPUs](../.assets/turbocraft2_cold_warm_pareto_light.svg)

All runs below used `--core benchmark` (`workers_per_gpu=1`, fixed seeds, relaxed acceptance filters so zero trajectories exit early, zero `BC2_*`/`TC2_*` env overrides, and verified 1:1 `design_hash` input/seed pairing against [`benchmarks/ledger/supplemental/cuda_v130_paired_baselines.json`](https://github.com/cytokineking/TurboCraft2/blob/main/benchmarks/ledger/supplemental/cuda_v130_paired_baselines.json) — same-SKU paired for `v1.4.0`, same-host paired for `v1.3.0`). Both flagship FoldJet GPUs (**`RTX PRO 6000`** Blackwell `sm_120a` and **`H100 SXM5 700 W`** Hopper `sm_90a`) were freshly benchmarked in **`v1.4.0`** with zero-override `cf-af2 --serve --no-fp8` verified live (`100%` `design_hash` parity); **`H100 PCIe`**, **`A100 PCIe`**, and **`L40S`** rows show their verified `v1.3.0` ledger baselines (`H100 PCIe` additionally benefits from `sm_90a` FoldJet, projected in Section 1).

### Primary Server Campaign Matrix (`v1.4.0` Flagships + `v1.3.0` Carried-Forward Server GPUs)

| GPU SKU | Campaign (`140 rounds`) | First Traj (`b972681 → latest`) | Total Wall (`b972681 → latest`) | Warm Rate (`b972681 → latest`) | Peak GPU Mem (`NVML`) |
| --- | --- | --- | --- | --- | --- |
| **RTX PRO 6000** (`96 GB`, `600 W`, **`v1.4.0`**) | `PD-L1 Fixed` (`179 aa`, 3t, `sc=10`) | `257.4 → 119.4 s` (`2.16×`; `37.7 s` cached) | `370.8 → 163.6 s` (**`2.27×`**) | `64.6 →` **`170.6 /hr`** (**`2.64×`**) | `8.80 → 9.26 GiB` *(incl. `cf-af2`)* |
| **RTX PRO 6000** (**`v1.4.0`**) | `PD-L1 Varlen` (`[60,100]`, 4t, `sc=2`) | `282.1 → 121.3 s` (**`2.33×`**) | `663.3 → 229.5 s` (**`2.89×`**) | `28.6 →` **`102.8 /hr`** (**`3.59×`**) | `8.85 → 9.29 GiB` *(incl. `cf-af2`)* |
| **RTX PRO 6000** (**`v1.4.0`**) | **`PD-L1 + VHH`** (`242/244 aa`, 2t, `sc=4`) | `312.6 → 45.0 s` (`6.94×` cached/cold) | `505.6 → 78.2 s` (`6.47×` cached/cold; `3.00×` cold) | `19.0 →` **`115.1 /hr`** (**`6.07×`**; `94.1 /hr` cold) | `8.83 → 11.33 GiB` *(incl. `cf-af2`)* |
| **RTX PRO 6000** (**`v1.4.0`**) | `IL-2R Receptor` (`457 aa`, 2t, `sc=2`) | `663.6 → 194.9 s` (**`3.40×`**) | `1,109.2 → 301.6 s` (**`3.68×`**) | `8.1 →` **`34.5 /hr`** (**`4.25×`**) | `32.81 → 17.31 GiB` (**`-47%`**) |
| **H100 SXM5** (`80 GB`, `700 W`, **`v1.4.0`**) | `PD-L1 Fixed` (`179 aa`, 3t, `sc=10`) | `231.1 → 155.9 s` (`1.48×`; `65.3 s` cached) | `338.9 → 212.3 s` (**`1.60×`**) | `68.0 →` **`135.2 /hr`** (**`1.99×`**) | `8.77 → 9.51 GiB` *(incl. `cf-af2`)* |
| **H100 SXM5** (**`v1.4.0`**) | `PD-L1 Varlen` (`[60,100]`, 4t, `sc=2`) | `242.7 → 154.3 s` (`1.57×`) | `576.9 → 316.5 s` (**`1.82×`**) | `32.7 →` **`68.4 /hr`** (**`2.09×`**) | `8.82 → 9.47 GiB` *(incl. `cf-af2`)* |
| **H100 SXM5** (**`v1.4.0`**) | **`PD-L1 + VHH`** (`242/244 aa`, 2t, `sc=4`) | `265.2 → 69.5 s` (`3.82×` cached/cold) | `437.0 → 113.8 s` (`3.84×` cached/cold; `1.93×` cold) | `21.3 →` **`87.0 /hr`** (**`4.08×`**; `66.6 /hr` cold) | `8.87 → 10.99 GiB` *(incl. `cf-af2`)* |
| **H100 SXM5** (**`v1.4.0`**) | `IL-2R Receptor` (`457 aa`, 2t, `sc=2`) | `509.4 → 255.8 s` (**`1.99×`**) | `823.5 → 362.1 s` (**`2.27×`**) | `11.5 →` **`35.1 /hr`** (**`3.04×`**) | `32.79 → 19.85 GiB` (**`-39%`**) |
| **H100 PCIe** (`80 GB`, `350 W`, `v1.3.0`) | `PD-L1 Fixed` (`179 aa`, 3t, `sc=10`) | `386.4 → 154.6 s` (**`2.50×`**) | `544.0 → 253.3 s` (**`2.15×`**) | `46.3 →` **`74.0 /hr`** (`97.8 /hr*` `v1.4` proj.) | `8.71 → 5.07 GiB` (`-42%`) |
| **H100 PCIe** (`v1.3.0`) | `PD-L1 Varlen` (`[60,100]`, 4t, `sc=2`) | `373.4 → 148.5 s` (**`2.51×`**) | `931.6 → 356.0 s` (**`2.62×`**) | `19.6 →` **`52.6 /hr`** (**`2.69×`**) | `8.76 → 5.12 GiB` (`-42%`) |
| **H100 PCIe** (`v1.3.0`) | **`PD-L1 + VHH`** (`242/244 aa`, 2t, `sc=4`) | `450.0 → 210.1 s` (**`2.14×`**) | `696.0 → 310.3 s` (**`2.24×`**) | `14.8 →` **`36.5 /hr`** (`54.5 /hr*` `v1.4` proj.) | `8.79 → 5.95 GiB` (`-32%`) |
| **H100 PCIe** (`v1.3.0`) | `IL-2R Receptor` (`457 aa`, 2t, `sc=2`) | `779.9 → 364.3 s` (**`2.14×`**) | `1,239.8 → 617.5 s` (**`2.01×`**) | `7.9 →` **`14.3 /hr`** (`23.1 /hr*` `v1.4` proj.) | `32.72 → 16.36 GiB` (**`-50%`**) |
| **A100 PCIe** (`80 GB`, `300 W`, `v1.3.0`) | `PD-L1 Fixed` (`179 aa`, 3t, `sc=10`) | `356.7 → 138.4 s` (**`2.58×`**) | `542.8 → 256.5 s` (**`2.12×`**) | `39.5 →` **`62.5 /hr`** (**`1.58×`**) | `8.61 → 4.77 GiB` (`-45%`) |
| **A100 PCIe** (`v1.3.0`) | `PD-L1 Varlen` (`[60,100]`, 4t, `sc=2`) | `375.6 → 130.4 s` (**`2.88×`**) | `918.8 → 357.0 s` (**`2.57×`**) | `20.1 →` **`48.6 /hr`** (**`2.42×`**) | `8.66 → 5.75 GiB` (`-34%`) |
| **A100 PCIe** (`v1.3.0`) | **`PD-L1 + VHH`** (`242/244 aa`, 2t, `sc=4`) | `412.0 → 202.3 s` (**`2.04×`**) | `707.7 → 306.1 s` (**`2.31×`**) | `12.4 →` **`35.8 /hr`** (**`2.89×`**) | `8.63 → 7.00 GiB` (`-19%`) |
| **A100 PCIe** (`v1.3.0`) | `IL-2R Receptor` (`457 aa`, 2t, `sc=2`) | `950.5 → 390.1 s` (**`2.44×`**) | `1,611.2 → 713.1 s` (**`2.26×`**) | `5.5 →` **`11.2 /hr`** (**`2.05×`**) | `32.62 → 13.83 GiB` (**`-58%`**) |
| **L40S** (`48 GB`, `350 W`, `v1.3.0`) | `PD-L1 Fixed` (`179 aa`, 3t, `sc=10`) | `412.2 → 162.4 s` (**`2.54×`**) | `619.7 → 273.7 s` (**`2.26×`**) | `35.5 →` **`66.1 /hr`** (**`1.86×`**) | `8.55 → 4.55 GiB` (`-47%`) |
| **L40S** (`v1.3.0`) | `PD-L1 Varlen` (`[60,100]`, 4t, `sc=2`) | `414.7 → 154.9 s` (**`2.68×`**) | `1,002.0 → 384.0 s` (**`2.61×`**) | `18.5 →` **`47.8 /hr`** (**`2.58×`**) | `8.59 → 5.44 GiB` (`-37%`) |
| **L40S** (`v1.3.0`) | **`PD-L1 + VHH`** (`242/244 aa`, 2t, `sc=4`) | `486.1 → 195.3 s` (**`2.49×`**) | `831.9 → 307.0 s` (**`2.71×`**) | `10.6 →` **`33.1 /hr`** (**`3.13×`**) | `8.57 → 5.72 GiB` (`-33%`) |
| **L40S** (`v1.3.0`) | `IL-2R Receptor` (`457 aa`, 2t, `sc=2`) | `1,334.7 → 549.9 s` (**`2.43×`**) | `2,334.1 → 997.7 s` (**`2.34×`**) | `3.6 →` **`8.1 /hr`** (**`2.23×`**) | `33.21 → 15.56 GiB` (**`-53%`**) |

### Release Progression on Hero GPU (`RTX PRO 6000`, `v1.0.0 → v1.1.1 → v1.3.0 → v1.4.0`)

Comparing absolute warm throughput on RTX PRO 6000 (`96 GB`, `600 W`, `AMD EPYC 9575F`, driver `620.70.10`) across releases shows the cumulative progression through **`v1.4.0`**'s lossless FoldJet + CUDA Graphs + `cf-af2` stack:

| RTX PRO 6000 Workload | `v1.0.0` | `v1.0.3` | `v1.1.1` | `v1.3.0` | **`v1.4.0`** | **`v1.4.0` vs. `v1.3.0`** |
| --- | --- | --- | --- | --- | --- | --- |
| `PD-L1 Fixed` warm (`traj/hr`) | `94.8 /hr` | `107.0 /hr` | `111.5 /hr` | `126.2 /hr` | **`170.6 /hr`** | **`+35.2%` (`1.35×`)** |
| `PD-L1 Varlen` warm (`traj/hr`) | `36.8 /hr` | `76.5 /hr` | `82.9 /hr` | `82.2 /hr` | **`102.8 /hr`** | **`+25.0%` (`1.25×`)** |
| **`PD-L1 + VHH`** warm (`traj/hr`) | — | `57.4 /hr` | `62.3 /hr` | `80.2 /hr` | **`115.1 /hr`** | **`+43.5%` (`1.44×`)** |
| **`PD-L1 + scFv`** warm (`traj/hr`) | — | `25.7 /hr` | `26.6 /hr` | `30.8 /hr` | **`52.2 /hr`** | **`+69.7%` (`1.70×`)** |
| `IL-2R Receptor` warm (`traj/hr`) | `14.8 /hr` | `19.2 /hr` | `19.2 /hr` | `20.6 /hr` | **`34.5 /hr`** | **`+67.3%` (`1.67×`)** |
| **`IL-2R + VHH`** warm (`traj/hr`) | — | — | `13.2 /hr` | `14.1 /hr` | **`23.5 /hr`** | **`+66.9%` (`1.67×`)** |
| Max Unchunked Complex (`aa`) | `1,280*` | `1,280*` | `1,280*` | `1,920 aa` | **`1,920 aa`** | *carried forward from `v1.3.0`* |

*(Note: `v1.4.0` cold-start runs include a one-time `~34 s` `nvcc` build of FoldJet `.so` libraries cached into `XDG_CACHE_HOME`; once cached, warm-cache `PD-L1 Fixed` TTFD drops to **`37.7 s`** on RTX PRO 6000 (`1.22×` faster than `v1.3.0`) and `PD-L1 + VHH` warm-cache TTFD drops to **`45.0 s`** (`1.33×` faster than `v1.3.0`). Resident `cf-af2 --serve` validation adds ~`3.5 GiB` NVML during post-design while design-step JAX peak VRAM drops **`31%–42%`** vs. `v1.3.0` on Blackwell (`457 aa` `8.12 → 4.74 GiB`); pass `BC2_CUDA_CFAF2_VAL=0` on tight VRAM hosts to reclaim the resident `cf-af2` footprint.)*

### Live CUDA Off-By-Default Kernel Sweep Verification (`RTX PRO 6000`)

Before locking `v1.3.0` and `v1.4.0`, we ran empirical A/B sweeps on `RTX PRO 6000` across off-by-default CUDA knobs (`BC2_CUDA_REMAT_MODE={save_cueq_attn,split,submod}`, `BC2_CUDA_TRI_MUL_IMPL=pallas`, `BC2_CUDA_BF16_PAIR_OUTPUT=1`, and `BC2_CUDA_VAL_BATCH_SIZE={2,4,5}` at `N=192/256`). Every off-by-default kernel option either regressed speed (`pallas` TriMul `2%–9%` slower; `B=2/4/5` val `5%–40%` slower than `B=1` at `N ≥ 192`; non-`full` remat alternatives slower on Blackwell), increased VRAM/OOM (`save_cueq_attn` / `submod`), or added numerical drift (`bf16_pair_output`). A 36-run remat sweep across `179`/`244`/`457 aa` after wiring the legacy `BC2_CUDA_REMAT_POLICY` alias to `BC2_CUDA_REMAT_MODE` confirmed `full` remains fastest on Blackwell while `BC2_CUDA_REMAT_PREVENT_CSE=0` saves up to `2.47%` at zero extra VRAM (enabled by default in `v1.4.0`).

---

## 3. Consumer 16–32 GB NVIDIA GPUs (`RTX 5090`, `RTX 5080` & `RTX 4090`)

![Consumer 16 GB and 24 GB NVIDIA GPU b972681 vs v1.3.0 step speedups, OOM to PASS unlocks, and VHH/binder campaign throughput](../.assets/turbocraft2_consumer_gpus_light.svg)

In **`v1.4.0`**, we verified consumer Blackwell **`RTX 5090` (`32 GB`, `500 W`)** live with zero environment overrides (`f601e3f`, FoldJet `sm_120a` + CUDA Graphs + `cf-af2` auto): **`157.9 traj/hr`** `PD-L1 Fixed` (`177.8 /hr` `+bal`, `40/40` `cf-af2` hits), **`91.9 traj/hr`** `PD-L1 + VHH` (`113.3 /hr` `+bal`, cold 2t, `16/16` masked `cf-af2` hits), and single-step latencies of **`142.35 ms`** (`179 aa`), **`167.73 ms`** (`195 aa`), and **`896.23 ms`** (`457 aa` → `~29.9 /hr` projected `IL-2R`). Below is the matched same-host `b972681 → v1.3.0` consumer matrix on physical **RTX 5080 (`15.92 GiB`, `360 W`, Blackwell `sm_120a`)** and **RTX 4090 (`23.99 GiB`, `450 W`, Ada `sm_89`)** ([`consumer_16gb_24gb_v130.json`](https://github.com/cytokineking/TurboCraft2/blob/main/benchmarks/ledger/supplemental/consumer_16gb_24gb_v130.json)); in `v1.4.0`, `RTX 5080` additionally inherits the full Blackwell `sm_120a` FoldJet stack (`~104.6 /hr` `PD-L1`, `~55.8 /hr` `VHH`, `~16.3 /hr` `IL-2R` projected in Section 1), while `RTX 4090` keeps FoldJet off by default.

| Consumer GPU | Workload (`140 rounds` / Step) | `b972681` | **`v1.3.0`** | Speedup / Unlock (`+bal` EE) | Peak NVML VRAM |
| --- | --- | --- | --- | --- | --- |
| **RTX 5080** (`16 GB`) | **`PD-L1 + VHH`** (`244 aa`, 2t) | `11.3 /hr` · `731.1 s` wall | **`39.6 /hr`** · `258.0 s` wall | **`3.51×` warm** (**`4.33×` bal**) · `2.83×` wall | `8.54 → 5.60 GiB` |
| **RTX 5080** (`16 GB`) | `PD-L1 Varlen` (`[60,100]`, 4t) | `20.5 /hr` · `889.7 s` wall | **`52.1 /hr`** · `336.0 s` wall | **`2.55×` warm** (`2.87×` bal) · `2.65×` wall | `8.56 → 4.90 GiB` |
| **RTX 5080** (`16 GB`) | `PD-L1 Fixed` (`179 aa`, 3t)† | `38.2 /hr` · `535.7 s` wall | **`77.4 /hr`** · `218.5 s` wall | **`2.02×` warm** (`2.28×` bal) · `2.45×` wall | `8.52 → 4.58 GiB` |
| **RTX 5080** (`16 GB`) | **`IL-2R Receptor`** (`457 aa`, 2t) | **OOM** (`11.99 GiB`) | **`9.7 /hr` PASS** (`865.4 s` wall) | **`OOM → PASS`** (`11.0 /hr` bal) | `13.73 GiB` |
| **RTX 5080** (`16 GB`) | Max Unchunked Step (`subbatch=None`) | `179 aa` (OOM @ `457`) | **`768 aa`** (`8.03 s/step`) | **`4.29×` complex size** (`640 aa` `auto`) | `15.45 GiB` |
| **RTX 4090** (`24 GB`) | **`PD-L1 + VHH`** (`244 aa`, 2t) | `13.7 /hr` · `627.2 s` wall | **`39.8 /hr`** · `248.5 s` wall | **`2.92×` warm** (**`3.60×` bal**) · `2.52×` wall | `8.53 → 6.02 GiB` |
| **RTX 4090** (`24 GB`) | `PD-L1 Varlen` (`[60,100]`, 4t) | `24.0 /hr` · `765.6 s` wall | **`55.6 /hr`** · `311.1 s` wall | **`2.32×` warm** (`2.61×` bal) · `2.46×` wall | `8.56 → 5.33 GiB` |
| **RTX 4090** (`24 GB`) | `PD-L1 Fixed` (`179 aa`, 3t) | `45.2 /hr` · `459.6 s` wall | **`75.4 /hr`** · `215.6 s` wall | **`1.67×` warm** (`1.88×` bal) · `2.13×` wall | `8.51 → 5.42 GiB` |
| **RTX 4090** (`24 GB`) | **`IL-2R Receptor`** (`457 aa`, 2t) | **OOM** (`17.00 GiB`) | **`9.7 /hr` PASS** (`828.0 s` wall) | **`OOM → PASS`** (`11.0 /hr` bal) | `15.25 GiB` |
| **RTX 4090** (`24 GB`) | **`hIL2R_large`** (`544 aa`, 2t) | **TIMEOUT** (`>2,400 s`, 1t) | **`7.4 /hr` PASS** (`1,060.8 s` wall) | **`TIMEOUT → PASS`** (`8.3 /hr` bal) | `17.98 GiB` |
| **RTX 4090** (`24 GB`) | Max Unchunked Step (`subbatch=None`) | `179 aa` (OOM @ `457`) | **`896 aa`** (`11.86 s/step`) | **`5.01×` complex size** (`896 aa` `auto`) | `20.30 GiB` |

- **† RTX 5080 `PD-L1 Fixed` diagnostic note:** The initial cold `pdl1_fixed` suite invocation on the 16 GB card hit a transient `gpu_async_0` OOM (`949.8 MiB` during `anneal` alongside background compilation). A targeted 4-run diagnostic matrix (`default_1t`, `default_3t`, `val_batch_0_1t`, `bg_compile_0_1t`) subsequently passed **4/4** cleanly at `4.51–4.76 GiB` (`default_3t`: `218.53 s` wall, `77.36 traj/hr` warm). On 16 GB hosts running tight cold launches, passing `BC2_BG_COMPILE=0` eliminates concurrent background-compile VRAM contention.
- **Consumer `subbatch_size="auto"` tuning tip:** On 16–24 GB cards, `subbatch_size="auto"` currently switches to chunking (`sb=256/128`) above `480 aa` (16 GB) or `640 aa` (24 GB), capping 16 GB `auto` at `640 aa`. For complexes between `480–768 aa` (16 GB) or `640–896 aa` (24 GB), passing `--set subbatch_size=null` runs unchunked (`21%–23%` faster and `2.7–4.5 GiB` lower NVML peak).

---

## 4. Google Cloud TPU (`v5e`, `v6e` Trillium & `v5p` Megacore)

![Google Cloud TPU v5e, v6e, and v5p single-chip and 4-chip throughput, default-on kernel speedups, HBM capacity, and native TPU Mol-1 parity](../.assets/turbocraft2_tpu_light.svg)

All Cloud TPU benchmarks ran on CPython 3.12 with locked **`jax[tpu]==0.11.2` + `libtpu==0.0.48.1`** (`tpu-jax0.11.2-libtpu0.0.48.1-e1`) and **zero user environment overrides** — verifying default-on **`BC2_TPU_REMAT_POLICY=auto`** (`save_pallas`) and **`BC2_TPU_LN_IMPL=pallas`** (`centered` variance). Live TPU qualification pytests passed **`108/108`** on `v5e-1`, **`123/123`** on `v6e-4` (including `test_mol1_tpu.py`), and **`108/108`** on `v5p-8` (raw ledgers in `benchmarks/ledger/epochs/tpu-jax0.11.2-libtpu0.0.48.1-e1/v1.3.0/` and [`supplemental/tpu_v130_extras.json`](https://github.com/cytokineking/TurboCraft2/blob/main/benchmarks/ledger/supplemental/tpu_v130_extras.json)).

### Single-Chip & 4-Chip Host VFIO Campaigns (`v1.3.0`)

| Cloud TPU Configuration | PD-L1 Fixed (`traj/hr`; `+bal` EE) | PD-L1 Varlen (`traj/hr`) | PD-L1 + VHH (`traj/hr`; `+bal` EE) | IL-2R `457 aa` (`traj/hr`) | Max Complex Size (`aa`) |
| --- | --- | --- | --- | --- | --- |
| **`v5e-1`** (`16 GB` Colab TPU, 1 chip) | **`64.2`** (`72.3`) · `1.53×` vs. `fk=off` | **`45.5`** | **`37.5`** (`46.3`) | **`7.9`** | `617 aa` unchunked / **`640 aa`** auto (`6.5 s`) |
| **`v6e-1`** (`32 GB` Trillium, 1 chip) | **`85.1`** (`95.8`) · `1.35×` vs. `fk=off` | **`57.8`** | **`52.8`** (`65.1`) | **`14.9`** | **`896 aa`** unchunked & auto (`8.3 s`) |
| **`v5p-1`** (`95.7 GiB` Megacore, 1 chip) | **`78.7`** (`88.6`) · `1.23×` vs. `fk=off` | **`57.2`** | **`49.2`** (`60.7`) | **`20.7`** | **`1,280 aa`** HBM (`12.3 s`) · `1,664` spill |
| **`v6e-4`** (`4×32 GB`, 4-chip VFIO host) | **`259.0`** (**`291.6`**) · `3.04×` scaling | — | **`170.9`** (**`210.7`**) · `3.23×` scaling | **`54.9`** (`3.69×` scaling) | `896 aa` / chip |
| **`v5p-8`** (`4×95.7 GiB`, 4-chip VFIO host) | **`255.3`** (**`287.4`**) · `3.24×` scaling | — | **`165.9`** (**`204.6`**) · `3.37×` scaling | **`75.5`** (`3.65×` scaling) | `1,280 aa` HBM / chip |

### Default-On Cloud TPU Fast Kernels vs. Same-Chip `fast_kernels=false` (`block` + `stock` LN)

| TPU Chip | `179 aa` Grad (`fk=off → v1.3.0`) | `457 aa` Grad (`fk=off → v1.3.0`) | `617 aa` Grad (`fk=off → v1.3.0`) | `617 aa` 3-Rec Val (`fk=off → v1.3.0`) | `PD-L1 Fixed` Warm (`fk=off → v1.3.0`) |
| --- | --- | --- | --- | --- | --- |
| **`v5e-1`** (`16 GB`) | `548 → 369 ms` (**`1.49×`**) | `5,845 → 3,368 ms` (**`1.74×`**) | `13,662 → 6,477 ms` (**`2.11×`**) | `8,671 → 5,183 ms` (**`1.67×`**) | `41.9 → 64.2 /hr` (**`1.53×`**) |
| **`v6e-1`** (`32 GB`) | `356 → 273 ms` (**`1.31×`**) | `3,334 → 1,777 ms` (**`1.88×`**) | `7,833 → 3,893 ms` (**`2.01×`**) | `5,055 → 3,163 ms` (**`1.60×`**) | `63.3 → 85.1 /hr` (**`1.35×`**) |
| **`v5p-1`** (`95.7 GiB`) | `340 → 284 ms` (**`1.20×`**) | `2,324 → 1,264 ms` (**`1.84×`**) | `4,858 → 2,382 ms` (**`2.04×`**) | `3,347 → 2,120 ms` (**`1.58×`**) | `63.9 → 78.7 /hr` (**`1.23×`**) |

*(Capacity notes: On `v5p` Megacore, single-chip execution stays fully HBM-resident through `1,280 aa` (`12.26 s/step`, `auto_unchunked_eligible=true`), completes `1,408–1,664 aa` via host-memory spilling (`153–252 s/step`), and hits HBM OOM at `1,792 aa` (`165.5 GiB > 95.7 GiB`). On `v6e-1`, `subbatch_size="auto"` cleanly rejects `1,024 aa` at memory admission (`28.84 GiB` est. vs. `24.99 GiB` threshold). On `v5e-1`, `617/640 aa` passes in `6.47 s/step` and `768 aa` OOMs at `18.30 GiB > 15.75 GiB`.)*

---

## 5. Apple Silicon M5 Max Metal (`128 GB Unified`, `metaljax 0.11.9+fbc7`)

`v1.3.0` upgrades Apple Silicon to **`metaljax 0.11.9+fbc7`** (`caps=0x3ff`, `metal-jax0.11.2-metaljax0.11.9-fbc7-e2`) with fused Metal 4 NAX Flash Triangle Attention, fused PG4+LN TriMul, automatic `T=4` batched small-complex design (`N ≤ 256 aa`), and **`1,536 aa` unchunked (`1,664 aa` auto-chunked)** capacity (`182/182` live Metal GPU pytests passed; backward-compatibility smoke verified on `0.11.9+fbc4`; raw JSON in [`supplemental/metal_fbc7_v130_extras.json`](https://github.com/cytokineking/TurboCraft2/blob/main/benchmarks/ledger/supplemental/metal_fbc7_v130_extras.json)).

![TurboCraft2 v1.3.0 Apple Silicon M5 Max Metal speedups, end-to-end campaign throughput, and unified memory capacity](../.assets/turbocraft2_apple_silicon_light.svg)

### Tier 1 Per-Step Microbenchmarks (Apple M5 Max Metal, `v1.3.0` vs. Same-Commit `fk=off` & `v1.0.1`)

| Workload (`N`, Pad) | Warm Design Step (`fk=off → v1.3.0`) | vs. `v1.0.1` (`fbc4`) | Warm 3-Rec Refold (`fk=off → v1.3.0`) | JAX Peak Unified Mem | Phys Footprint (`0` pageouts) |
| --- | --- | --- | --- | --- | --- |
| **Small** (`179`, `192`) | `2.12 → 0.82 s` (**`2.60×`**) | `1.00×` (`-26%` JAX mem) | `1.72 → 0.72 s` (**`2.41×`**) | `3.91 → 3.06 GiB` (`-22%`) | `5.08 GiB` |
| **Medium** (`457`, `480`) | `26.47 → 5.52 s` (**`4.80×`**) | **`1.37×`** (`7.53 → 5.52 s`) | `16.24 → 4.97 s` (**`3.27×`**) | `12.39 → 8.49 GiB` (`-31%`) | `14.41 GiB` |
| **Large** (`617`, `640`) | `99.17 → 10.87 s` (**`9.12×`**) | **`1.39×`** (`15.14 → 10.87 s`) | `>900 s TO →` **`9.39 s`** | `22.76 → 13.40 GiB` (**`-41%`**) | `23.11 GiB` |

### Tier 2 Campaigns & Tier 3 Unified Memory Frontier (Apple M5 Max, `v1.3.0`)

| Benchmark (`Apple M5 Max`, `fast_kernels=true`) | First Traj / Batch 1 | Total Wall | Warm Cycle | Warm Throughput (`+bal` EE) | Phys Footprint (`0` pageouts) |
| --- | --- | --- | --- | --- | --- |
| **`PD-L1 Fixed`** (`179 aa`, `8t` `2×T=4`, `sc=10`) | `448.5 s` T1 (`505.4 s` 4t batch) | `1,005.6 s` | `125.0 s/traj` | **`28.8 /hr`** (`32.4 /hr`) · `+7.4%` vs. `v1.0.1` | `14.99 GiB` |
| **`PD-L1 Varlen`** (`[60,100]`, 4t, `sc=2`) | `136.2 s` | `538.9 s` (`1.20×` vs. `v1.0.1`) | `134.1 s` | **`26.8 /hr`** (`30.2 /hr`) · `+14.6%` vs. `v1.0.1` | `11.34 GiB` |
| **`PD-L1 + VHH`** (`242–244 aa`, 4t, `sc=4`) | `226.9 s` | `861.8 s` | `211.5 s` | **`17.0 /hr`** (`21.0 /hr`) | `10.67 GiB` |
| **`IL-2R Receptor`** (`457 aa`, 2t, `sc=2`) | `807.3 s` | `1,582.1 s` (`1.35×` vs. `v1.0.1`) | `774.5 s` | **`4.65 /hr`** (`5.23 /hr`) · `+35.9%` vs. `v1.0.1` | `19.12 GiB` |
| **Max Unchunked Step** (`subbatch=None`) | — | — | `60.2 GiB` JAX | **`1,536 aa`** (`1,408 aa` zero-pageout; **`1,664 aa` `auto`**) | `128 GB` unified |

---

## 6. Antibody (`VHH` & `scFv`) & Hero-GPU Supplemental Campaigns (`RTX PRO 6000`)

![Antibody VHH and scFv paired campaign speedups and peak GPU memory reductions on RTX PRO 6000](../.assets/turbocraft2_antibody_light.svg)

All antibody rows below come from [`benchmarks/ledger/supplemental/antibody_rtx_pro_6000.json`](https://github.com/cytokineking/TurboCraft2/blob/main/benchmarks/ledger/supplemental/antibody_rtx_pro_6000.json) — paired against `b972681` on RTX PRO 6000 (`96 GB`, `600 W`, `AMD EPYC 9575F`, driver `620.70.10`; `v1.3.0` same-host paired, `v1.4.0` same-SKU paired, 3/3 `design_hash` input/seed parity verified; matching historical `b972681` within `0.14%–1.1%`).

| Supplemental Case (`140 rounds`, RTX PRO 6000) | `b972681` | `v1.3.0` | **`v1.4.0`** | Pure Kernel Gain | `+ safe / balanced` EE *(modeled replay)* |
| --- | --- | --- | --- | --- | --- |
| **`PD-L1 + VHH` (warm steady-state)** (`2t, sc=4`, `672/672` hits) | Wall `505.6 s` · `19.0 /hr` · `8.83 GiB` | Wall `106.3 s` · `80.2 /hr` · `6.06 GiB` | **Wall `78.2 s` · `TTFD 45.0 s` · `115.1 /hr` · `11.33 GiB`** | **`6.07×` warm** (`6.47×` cached/cold wall · `6.94×` cached/cold TTFD) | **`134.2 / 141.9 /hr` (`7.08×–7.49×` modeled warm)** |
| **`PD-L1 + VHH` (1st-run cold)** (`242/244 aa`, 2t, `sc=4`) | Wall `505.6 s` · `19.0 /hr` · `8.83 GiB` | Wall `177.4 s` · `66.7 /hr` · `6.98 GiB` | **Wall `168.6 s` · `94.1 /hr` · `10.62 GiB`** | **`4.97×` warm** (`3.00×` cold wall) | **`109.8 / 116.1 /hr` (`5.79×–6.13×`)** |
| **`PD-L1 + scFv`** (`338/342 aa`, 2t, `sc=4`) | Wall `743.7 s` · `11.9 /hr` · `16.82 GiB` | Wall `303.5 s` · `30.8 /hr` · `6.79 GiB` | **Wall `229.0 s` · `52.2 /hr` · `9.37 GiB`** | **`4.37×` warm** (`3.25×` wall, `-44%` VRAM) | **`56.5 / 58.6 /hr` (`4.73×–4.91×`)** |
| **`IL-2R + VHH`** (`514/516 aa`, 2t, `sc=4`) | Wall `1,372.7 s` · `5.5 /hr` · `21.64 GiB` | Wall `572.3 s` · `14.1 /hr` · `18.34 GiB` | **Wall `391.0 s` · `23.5 /hr` · `20.35 GiB`** | **`4.27×` warm** (`3.51×` wall) | **`27.4 / 29.0 /hr` (`4.98×–5.27×`)** |
| **`PD-L1 Default Workers`** (`auto`, 6t, `sc=2`) | `434.9 s` (`6` w) · `49.7 /hr` · `37.17 GiB` | `219.7 s` (`1` w) · `98.3 /hr` · `5.82 GiB` | **`211.0 s` (`1` w) · `102.4 /hr` · `9.57 GiB`** | **`2.06×` wall** at **`-74%` VRAM** | — |

### Why `hPDL1 + VHH` (`242/244 aa`) Achieves Maximum VHH Speedup

`scaffolds/VHH.cif` (`127 aa`) with `settings/modality/VHH.json` CDR edits (`CDR-H2: 5–7`, `CDR-H3: 3–25`) spans **`25` editable binder lengths (`114–138 aa`)**. Upstream `b972681` uses per-chain 32-aa padding, splitting `[114, 138]` across two buckets (`128` and `160`) on every target and forcing full XLA design + multimer validation recompiles whenever CDR-H3 crosses `128 aa`. TurboCraft2's complex-aligned bucketing collapses VHH lengths cleanly and combines with **`v1.4.0`** FoldJet kernels + CUDA Graphs + interchain-masked `cf-af2` (**`6.07×`** pure kernels, **`7.49×`** modeled warm with `--early-exit balanced` on RTX PRO 6000; **`4.08×`** pure / **`5.03×`** `+bal` on H100 SXM5).

---

## 7. Startup, Persistent Cache & `turbocraft2 warmup`

![Launch-to-exit wall-clock cold-start and warm-cache breakdown on RTX PRO 6000](../.assets/turbocraft2_cold_breakdown_light.svg)

`turbocraft2 warmup <settings.json>` pre-compiles design, ProteinMPNN, and validation graphs into JAX's persistent on-disk cache on both **NVIDIA CUDA** and **Google Cloud TPU** (including shared `gs://` buckets on TPU; Metal skips persistent XLA disk caching).

| Accelerator (`PD-L1 Fixed`, 1-Traj Subprocess) | `b972681` Empty Cache | `b972681` Repeat (Run B) | **Latest Repeat After Design (Run B)** | Run B vs. Cached `b972681` | One-Time `warmup` | **After `warmup` (Run C, excl. warmup)** |
| --- | --- | --- | --- | --- | --- | --- |
| **RTX PRO 6000** (`96 GB`, **`v1.4.0`**) | `257.4 s` | `90.5 s` | **`37.7 s`** (`39.4 s` wall) | **`2.40×`** | **`115.6 s`** | **`44.2 s`** (`2.05×` vs. cached) |
| **H100 SXM5** (`80 GB`, **`v1.4.0`**) | `231.1 s` | `108.5 s` | **`65.3 s`** (`68.1 s` wall) | **`1.66×`** | **`153.0 s`** | **`78.5 s`** (`1.38×` vs. cached) |
| **H100 PCIe** (`80 GB`, `v1.3.0`) | `386.4 s` | `131.2 s` | **`75.3 s`** | **`1.74×`** | **`130.4 s`** | **`94.3 s`** (`1.39×` vs. cached) |
| **A100 PCIe** (`80 GB`, `v1.3.0`) | `356.7 s` | `155.7 s` | **`83.0 s`** | **`1.88×`** | **`111.9 s`** | **`94.5 s`** (`1.65×` vs. cached) |
| **L40S** (`48 GB`, `v1.3.0`) | `412.2 s` | `169.2 s` | **`82.8 s`** | **`2.04×`** | **`147.3 s`** | **`95.4 s`** (`1.77×` vs. cached) |
| **Cloud TPU v6e-1** (`32 GB`) | — | — | — | — | **`160.4 s`** | **`72.9 s`** (`345` hits, `1` extra compiled exec) |
| **Cloud TPU v5p-1** (`95.7 GiB`) | — | — | — | — | **`134.1 s`** | **`73.6 s`** (`345` cache hits, `delta=0`) |
| **Cloud TPU v5e-1** (`16 GB`) | — | — | — | — | **`166.1 s`** | **`83.8 s`** (`345` cache hits, `delta=0`) |

---

## 8. Largest Tested Unchunked Complexes (Probed up to `2,048 aa`)

![Unchunked memory scaling and tested size frontier across RTX PRO 6000, H100 SXM5, H100 PCIe, A100 PCIe, L40S, Consumer GPUs, Cloud TPU, and Apple Silicon](../.assets/turbocraft2_capacity_light.svg)

Tier 3 probes one forced-unchunked design gradient step (`subbatch_size=None`, `model_1_multimer_v3`) across `N ∈ {179, 457, 617, 768, 896, 1024, 1152, 1280, 1408, 1536, 1664, 1792, 1920, 2048}`. Across all 5 server NVIDIA GPUs, `v1.3.0` **doubles or more than doubles** the maximum unchunked complex length over upstream `b972681`, and pushes **`+512` to `+640 aa` beyond `v1.1.1`**:

| NVIDIA Server GPU (Usable VRAM) | Arm | `N=896` | `N=1280` | `N=1536` | `N=1792` | `N=1920` | `N=2048` | Max Unchunked OK (Step Time · NVML Peak) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **RTX PRO 6000** (`95.59 GiB`) | `b972681` | `41.1 G` | **OOM** (`@1024`) | — | — | — | — | `896 aa` (`14.88 s` · `73.00 GiB`) |
| **RTX PRO 6000** (`95.59 GiB`) | **`v1.3.0`** | `19.6 G` | `39.7 G` | `57.1 G` | `72.3 G` | **`89.1 G`** | Guard refusal | **`1,920 aa`** (**`2.14×`**, `35.61 s` · `91.61 GiB`) |
| **H100 SXM5** (`79.65 GiB`) | `b972681` | `41.7 G` | **OOM** (`@1024`) | — | — | — | — | `896 aa` (`9.69 s` · `60.12 GiB`) |
| **H100 SXM5** (`79.65 GiB`) | **`v1.3.0`** | `23.7 G` | `42.7 G` | `54.9 G` | **`71.5 G`** | Guard refusal | — | **`1,792 aa`** (**`2.00×`**, `43.03 s` · `74.04 GiB`) |
| **H100 PCIe** (`79.65 GiB`) | `b972681` | `41.7 G` | **OOM** (`@1024`) | — | — | — | — | `896 aa` (`14.00 s` · `60.04 GiB`) |
| **H100 PCIe** (`79.65 GiB`) | **`v1.3.0`** | `24.9 G` | `44.7 G` | `57.7 G` | **`73.0 G`** | Guard refusal | — | **`1,792 aa`** (**`2.00×`**, `62.96 s` · `74.88 GiB`) |
| **A100 PCIe** (`80.00 GiB`) | `b972681` | `42.2 G` | **OOM** (`@1024`) | — | — | — | — | `896 aa` (`19.03 s` · `60.01 GiB`) |
| **A100 PCIe** (`80.00 GiB`) | **`v1.3.0`** | `19.0 G` | `38.5 G` | `55.4 G` | **`76.1 G`** | Guard refusal | — | **`1,792 aa`** (**`2.00×`**, `71.46 s` · `78.39 GiB`) |
| **L40S** (`44.99 GiB`) | `b972681` | **OOM** (`@768`) | — | — | — | — | — | `617 aa` (`14.11 s` · `34.46 GiB`) |
| **L40S** (`44.99 GiB`) | **`v1.3.0`** | `20.2 G` | **`37.8 G`** | Guard (`@1408`) | — | — | — | **`1,280 aa`** (**`2.07×`**, `32.43 s` · `39.64 GiB`) |

---

## 9. Per-Step AlphaFold 2 Microbenchmarks & First-Use Compile Overhead (Tier 1)

![Per-step AlphaFold 2 warm design, warm candidate refold, and first-use validation compile speedups across all 5 NVIDIA Server GPUs](../.assets/turbocraft2_cuda_scaling_light.svg)

Same-SKU paired (same-host on `v1.3.0`) isolated subprocess probes measure one warm design step (`model_1_multimer_v3`, 1 recycle), one warm 3-recycle candidate refold (`model_4_multimer_v3`), and first-use compile overhead (`cold − warm`):

| GPU SKU | Size (`N`) | Warm Design Step (`b972681 → latest`) | Design Compile (`b972681 → latest`) | Warm 3-Rec Refold (`b972681 → latest`) | Val Compile (`b972681 → latest`) | Design JAX Peak |
| --- | --- | --- | --- | --- | --- | --- |
| **RTX PRO 6000** (**`v1.4.0`**) | `179 aa` | `335.9 → 131.8 ms` (**`2.55×`**) | `51.1 → 72.5 s`\* | `298.2 → 102.5 ms` (**`2.91×`**) | `46.7 → 56.3 s`\* | `1.62 →` **`1.02 GiB`** |
| **RTX PRO 6000** (**`v1.4.0`**) | `457 aa` | `3,292.0 → 777.0 ms` (**`4.24×`**) | `55.4 → 71.5 s`\* | `2,097.6 → 559.2 ms` (**`3.75×`**) | `51.5 → 56.5 s`\* | `9.54 →` **`4.74 GiB`** (`-50%`) |
| **RTX PRO 6000** (**`v1.4.0`**) | `617 aa` | `6,549.1 → 1,496.6 ms` (**`4.38×`**) | `62.5 → 70.2 s`\* | `4,816.5 → 1,086.6 ms` (**`4.43×`**) | `54.0 → 56.5 s`\* | `18.10 →` **`8.35 GiB`** (`-54%`) |
| **H100 SXM5** (**`v1.4.0`**) | `179 aa` | `315.3 → 165.9 ms` (**`1.90×`**) | `46.2 → 62.5 s`\* | `251.1 → 122.2 ms` (**`2.06×`**) | `41.5 → 35.8 s`\* | `1.62 →` **`1.07 GiB`** |
| **H100 SXM5** (**`v1.4.0`**) | `457 aa` | `2,294.8 → 763.6 ms` (**`3.01×`**) | `49.9 → 106.6 s`\* | `1,560.5 → 585.4 ms` (**`2.67×`**) | `46.3 → 36.8 s`\* | `9.65 →` **`7.60 GiB`** |
| **H100 SXM5** (**`v1.4.0`**) | `617 aa` | `4,241.4 → 1,311.9 ms` (**`3.23×`**) | `51.6 → 65.6 s`\* | `3,562.2 → 1,032.9 ms` (**`3.45×`**) | `49.5 → 38.0 s`\* | `18.41 →` **`9.28 GiB`** (`-50%`) |
| **H100 PCIe** (`v1.3.0`) | `179 aa` | `443.9 → 282.4 ms` (**`1.57×`**) | `70.1 → 48.9 s` (`1.43×`) | `437.7 → 212.8 ms` (**`2.06×`**) | `77.0 → 29.7 s` (**`2.59×`**) | `1.62 → 1.12 GiB` |
| **H100 PCIe** (`v1.3.0`) | `457 aa` | `3,443.3 → 1,884.8 ms` (**`1.83×`**) | `74.4 → 51.5 s` (`1.44×`) | `2,319.0 → 1,290.7 ms` (**`1.80×`**) | `79.9 → 23.1 s` (**`3.46×`**) | `9.43 → 6.76 GiB` |
| **H100 PCIe** (`v1.3.0`) | `617 aa` | `6,093.8 → 3,294.1 ms` (**`1.85×`**) | `85.3 → 73.4 s` (`1.16×`) | `5,098.8 → 2,376.7 ms` (**`2.15×`**) | `78.3 → 31.8 s` (**`2.46×`**) | `18.41 → 12.10 GiB` |
| **A100 PCIe** (`v1.3.0`) | `179 aa` | `573.4 → 365.5 ms` (**`1.57×`**) | `66.5 → 41.8 s` (`1.59×`) | `500.8 → 283.5 ms` (**`1.77×`**) | `62.4 → 19.9 s` (**`3.14×`**) | `1.62 → 1.10 GiB` |
| **A100 PCIe** (`v1.3.0`) | `457 aa` | `4,827.0 → 2,361.6 ms` (**`2.04×`**) | `69.3 → 42.5 s` (`1.63×`) | `3,207.2 → 1,757.0 ms` (**`1.83×`**) | `64.8 → 19.6 s` (**`3.31×`**) | `9.76 → 5.60 GiB` |
| **A100 PCIe** (`v1.3.0`) | `617 aa` | `8,645.8 → 4,386.4 ms` (**`1.97×`**) | `82.3 → 44.7 s` (`1.84×`) | `6,959.3 → 3,207.7 ms` (**`2.17×`**) | `78.0 → 19.6 s` (**`3.98×`**) | `18.79 → 9.81 GiB` |
| **L40S** (`v1.3.0`) | `179 aa` | `591.0 → 342.1 ms` (**`1.73×`**) | `72.1 → 52.2 s` (`1.38×`) | `519.2 → 236.5 ms` (**`2.19×`**) | `66.6 → 24.7 s` (**`2.70×`**) | `1.62 → 1.10 GiB` |
| **L40S** (`v1.3.0`) | `457 aa` | `7,347.2 → 3,298.0 ms` (**`2.23×`**) | `78.0 → 67.6 s` (`1.15×`) | `5,328.1 → 2,539.5 ms` (**`2.10×`**) | `73.3 → 26.7 s` (**`2.75×`**) | `9.76 → 5.93 GiB` |
| **L40S** (`v1.3.0`) | `617 aa` | `14,113.5 → 6,391.0 ms` (**`2.21×`**) | `99.6 → 75.7 s` (`1.32×`) | `10,884.4 → 4,918.5 ms` (**`2.21×`**) | `92.9 → 23.6 s` (**`3.94×`**) | `18.79 → 10.39 GiB` |

*(\* Isolated `v1.4.0` Tier 1 cold probes start with an empty `XDG_CACHE_HOME`, so reported compile times include the one-time `~24–34 s` `nvcc` build of FoldJet `.so` libraries that is cached across real runs. On `RTX PRO 6000` at `457 aa`, design JAX peak drops **`−42%`** vs. `v1.3.0` (`8.12 → 4.74 GiB`, **`−50%`** vs. `b972681`).)*

---

## 10. Mol-1 Cross-Backend Throughput & `interface_v1` Pose-Gate Parity (`v1.3.0`)

We benchmarked `turbocraft2 mol1-rank --no-msa` (`19` recycles × `5` diffusion samples × `200` steps) on the 8-design **4-chain WT1 pMHC** corpus (`HLA-A*02:01 + β2m + WT1 9-mer + binder`) across all three accelerator backends ([`benchmarks/ledger/supplemental/mol1_cross_backend_v130.json`](https://github.com/cytokineking/TurboCraft2/blob/main/benchmarks/ledger/supplemental/mol1_cross_backend_v130.json)):

| Backend / Hardware | Engine | Total Wall (`8` designs) | Rate (`designs/hr`) | `ok` / `pose_mismatch` | Cross-Backend Parity & Notes |
| --- | --- | --- | --- | --- | --- |
| **NVIDIA CUDA** (`RTX PRO 6000`) | `colabfold-cuda cf-af3` (`int8`) | **`97.7 s`** (`12.2 s/design`) | **`294.7 /hr`** | `7 ok` · `1 mismatch` · `0 clash` | Reference CUDA baseline |
| **Cloud TPU** (`v6e-1`, `32 GB`) | `bindcraft._mol1_tpu` + `colabfold-cpp` | **`184.9 s` warm** (`305.7 s` cold; `23.1 s/design`) | **`155.7 /hr`** | `8 ok` · `0 mismatch` · `0 clash` | **100% (8/8) exact rank match** vs. CUDA; across the 7 CUDA-passing designs: median `\|Δi_pTM\| = 0.0020`, max `\|ΔiB_RMSD\| = 0.20 Å`, max `\|ΔFnat\| = 0.038`; byte-identical CSV across cold/warm/4-chip |
| **Apple Silicon** (`M5 Max 128 GB`) | `colabfold-metal cf-af3` (`half`) | `393.7 s` (`49.2 s/design`; `0.9–2.3 s` cache re-gate) | **`73.2 /hr`** | `0 ok` · `8 mismatch`* | Spearman `ρ = 0.922` vs. BC2 `i_pDAE`; FP16 diffusion drift (see note below) |

- **`interface_v1` rescue highlight:** Design `WT-VLD-A02-rht_l115_s49740_mpnn3` had global `Mol1_Pose_RMSD = 3.24 Å` (CUDA) / `3.25 Å` (TPU) due to distal MHC domain motion — which `v1.1.0`'s `2.5 Å` global gate falsely disqualified — yet passes cleanly under `v1.3.0`'s epitope-aligned **`interface_v1`** gate (`iB_RMSD = 0.67 / 0.81 Å`, `Fnat = 0.827 / 0.846`, `Epitope_RMSD = 0.48 / 0.51 Å`). Low-confidence rank-#8 `WT-VLD-A02-rht_l84_s198574_mpnn6` (ranked last on both backends) is the sole status boundary flip (`pose_mismatch` on CUDA at `i_pTM = 0.25` vs. `ok` on TPU at `i_pTM = 0.47`).
- **Cloud TPU end-to-end VFIO handoff smoke:** Verified live on `v6e-1` with `turbocraft2 design examples/pdl1.json --mol1` — design worker deferred inline scoring cleanly due to single-owner VFIO, exited, and post-worker catch-up scored the accepted design (`status=ok`, `i_pTM=0.892`, `iB_RMSD=1.66 Å`, `Epitope_RMSD=1.40 Å`, `Fnat=0.82`). Note that 4-chip `v6e-4` `mol1-rank` on only 8 designs took `377.8 s` because 4 independent workers each warm PJRT for only 2 designs/chip; multi-chip sharding shines on `≥ 32`-design campaigns.
- **\*Apple Silicon `colabfold-metal` caveat:** Upstream `sokrypton/colabfold-metal` (`f44d58d1` and `6891dfd`) stores intermediate tensors in IEEE FP16 (`half`, `--exact` unsupported). While confidence ranking remains strong (`Spearman ρ = 0.922`, top-2 `Mol1_i_pTM = 0.908`), the 4-chain WT1 pMHC diffusion coordinates exhibit FP16 numerical drift (`Epitope_RMSD = 11.9–13.5 Å`), which TurboCraft2's `interface_v1` gate properly catches and flags (`pose_mismatch=8`). For strict structural pose gating on multi-chain pMHC complexes, run `mol1-rank` on CUDA or Cloud TPU (pass `--rescore` if re-running on CUDA/TPU against a folder previously scored on Metal, because the Mol-1 cache digest does not encode backend identity).

---

## 11. Empirical Trajectory Early Exit (`default: safe`) & Methodology

### Stacked Early-Exit Throughput (`v1.4.0` Engine × Frozen `v1` Replay)

All kernel benchmarks in Sections 1–9 run under `--core benchmark` (`early_exit="off"`). On top of those pure kernel gains, TurboCraft2's default **`--early-exit safe`** (or **`balanced`**) reclaims dead-end GPU/TPU/Metal hours calibrated across **`36,313` trajectories** (full specification in [early_exit.md](early_exit.md)):

![TurboCraft2 early-exit compute funnel showing 82.1% baseline unsuccessful GPU hours, reclaimed safe and balanced compute, and fixed-budget campaign odds](../.assets/turbocraft2_early_exit_funnel_light.svg)

| Workload (RTX PRO 6000 `v1.4.0` vs. Same-SKU Paired `b972681`, Modeled Warm Throughput) | Pure Kernels (`off`) | `+ safe` *(default)* | `+ balanced` | Early-Exit Basis |
| --- | ---: | ---: | ---: | --- |
| **`PD-L1 + VHH` (warm steady-state)** *(warm rate)* | `6.07×` (`115.1 /hr`) | **`7.08×`** (`134.2 /hr`) | **`7.49×`** (`141.9 /hr`) | `1,843`-traj full-trace `VHH` (`164/164` safe & balanced) |
| **`PD-L1 + VHH` (1st-run cold)** *(2nd-traj rate)* | `4.97×` (`94.1 /hr`) | **`5.79×`** (`109.8 /hr`) | **`6.13×`** (`116.1 /hr`) | `1,843`-traj full-trace `VHH` (`164/164` safe & balanced) |
| **`PD-L1` varlen** (`[60–100 aa]`, warm rate) | `3.59×` (`102.8 /hr`) | **`3.76×`** (`107.4 /hr`) | **`4.05×`** (`115.7 /hr`) | `17,524`-traj historical non-FT `binder` (`598/598` safe, `0` elite lost) |
| **`PD-L1 + scFv`** (`338–342 aa`, warm rate) | `4.37×` (`52.2 /hr`) | **`4.73×`** (`56.5 /hr`) | **`4.91×`** (`58.6 /hr`) | `608`-traj full-trace `scFv` (`101/101` safe, `100/101` balanced) |
| **`IL-2R` receptor** (`457 aa`, warm rate) | `4.25×` (`34.5 /hr`) | **`4.44×`** (`36.0 /hr`) | **`4.78×`** (`38.8 /hr`) | `17,524`-traj historical non-FT `binder` (`598/598` safe, `0` elite lost) |
| **`PD-L1` fixed** (`179 aa`, warm rate) | `2.64×` (`170.6 /hr`) | **`2.76×`** (`178.4 /hr`) | **`2.97×`** (`192.1 /hr`) | `17,524`-traj historical non-FT `binder` (`598/598` safe, `0` elite lost) |

Active 7-modality full-trace replay (`114` campaigns, `5,523` trajectories, `695` winners, `283` elite `i_pTM ≥ 0.80`): **`safe`** reclaims **`8.46%`** of GPU-hours with **`695/695`** winners, **`283/283`** elite, and **`97/97`** `#1` retained (**`+9.2%`** accepted & elite hits/GPU-hr); **`balanced`** reclaims **`12.47%`** with **`693/695`** winners, **`282/283`** elite, and **`97/97`** `#1` retained (**`+13.9%`** accepted / **`+13.8%`** elite hits/GPU-hr). Fixed-budget odds (`2,000` paired draws) rise **`68.3% → 70.5% → 71.4%`** (`≥ 1` hit) and **`38.4% → 39.6% → 40.4%`** (`≥ 1` elite).

### Frozen Stack-Epoch Standard & `v1.4.0` Implementation Summary

- **Locked Epochs:** CUDA 13 (`cuda13-jax0.11.2-cueq0.14.0-e1`: `jax==0.11.2`, `cuequivariance==0.14.0`), Cloud TPU (`tpu-jax0.11.2-libtpu0.0.48.1-e1`: `jax[tpu]==0.11.2`, `libtpu==0.0.48.1`), Apple Silicon Metal (`metal-jax0.11.2-metaljax0.11.9-fbc7-e2`: `jax==0.11.2`, `metaljax==0.11.9+fbc7`).
- **4-Cache Hermetic Isolation & Pairing:** Every cold run isolates `XDG_CACHE_HOME`, `JAX_COMPILATION_CACHE_DIR`, `TRITON_CACHE_DIR`, and `CUDA_CACHE_PATH`, verifies strict 140-round `losses.csv` counts (`50/25/45/5/15`), and verifies ordered 1:1 `design_hash` pairing across arms.
- **What `v1.4.0` Added on Top of `v1.3.0`:**
  - **FoldJet Blackwell (`sm_120a`) & Hopper (`sm_90a`) XLA FFI Kernels + CUDA Graphs:** Default-on JIT-compiled `TriangleMultiplication` and `TriangleAttention` FFI libraries (with zero-copy ending-node fusion, Blackwell `F1`/`F3`/`B1`/`B3` + `F1_MT1` + `NO_DY_COPY` + `DB_ATOMIC` + fused dropout, Hopper WGMMA/TMA with `TRIMUL_MIN_L=240`, and XLA `kCommandBuffer` CUDA Graph capture), cutting design JAX peak VRAM by `31%–42%` on Blackwell and speeding up warm steps up to `1.85×` vs. `v1.3.0` (`4.43×` vs. `b972681`).
  - **Lossless Pipeline & Exact Algebraic Collapses:** Default-on `BC2_CUDA_ASYNC_STEP=1`, `BC2_CUDA_REMAT_PREVENT_CSE=0`, exact single-sequence MSA/IPA collapses (`MSACOL2_OPT`, `MSAROW_FUSED_BIAS`, `FAST_IPA`, `REC0_BB_ONLY`), tighter AF2 length buckets (`16` Blackwell; `8` fixed / `32` varlen Hopper), Hopper VRAM-safe `layer_stride2` (`321–599 aa`), and `TC2_CPU_POSTPROCESS_WORKERS=2`.
  - **Default Interchain-Masked `cf-af2` Validation:** Installed automatically on CUDA by `install.sh` (`scripts/install_cf_af2.sh`), running persistent `cf-af2 --serve --no-fp8` (upstream INT8-stored weights dequantized to `bf16` compute, pipelined CPU parsing, SHA-256-bound interchain template mask verification, automatic JAX fallback; disabled by `BC2_CUDA_CFAF2_VAL=0` or `fast_kernels=false`).
  - **Zero Lossy Shortcuts in Backpropagation:** Strict algorithmic parity to BindCraft2 is preserved across every shipped design default (no step-skipping, no FP8/MXFP8 backpropagation).
- **Automated Verification (`v1.4.0`):** Full CPU pytest (`266+` passed, `0` failed), plus live zero-env-var CUDA verification across **RTX PRO 6000**, **H100 SXM5 `700 W`**, and **RTX 5090** (100% `design_hash` input/seed parity, `0` NaN leaks, `0.0 Å` `+30 Å` VHH template leak check, and `0.0 MiB` CUDA Graph recapture drift).
- **Historical `v1.0.0` Engineering Rationale (Pre-Epoch Archive):** Multi-worker GPU saturation sweeps (`H100 SXM5` / `RTX PRO 6000`) confirmed `k=1` already saturates fused kernels (`0.92×–1.00×` scaling at `2×–4×` VRAM for `k=2..4`), grounding the `workers_per_gpu=1` default; and the 48-layer FP32 Evoformer oracle (`N=275/276`) established that upstream CUDA BF16 query-chunking degrades gradient cosine to `0.54–0.82` (vs. `0.993–0.995` for `cuEquivariance` Flash), grounding the `BC2_ALLOW_CUDA_CHUNKED_ATTENTION` safety guard.

### Reproducing Benchmarks & Opt-Out Controls

```bash
# Reproduce paired b972681 vs v1.4.0 on NVIDIA CUDA (stage cf-af2 on PATH + /tmp/cf_af2_weights)
PATH="$PWD/.bindcraft-tools:$PATH" python -m benchmarks.suite \
  --arms b972681=b972681,v1.4.0=v1.4.0 \
  --tiers micro,campaign \
  --ledger-dir /tmp/tc2_repro_ledger \
  --params-dir /path/to/alphafold_params

# Reproduce single-arm v1.4.0 on Google Cloud TPU or Apple Silicon Metal
python -m benchmarks.suite \
  --arms v1.4.0=v1.4.0 \
  --tiers micro,campaign,capacity \
  --ledger-dir /tmp/tc2_repro_ledger \
  --params-dir /path/to/alphafold_params

# Regenerate all 24 light/dark SVGs and Markdown summary from benchmarks/ledger/
python -m benchmarks.plot --ledger-dir benchmarks/ledger --out-dir docs/.assets --emit-markdown

# Opt out of all accelerated kernels on any platform (CUDA / TPU / Metal)
turbocraft2 design examples/pdl1.json --core benchmark --set fast_kernels=false
# Equivalent env var: BC2_FAST_KERNELS=0
# Opt out of FoldJet FFI or cf-af2 individually on CUDA:
#   BC2_CUDA_FOLDJET_TRIMUL=0 BC2_CUDA_FOLDJET_TRIATTN=0 BC2_CUDA_CFAF2_VAL=0
# Cloud TPU portable baseline opt-out: BC2_TPU_REMAT_POLICY=block BC2_TPU_LN_IMPL=stock
# CUDA allocator opt-out (restricted vGPU/MIG): XLA_PYTHON_CLIENT_ALLOCATOR=default
```
