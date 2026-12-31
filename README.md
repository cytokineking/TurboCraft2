# TurboCraft2

[![License: AriaxBio-SAL-1.2](https://img.shields.io/badge/License-LicenseRef--AriaxBio--SAL--1.2-blue.svg)](LICENSE)

**Up to `8.6×` faster VHH antibody campaigns (`10.0×` safe / `10.6×` balanced early exit), up to `13.5×–14.1×` (`14.95×` stock) faster per-step AF2 scaling vs. `BindCraft2 v1.0.0` (`4.2×–7.7×` vs. `v1.0.4`), and `2×–5×` larger complexes (up to `1,920 aa`) — in exact 16-bit precision across NVIDIA CUDA GPUs, Google Cloud TPUs, and Apple Silicon Macs, powered by [AriaxFormers](https://github.com/cytokineking/ariax-formers).**

TurboCraft2 is an independent accelerated fork of **[BindCraft2](https://github.com/PacesaLab/BindCraft2)** (`b972681`) maintained by **[Ariax Bio, LLC](https://www.ariax.bio)**. It runs the **same BindCraft2 design algorithm, weights, and acceptance filters** in **exact 16-bit `BF16×BF16→FP32` precision** (`BC2_CUDA_FP8=0` default, IEEE-FP32 StructureModule/IPA, exact `560/560` JAX PRNG dropout masks) — drop-in compatible with every upstream preset, JSON file, and CLI flag — while accelerating execution across **NVIDIA CUDA GPUs (`Ampere → Blackwell`)**, **Google Cloud TPUs (`v5e` / `v6e` / `v5p`)**, and **Apple Silicon Macs** (`MetalJAX 0.11.9+fbc8`; Metal foundation ported from [FreeBindCraft](https://github.com/cytokineking/FreeBindCraft); see [NOTICE](NOTICE)).

**Engine architecture.** CUDA, Cloud TPU, and Apple Silicon acceleration are powered by the standalone **[AriaxFormers](https://github.com/cytokineking/ariax-formers)** (`ariax-formers`) Evoformer/Pairformer engine through TurboCraft2's explicit public adapter ([`bindcraft/_engine/`](bindcraft/_engine/)). The base CPU package runs the portable JAX reference model without requiring `ariax-formers`.

[Same Algorithm, Verified](#same-algorithm-verified) · [Quality & Fidelity](docs/source/fidelity_and_quality.md) · [Benchmarks](#benchmarks) · [L=200–800 Step Speedups](#matched-length-l200800-af2-step-speedups-vs-bindcraft2-v100--v104) · [Quickstart](#quickstart) · [Early Exit](#empirical-trajectory-early-exit-default-safe) · [Mol-1 Validation](#mol-1-co-folding-validation--ranking) · [Changelog](#changelog) · [License](#license) · [Upstream BindCraft2 Guide](#upstream-bindcraft2-guide)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/.assets/turbocraft2_hero_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/.assets/turbocraft2_hero_light.svg">
  <img alt="TurboCraft2 v2.0.0 hero summary: Panel A compares BindCraft2 (b972681) to TC2 v1.4.0 to v2.0.0 (AriaxFormers) on PD-L1 + VHH (244 aa) across 9 single-device CUDA, Cloud TPU, and Apple Silicon platforms plus 4-chip TPU v5p-8, showing up to 8.6x pure (10.6x bal) on L40S, 7.9x (9.7x bal) on RTX PRO 6000 (149.3/h), and every v2.0.0 device including an M5 Max laptop (29.2/h) beating an enterprise H100 on upstream BindCraft2 (21.3/h); Panel B shows unchunked complex sizes up to 1,920 aa; Panel C summarizes exact 16-bit fidelity, live L=179 validation parity, and a visual bar chart of H100 L=200-800 step speedups peaking at 13.5x/14.1x at L=400." src="docs/.assets/turbocraft2_hero_light.svg">
</picture>

- **Up to `8.6×` pure (`10.0×` safe / `10.6×` balanced) faster VHH antibody & large-target campaigns (`1.2×–2.7×` over `v1.4.0`):** Zero-flag native **[AriaxFormers](https://github.com/cytokineking/ariax-formers)** CUDA, TPU Pallas, and Metal 4 NAX trunks slash warm `PD-L1 + VHH` (`244 aa`) trajectories from `2.6–5.7 min` down to **`24–40 s`** — hitting **`149.3 /hr`** (`184.2` bal, **`7.88× / 9.72×`**) on **RTX PRO 6000**, **`138.3 /hr`** (`170.5` bal, **`6.08× / 7.50×`**) on consumer **RTX 5090**, **`90.5 /hr`** (`111.6` bal, **`8.57× / 10.57×`**, `2.74×` vs. `v1.4.0`) on **Ada L40S**, and **`54.7 /hr`** (`H100`) / **`51.7 /hr`** (`6.37×`, `PRO 6000`) / **`OOM → 37.2 /hr PASS`** (`3.22×` upstream H100 on 32 GB **RTX 5090**) on **`IL-2R` (`457 aa`)**, while `PD-L1` (`179 aa`) reaches **`257.7 /hr`** (`290.1` bal, `14.0 s/traj`).
- **Up to `13.5×–14.1×` (`14.95×` stock) faster per-step AF2 scaling across `L=200–800 aa` (exact 16-bit):** Isolating the 1-recycle AF2 design gradient step (`BC2_CUDA_FP8=0`) reveals the raw engine speedup behind the campaign numbers — **H100 SXM5** achieves **`GM7 = 7.88×`** default (`8.52×` unpadded `b=1`) vs. **`BindCraft2 v1.0.0 (44566fe)`**, peaking at **`13.5×` (`14.1×` `b=1`, `14.95×` stock) at `L=400`** and **`12.1×` (`12.7×`) at `L=500`**, while **RTX PRO 6000** achieves **`GM7 = 8.67×` (`8.80×` `b=1`)** vs. `v1.0.0 stock` (peaking **`11.7×–11.8×`** @ `L=500`) and **`4.99×` auto / `6.42×` stock (up to `7.72×`)** vs. **`BindCraft2 v1.0.4 (b972681)`** (cuDNN Flash ON).
- **Every `v2.0.0` platform — including an Apple M5 Max laptop & Colab TPU `v5e` — beats an enterprise H100 on upstream `VHH`:** Upstream BindCraft2 (`b972681`) delivers `21.3 /hr` `VHH` on an 80 GB H100 SXM5 and cannot run on Cloud TPUs or Apple Silicon (`⊘`). In `v2.0.0`, **Apple M5 Max (`128 GB`, `MetalJAX 0.11.9+fbc8`)** reaches **`29.2 /hr`** `VHH` (**`1.37×` pure / `1.69×` bal faster than upstream H100**), **`56.7 /hr`** `PD-L1` (`1.97×` vs. `v1.4.0`), and **`1,536 aa`** unchunked (`0` swap); **Cloud TPU `v6e-1`** hits **`140.1 /hr`** `PD-L1` & **`24.9 /hr`** `IL-2R` (beating A100 & L40S); and 4-chip **`v5p-8`** hits **`166.6 /hr`** `VHH` & **`67.2 /hr`** `IL-2R` end-to-end.
- **`2×–5×` larger unchunked complexes, Mol-1 validation, calibrated early exit & crash-safe resume:** Live-verified unchunked complexes up to **`1,920 aa`** on 96 GB PRO 6000 (`2.14×`), **`1,536 aa`** (`0` swap; `1,664 aa` PASS) on M5 Max, **`1,280 aa`** on 48 GB L40S (`2.07×`) & TPU `v5p`, and **`1,024 aa`** on 32 GB RTX 5090 (`1.71×`) — plus zero-PyTorch **[Mol-1](https://github.com/molence/Mol-1)** co-folding across CUDA/TPU/Metal, default-on calibrated early exit (`695/695` winners retained in replay), and `flock`-backed crash-safe resume.

---

## Same Algorithm, Verified

Speedups in protein design only matter if they preserve design quality. TurboCraft2 `v2.0.0` runs the **same BindCraft2 weights, 140-round optimization loop, loss functions, and acceptance filters** in **exact 16-bit math** — validated against a pure IEEE-FP32 oracle, paired JAX re-scoring, five full head-to-head campaigns, and FP64 stereochemistry audits:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/.assets/turbocraft2_fidelity_quality_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/.assets/turbocraft2_fidelity_quality_light.svg">
  <img alt="TurboCraft2 v2.0.0 fidelity and quality summary: Panel A compares backward gradient error against a true IEEE-FP32 oracle (2.86x lower mean, 8.28x lower max spike) plus paired cf-af2 vs. stock JAX cross-scoring (r=0.9993, 100% filter match); Panel B summarizes head-to-head yield and orthogonal Mol-1 validation across 1,648 A/B trajectories covering PD-L1 miniproteins, VHH antibodies, 477 aa hIL2R, and beta-sheet binders; Panel C shows the FP64 stereochemistry scorecard across 14,757 audited CIFs (0 D-isomer inversions, 0 non-finite atoms, 0 collapses in TC2 vs. 2 in BC2)." src="docs/.assets/turbocraft2_fidelity_quality_light.svg">
</picture>

- **Closer to IEEE-FP32 math than stock `BindCraft2`:** Exact `BF16×BF16→FP32` Evoformer accumulation, strict IEEE-FP32 StructureModule/IPA (`AFM_SM_TF32=0` default), and unquantized FP32 attention bias/LayerNorm cut mean gradient error **`2.86×`** (`4.55 → 1.59`) and worst-case spikes **`8.28×`** (`40.67 → 4.91`) vs. a true FP32 oracle (`L=192–768`). Paired `cf-af2 --no-fp8` validation (`n=138`) matches stock JAX to **`r = 0.9993` (`pLDDT`)**, **`0.027–0.034 Å` median Cα RMSD**, and **`100%` filter agreement**.
- **Full multi-modality yield & Mol-1 parity:** Across **`1,648` head-to-head trajectories** (`--early-exit off`) spanning PD-L1 miniproteins (`36.4% vs 32.8%` accepted, `Mol-1` `85% vs 83%`), canonical **`VHH` antibodies** (`31.7% vs 35.8%`, `100%` framework & disulfide retention, `Mol-1` `66% vs 60%`), **`477 aa` 2-chain `hIL2R`** (`54.0% vs 29.4%` hallucination pass, `1` vs. `0` Mol-1 `0.915` binder), and non-helical **`β`-sheet binders** (`2` vs. `0` Mol-1-validated interfaces), TurboCraft2 matches or exceeds stock `BindCraft2 v1.0.4` yields and orthogonal validation metrics.
- **Zero structural failures across `14,757` CIF audits:** Strict FP64 auditing (`2,949,365` non-Gly residues across all campaigns) recorded **`0` D-isomer inversions**, **`0` non-finite atoms**, and **`0` catastrophic collapses** in TurboCraft2 — compared with **`2`** severe `60k–79k`-clash collapses in stock `BindCraft2`.
- **Cross-platform parity, safe early exit & one-flag escape hatch:** Live `L=179` 4-recycle validation matches stock JAX (`ΔpLDDT ≤ 0.0029`, `0.14–0.43 Å` Cα RMSD) across all 7 CUDA, Cloud TPU, and Apple Silicon backends. Optional `--early-exit safe` (`36,313`-trajectory calibration, **`695/695` winners kept**) is bypassed automatically on uncalibrated modalities, unsupported configurations, or relaxed `i_pTM (< 0.70)` filters; pass `--early-exit off` or `--set fast_kernels=false` at any time to run full trajectories or stock JAX kernels.

See **[docs/source/fidelity_and_quality.md](docs/source/fidelity_and_quality.md)** for full IEEE-FP32 oracle tables, paired `cf-af2` calibration, per-modality confidence intervals & BH-FDR tests, and complete FP64 stereochemistry breakdowns.

> *Independent derivative work: TurboCraft2 is maintained by Ariax Bio, LLC and is not affiliated with or endorsed by the University of Zurich or the upstream BindCraft2 authors.*

---

## Benchmarks

Freshly measured **`v2.0.0`** equal-work steady-state throughput (**trajectories/hour**, higher is better, zero kernel env overrides, exact 16-bit `BC2_CUDA_FP8=0`, `--core benchmark`) and **maximum unchunked complex size** across **5 NVIDIA GPUs**, **4 Google Cloud TPU configurations**, and **Apple Silicon M5 Max (`MetalJAX 0.11.9+fbc8`)** — with zero projected rows. NVIDIA speedups pair against unmodified upstream **BindCraft2 `v1.0.4` (`b972681`, cuDNN Flash ON)**; Cloud TPU and Apple Silicon are unsupported upstream (`⊘`).

Columns lead with our highest-impact antibody & large-target workloads (`PD-L1 + VHH`, `IL-2R`, then `PD-L1 Fixed`). Each cell shows **pure kernel speed (`--early-exit off`) → modeled effective throughput with `--early-exit balanced`** (`+23.3%` VHH, `+12.6%` binder/IL-2R from calibrated accepted-design replay).

| Hardware (`v2.0.0`, Zero Overrides) | PD-L1 + VHH (`244 aa`, traj/hr) | vs. Upstream BC2 | IL-2R (`457 aa`, traj/hr) | vs. Upstream BC2 | PD-L1 (`179 aa`, traj/hr) | vs. Upstream BC2 | Max Unchunked Complex |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **RTX PRO 6000** (`96 GB`, Blackwell) | **149.3 → 184.2** | **7.88× → 9.72×** *(1.30× v1.4)* | **51.7 → 58.2** | **6.37× → 7.17×** *(1.50× v1.4)* | **257.7 → 290.1** | **3.99× → 4.49×** *(1.51× v1.4)* | **1,920 aa** *(2.14×)* |
| **RTX 5090** (`32 GB`, Blackwell) | **138.3 → 170.5** | **6.08× → 7.50×** *(1.50× v1.4)* | **37.2 → 41.9** | **OOM → PASS** *(3.22× up-H100)* | **247.2 → 278.4** | **4.18× → 4.71×** *(1.57× v1.4)* | **1,024 aa** *(1.71×)* |
| **H100 SXM5** (`80 GB`, Hopper 700W) | **114.6 → 141.4** | **5.38× → 6.63×** *(1.32× v1.4)* | **54.7 → 61.5** | **4.74× → 5.33×** *(1.56× v1.4)* | **229.9 → 258.9** | **3.38× → 3.81×** *(1.70× v1.4)* | **1,792 aa‡** *(2.00×)* |
| **NVIDIA L40S** (`48 GB`, Ada 350W) | **90.5 → 111.6** | **8.57× → 10.57×** *(2.74× v1.4)* | **21.0 → 23.6** | **5.80× → 6.53×** *(2.60× v1.4)* | **172.8 → 194.6** | **4.87× → 5.48×** *(2.62× v1.4)* | **1,280 aa** *(2.07×)* |
| **Cloud TPU v5p-1** (`96 GB`, 1 chip) | **81.0 → 99.9** | *3.80× up-H100* *(1.64× v1.4)* | — | *1.46× step vs v1.4* | — | *1.39× step vs v1.4* | **1,280 aa** *(1,664 spill)* |
| **A100 PCIe** (`80 GB`, Ampere 300W) | **68.5 → 84.5** | **5.53× → 6.82×** *(1.91× v1.4)* | **20.6 → 23.1** | **3.75× → 4.22×** *(1.83× v1.4)* | **120.2 → 135.3** | **3.04× → 3.43×** *(1.92× v1.4)* | **1,792 aa‡** *(2.00×)* |
| **Cloud TPU v6e-1** (`32 GB`, 1 chip) | **68.2 → 84.1** | *3.20× up-H100* *(1.29× v1.4)* | **24.9 → 28.1** | *2.16× up-H100* *(1.67× v1.4)* | **140.1 → 157.8** | *2.06× up-H100* *(1.65× v1.4)* | **896 aa** |
| **Cloud TPU v5e-1** (`16 GB`, Colab) | **44.3 → 54.7** | *2.08× up-H100* *(1.18× v1.4)* | **9.4 → 10.6** | *0.81× up-H100* *(1.19× v1.4)* | **79.7 → 89.7** | *1.17× up-H100* *(1.24× v1.4)* | **617 aa** *(640 auto)* |
| **Apple M5 Max** (`128 GB`, Metal `fbc8`) | **29.2 → 36.1** | *1.37× up-H100* *(1.72× v1.4)* | **8.0 → 9.1** | *0.70× up-H100* *(1.73× v1.4)* | **56.7 → 63.9** | *0.83× up-H100* *(1.97× v1.4)* | **1,536 aa** *(0 swap)* |
| *Multi-Chip (`4×`):* **TPU v5p-8** (`4×96 GB`, e2e†) | **166.6† → 205.4†** | *7.81× up-H100* | **67.2† → 75.6†** | *5.82× up-H100* | **151.7† → 170.8†** | *2.23× up-H100* | **1,280 aa** / chip |

*† `TPU v5p-8` (`4`-chip Megacore) reports total end-to-end throughput including cold `T=2` XLA compilation (`TPU v6e-4` was globally exhausted across all 20 spot + 5 on-demand GCP zones during the `v2.0.0` sweep; `v1.3.0` 4-chip baseline: `259.0 / 170.9 / 54.9 /hr`). ‡ `1,792 aa` on 80 GB `H100`/`A100` was verified unchunked via the JAX-remat path (`v1.3.0` / `AFM_DISABLE=1`); default `v2.0.0` native memory guards protect 80 GB cleanly (`PRO 6000 1,920`, `M5 Max 1,536/1,664`, `L40S 1,280`, and `RTX 5090 1,024` are live-verified in `v2.0.0`). `RTX 5090` is paired same-host against `b972681` (`59.1 /hr` PD-L1, `22.7 /hr` VHH, `IL-2R` OOM); all other NVIDIA GPUs pair against locked same-SKU `b972681` baselines.*

### Matched-Length `L=200–800` AF2 Step Speedups vs. `BindCraft2 v1.0.0` & `v1.0.4`

End-to-end `traj/hr` blends AlphaFold 2 steps with fixed ProteinMPNN, refolding, and I/O overhead (Amdahl's Law: on RTX PRO 6000, fixed post-design work accounts for `~26%` of a `14.0 s` `PD-L1 179 aa` trajectory, `~14%` of a `24.1 s` `VHH 244 aa` trajectory, and only `~4%` of a `69.6 s` `IL-2R 457 aa` trajectory — which is why `IL-2R` hits `6.37×` end-to-end, nearly matching its `6.46×` real-PDB step speedup). Isolating the core 1-recycle AF2 design gradient step (`ms/step`, exact 16-bit `BC2_CUDA_FP8=0`) across `L ∈ {200, 300, 400, 500, 600, 700, 800}` shows the pure engine speedup against **both** **`BindCraft2 v1.0.0 (44566fe)`** (the initial release benchmarked in the bioRxiv `2026.11.29.770035v2` preprint, which fell back to chunked attention above `384 aa`) **and** **`BindCraft2 v1.0.4 (b972681)`** (cuDNN Flash attention ON):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/.assets/turbocraft2_step_scaling_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/.assets/turbocraft2_step_scaling_light.svg">
  <img alt="Matched-length L=200-800 exact 16-bit AF2 step scaling on H100 SXM5 and RTX PRO 6000: Panel A plots latency curves showing BindCraft2 v1.0.0 shooting past the 384 aa chunking cliff to 13.6s and v1.0.4 cuDNN to 7.2s while TurboCraft2 v2.0.0 stays at 1.66s (13.5x default / 14.1x b=1 / 14.95x stock at L=400); Panel B compares per-length horizontal speedup bars for H100 and RTX PRO 6000 against both v1.0.0 and v1.0.4." src="docs/.assets/turbocraft2_step_scaling_light.svg">
</picture>

| GPU (`v2.0.0`, Exact 16-Bit) | `L=200` | `L=400` | `L=500` | `L=600` | `L=800` | **`GM7` vs. `v1.0.0`** *(peak)* | **`GM7` vs. `v1.0.4`** *(auto / stock)* |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **H100 SXM5** (`700 W`, default bucket) | `108 ms` | **`344 ms`** | **`535 ms`** | `822 ms` | `1,659 ms` | **`7.88×`** *(**`13.5×`** @ `L=400`, **`12.1×`** @ `500`)* | **`4.21×`** auto · **`5.43×`** stock |
| **H100 SXM5** (`700 W`, unpadded `b=1`) | `89 ms` | **`330 ms`** | **`511 ms`** | `790 ms` | `1,600 ms` | **`8.52×`** *(**`14.1×`** auto / **`14.95×`** stock @ `400`)* | **`4.56×`** auto · **`5.87×`** stock |
| **RTX PRO 6000** (`600 W`, default bucket) | `92 ms` | **`382 ms`** | **`610 ms`** | `913 ms` | `1,948 ms` | **`8.67×`** stock · **`7.18×`** auto *(**`11.7×`** @ `500`)* | **`4.99×`** auto · **`6.42×`** stock *(**`7.7×`** @ `700`)* |
| **RTX 5090** (`32 GB`, default bucket) | `103 ms` | **`490 ms`** | **`827 ms`** | `1,290 ms` | `2,723 ms` | **`6.37×`** `GM5` stock *(**`8.2×`** @ `400`; `700–800` OOM→PASS)* | **`3.86×`** `GM4` auto · **`4.81×`** `GM4` stock *(`v1.0.4` OOM @ `500`/`600`)* |
| **NVIDIA L40S** (`48 GB`, default bucket) | `177 ms` | **`824 ms`** | **`1,372 ms`** | `2,156 ms` | `4,739 ms` | **`5.58×`** auto *(**`7.3×`** @ `L=400`, **`8.1×`** `b=1`)* | **`5.06×`** auto *(**`5.93×`** @ `L=800`)* |

*(Opt-in FP8/MXFP8 mode via `BC2_CUDA_FP8=1` is available for experimental runs, but **exact 16-bit `BC2_CUDA_FP8=0` is always default** and used for all published numbers above.)*

<details>
<summary>Full all-version fleet charts (PD-L1 &amp; IL-2R), v2.0.0 vs. v1.4.0 &amp; real-PDB micros, same-SKU speedups &amp; raw CSV</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/.assets/turbocraft2_fleet_throughput_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/.assets/turbocraft2_fleet_throughput_light.svg">
  <img alt="Full TurboCraft2 fleet throughput across BindCraft2 b972681, TC2 v1.4.0, and v2.0.0 for PD-L1 Fixed (179 aa) and IL-2R (457 aa) across NVIDIA CUDA GPUs, Cloud TPUs, and Apple M5 Max" src="docs/.assets/turbocraft2_fleet_throughput_light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/.assets/turbocraft2_v20_ariax_speedup_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/.assets/turbocraft2_v20_ariax_speedup_light.svg">
  <img alt="TurboCraft2 v2.0.0 (AriaxFormers) vs. v1.4.0 campaign speedups across CUDA, Apple Silicon (MetalJAX fbc8), and Cloud TPU alongside real-PDB 179/457/617 aa Tier-1 step speedups vs. BindCraft2 b972681" src="docs/.assets/turbocraft2_v20_ariax_speedup_light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/.assets/turbocraft2_vs_upstream_speedup_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/.assets/turbocraft2_vs_upstream_speedup_light.svg">
  <img alt="TurboCraft2 v2.0.0 same-SKU NVIDIA speedups versus upstream BindCraft2 b972681 (pure kernels and modeled balanced early-exit) plus Cloud TPU and Apple Silicon cross-hardware index versus upstream H100 SXM5" src="docs/.assets/turbocraft2_vs_upstream_speedup_light.svg">
</picture>

[Download raw `v2.0.0` fleet CSV (`284` measured rows)](benchmarks/ledger/v200_fleet.csv) · [Full tables, `L=200–800` &amp; real-PDB micros, latency/cost economics, live parity &amp; methodology](docs/source/benchmarks.md)

</details>

Full cross-platform tables, complete `L=200–800` & real-PDB `179/457/617 aa` step scaling, trajectory latency & compute economics, live 7-platform parity audit, unchunked complex ceilings, historical `v1.3.0`/`v1.4.0` consumer/antibody/Mol-1 tables, and reproduction commands live in **[docs/source/benchmarks.md](docs/source/benchmarks.md)** and **[benchmarks/ledger/v200_fleet.csv](benchmarks/ledger/v200_fleet.csv)**.

---

## Quickstart

For the CPU reference path, install the base package with `python -m pip install .` from a checkout. Run `turbocraft2 --list-core` and `turbocraft2 --list-settings` from any directory to inspect the installed presets. Each accelerator extra (`cuda12`, `cuda13`, `tpu`, `metal`) installs [`ariax-formers`](https://github.com/cytokineking/ariax-formers) from PyPI alongside the platform-specific JAX dependencies.

From a `TurboCraft2` checkout on Linux (NVIDIA CUDA 12/13 or Google Cloud TPU `v5e`/`v5p`/`v6e`) or macOS (Apple Silicon arm64), start in a clean terminal without an active Python or Conda environment:

```bash
bash install.sh
source .venv/bin/activate
```

`install.sh` auto-detects `cuda13`, `cuda12`, `tpu`, or `metal`, installs both `turbocraft2` and `bindcraft` CLI entrypoints, fetches AF2 weights, builds native `cf-af3` / TPU Mol-1 + Mol-1 weights, and on CUDA builds the interchain-masked `cf-af2` BF16 validator by default (opt out with `--no-mol1`, `--no-cf-af2`, or `--no-weights`). See the [installation guide](docs/source/installation.md) for Cloud TPU VM setup, clusters, containers, and GPU controls.

If you prefer not to manage local GPUs, TurboCraft2 is also available as a hosted runner on [Ariax Bio](https://www.ariax.bio/resources/faster-bindcraft-and-bindcraft2) ([project setup guide](https://www.ariax.bio/docs/bindcraft2-project-setup)).

### Run your first design

```bash
turbocraft2 design examples/pdl1.json                              # 10 accepted PD-L1 binders -> results/pdl1/
turbocraft2 design examples/pdl1.json --modality VHH --humanize \
  --set 'project_folder=results/pdl1_vhh'                          # humanized VHH binders
turbocraft2 warmup examples/pdl1.json                              # optional: pre-compile CUDA or TPU graph cache once
```

### Empirical trajectory early exit (default: `safe`)

In standard BindCraft2 campaigns, **`82.1%` of GPU hours go to trajectories that never yield an accepted design**, while stock `screen`/`refine` filters stop only **`2.3%`** of that compute. Starting in **`v1.2.0`**, TurboCraft2 enables calibrated trajectory early exit (**`--early-exit safe`**) by default to terminate dead-end AF2 trajectories early and reinvest those GPU hours into fresh attempts.

Calibrated across **`5,747` full per-step trajectories** (`121` campaigns, `21` targets, `8` modalities, `757` accepted designs) and cross-checked on stage-boundary gates across **`30,566` historical trajectories** (`201` filter-matched campaigns, `796` accepted designs) — **`36,313` trajectories total**:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/.assets/turbocraft2_early_exit_funnel_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/.assets/turbocraft2_early_exit_funnel_light.svg">
  <img alt="TurboCraft2 v1.2.0 early-exit compute funnel showing 82.1% baseline unsuccessful GPU hours, reclaimed safe and balanced compute, and fixed-budget campaign odds for accepted and elite i_pTM >= 0.80 designs" src="docs/.assets/turbocraft2_early_exit_funnel_light.svg">
</picture>

| Mode | Active-7 trajectories pruned | Accepted winners kept | Elite (`i_pTM ≥ 0.80`) kept | `#1` (`i_pDAE`) kept | Modeled compute saved | Projected hits / GPU-hr | Projected elite (`≥ 0.80`) / GPU-hr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `off` | `0.0%` | `695 / 695` | `283 / 283` | `97 / 97` | — | `5.44 /hr` | `2.21 /hr` |
| `shadow` | `0.0%` *(audit log)* | `695 / 695` | `283 / 283` | `97 / 97` | — | `5.44 /hr` | `2.21 /hr` |
| **`safe`** *(default)* | **`21.3%`** | **`695 / 695`** (`100%`) | **`283 / 283`** (`100%`) | **`97 / 97`** | **`8.5%`** | **`5.94 /hr` (`+9.2%`)** | **`2.42 /hr` (`+9.2%`)** |
| **`balanced`** | **`28.3%`** | **`693 / 695`** (`99.7%`) | **`282 / 283`** (`99.6%`) | **`97 / 97`** | **`12.5%`** | **`6.19 /hr` (`+13.9%`)** | **`2.52 /hr` (`+13.8%`)** |

```bash
# Default (safe): zero winner loss in replay, +16.6% VHH & +16.7% ARP hits/GPU-hr
turbocraft2 design examples/pdl1.json --modality VHH --set 'project_folder=results/pdl1_vhh_safe'

# Higher throughput (balanced): +23.3% VHH, +23.7% ARP (+26.1% elite), +12.6% historical non-FT binder
turbocraft2 design examples/pdl1.json --modality VHH --early-exit balanced --set 'project_folder=results/pdl1_vhh_bal'

# Counterfactual audit log (early_exit_shadow.jsonl) or full trajectories (also used by --core benchmark)
turbocraft2 design examples/pdl1.json --modality VHH --early-exit shadow --set 'project_folder=results/pdl1_vhh_shadow'
turbocraft2 design examples/pdl1.json --modality VHH --early-exit off --set 'project_folder=results/pdl1_vhh_off'
```

- **Higher accepted & elite (`i_pTM ≥ 0.80`) hit rates per GPU-hour:** Early refine `G = max(S, R)` tracks final accepted `i_pTM` across every calibrated modality (`Spearman ρ = +0.43` to `+0.55`, all nominal `p < 0.002`; elite winners run `+0.03` to `+0.06` higher median `G`). While the elite share within accepted designs stays steady at **`40.7%`**, reinvesting pruned compute lifts fixed-budget odds (`2,000` paired draws, `20` avg baseline attempts) from **`68.3% → 70.5% → 71.4%`** for `≥ 1` accepted hit and **`38.4% → 39.6% → 40.4%`** for `≥ 1` elite `i_pTM ≥ 0.80` hit.
- **Automatic guardrails:** `large_binder`, multistate/detarget/conformational runs, custom scaffolds, custom stage rounds, and relaxed `i_pTM < 0.70` filters (such as `examples/pdl1_vhh.json`, which sets `min_iptm_final: 0.6`) automatically bypass early exit and run complete trajectories. See **[docs/source/early_exit.md](docs/source/early_exit.md)** for the full frozen `v1` gate map, per-modality gains, target-grouped cross-validation, and shadow auditing.

### Mol-1 co-folding validation & ranking

Orthogonal **[Mol-1](https://github.com/molence/Mol-1)** ([Molence Bio](https://www.molence.com), Apache-2.0) validation runs natively across all three accelerator backends — Sergey Ovchinnikov's `cf-af3` binary on NVIDIA CUDA ([`colabfold-cuda`](https://github.com/sokrypton/colabfold-cuda)) and Apple Silicon ([`colabfold-metal`](https://github.com/sokrypton/colabfold-metal)), plus **`bindcraft._mol1_tpu`** (JAX TPU inference + `colabfold-cpp` CPU featurisation) on Google Cloud TPU — installed by default via `install.sh` (or run `bash scripts/install_mol1.sh` / `--tpu` standalone).

```bash
# Validate & rank accepted designs live during a campaign (updates 3_Ranked/!_Ranked.csv)
turbocraft2 design examples/pdl1.json --mol1

# Post-hoc validation, offline mode (--no-msa), or candidate rescue without loading JAX
turbocraft2 mol1-rank results/pdl1
turbocraft2 mol1-rank results/pdl1 --table candidates --top 50 --no-msa
```

- **Target-only MSA + modality-aware templates:** Caches one target-only ColabFold MSA per campaign (`≥ 15 aa`, never sending binders; `--no-msa` for offline, `--msa-server URL` for custom MMseqs2) alongside structural templates (Slot 0 target; Slot 1 CDR-stripped framework for `VHH`/`scFv`/`Fab`/`ARP`; AF3 JSON `bondedAtomPairs` for `cyclic_peptide`).
- **Full Mol-1 defaults & `interface_v1` epitope-aligned pose gate:** Runs 20 trunk passes (`recycles=19`) × 5 mean-aggregated samples (**`294.7 designs/hr`** on RTX PRO 6000, **`155.7 designs/hr`** warm on Cloud TPU `v6e-1` with **`100%` (8/8) rank agreement and `0.002` median `|Δi_pTM|`** across the 7 CUDA-passing designs, **`73.2 designs/hr`** on M5 Max). Poses are verified against the BindCraft2 complex by fitting backbone atoms (`N, CA, C, O`) on the reference target epitope (`< 10 Å` heavy-atom) and requiring `Mol1_iB_RMSD ≤ 2.5 Å` (`--max-rmsd`), native contact recall `Mol1_Fnat ≥ 0.50`, and `Mol1_Epitope_RMSD ≤ 2.5 Å` (`--no-pose-gate` disables the gate; see [Mol-1 validation](docs/source/outputs.md#mol-1-validation)).
- **VRAM/VFIO-safe execution:** Scores inline right after acceptance when single-worker CUDA/Metal headroom permits (with `--memory` capping), automatically handing off tight GPUs, multi-worker runs, and single-owner VFIO Cloud TPUs to post-worker catch-up after JAX exits.

---

## Changelog

The release notes describe the implementations shipped at the time. Starting in **`v2.0.0`**, all hardware acceleration across CUDA, Cloud TPU, and Apple Silicon is unified in **[AriaxFormers](https://github.com/cytokineking/ariax-formers)** (and the legacy standalone FoldJet backend has been retired).

### What's new in v2.0.1 — 32 GB CUDA VRAM Resilience, Multi-Modality Fidelity Validation & `AriaxBio-SAL-1.2` Governance
- **32 GB CUDA VRAM contention fix (`bindcraft/_cfaf2_validator.py`, `bindcraft/MPNN_stage.py`, `bindcraft/af2.py`, `bindcraft/protein_preparation.py`):** Trims idle JAX `cuda_async` mempool pages before `cf-af2` validation/spawn, adds adaptive live-VRAM LRU eviction (`< 4.5 GiB` when `BC2_CUDA_CFAF2_MAX_RESIDENT` is unset), post-validation `release_if_low_vram` (`< 2.5 GiB`), and bounded CUDA OOM retry/fallback handling; short-circuits redundant subbatch narrowing and `'chunked'` recursion on the native CUDA trunk (re-admitting compiled executables after idle reclaim with zero recompile); and fixes `+16 aa` single-copy double-padding in `design_residue_count()`. Eliminates `256–304 aa` OOMs/fallbacks on 32 GB RTX 5090 GPUs while remaining backwards-compatible with PyPI `ariax-formers==1.0.0`.
- **Mathematical fidelity, multi-modality parity & FP64 stereochemistry validation ([docs/source/fidelity_and_quality.md](docs/source/fidelity_and_quality.md)):** Adds full technical documentation and matching light/dark SVGs (`benchmarks/plot_fidelity_v200.py`) covering the IEEE-FP32 oracle gradient audit (`L=192–768`, `AFM_SM_TF32` ablation), paired `cf-af2` vs. stock JAX cross-scoring (`n=138`, `r=0.9993`, `100%` filter concordance), five head-to-head campaigns (`1,648` trajectories across four modalities), and FP64 stereochemistry across `14,757` CIF audits (`2,949,365` non-Gly residues, `0` D-isomer inversions, `0` non-finite atoms).
- **`LicenseRef-AriaxBio-SAL-1.2` licensing & AI-agent guardrails (`LICENSE`, `AGENTS.md`, `CLAUDE.md`, `.claude/settings.json`, `docs/AI_POLICY_RATIONALE.md`):** Harmonizes licensing, PEP 639 package metadata/license-files, SPDX headers, and Claude/Codex guardrails with [AriaxFormers](https://github.com/cytokineking/ariax-formers) while preserving all upstream `BindCraft2-SAL` and third-party attributions in `NOTICE` and `LICENSES/`.

### What's new in v2.0.0 — Unified AriaxFormers Engine (CUDA `sm_80`→`sm_120a`, Cloud TPU & Apple Silicon `MetalJAX 0.11.9+fbc8`)
- **Full-architecture native CUDA trunk via [AriaxFormers](https://github.com/cytokineking/ariax-formers) (`bindcraft/_engine/cuda.py`):** Replaces the standalone FoldJet backend with AriaxFormers's unified, exact 16-bit (`BF16×BF16→FP32`, `BC2_CUDA_FP8=0` default, IEEE-FP32 StructureModule/IPA, exact `560/560` JAX PRNG dropout masks) Evoformer, ExtraMSA, TemplateStack, and StructureModule CUDA engine across **Ampere (`sm_80`), Ada (`sm_89`), Hopper (`sm_90a`), and Blackwell (`sm_120a`)**. Slashes warm `PD-L1 + VHH` trajectories to `24–40 s` (**`8.57×`** pure / **`10.57×`** bal on **Ada L40S**, `2.74×` over `v1.4.0`; **`149.3 /hr`**, **`7.88× / 9.72×`** on **RTX PRO 6000**; **`138.3 /hr`** on **RTX 5090**), lifts **`IL-2R`** to **`54.7 /hr`** (`H100`), **`51.7 /hr`** (`6.37×`, `PRO 6000`), and **`OOM → 37.2 /hr PASS`** (`32 GB` `RTX 5090`), and drives `PD-L1` to **`257.7 /hr`** (`PRO 6000`) & **`1.83×–1.92×`** over `v1.4.0` on **A100**. On matched-length `L=200–800` AF2 steps, exact 16-bit `v2.0.0` reaches **`GM7 = 7.88×–8.80×`** and up to **`13.5×–14.1×`** (`14.95×` stock) at `L=400` vs. `BindCraft2 v1.0.0` (**`4.21×–7.72×`** vs. `v1.0.4`).
- **Apple Silicon `MetalJAX 0.11.9+fbc8` + AriaxFormers Metal trunk (`bindcraft/_engine/metal.py`):** Upgrades macOS acceleration to published **`metaljax 0.11.9+fbc8`** paired with AriaxFormers's fused Metal 4 NAX Evoformer/IPA/TemplateStack kernels — doubling Apple M5 Max `PD-L1` throughput (`28.8 → 56.7 /hr`, **`1.97×`**), lifting `VHH` to **`29.2 /hr`** (**`1.72×`** vs. `v1.4.0`, **`1.37×`** pure / **`1.69×`** bal faster than an enterprise H100 SXM5 on upstream `b972681`), lifting `IL-2R` to **`8.04 /hr`** (**`1.73×`**), and verifying **`1,536 aa`** unchunked (`1,664 aa` PASS) with **`0` swap pageouts**.
- **Google Cloud TPU acceleration via AriaxFormers Pallas/Mosaic (`bindcraft/_engine/tpu.py`):** Upgrades Cloud TPU `v6e`, `v5p`, and `v5e` through AriaxFormers's public TPU backend, lifting **`v6e-1`** to **`140.1 /hr`** `PD-L1` (**`1.65×`** vs. `v1.4.0`, `2.06×` upstream H100), **`68.2 /hr`** `VHH` (`1.29×`), and **`24.9 /hr`** `IL-2R` (`1.67×`, beating A100 & L40S); **`v5p-1`** `VHH` to **`81.0 /hr`** (`1.64×`, `1.45×–1.46×` step gains); and **`v5e-1`** `PD-L1` to **`79.7 /hr`** (`1.24×`).
- **Clean public engine boundary & zero-flag resilience (`bindcraft/_engine/`, `modules.py`, `_tpu_val_batch.py`):** Sets `bindcraft.__ariax_formers_explicit_api__ = 1` so TurboCraft2 owns campaign orchestration natively while calling only AriaxFormers's public Direct AF2 API (with zero private reach-ins and clean portable JAX fallback when `ariax-formers` is absent or tight-VRAM monomer validation falls back), plus fixes for TPU hoisted validation cache unpacking and `campaign.py` early-exit path checks.

<details>
<summary><strong>v1.4.0</strong> — Default-ON Lossless FoldJet CUDA (<code>sm_120a</code> / <code>sm_90a</code>), CUDA Graphs, Exact Algebraic Collapses &amp; Interchain-Masked <code>cf-af2</code> Validation</summary>

- **FoldJet Blackwell (`sm_120a`) & Hopper (`sm_90a`) XLA FFI kernels + CUDA Graphs (historical release):** Shipped native JIT-compiled FoldJet `TriangleMultiplication` and `TriangleAttention` XLA FFI kernels (MIT-licensed upstream FoldJet foundations adapted with zero-copy ending-node fusion, `F1`/`F3`/`B1`/`B3` + `F1_MT1` + `NO_DY_COPY` + `DB_ATOMIC` Blackwell pipelines, fused dropout on Blackwell `remat=full`, Hopper `sm_90a` WGMMA/TMA kernels with `TRIMUL_MIN_L=240`, and XLA `kCommandBuffer` CUDA Graph capture) enabled by default on verified Blackwell and Hopper GPUs. Lifts **RTX PRO 6000** warm throughput another **`1.25×–1.70×` over `v1.3.0`** (**`170.6 /hr`** `PD-L1 Fixed`, **`102.8 /hr`** `PD-L1 Varlen`, **`115.1 /hr`** warm `VHH` = **`6.07×`** pure / **`7.49×`** `+bal`, **`52.2 /hr`** `scFv` = **`4.37×`** pure / **`4.91×`** `+bal`, **`34.5 /hr`** `IL-2R` = **`4.25×`** pure / **`4.78×`** `+bal`, **`23.5 /hr`** `IL-2R + VHH`), cuts design JAX VRAM **`31%–42%`** on Blackwell, and lifts **H100 SXM5** to **`135.2 /hr`** `PD-L1`, **`87.0 /hr`** warm `VHH` (**`4.08×`** pure / **`5.03×`** `+bal`), and **`35.1 /hr`** `IL-2R` (**`3.04×`** pure / **`3.42×`** `+bal`).
- **Exact algebraic collapses, async gradient steps & finer length buckets (`af2.py`, `trajectory.py`, `remat_policy.py`, `folding.py`, `modules.py`):** Enabled `BC2_CUDA_ASYNC_STEP=1` (overlapped host/device stepping), `BC2_CUDA_REMAT_PREVENT_CSE=0`, exact single-sequence MSA/IPA collapses (`MSACOL2_OPT`, `MSAROW_FUSED_BIAS`, `FAST_IPA`, `REC0_BB_ONLY`), tighter AF2 length buckets (`16` on Blackwell; `8` fixed / `32` variable-length on Hopper), Hopper VRAM-safe `layer_stride2` for `321–599 aa` (keeping `full` for `≤ 320 aa` / `≥ 600 aa` to eliminate `split48` OOMs), and 2-worker background CPU post-processing (`TC2_CPU_POSTPROCESS_WORKERS=2`) by default — preserving 100% mathematical fidelity to BindCraft2 with zero lossy shortcuts.
- **Default-installed interchain-masked `cf-af2` validation (`bindcraft/_cfaf2_validator.py`, `scripts/install_cf_af2.sh`, `install.sh`):** Builds Sergey Ovchinnikov's native CUDA `cf-af2` patched with strict interchain template masking (`cf_af2_mask_template_interchain.patch`, `0.0 Å` docked-pose leak verified on `+30 Å` shifted VHH templates, verified via SHA-256-bound sidecar marker) and runs resident `cf-af2 --serve --no-fp8` (upstream INT8-stored weights dequantized to `bf16` compute, pipelined CPU parsing, automatic JAX fallback; disabled automatically by `BC2_CUDA_CFAF2_VAL=0`, `fast_kernels=false` / `BC2_FAST_KERNELS=0`, or `install.sh --no-cf-af2`), slashing warm post-design validation times by **`1.7×–2.6×`** on `IL-2R`, `VHH`, and `scFv`.
- **Standalone CPU-parent Cloud TPU Mol-1 discovery (`bindcraft/_mol1.py`, `bindcraft/_engine/tpu.py`, `bindcraft/mol1_rank.py`):** Fixed `is_tpu_mol1_target()` to detect local TPU devices even when standalone scripts set `JAX_PLATFORMS=cpu` without `BINDCRAFT_TPU_PARENT_CHIPS`.

</details>

<details>
<summary><strong>v1.3.0</strong> — CUDA multi-stage optimizations (<code>1,920 aa</code>), Cloud TPU (<code>v5e</code>/<code>v5p</code>/<code>v6e</code>) + TPU Mol-1, Metal 4 NAX (<code>fbc7</code>) &amp; Mol-1 <code>interface_v1</code> pose gate</summary>

- **NVIDIA CUDA multi-stage speedups & 2.00×–5.01× complex size leap (historical release):** Enabled BF16 weight residency (`BC2_BF16_WEIGHT_RESIDENCY=1`), Hopper SM90 cuDNN triangle attention routing (`BC2_CUDA_SM90_CUDNN_TRI_ATTN=auto`), and batched candidate validation (`BC2_CUDA_VAL_BATCH_SIZE=auto`) by default. Lifts RTX PRO 6000 warm throughput over `v1.1.1` (**`80.2 /hr`** warm `VHH`, **`126.2 /hr`** `PD-L1`, **`30.8 /hr`** `scFv`, **`20.6 /hr`** `IL-2R`) and raises max unchunked complex size to **`1,920 aa`** on 96 GB, **`1,792 aa`** on 80 GB, **`1,280 aa`** on 48 GB, **`896 aa`** on 24 GB, and **`768 aa`** on 16 GB.
- **First-class Google Cloud TPU support & native TPU Mol-1 (historical release):** Full support for `v5e` (Colab 16 GB), `v6e` (Trillium 32 GB), and `v5p` (Megacore 95.7 GiB) with default-on Pallas Mosaic LayerNorm (`BC2_TPU_LN_IMPL=pallas`, centered variance) and `BC2_TPU_REMAT_POLICY=auto` (`save_pallas` — **`1.20×–2.11×`** faster vs. `fk=off`), multi-chip VFIO host scaling (**`259.0 /hr`** `PD-L1` / **`170.9 /hr`** `VHH` on `v6e-4`; **`75.5 /hr`** `IL-2R` on `v5p-8`), TPU `warmup` + persistent XLA cache, and native JAX TPU Mol-1 (**`155.7 designs/hr`** on `v6e-1`, **`100%` (8/8) rank match** & `0.002` median `|Δi_pTM|` across the 7 CUDA-passing designs).
- **Apple Silicon Metal 4 NAX (`metaljax 0.11.9+fbc7`) & batched design (historical release):** Ships `metaljax 0.11.9+fbc7` (`caps=0x3ff`) with fused Metal NAX Flash attention, PG4+LN TriMul, automatic `T=4` batched small-complex design (`28.8 /hr` `PD-L1`, `26.8 /hr` `Varlen`, `17.0 /hr` `VHH`, `4.65 /hr` `IL-2R` — **`+36%`** faster `IL-2R` & up to **`9.12×`** vs. `fk=off`), and **`1,536 aa` unchunked (`1,664 aa` auto)** capacity on M5 Max (`128 GB`) while retaining `fbc3`/`fbc4` backward compatibility.
- **Epitope-aligned Mol-1 `interface_v1` pose gate (`_mol1.py`, `mol1_rank.py`):** Replaced global Cα target-aligned RMSD with epitope-aligned (`< 10 Å` N/CA/C/O fit) `Mol1_iB_RMSD ≤ 2.5 Å`, native contact recall `Mol1_Fnat ≥ 0.50`, and `Mol1_Epitope_RMSD ≤ 2.5 Å` (plus `unverified_pose` sparse-interface protection and homomer/multichain handling) — eliminating false disqualifications on flexible multi-domain targets (e.g. rescuing valid `WT1` pMHC binders with global `Pose_RMSD = 3.24 Å` yet `iB_RMSD = 0.67 Å`, `Fnat = 0.83`).

</details>

<details>
<summary><strong>v1.2.0</strong> — Default-safe empirical early exit, crash-safe resume &amp; runtime simplification</summary>

- **Default-on empirical trajectory early exit (`--early-exit safe|balanced|shadow|off`, default `safe`):** Calibrated across `36,313` trajectories (`5,747` full per-step traces across `121` campaigns / `21` targets / `8` modalities + `30,566` historical stage-boundary trajectories across `201` campaigns). Reclaims `8.5%` (`safe`, `695/695` winners, `283/283` elite `≥ 0.80`, `97/97` `#1` retained) to `12.5%` (`balanced`, `693/695` winners, `282/283` elite) of GPU compute—projecting **`+9.2%` to `+13.9%`** accepted and **`+9.2%` to `+13.8%`** elite hits/GPU-hr overall (**`+16.6% / +23.3%`** on `VHH`, **`+16.7% / +23.7%`** accepted & **`+26.1%`** elite on `ARP`, **`+4.5% / +12.6%`** on historical non-FT `binder`). Automatically bypasses `large_binder`, multistate, custom scaffolds/rounds, and relaxed filters; `--core benchmark` remains `early_exit: "off"`.
- **Crash-safe `flock` claims & instant resume (`campaign_output.py`, `campaign.py`, `_mol1.py`, `mol1_rank.py`):** Replaced fragile PID/timestamp stale-claim heuristics with OS-reclaimed `fcntl.flock` locks under `.claims/`, added `<2 s` no-op resume on completed campaigns, atomic `.partial` structure/CSV/metadata writes, cross-worker sequence reservation deduplication, and manifest-owned Mol-1 cleanup.
- **Runtime & cache simplification (`af2.py`, `campaign.py`, `_gpu_env.py`, `filters.py`, `settings.py`):** Eliminated startup SHA-256 checkpoint hashing (now records checkpoint sizes in canonical format-2 `campaign_metadata.json`), unified AF2 base-shape locking with a bounded LRU cache, moved shape planning into the model layer, and stripped unnecessary JAX imports from `_gpu_env`.

</details>

<details>
<summary><strong>v1.1.1</strong> — Pipeline fast-path, scoring JITs, background MPNN &amp; higher unchunked tiers</summary>

- **Cached prediction fast-path & complex-aligned worker buckets (`af2.py`, `design_workers.py`):** Eliminated repeated `nvidia-smi` budget queries on cached predictions (`−93%` calls on `PD-L1`, cutting `179 aa` validation latency `8%–11%`) and aligned multi-worker length buckets by padded complex length. End-to-end `PD-L1` campaigns speed up another **3%–10%** vs. `v1.0.3` (**`3.05×`** variable-length `PD-L1`, **`3.30×`** warm `VHH`, **`2.01×`** single-worker default vs. upstream's 6 workers).
- **Isolated scoring JITs & background ProteinMPNN precompilation (`filters.py`, `af2.py`, `MPNN_stage.py`, `proteinmpnn.py`, `campaign.py`):** Jitted interface `i_pDAE` and lazy metric gathers, pruned unnecessary reachability math (**`−212`** cold compiles on variable-length `PD-L1`), and added pure-abstract background ProteinMPNN precompilation preserving bit-exact seeded decoding order.
- **Expanded auto-unchunked VRAM tiers (via `AriaxFormers` / `bindcraft._engine`):** Raised default `subbatch_size="auto"` ceilings to **`896–960 aa`** on 48 GB GPUs (`L40/L40S`: **−11% to −12%** campaign wall, **−6.8 to −7.6 GiB** NVML) and **`1,280 aa`** on 96 GB GPUs (`RTX PRO 6000`: **−14%** wall, **−12.8 GiB** NVML) with zero OOM fallbacks.

</details>

<details>
<summary><strong>v1.1.0</strong> — Native Mol-1 co-folding validation &amp; ranking</summary>

- **Zero-PyTorch Mol-1 integration (`--mol1`, `turbocraft2 mol1-rank`):** Added orthogonal [Mol-1](https://github.com/molence/Mol-1) validation via Sergey Ovchinnikov's native `cf-af3` ([`colabfold-cuda`](https://github.com/sokrypton/colabfold-cuda) / [`colabfold-metal`](https://github.com/sokrypton/colabfold-metal)), installed by default in `install.sh` (opt out with `--no-mol1`) and ~4× faster than stock PyTorch Mol-1.
- **Modality-aware conditioning & pose-RMSD gate:** Batched, cached target-only ColabFold MSAs (`--no-msa` offline mode, `--msa-server` custom override), Slot-0 target templates, Slot-1 CDR-stripped framework templates (`VHH`/`scFv`/`Fab`/`ARP`), cyclic peptide `bondedAtomPairs` + target template, multi-target/detarget/sweep/FASTA multi-crop support, and a `2.5 Å` target-aligned binder Cα RMSD disqualification gate.
- **Live inline scoring + safe VRAM handoff:** Scores newly accepted designs inline with `--memory` caps when VRAM permits, routes single-worker CUDA `--mol1` runs through a child worker so JAX exits and releases 100% of VRAM before catch-up, supports offline cache-only `--max-rmsd` re-gating, and enables `2_Refolded` candidate rescue (`--table candidates --top N`).

</details>

<details>
<summary><strong>v1.0.3</strong> — <code>cuda_async</code> memory pooling, 16–24 GB consumer GPU unlocks &amp; L40 1,280 aa capacity</summary>

- **Native `cuda_async` pooling:** Enabled `XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async` + `PREALLOCATE=false` on Linux CUDA hosts (opt out via `XLA_PYTHON_CLIENT_ALLOCATOR=default`), cutting peak NVML VRAM **20%–57%** across campaigns (`IL-2R` down to `9.1–10.5 GiB`, **−68% to −72%** vs. upstream).
- **16–24 GB consumer GPU & L40 unlocks:** Recalibrated unchunked memory tiers and added `predict()` OOM fallback ladders — turning **`OOM → PASS`** on RTX 5080 16 GB (`IL-2R 457 aa`, `512 aa` grad) and RTX 4090 24 GB (`hIL2R_large 544 aa`, `544–640 aa` unchunked), boosting `457–640 aa` warm steps **1.40×–1.63×**, and raising L40 48 GB unchunked capacity from **`896 → 1,280 aa`**.
- **Faster cold consumer campaigns & attention fix:** Tiered background compilation below 18 GiB + binder bucket deduplication cut cold variable-length `PD-L1` wall time by **−109.7 s (`1.28×`)** on 24 GB and fixed `sharded_apply` self-attention aliasing.

</details>

<details>
<summary><strong>v1.0.2</strong> — Fused Pallas Triton LayerNorm, complex-aligned padding &amp; dead-dropout bypass</summary>

- **Fused Pallas Triton BF16 LayerNorm:** Forward + split-`dx` backward kernels for widths `64/128/256/512` (`BC2_CUDA_LN_IMPL=pallas|stock`), removing multi-pass XLA LayerNorm overhead on NVIDIA CUDA.
- **Complex-aligned padding & recycle optimizations:** `N % 8` cuEquivariance-aligned chain padding (`pad_design_chains`), no-remat intermediate recycle passes, dead-dropout ThreeFry RNG elimination, post-transpose PG4 TriMul bias, and state-cascaded early-exit validation for multi-state filters.
- **End-to-end impact:** Cut variable-length `PD-L1` warm cycle time another **16%–19%** and `IL-2R` warm cycle time **15%–22%** across all 4 server NVIDIA GPUs (`2.23×–2.75×` vs. upstream).

</details>

<details>
<summary><strong>v1.0.1</strong> — Rolled-recycle validation, <code>warmup</code> CLI &amp; async pipeline</summary>

- **Rolled-recycle validation & background precompilation:** Switched validation recycles to `jax.lax.scan` (**2.8×–3.2×** faster validation compiles), overlapped validation compilation in the background, and added asynchronous gradient-step execution plus compiled mutate/`cKDTree` filter paths.
- **New `turbocraft2 warmup` CLI:** Pre-populates the persistent CUDA XLA compilation cache once before repeated or multi-worker runs (cutting first-trajectory latency to **54.9–94.1 s**).
- **Benchmark harness:** Added the reproducible Epoch-Ledger benchmark suite (`benchmarks/`) across 4 server NVIDIA GPUs, Apple M5 Max Metal, and paired VHH/scFv antibody campaigns.

</details>

<details>
<summary><strong>v1.0.0</strong> — Initial accelerated fork vs. upstream BindCraft2 (<code>b972681</code>)</summary>

- **NVIDIA CUDA 12 & 13 acceleration:** Integrated cuEquivariance 0.14+ Flash Triangle Attention (with Blackwell SM100f `pad_kv8` and dead-row guards), fused QKVG projections, PG4 `TriangleMultiplication`, flat-2D `Transition`, shallow-MSA bilinear `OuterProductMean`, and VRAM-tiered unchunking (**1.45×–1.80×** warm throughput and **23%–40%** lower peak memory vs. upstream `b972681`).
- **Native Apple Silicon Metal backend:** Ported Metal acceleration from [FreeBindCraft](https://github.com/cytokineking/FreeBindCraft) (`metaljax 0.11.9+fbc3/+fbc4`, M5 NAX Flash Triangle Attention, 1-dispatch Haiku LayerNorm & Threefry2x32, zero-copy PG4 TriMul, cyclic Jacobi quaternion alignment; **2.3×–11.6×** faster warm steps on M5 Max).
- **Pipeline & runtime optimizations:** Unused head pruning, dead `ExtraMsaStack` short-circuit, lazy prediction unpacking, compiled relaxation and sequence updates, per-pass Biotite filter caching, and single-worker GPU saturation defaults.

</details>

---

## Acknowledgements

In addition to the [upstream BindCraft2 acknowledgements](#acknowledgements-1), TurboCraft2 builds on and integrates:

- **[BindCraft2](https://github.com/PacesaLab/BindCraft2)** (Martin Pacesa, University of Zurich, and contributors) — upstream binder design methodology, settings hierarchy, modalities, and validation pipeline.
- **[Mol-1](https://github.com/molence/Mol-1)** ([technical report](https://arxiv.org/abs/2612.08103), [Molence Bio](https://www.molence.com), Apache-2.0) — open biomolecular co-folding model used for orthogonal binder validation and ranking (`--mol1` / `turbocraft2 mol1-rank`).
- **[colabfold-cuda](https://github.com/sokrypton/colabfold-cuda)**, **[colabfold-metal](https://github.com/sokrypton/colabfold-metal)**, and **[colabfold-cpp](https://github.com/sokrypton/colabfold-cpp)** (Sergey Ovchinnikov, Beerware) — native CUDA and Apple Silicon Metal `cf-af3` inference engines, CPU `af3-featurise` for native Cloud TPU Mol-1, [`af3-any-model`](https://huggingface.co/sokrypton/af3-any-model) quantized weights, and the ColabFold MMseqs2 MSA API.
- **[AriaxFormers](https://github.com/cytokineking/ariax-formers)** (Ariax Bio, LLC) — standalone CUDA, Apple Silicon Metal, and Google Cloud TPU Evoformer/Pairformer acceleration engine.
- **[FreeBindCraft](https://github.com/cytokineking/FreeBindCraft)** and **[metaljax](https://github.com/cytokineking/metaljax)** (upstream [eterevsky/metaljax](https://github.com/eterevsky/metaljax)) — Apple Silicon Metal backend and CUDA/Metal acceleration utilities.
- **[NVIDIA cuEquivariance](https://github.com/NVIDIA/cuEquivariance)** and **[JAX Pallas / Mosaic](https://docs.jax.dev/en/latest/pallas/index.html)** — accelerated CUDA triangle-attention/triangle-multiplication and Cloud TPU Pallas kernels.

---

## License

TurboCraft2 is **source-available and free for academic research and internal commercial R&D and production** (including biotech and pharmaceutical drug discovery on your own hardware or private cloud), subject to each license's full terms. Under the **[Ariax Bio Source-Available License 1.2](LICENSE)** (`LicenseRef-AriaxBio-SAL-1.2`), Ariax Bio also permits internally operated contracted design/CRO work (where the operator controls execution, exercises material scientific or professional judgment, prevents client access to the running environment, and delivers Outputs) and claims no ownership, royalties, or restrictions in Outputs (and upstream BindCraft2 permits delivering design outputs).

TurboCraft2 is an independent fork maintained by **Ariax Bio, LLC**, derived from [BindCraft2](https://github.com/PacesaLab/BindCraft2) (`b972681`), and is not affiliated with or endorsed by the University of Zurich or the upstream BindCraft2 authors (`"BindCraft2"` is a trademark of the University of Zurich). Ariax Bio, LLC's additions and modifications are governed by **[LICENSE](LICENSE)** (**Ariax Bio Source-Available License 1.2**), including Section 9 AI agent and AI model provider policies in **[AGENTS.md](AGENTS.md)** and **[CLAUDE.md](CLAUDE.md)** (policy background in **[docs/AI_POLICY_RATIONALE.md](docs/AI_POLICY_RATIONALE.md)**), while the upstream BindCraft2 codebase remains governed by the verbatim **BindCraft2 Source-Available License ([LICENSES/BindCraft2-SAL.txt](LICENSES/BindCraft2-SAL.txt))**. Each component's terms apply to the material it covers, and any use restricted by either license (such as providing third parties with hosted, API, agentic, or on-demand execution, or commercial-platform, BYOC/BYOL, or fee-licensed offerings) requires separate written commercial authorization from each licensor whose restriction that use triggers (for Ariax Bio, LLC: `licensing@ariax.bio`). This summary does not replace the full license texts; full provenance and third-party license texts are in [NOTICE](NOTICE) and [LICENSES/](LICENSES/).

---

## Upstream BindCraft2 Guide

> **Upstream attribution & compatibility note:** Everything below is preserved from the original **[BindCraft2](https://github.com/PacesaLab/BindCraft2/blob/b972681f4910fd4e343f06b70d6b86cde0b22896/README.md)** user documentation (`b972681`, Pacesa Lab, University of Zurich). In these sections, `BindCraft2` (`BC2`) refers to the upstream project whose binder design methodology, settings hierarchy, modalities, and evaluation pipeline TurboCraft2 is derived from and compatible with. TurboCraft2 modifies the execution kernels and default GPU worker policy (`workers_per_gpu=1` when `fast_kernels=true`; see [Benchmarks](docs/source/benchmarks.md) and [Installation](docs/source/installation.md#gpu-and-memory-controls)).
>
> **Running the examples below:** Both `bindcraft` and `turbocraft2` invoke the same CLI when your TurboCraft2 environment is active, so every `bindcraft ...` command and JSON file below runs unchanged from your `TurboCraft2` checkout (relative output paths such as `results/my_target/` write under the directory where you launch the command).

**Design protein binders around the biology of your experiment.**

BindCraft2 (BC2) brings de novo miniproteins, scaffolded binders, cyclic peptides and multistate design into one workflow. Describe your target, choose the kind of binder you want, and add properties that matter for your experiment. Named presets supply the design settings and acceptance filters; you can adjust individual settings when needed.

BC2 combines sequence optimisation through [AlphaFold 2](https://www.nature.com/articles/s41586-021-03819-2) with [ProteinMPNN](https://www.science.org/doi/10.1126/science.add2187) redesign, then evaluates candidates with separate AlphaFold models and structural filters. It returns sequences, predicted complexes and ranked results, with measurements of the interface, fold and molecular properties to help choose candidates for testing. These are computational designs: binding, selectivity and the requested biological behaviour require experimental validation.

### Design against your own target

Put your target structure beside a file called `design.json`. This complete input requests a de novo binder to chain A of `target.pdb`:

```json
{
  "targets": [{"name": "my_target", "target_path": "target.pdb", "chains": "A"}],
  "modality": "binder",
  "binder_lengths": [80, 80],
  "number_of_final_designs": 10,
  "project_folder": "results/my_target"
}
```

```bash
bindcraft design design.json
```

Change `target.pdb` and `A` to match your structure, then choose your binder length and how many accepted designs you want.

- **Length:** `[80, 80]` requests exactly 80 residues; `[60, 100]` allows any length in that range. For a scaffolded format such as `VHH`, remove `binder_lengths` and change `modality`; the scaffold determines the length.
- **Binding site:** add `"hotspots": "54,56,66-70"` inside the target entry, using residue numbers from your structure.
- **Output:** `project_folder` names the results folder. Launching this example from `BindCraft2` writes to `BindCraft2/results/my_target/`. Give each experiment its own folder.

For a shipped target, replace the `targets` entry with `"target": "hPDL1"`. List the available targets with `bindcraft design --list-targets`.

BC2 accepts PDB, mmCIF and FASTA inputs. See [target and scaffold settings](docs/source/reference.md#define-the-target-and-binder) for chain selections, custom scaffolds and sequence targets.

### How the input tiers work

**You write one campaign file.** BC2 layers the shipped baseline, an optional core profile, your chosen modality and properties, and any named target under the entries in that file. Each layer below overrides the one above it, so a target's own settings beat the generic modality and property defaults, and your campaign beats them all.

| Layer | What it provides | What you write |
| --- | --- | --- |
| **Core** — [settings/core/default.json](settings/core/default.json) | The baseline settings every campaign starts from. | Nothing. |
| **Core profile** — [settings/core/](settings/core/) | An opt-in profile applied under every preset, such as `benchmark` for a reproducible run. | `"core": "benchmark"`, or `--core benchmark`. |
| **Modality** — [settings/modality/](settings/modality/) | The binder format or conformational objective. | `"modality": "VHH"`. |
| **Properties** — [settings/property/](settings/property/) | Optional properties such as humanization or accessible termini. | `"humanize": true`. |
| **Target** — [settings/target/](settings/target/) | A shipped target, including its structure and binding-site selections; its settings win over the modality and property defaults. | `"target": "hPDL1"`, or write your own `targets` entry. |
| **Your campaign** | Desired number of designs, output folder and any adjustments. | Your JSON entries, or `--set 'name=value'`. |

**Your explicit settings take precedence over presets.** Command-line choices override matching entries in your JSON file. For example:

```bash
bindcraft design examples/pdl1.json --set 'binder_lengths=[70,90]' --set 'project_folder=results/pdl1_70_90'
```

`bindcraft design -h` names the settings changed most often, and `--list-settings` names every one of
them.

Edit the JSON file for a persistent choice, or use the command line for a one-off change:

| In your JSON file | On the command line |
| --- | --- |
| `"modality": "VHH"` | `--modality VHH` |
| `"forced_targeting": true` | `--forced-targeting` |
| `"humanize": true` | `--humanize` |
| `"termini_accessible": true` | `--termini-accessible` |

Use the exact names shown here, including capitals and underscores. `bindcraft design --help` lists the available targets, modalities and property flags. Start from [pdl1.json](examples/pdl1.json) when choosing presets; the other [example campaigns](examples/README.md) contain more specific settings that still take precedence when you add a preset. See [input tiers and overrides](docs/source/reference.md#input-tiers-and-overrides) for details.

### Design modalities

Choose a binder format, then add compatible targeting or conformational options. Each name links to the preset used by the code.

#### Binder format

| Design goal | `--modality` name | When to use it |
| --- | --- | --- |
| **De novo binder** | [binder](settings/modality/binder.json) | A new, independently folded protein binder without a starting scaffold. |
| **Larger binder** | [large_binder](settings/modality/large_binder.json) | Binders over 300 amino acids. Set your desired `binder_lengths`. |
| **Linear peptide** | [peptide](settings/modality/peptide.json) | Short binders below 25 amino acids that may fold only when bound. |
| **Cyclic peptide** | [cyclic_peptide](settings/modality/cyclic_peptide.json) | A short peptide intended for head-to-tail cyclisation. |
| **Homo-oligomer** | [homo_oligomer](settings/modality/homo_oligomer.json) | An assembly of identical binder chains. Set `copies` for the number of chains. |
| **Multidomain binder** | [multidomain](settings/modality/multidomain.json) | Several domains connected within one binder chain. |
| **VHH** | [VHH](settings/modality/VHH.json) | A single-domain antibody (VHH) binder built from a VHH scaffold. |
| **Ankyrin Repeat protein (ARP)** | [ARP](settings/modality/ARP.json) | A binder built from a consensus ankyrin-repeat scaffold. |
| **scFv variable domains** | [scFv](settings/modality/scFv.json) | Paired antibody variable domains. BC2 models two chains; the connecting linker must be designed separately. |
| **Fab** | [Fab](settings/modality/Fab.json) | An antibody-binding fragment with heavy and light chains, including their constant domains. |

The antibody and ARP presets use supplied [scaffolds](scaffolds/). See [scaffold editing](docs/source/reference.md#define-the-target-and-binder) to use your own.

#### Target recognition

Most targeting choices are made in the `targets` entries of your JSON file:

| Design goal | What to write | Detailed example |
| --- | --- | --- |
| **One binder for several targets** | Use `"target": ["hPDL1", "mPDL1"]` for shipped targets, or add each protein under `targets`. | [Human/mouse PD-L1](examples/pdl1_ortholog_pair.json) |
| **Avoid a specified off-target** | Add the off-target under `targets` with `"objective": "detarget"`. | [PD-L1 with PD-1 detargeting](examples/pdl1_detarget_pd1.json) |
| **Keep a target region free** | Add `coldspots` to its target entry, using input residue numbers. | [IL-7Rα patch](examples/il7ra_focused_epitope.json) |
| **Bind a peptide or disordered target** | Point `target_path` to a FASTA file. Choose the binder format separately. | [Dynorphin A](examples/dynorphin_idr.json) |
| **Bind a receptor assembly** | Select its chains with `"chains": "A,B"`; use chain-prefixed hotspots such as `"A54,B12-16"`. | [IL-2 receptor](examples/il2_receptor.json) |

For a **focused epitope**, add [--forced-targeting](settings/property/forced_targeting.json) and name `hotspots` on a structured target. See [targeting options](docs/source/reference.md#targeting-options) for the method and acceptance criteria.

#### Conformational design

| Design goal | `--modality` name | When to use it |
| --- | --- | --- |
| **Interface movement on binding** | [induced_fit](settings/modality/induced_fit.json) | A binder whose binding surface changes shape between the free and bound states. |
| **Whole-fold change on binding** | [fold_switch](settings/modality/fold_switch.json) | A binder intended to adopt different folds when free and bound. |

These presets each use **one target**. Combine one with a compatible binder format, for example `--modality binder,induced_fit`. [Conformational design details](docs/source/reference.md#conformational-design) cover the structural criteria and designs with explicit groups of conformations.

#### Additional design properties

Add a compatible property as a command-line flag or a top-level JSON entry:

| Property | Command-line flag | JSON entry |
| --- | --- | --- |
| **Focused epitope** — concentrate binding on named hotspots | `--forced-targeting` | `"forced_targeting": true` |
| **Humanization** — favour human-like, lower immunogenicity, sequence features (*in development*) | `--humanize` | `"humanize": true` |
| **Protease resistance** — reduce predicted cleavage susceptibility | `--protease-stable` | `"protease_stable": true` |
| **Disulfide staple** — include a predicted disulfide bond | `--disulfide-staple` | `"disulfide_staple": true` |
| **Mixed topology** — select for beta-sheet content and limit helicity | `--mixed-topology` | `"mixed_topology": true` |
| **Nearby termini** — bring the N and C termini together | `--termini-together` | `"termini_together": true` |
| **Accessible termini** — direct both chain ends away from the target | `--termini-accessible` | `"termini_accessible": true` |
| **Hard target** — re-predict each candidate from the pose the trajectory folded | `--hard-target` | `"hard_target": true` |
| **Large complex** — seed the gradient stages too, so a binder folded from nothing starts at the origin | `--large-complex` | `"large_complex": true` |

For example:

```bash
bindcraft design examples/pdl1.json --mixed-topology --set 'project_folder=results/pdl1_mixed'
```

These properties are judged using computational proxies. See [property objectives and acceptance filters](docs/source/reference.md#property-objectives-and-acceptance-filters) for what each one measures and requires, and [starting conformations](docs/source/reference.md#starting-conformations) for the optional `--hard-target` and `--large-complex` flags.

#### Combining modalities

![Compatibility of binder design modalities: supported combinations in green, unsupported combinations in red](docs/.assets/modality_compatibility.png)

The chart shows compatible pairs of biological design objectives. The named `fold_switch` preset still requires one target; see [conformational design](docs/source/reference.md#conformational-design). BC2 checks declared incompatibilities before starting a campaign.

### Continue a campaign

A campaign resumes by default: run it again against the same folder and it carries on, claiming the trajectories it has not run yet, which is what a timed-out session or a second process added for a GPU relies on.

```bash
bindcraft design examples/pdl1.json
```

Repeat any additional flags used to start that run. Add `--set 'resume=false'` to refuse a non-empty folder instead. See [campaign records](docs/source/reference.md#resolved-settings-and-reproducibility) for reproducibility and optional author or project metadata.

### Read your results

Start with `results/pdl1/3_Ranked/!_Ranked.csv`, then inspect the structures beside it. The three result folders follow the design process:

```text
results/pdl1/
  1_Trajectories/   design attempts and their optimisation records
  2_Refolded/       redesigned sequences, predicted complexes and filter outcomes
  3_Ranked/         accepted designs, ranked for selection
```

| Output | What to use it for |
| --- | --- |
| `3_Ranked/!_Ranked.csv` | Accepted designs ordered by `i_pDAE`, a distance-masked interface confidence score. Compare confidence, contacts, sequence and molecular properties before selecting candidates. |
| `3_Ranked/*.cif` | Predicted complex structures in mmCIF format. Check the binding pose, epitope access and fit to the biological assembly. Multitarget designs have a complex for each target. |
| `2_Refolded/!_Refolded.csv` | Scored ProteinMPNN candidates, including rejections and the filters they failed. |
| `2_Refolded/*.cif` | Predicted complexes for redesigned sequences, including failed candidates by default. |
| `1_Trajectories/!_Trajectories.csv` | A record of each design attempt, its final metrics and where it stopped. |
| `1_Trajectories/<design>/` | Optimisation records for individual attempts, with optional structures, plots and animations. |
| `campaign_metadata.json` | Resolved settings, model choices, source revision, checkpoint hashes and your metadata. |

A stage folder appears when its first file is written. If no designs have been accepted yet, start with the earlier stages to see their progress and filter outcomes.

To rank by another measurement or explore different acceptance thresholds:

```bash
bindcraft rank results/pdl1 --on i_pTM
bindcraft filter results/pdl1
```

The filter command reports which criteria rejected candidates. See [ranking and refiltering](docs/source/outputs.md#ranking-and-refiltering) for choosing new thresholds and saving a revised shortlist without running design again.

Confidence scores are not binding affinities. For cropped targets, inspect the binder against the full structure; for cell-surface targets, consider glycans, membrane orientation and access by other proteins. The [output and measurement reference](docs/source/outputs.md) explains every file and every measurement.

### Running on a cluster

Submit from the repository root:

```bash
sbatch bindcraft.slurm examples/pdl1.json
```

Add your site's account and partition options if required. See [Slurm and other schedulers](docs/source/installation.md#slurm-and-other-schedulers) for resource requests, containers and offline nodes.

### Reference

[Settings, losses and filters](docs/source/reference.md) · [Outputs and measurements](docs/source/outputs.md) · [Installing and running](docs/source/installation.md) · [Example catalogue](examples/README.md) · [Container recipes](containers/README.md)

Presets live in [settings/](settings/) and scaffolds in [scaffolds/](scaffolds/). For code navigation, [settings.py](bindcraft/settings.py) resolves the input tiers, [cli.py](bindcraft/cli.py) reads the flags, [loss.py](bindcraft/loss.py) defines design objectives, and [filters.py](bindcraft/filters.py) defines acceptance measurements.

### Acknowledgements

BC2 builds on a great deal of prior work, and we are grateful to the people and projects behind it:

- **[AlphaFold 2](https://github.com/google-deepmind/alphafold)** (DeepMind) — BC2 uses AlphaFold 2 code and models for both sequence optimisation and validation.
- **[ColabDesign](https://github.com/sokrypton/ColabDesign)** (Sergey Ovchinnikov) — the design engine is based on ColabDesign's hallucination and design framework.
- **[ProteinMPNN](https://github.com/dauparas/ProteinMPNN)** (Justas Dauparas) — used for sequence redesign.
- **[HyperMPNN](https://github.com/meilerlab/HyperMPNN)** — the "positive" design weights are taken from the MeilerLab GitHub repository.
- Special thanks to **Lennart Nickel** (Correia group).

### Citation (temporary)
```
Tredese, L., Mäeots, M.-E., Chernova, E., Dernič, J., Schärrer, T., & Pacesa, M. (2026). BindCraft2 [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24438235
```
