# Benchmarks, Methodology & Technical Notes

In **`v2.0.0`**, TurboCraft2 unifies its NVIDIA CUDA, Google Cloud TPU, and Apple Silicon Metal acceleration on the standalone **[AriaxFormers](https://github.com/cytokineking/ariax-formers)** (`ariax-formers`) engine plus published **`metaljax 0.11.9+fbc8`** on Apple Silicon. We ran fresh equal-work **`v2.0.0`** sweeps (`--core benchmark`, `--early-exit off`, exact 16-bit `BC2_CUDA_FP8=0`, **zero kernel environment overrides**) across **5 NVIDIA CUDA 13 GPUs** (`RTX PRO 6000 96 GB`, `H100 SXM5 80 GB 700 W`, `RTX 5090 32 GB`, `Ada L40S 48 GB`, `A100 PCIe 80 GB`), **4 Google Cloud TPU configurations** (`v6e-1`, `v5p-1`, `v5p-8` 4-chip, `v5e-1`), and **Apple Silicon** (`M5 Max 128 GB`, `0` swap pageouts). All raw measured rows live in **[`benchmarks/ledger/v200_fleet.csv`](../../benchmarks/ledger/v200_fleet.csv)** (`284` measured rows, zero projected `*` entries).

Across NVIDIA GPUs, end-to-end campaigns pair against unmodified upstream **BindCraft2 `v1.0.4` (`b972681`, cuDNN Flash ON)** under `--core benchmark` (`early_exit="off"`, `workers_per_gpu=1`, identical seeds, full 140-round execution). For per-step AlphaFold 2 design scaling (`L=200..800`), we report exact 16-bit `v2.0.0` against **both** **`BindCraft2 v1.0.0 (44566fe)`** (the initial release benchmarked in the bioRxiv `2026.11.29.770035v2` preprint) and **`BindCraft2 v1.0.4 (b972681)`** (cuDNN Flash attention ON), alongside real-PDB Tier-1 microbenchmarks (`179 / 457 / 617 aa`).

![TurboCraft2 v2.0.0 hero summary: cross-platform PD-L1 + VHH throughput, unchunked complex sizes up to 1,920 aa, exact 16-bit fidelity, live L=179 validation parity, and visual H100 L=200-800 step speedup bars peaking at 13.5x/14.1x](../.assets/turbocraft2_hero_light.svg)

---

## 1. Cross-Hardware `v2.0.0` Campaign Summary (`traj/hr` & Max Complex Size)

Every rate below is freshly measured in **`v2.0.0`** with zero kernel environment overrides (`--core benchmark`, exact 16-bit `BF16×BF16→FP32`). Columns lead with our highest-impact antibody & large-receptor workloads (`PD-L1 + VHH`, `IL-2R`, then `PD-L1 Fixed`). Ranges show **pure kernel speed (`--early-exit off`) → modeled `--early-exit safe / balanced`** throughput (`+16.60% / +23.34%` on `VHH`, `+4.53% / +12.59%` on `IL-2R`/`PD-L1` from calibrated accepted-design replay).

![Full TurboCraft2 fleet throughput across BindCraft2 b972681, TC2 v1.4.0, and v2.0.0 for PD-L1 Fixed (179 aa) and IL-2R (457 aa)](../.assets/turbocraft2_fleet_throughput_light.svg)

| Platform / SKU (`v2.0.0`) | PD-L1 + VHH `244 aa` (`traj/hr`; `+safe / +bal`) | IL-2R `457 aa` (`traj/hr`; `+safe / +bal`) | PD-L1 `179 aa` (`traj/hr`; `+safe / +bal`) | vs. `v1.4.0` (`VHH / IL-2R / PD-L1`) | Max Unchunked Complex (`aa`) |
| --- | --- | --- | --- | --- | --- |
| **RTX PRO 6000** (`96 GB`, `600 W`) | `19.0 →` **`149.3`** (`174.1 / 184.2`; **`7.88×–9.72×`**) | `8.1 →` **`51.7`** (`54.0 / 58.2`; **`6.37×–7.17×`**) | `64.6 →` **`257.7`** (`269.3 / 290.1`; **`3.99×–4.49×`**) | **`1.30× / 1.50× / 1.51×`** | `896 →` **`1,920 aa`** (`2.14×`) |
| **RTX 5090** (`32 GB`, `500 W`) | `22.7 →` **`138.3`** (`161.2 / 170.5`; **`6.08×–7.50×`**) | **`OOM → 37.2 PASS`** (`38.9 / 41.9`; `3.22×` up-H100) | `59.1 →` **`247.2`** (`258.5 / 278.4`; **`4.18×–4.71×`**) | **`1.50× / NEW / 1.57×`** | `600 →` **`1,024 aa`** (`1.71×`) |
| **H100 SXM5** (`80 GB`, `700 W`) | `21.3 →` **`114.6`** (`133.6 / 141.4`; **`5.38×–6.63×`**) | `11.5 →` **`54.7`** (`57.1 / 61.5`; **`4.74×–5.33×`**) | `68.0 →` **`229.9`** (`240.3 / 258.9`; **`3.38×–3.81×`**) | **`1.32× / 1.56× / 1.70×`** | `896 →` **`1,792 aa‡`** (`2.00×`) |
| **NVIDIA L40S** (`48 GB`, `350 W`) | `10.6 →` **`90.5`** (`105.5 / 111.6`; **`8.57×–10.57×`**) | `3.6 →` **`21.0`** (`21.9 / 23.6`; **`5.80×–6.53×`**) | `35.5 →` **`172.8`** (`180.6 / 194.6`; **`4.87×–5.48×`**) | **`2.74× / 2.60× / 2.62×`** | `617 →` **`1,280 aa`** (`2.07×`) |
| **Cloud TPU v5p-1** (`96 GB`, 1 chip) | **`81.0`** (`94.4 / 99.9`; **`3.80×`** up-H100) | — *(micro `457 aa`: `865.8 ms`, `1.46×` v1.4)* | — *(micro `179 aa`: `204.5 ms`, `1.39×` v1.4)* | **`1.64× / 1.46× / 1.39×`** | **`1,280 aa`** HBM (`1,664` spill) |
| **A100 PCIe** (`80 GB`, `300 W`) | `12.4 →` **`68.5`** (`79.9 / 84.5`; **`5.53×–6.82×`**) | `5.5 →` **`20.6`** (`21.5 / 23.1`; **`3.75×–4.22×`**) | `39.5 →` **`120.2`** (`125.6 / 135.3`; **`3.04×–3.43×`**) | **`1.91× / 1.83× / 1.92×`** | `896 →` **`1,792 aa‡`** (`2.00×`) |
| **Cloud TPU v6e-1** (`32 GB`, 1 chip) | **`68.2`** (`79.5 / 84.1`; **`3.20×`** up-H100) | **`24.9`** (`26.0 / 28.1`; **`2.16×`** up-H100) | **`140.1`** (`146.5 / 157.8`; **`2.06×`** up-H100) | **`1.29× / 1.67× / 1.65×`** | **`896 aa`** |
| **Cloud TPU v5e-1** (`16 GB`, Colab) | **`44.3`** (`51.7 / 54.7`; **`2.08×`** up-H100) | **`9.4`** (`9.8 / 10.6`; `0.81×` up-H100) | **`79.7`** (`83.3 / 89.7`; `1.17×` up-H100) | **`1.18× / 1.19× / 1.24×`** | **`617 aa`** (`640 aa` auto) |
| **Apple M5 Max** (`128 GB`, `fbc8`) | **`29.2`** (`34.1 / 36.1`; **`1.37×`** up-H100) | **`8.0`** (`8.4 / 9.1`; `0.70×` up-H100) | **`56.7`** (`59.3 / 63.9`; `0.83×` up-H100) | **`1.72× / 1.73× / 1.97×`** | **`1,536 aa`** (`0` swap; `1,664` PASS) |
| *Multi-Chip (`4×`):* **TPU v5p-8** (`4×96 GB`, e2e†) | **`166.6†`** (`194.2 / 205.4`; **`7.81×`** up-H100) | **`67.2†`** (`70.2 / 75.6`; **`5.82×`** up-H100) | **`151.7†`** (`158.5 / 170.8`; `2.23×` up-H100) | *4-chip e2e incl. T=2 compile* | **`1,280 aa`** HBM / chip |

*Rate-basis & provenance notes: On short 2–3 trajectory `PD-L1` / `VHH` runs that sample distinct AF2 models (`model_1..5`), NVIDIA `v2.0.0` reports dedicated 0-miss `warm_cached` steady-state throughput (eliminating one-time cold compile jitter to match 100-trajectory campaign steady state; RTX PRO 6000 verified on two independent 600 W hosts at `257.65` and `257.76 traj/hr`, `0.04%` spread, `26.7 s` cached TTFD), while `IL-2R` runs `warm_in_run` (`post_design_s = 2.8–5.1 s` natively in exact 16-bit without `cf-af2` INT8 storage). `RTX 5090` pairs same-host against `b972681` (`59.1 /hr` PD-L1, `22.7 /hr` VHH, `IL-2R` OOM). † `TPU v5p-8` reports 4-chip end-to-end throughput including cold Megacore `T=2` XLA compilation (`v6e-4` was unavailable across all 20 spot + 5 on-demand GCP zones during the `v2.0.0` sweep; `v1.3.0` 4-chip baseline was `259.0 / 170.9 / 54.9 /hr`). ‡ `1,792 aa` on 80 GB `H100`/`A100` was verified unchunked via the JAX-remat path (`v1.3.0` / `AFM_DISABLE=1`); default `v2.0.0` native guards protect 80 GB cleanly.*

### Trajectory Wall Latency, Cold-to-Cold `IL-2R` & Illustrative Compute Economics

| Metric / Workload | Upstream `b972681` | **`v2.0.0`** (Zero Overrides) | Practical Impact |
| --- | --- | --- | --- |
| **Warm `PD-L1 + VHH` (`244 aa`)** | `189.9 s` (`PRO 6000`) · `340.9 s` (`L40S`) | **`24.1 s`** (`PRO 6000`) · **`39.8 s`** (`L40S`) · **`26.0 s`** (`5090`) | `3.2–5.7 min → 24–40 s` per trajectory (**`7.88×–8.57×`**) |
| **Cold-to-cold `IL-2R` (`457 aa`, 2t wall)** | `1,109 s` (`PRO 6000`) · `2,334 s` (`L40S`) · `OOM` (`5090`) | **`246 s`** (`PRO 6000`) · **`555 s`** (`L40S`) · **`313 s PASS`** (`5090`) | `18.5–38.9 min → 4.1–9.2 min` (**`4.21×–4.50×`** cold wall) |
| **Illustrative `1,000` VHH trajectories**\* | `~$101` (`H100` @ `$2.16/hr`, `21.3 /hr`) | **`~$8.64`** (`$7.00` bal, `PRO 6000` @ `$1.29/hr`) · **`~$3.25`** (`$2.64` bal, `5090` @ `$0.45/hr`) | **~`12×–38×` lower compute spend** at `6.5×–7.0×` higher speed |

*\* Illustrative spot/cloud rates observed during our benchmark runs (`$2.16/hr` H100, `$1.29/hr` PRO 6000, `$0.45/hr` RTX 5090); actual cloud pricing varies by provider and region.*

![TurboCraft2 v2.0.0 same-SKU NVIDIA speedups versus upstream BindCraft2 b972681 plus Cloud TPU and Apple Silicon cross-hardware index versus upstream H100 SXM5](../.assets/turbocraft2_vs_upstream_speedup_light.svg)

---

## 2. Matched-Length `L=200–800` & Real-PDB Per-Step Scaling (`ms/step`, Exact 16-Bit)

End-to-end `traj/hr` blends AlphaFold 2 design steps with fixed ProteinMPNN, refolding, and I/O overhead (Amdahl's Law: on RTX PRO 6000, post-design overhead is `~26%` of a `14.0 s` `PD-L1 179 aa` trajectory, `~14%` of a `24.1 s` `VHH 244 aa` trajectory, and `~4%` of a `69.6 s` `IL-2R 457 aa` trajectory). To measure pure Evoformer + StructureModule acceleration across lengths, we timed warm 1-recycle `model_1_multimer_v3` gradient steps across **`L ∈ {200, 300, 400, 500, 600, 700, 800}`** in **exact 16-bit (`BC2_CUDA_FP8=0`)** against **both** upstream releases:

1. **`BindCraft2 v1.0.0 (44566fe)`** — the initial BindCraft2 release (and the baseline benchmarked in the bioRxiv `2026.11.29.770035v2` preprint), which fell back to chunked attention above `L=384`.
2. **`BindCraft2 v1.0.4 (b972681)`** — the later upstream release that added `attention_backend=auto` (cuDNN Flash attention) alongside `stock` JAX attention.

![Matched-length L=200-800 exact 16-bit AF2 step scaling curves and per-length speedup bars on H100 SXM5 and RTX PRO 6000 vs. BindCraft2 v1.0.0 and v1.0.4](../.assets/turbocraft2_step_scaling_light.svg)

### H100 SXM5 (`700 W`, `80 GB`) — `L=200..800` Exact 16-Bit Step Latency (`ms/step`)

| `L` (`aa`) | `v1.0.0` auto | `v1.0.4` stock | `v1.0.4` auto (cuDNN) | **`v2.0.0`** (default bucket) | **`v2.0.0`** (`b=1` unpadded)\* | `v2.0.0` vs. `v1.0.0` auto *(default / `b=1`)* | `v2.0.0` vs. `v1.0.4` *(auto / stock)* |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `200` | `411.7 ms` | `510.6 ms` | `423.7 ms` | **`108.4 ms`** | **`88.6 ms`** | `3.80×` / `4.65×` (`5.62×` stk) | `3.91×` / `4.71×` (`4.78×` / `5.76×` `b=1`) |
| `300` | `844.8 ms` | `1,027.6 ms` | `863.0 ms` | **`213.2 ms`** | **`186.2 ms`** | `3.96×` / `4.54×` (`5.51×` stk) | `4.05×` / `4.82×` (`4.64×` / `5.52×` `b=1`) |
| **`400`** | `4,650.7 ms` | `1,896.5 ms` | `1,515.2 ms` | **`343.8 ms`** | **`330.1 ms`** | **`13.53×`** / **`14.09×`** (**`14.95×`** stk) | `4.41×` / `5.52×` (`4.59×` / `5.75×` `b=1`) |
| **`500`** | `6,468.0 ms` | `3,148.8 ms` | `2,409.7 ms` | **`534.6 ms`** | **`511.2 ms`** | **`12.10×`** / **`12.65×`** | `4.51×` / `5.89×` (`4.71×` / `6.16×` `b=1`) |
| `600` | `8,284.7 ms` | `4,600.0 ms` | `3,399.0 ms` | **`821.7 ms`** | **`789.7 ms`** | **`10.08×`** / **`10.49×`** | `4.14×` / `5.60×` (`4.30×` / `5.82×` `b=1`) |
| `700` | `10,681.1 ms` | `6,682.6 ms` | `4,870.5 ms` | **`1,160.4 ms`** | **`1,098.3 ms`** | **`9.20×`** / **`9.73×`** | `4.20×` / `5.76×` (`4.43×` / `6.08×` `b=1`) |
| `800` | `13,642.4 ms` | `9,635.6 ms` | `7,154.8 ms` | **`1,659.4 ms`** | **`1,600.3 ms`** | **`8.22×`** / **`8.52×`** | `4.31×` / `5.81×` (`4.47×` / `6.02×` `b=1`) |
| **`GM7`** | — | — | — | — | — | **`7.88×`** / **`8.52×`** | **`4.21×`** / **`5.43×`** (`4.56×` / `5.87×` `b=1`) |

### RTX PRO 6000 (`600 W`, `96 GB`) — `L=200..800` Exact 16-Bit Step Latency (`ms/step`)

| `L` (`aa`) | `v1.0.0` stock | `v1.0.0` auto | `v1.0.4` stock | `v1.0.4` auto | **`v2.0.0`** (default bucket) | `v2.0.0` vs. `v1.0.0` *(stock / auto)* | `v2.0.0` vs. `v1.0.4` *(stock / auto)* |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `200` | `448.4 ms` | `434.6 ms` | `444.8 ms` | `418.9 ms` | **`92.2 ms`** (`87.2` `b=1`) | `4.86×` / `4.72×` | `4.83×` / `4.54×` |
| `300` | `1,208.8 ms` | `935.3 ms` | `1,205.6 ms` | `928.6 ms` | **`210.6 ms`** (`193.8` `b=1`) | `5.74×` / `4.44×` | `5.73×` / `4.41×` |
| **`400`** | `4,199.1 ms` | `4,088.6 ms` | `2,274.7 ms` | `1,847.8 ms` | **`382.0 ms`** (`361.5` `b=1`) | **`10.99×`** / **`10.70×`** (`11.31×` `b=1`) | `5.95×` / `4.84×` |
| **`500`** | `7,151.2 ms` | `5,900.6 ms` | `4,626.1 ms` | `3,311.2 ms` | **`609.7 ms`** (`606.8` `b=1`) | **`11.73×`** (`11.79×` `b=1`) / **`9.68×`** | **`7.59×`** / **`5.43×`** |
| `600` | `9,391.9 ms` | `7,642.2 ms` | `6,167.2 ms` | `4,832.5 ms` | **`913.1 ms`** | **`10.29×`** / **`8.37×`** | **`6.75×`** / `5.29×` |
| `700` | `14,051.4 ms` | `10,350.3 ms` | `10,651.1 ms` | `7,295.5 ms` | **`1,379.3 ms`** | **`10.19×`** / `7.50×` | **`7.72×`** / `5.29×` |
| `800` | `19,022.4 ms` | `14,027.9 ms` | `13,506.0 ms` | `10,137.5 ms` | **`1,948.1 ms`** | **`9.76×`** / `7.20×` | **`6.93×`** / `5.20×` |
| **`GM7`** | — | — | — | — | — | **`8.67×`** (`8.80×` `b=1`) / **`7.18×`** | **`6.42×`** (`6.52×` `b=1`) / **`4.99×`** |

*\* Provenance note: Default `v2.0.0` rows come from the fresh `ariax-formers 0.1.0` fleet sweep with standard campaign length bucketing (e.g. `200→208`, `500→512`); unpadded `b=1` rows come from the direct `sm_90a`/`sm_120a` qualification sweep on the identical kernels. On Blackwell PRO 6000, default 16-aligned bucketing (`608`/`704`) is `4%–8%` faster than unpadded `600`/`700` (`913 vs 986 ms`, `1,379 vs 1,440 ms`).*

### Full Fleet `v2.0.0` `L=200..800` Step Latency (`ms/step`, Default Bucketing)

| Accelerator (`v2.0.0`) | `L=200` | `L=300` | `L=400` | `L=500` | `L=600` | `L=700` | `L=800` | Notable Scaling Highlight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **H100 SXM5** (`700 W`) | `108.4` | `213.2` | `343.8` | `534.6` | `821.7` | `1,160.4` | `1,659.4` | `GM7 7.88×` (`8.52×` `b=1`) vs. `v1.0.0` |
| **RTX PRO 6000** (`600 W`) | `92.2` | `210.6` | `382.0` | `609.7` | `913.1` | `1,379.3` | `1,948.1` | `GM7 8.67×` (`8.80×` `b=1`) vs. `v1.0.0 stock` |
| **RTX 5090** (`32 GB`) | `103.0` | `258.6` | `489.9` | `827.1` | `1,289.5` | `1,905.2` | `2,722.6` | `GM5 6.37×` vs `v1.0.0 stk`; `v1.0.4` OOMs @ `500`/`600` (`GM4 3.86×` auto / `4.81×` stk) |
| **Cloud TPU `v5p-1`** (`96 GB`) | `257.3` | `430.8` | `686.2` | `956.1` | `1,505.3` | `2,079.4` | `3,200.0` | Beats Ada L40S & A100 at `L ≥ 400` |
| **Cloud TPU `v6e-1`** (`32 GB`) | `281.7` | `505.6` | `829.8` | `1,164.8` | `1,730.1` | `2,638.8` | `3,745.0` | Beats Ada L40S & A100 at `L ≥ 500` |
| **NVIDIA L40S** (`48 GB`) | `177.3` | `417.7` | `823.7` | `1,372.1` | `2,156.2` | `3,253.8` | `4,738.6` | `GM7 5.58×` vs `v1.0.0` (`7.28×` @ `400`) · `5.06×` vs `v1.0.4` (`5.93×` @ `800`) |
| **A100 PCIe** (`80 GB`) | `226.4` | `505.6` | `971.1` | `1,475.1` | `2,514.0` | `3,846.8` | `5,338.2` | Full `sm_80` native AriaxFormers trunk |
| **Apple M5 Max** (`128 GB`) | `457.8` | `1,321.3` | `2,054.0` | `3,972.8` | `6,189.2` | `8,721.3` | `12,859.5` | `0` swap pageouts (`MetalJAX 0.11.9+fbc8`) |

### Real-PDB Tier-1 Microbenchmarks (`179 / 457 / 617 aa`) & `v2.0.0` vs. `v1.4.0` Gains

Isolated real-PDB Tier-1 probes (`hPDL1 179 aa`, `hIL2R 457 aa`, and large receptor `617 aa`) directly confirm **`4.19×–6.71×`** warm design-step speedups over paired `BindCraft2 v1.0.4 (b972681, cuDNN ON)` across server GPUs (`benchmarks/ledger/v200_fleet.csv`, `record_type=micro_step`):

![TurboCraft2 v2.0.0 vs. v1.4.0 upgrade gains and real-PDB 179/457/617 aa Tier-1 microbenchmark speedups vs. BindCraft2 b972681](../.assets/turbocraft2_v20_ariax_speedup_light.svg)

| Accelerator (`v2.0.0`) | `179 aa` Grad (`val`) | `457 aa` Grad (`val`) | `617 aa` Grad (`val`) | Paired Speedup vs. `b972681` (`179 / 457 / 617`) |
| --- | ---: | ---: | ---: | --- |
| **H100 SXM5** (`700 W`) | **`74.0 ms`** (`77.4`) | **`451.3 ms`** (`420.5`) | **`871.9 ms`** (`822.1`) | **`4.26× / 5.09× / 4.86×`** |
| **RTX PRO 6000** (`600 W`) | **`80.1 ms`** (`76.4`) | **`509.9 ms`** (`465.6`) | **`976.2 ms`** (`900.7`) | **`4.19× / 6.46× / 6.71×`** |
| **RTX 5090** (`32 GB`) | **`84.1 ms`** (`86.1`) | **`687.9 ms`** (`635.7`) | **`1,366.8 ms`** (`1,179.5`) | *32 GB Blackwell (`1,024 aa` unchunked)* |
| **Cloud TPU `v5p-1`** (`96 GB`) | `204.5 ms` (`182.2`) | **`865.8 ms`** (`818.4`) | **`1,648.5 ms`** (`1,526.1`) | *Beats L40S & A100 at `457` & `617 aa`* |
| **Cloud TPU `v6e-1`** (`32 GB`) | `164.0 ms` (`146.1`) | **`1,059.6 ms`** (`974.8`) | **`1,882.5 ms`** (`1,725.8`) | *Beats L40S & A100 at `457` & `617 aa`* |
| **NVIDIA L40S** (`48 GB`) | **`124.6 ms`** (`114.9`) | **`1,158.8 ms`** (`949.6`) | **`2,357.6 ms`** (`1,792.7`) | **`4.74× / 6.34× / 5.99×`** |
| **A100 PCIe** (`80 GB`) | **`169.7 ms`** (`167.9`) | **`1,264.5 ms`** (`1,108.0`) | **`2,788.2 ms`** (`2,224.8`) | **`3.38× / 3.82× / 3.10×`** |
| **Cloud TPU `v5e-1`** (`16 GB`) | `282.2 ms` (`214.8`) | `2,018.0 ms` (`1,888.8`) | `4,163.8 ms` (`3,576.8`) | *Colab TPU (`16 GB`)* |
| **Apple M5 Max** (`128 GB`) | `389.2 ms` (`361.7`) | `3,314.4 ms` (`3,190.3`) | `6,940.5 ms` (`6,345.8`) | *`0` swap pageouts (`MetalJAX 0.11.9+fbc8`)* |

*(Note: Optional `BC2_CUDA_FP8=1` experimental FP8/MXFP8 mode exists for opt-in evaluation, but all defaults and published figures above use exact 16-bit `BC2_CUDA_FP8=0`.)*

---

## 3. Live Cross-Platform Numerical Parity (`v2.0.0` vs. Stock JAX)

Every accelerator ran a live same-host `L=179` (`PD-L1`) parity probe comparing default `v2.0.0` (`fast_kernels=true`) against stock upstream JAX (`fast_kernels=false`) on 4-recycle complex validation (`model_4_multimer_v3`, `nr=3`, `dropout=false`) and 1-recycle design gradient (`model_1_multimer_v3`, `nr=1`, `dropout=false`):

| Accelerator (`v2.0.0`) | `val_4rec` `pLDDT MAE` | `val_4rec` `\|ΔpTM\|` | `val_4rec` `\|Δi_pTM\|` | `val_4rec` `Cα RMSD` | `grad_1rec` `pLDDT MAE` | All Finite |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| **RTX PRO 6000** (`sm_120a`) | `0.00122` | `0.000017` | `0.00030` | `0.136 Å` | `0.00262` | `True` |
| **H100 SXM5** (`sm_90a`) | `0.00094` | `0.000338` | `0.00064` | `0.178 Å` | `0.00248` | `True` |
| **RTX 5090** (`sm_120a`) | `0.00149` | `0.000109` | `0.00023` | `0.210 Å` | `0.00368` | `True` |
| **NVIDIA L40S** (`sm_89`) | `0.00182` | `0.000003` | `0.00149` | `0.327 Å` | `0.00342` | `True` |
| **A100 PCIe** (`sm_80`) | `0.00288` | `0.000112` | `0.00083` | `0.250 Å` | `0.00497` | `True` |
| **Cloud TPU `v6e-1`** (`Pallas`) | `0.00153` | `0.000627` | `0.00163` | `0.250 Å` | `0.00181` | `True` |
| **Apple M5 Max** (`Metal fbc8`) | `0.00211` | `0.000004` | `0.00037` | `0.431 Å` | `0.00204` | `True` |

*Fidelity note: On step-0 unfolded random-logit binders (`pLDDT ≈ 0.646`), tiny BF16 reduction-order differences can move the flexible random coil `1–3 Å` Cα and flip individual contact-gradient signs — even unmodified upstream `b972681` BF16 shifts `2.89–3.17 Å` Cα across H100 vs. RTX PRO 6000 at `nr=1, dropout=True (L=195/244/457)`. Across four-pass validation (`num_recycle=3`) of the initialized `L=179` fixture (`val_4rec`), `v2.0.0` matches stock JAX to `0.0009–0.0029` pLDDT and `0.14–0.43 Å` Cα across all 7 backends, matches exact `560/560` upstream JAX PRNG dropout masks, and recorded `0` D-isomer inversions and `0` non-finite atoms across `14,757` CIF audits (`2,949,365` non-Gly residues). See **[Mathematical Fidelity, Design Quality & Stereochemistry Validation](fidelity_and_quality.md)** for the IEEE-FP32 forward+backward oracle audit (`L=192–768`), paired `cf-af2` vs. stock JAX cross-scoring (`n=138`), and five multi-modality head-to-head A/B studies (`1,648` trajectories).*

---

## 4. Largest Tested Unchunked Complexes & Release Progression

Forced-unchunked design gradient probes (`subbatch_size=None`, `model_1_multimer_v3`) verify **2×–5× larger complex ceilings** across datacenter GPUs, consumer GPUs, Cloud TPUs, and Apple Silicon:

| Accelerator (Usable Memory) | Upstream `b972681` Max | **`v2.0.0` Max Unchunked** | Expansion / Verification Basis |
| --- | ---: | ---: | --- |
| **RTX PRO 6000** (`96 GB`) | `896 aa` (`OOM @ 1,024`) | **`1,920 aa`** | **`2.14×`** (live-verified `v2.0.0`; clean guard at `2,048 aa`) |
| **H100 SXM5 / A100 PCIe** (`80 GB`) | `896 aa` (`OOM @ 1,024`) | **`1,792 aa‡`** | **`2.00×`** (verified via JAX remat `v1.3.0` / `AFM_DISABLE=1`; default `v2.0.0` native guard protects 80 GB) |
| **Apple M5 Max** (`128 GB` Unified) | *Unsupported (`⊘`)* | **`1,536 aa`** (`0` swap) | Live-verified `v2.0.0` (`1,664 aa` PASS) |
| **NVIDIA L40S** (`48 GB`) | `617 aa` (`OOM @ 768`) | **`1,280 aa`** | **`2.07×`** (live-verified `v2.0.0`; clean guard at `1,408 aa`) |
| **Cloud TPU `v5p-1`** (`96 GB` HBM) | *Unsupported (`⊘`)* | **`1,280 aa`** HBM | `1,664 aa` with host-memory spill |
| **RTX 5090** (`32 GB`) | `600 aa` (`OOM @ 700`) | **`1,024 aa`** | **`1.71×`** (live-verified `v2.0.0`; `IL-2R 457 aa` `OOM → PASS`) |
| **Cloud TPU `v6e-1`** (`32 GB` HBM) | *Unsupported (`⊘`)* | **`896 aa`** | HBM-resident (`v5e-1` `16 GB`: `617 aa` / `640 aa` auto) |
| **RTX 4090 / RTX 5080** (`24 / 16 GB`, `v1.3.0`) | `179 aa` (`OOM @ 457`) | **`896 / 768 aa`** | **`5.01× / 4.29×`** (`IL-2R 457 aa` `OOM → PASS`) |

### Hero GPU Release Progression (`RTX PRO 6000`, `b972681 → v2.0.0`)

| RTX PRO 6000 Workload | `b972681` | `v1.0.0` | `v1.1.1` | `v1.3.0` | `v1.4.0` | **`v2.0.0`** | **`v2.0.0` vs. `b972681`** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`PD-L1 + VHH`** (`244 aa`, warm) | `19.0 /hr` | — | `62.3 /hr` | `80.2 /hr` | `115.1 /hr` | **`149.3 /hr`** | **`7.88×`** (**`9.72×`** bal) |
| `IL-2R Receptor` (`457 aa`, warm) | `8.1 /hr` | `14.8 /hr` | `19.2 /hr` | `20.6 /hr` | `34.5 /hr` | **`51.7 /hr`** | **`6.37×`** (**`7.17×`** bal) |
| `PD-L1 Fixed` (`179 aa`, warm) | `64.6 /hr` | `94.8 /hr` | `111.5 /hr` | `126.2 /hr` | `170.6 /hr` | **`257.7 /hr`** | **`3.99×`** (`4.49×` bal) |
| `179 aa` Warm Grad Step | `335.9 ms` | — | — | `205.0 ms` | `131.8 ms` | **`80.1 ms`** | **`4.19×`** |
| `457 aa` Warm Grad Step | `3,292.0 ms` | — | — | `1,303 ms` | `777.0 ms` | **`509.9 ms`** | **`6.46×`** |
| `617 aa` Warm Grad Step | `6,549.1 ms` | — | — | `2,690 ms` | `1,496.6 ms` | **`976.2 ms`** | **`6.71×`** |

---

## 5. Archived Reference Suites & Supplemental Notes

The following verified suites from `v1.3.0` / `v1.4.0` and kernel qualification remain part of the repository ledger (`benchmarks/ledger/supplemental/`):

- **16–24 GB Consumer GPUs (`consumer_16gb_24gb_v130.json`):** Both **RTX 5080 (`16 GB`)** and **RTX 4090 (`24 GB`)** turn upstream `OOM` into `PASS` on `IL-2R 457 aa` (`9.7 /hr` in `v1.3.0`, and `hIL2R_large 544 aa` `TIMEOUT → 7.4 /hr PASS` on RTX 4090) and reach `768 aa` (`4.29×`) / `896 aa` (`5.01×`) unchunked — and in `v2.0.0` inherit full `sm_120a`/`sm_89` AriaxFormers acceleration.
- **Additional Antibody Modalities (`antibody_rtx_pro_6000.json`, `v1.4.0`):** On RTX PRO 6000, `PD-L1 + scFv` (`338–342 aa`) reached `52.2 /hr` (`4.37×` pure / `4.91×` bal vs. `b972681` `11.8 /hr`), and `IL-2R + VHH` (`514–516 aa`) reached `23.5 /hr` (`4.27×` / `5.27×` vs. `5.5 /hr`).
- **Cached Startup, Production Filters & Step-Level MPS:** Pre-compiling persistent XLA graphs drops `PD-L1 Fixed` first-trajectory latency on RTX PRO 6000 from `257.4 s` (`b972681` empty) / `90.5 s` (`b972681` cached) down to **`26.7 s`** in `v2.0.0` (**`3.39×`** faster cached startup). Under real production filters on `PD-L1 L=195` (`80 aa` binder), steady-state runs reached `268.5 /hr` (`13.41 s`) on PRO 6000 and `223.9 /hr` (`16.08 s`) on H100; at the AF2 step level, 2-process CUDA MPS (`B=2` at `L=195`) delivered `75.0 ms/design` (`+9.4%` step throughput over `B=1` `82.1 ms`).
- **Mol-1 Cross-Backend Validation (`mol1_cross_backend_v130.json`, 4-chain WT1 pMHC, `19` recycles × `5` samples):**
  - **NVIDIA CUDA (`RTX PRO 6000`, `cf-af3`):** **`294.7 designs/hr`** (`12.2 s/design`, `7 ok`, `1 pose_mismatch`).
  - **Cloud TPU (`v6e-1`, `bindcraft._mol1_tpu`):** **`155.7 designs/hr`** warm (`23.1 s/design`), **`100%` (8/8) exact rank match** vs. CUDA, median `|Δi_pTM| = 0.0020`, max `|ΔiB_RMSD| = 0.20 Å`.
  - **Apple Silicon (`M5 Max`, `colabfold-metal`):** **`73.2 designs/hr`** (`Spearman ρ = 0.922` vs. BC2 `i_pDAE`; upstream `colabfold-metal` uses FP16 diffusion intermediates, so use CUDA or Cloud TPU for strict multi-chain pMHC pose gating).

---

## 6. Empirical Trajectory Early Exit (`default: safe`) & Reproduction

All kernel benchmarks above run under `--core benchmark` (`early_exit="off"`). Layering TurboCraft2's calibrated **`--early-exit safe`** or **`balanced`** (frozen across **`36,313` trajectories**; full specification in [early_exit.md](early_exit.md)) compounds directly on top of `v2.0.0`:

![TurboCraft2 early-exit compute funnel showing 82.1% baseline unsuccessful GPU hours, reclaimed safe and balanced compute, and fixed-budget campaign odds](../.assets/turbocraft2_early_exit_funnel_light.svg)

| Workload (`v2.0.0` vs. Paired `b972681`, Modeled Warm Throughput) | Pure Kernels (`off`) | `+ safe` *(default)* | `+ balanced` | Early-Exit Basis |
| --- | ---: | ---: | ---: | --- |
| **Ada L40S · `PD-L1 + VHH`** (`244 aa`) | `8.57×` (`90.5 /hr`) | **`9.99×`** (`105.5 /hr`) | **`10.57×`** (`111.6 /hr`) | `1,843`-traj full-trace `VHH` (`164/164` safe & bal) |
| **RTX PRO 6000 · `PD-L1 + VHH`** (`244 aa`) | `7.88×` (`149.3 /hr`) | **`9.18×`** (`174.1 /hr`) | **`9.72×`** (`184.2 /hr`) | `1,843`-traj full-trace `VHH` (`164/164` safe & bal) |
| **RTX 5090 · `PD-L1 + VHH`** (`244 aa`) | `6.08×` (`138.3 /hr`) | **`7.09×`** (`161.2 /hr`) | **`7.50×`** (`170.5 /hr`) | `1,843`-traj full-trace `VHH` (`164/164` safe & bal) |
| **RTX PRO 6000 · `IL-2R`** (`457 aa`) | `6.37×` (`51.7 /hr`) | **`6.66×`** (`54.0 /hr`) | **`7.17×`** (`58.2 /hr`) | `17,524`-traj historical non-FT `binder` (`598/598` safe) |
| **H100 SXM5 · `PD-L1 + VHH`** (`244 aa`) | `5.38×` (`114.6 /hr`) | **`6.27×`** (`133.6 /hr`) | **`6.63×`** (`141.4 /hr`) | `1,843`-traj full-trace `VHH` (`164/164` safe & bal) |
| **RTX PRO 6000 · `PD-L1 Fixed`** (`179 aa`) | `3.99×` (`257.7 /hr`) | **`4.17×`** (`269.3 /hr`) | **`4.49×`** (`290.1 /hr`) | `17,524`-traj historical non-FT `binder` (`598/598` safe) |

### Reproducing Benchmarks & Opt-Out Controls

```bash
# Regenerate all 5 v2.0.0 light/dark SVG pairs directly from benchmarks/ledger/v200_fleet.csv
python -m benchmarks.plot_v200 --csv benchmarks/ledger/v200_fleet.csv --out-dir docs/.assets

# Run an equal-work benchmark campaign (exact 16-bit default, early-exit disabled automatically)
turbocraft2 design examples/pdl1.json --core benchmark --set max_trajectories=3

# Opt out of all accelerated kernels on any platform (CUDA / Cloud TPU / Apple Silicon)
turbocraft2 design examples/pdl1.json --core benchmark --set fast_kernels=false
# Equivalent env var: BC2_FAST_KERNELS=0

# Opt out of native AriaxFormers kernels or cf-af2 individually on CUDA:
#   AFM_DISABLE=1 BC2_CUDA_CFAF2_VAL=0
# Opt in to experimental FP8/MXFP8 CUDA trunk (OFF by default):
#   BC2_CUDA_FP8=1
# CUDA allocator opt-out (restricted vGPU/MIG): XLA_PYTHON_CLIENT_ALLOCATOR=default
```
