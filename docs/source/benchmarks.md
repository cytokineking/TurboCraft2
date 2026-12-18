# Benchmarks, Methodology & Technical Notes

We timed complete binder-design runs from launch to exit on NVIDIA CUDA 13 GPUs (four server SKUs plus physical 16 GB and 24 GB consumer cards) and Apple Silicon (Metal). In the variable-length `PD-L1` comparison, each version designed the same four binder lengths (`74`, `63`, `70`, and `94` residues drawn from `[60, 100]`), completed all **140 optimization rounds** per trajectory, and refolded eight candidates. Across four server NVIDIA GPUs, **TurboCraft2** (`v1.1.1` / `v1.2.0` — AF2 kernels are unchanged in `v1.2.0`, and `--core benchmark` sets `early_exit: "off"` for lossless parity) finishes the campaign **2.43×–3.05× as fast as upstream BindCraft2 (`b972681`)**, accelerates `PD-L1 + VHH` warm rate to **`3.30×`** (`62.3 /hr`), cuts `IL-2R` peak GPU memory **67.9%–71.3%**, and expands default `subbatch_size="auto"` unchunked ceilings to **`896–960 aa`** on 48 GB GPUs (`L40/L40S`) and **`1,280 aa`** on 96 GB GPUs (`RTX PRO 6000`). Stacking `v1.2.0` default `--early-exit safe` (or `balanced`) projects up to **`3.85×–4.08×`** on `VHH` and **`3.18×–3.43×`** on `PD-L1` campaigns (see Section 10). The tables below report time to complete the first trajectory, total wall time, later-trajectory throughput (`traj/hr`, averaged over trajectories after the first), and sampled process peak GPU memory separately.

![TurboCraft2 v1.2.0 vs. upstream BindCraft2 (b972681): up to 4.08x projected VHH throughput (3.30x lossless engine + early exit), early-exit accepted and elite i_pTM >= 0.80 gains across 7 modalities, and unchunked memory and step-speed scaling to 1,280 aa](../.assets/turbocraft2_hero_light.svg)

---

## 1. Complete 140-Round Binder Campaigns (`b972681 → v1.0.0 → v1.0.1 → v1.0.2 → v1.0.3 → v1.1.1`)

![First-launch vs. later-trajectory speedup across releases and NVIDIA GPUs](../.assets/turbocraft2_cold_warm_pareto_light.svg)

All runs below used `--core benchmark` (`workers_per_gpu=1`, fixed seeds, relaxed acceptance filters so zero trajectories exit early, and verified 1:1 `design_hash` pairing across versions). Each entry is a single timed launch per configuration; because relaxed filters hold compute work constant rather than measuring production acceptance yield or wet-lab binding success, these numbers strictly measure computational speed and memory footprint.

### Primary Campaign Matrix (All 4 Server NVIDIA CUDA 13 GPUs)

| GPU SKU | Campaign (`140 rounds`) | Release | First Trajectory (`s`) | Total Wall (`s`) | Later-Traj Cycle (`s`) | Warm Throughput (`traj/hr`) | Peak GPU Memory (`GiB`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **RTX PRO 6000** (`96 GB`, `600 W`) | `PD-L1 Fixed` (`179 aa`, 3t, `sc=10`) | `b972681` | `257.9 s` | `373.7 s` | `56.8 s` | `63.4 /hr` | `8.80 GiB` |
| | | `v1.0.0` | `225.3 s` (`1.14×`) | `303.2 s` (`1.23×`) | `38.0 s` | `94.8 /hr` (`1.50×`) | `8.81 GiB` |
| | | `v1.0.1` | `105.9 s` (`2.43×`) | `176.1 s` (`2.12×`) | `34.2 s` | `105.2 /hr` (`1.66×`) | `4.81 GiB` (`-45.4%`) |
| | | `v1.0.2` | `95.5 s` (`2.70×`) | `166.3 s` (`2.25×`) | `34.3 s` | `104.9 /hr` (`1.65×`) | `4.79 GiB` (`-45.5%`) |
| | | `v1.0.3` | `93.8 s` (`2.75×`) | `162.7 s` (`2.30×`) | `33.7 s` | `107.0 /hr` (`1.69×`) | `4.45 GiB` (`-49.5%`) |
| | | **`v1.1.1`** | **`91.8 s`** (**`2.81×`**) | **`158.0 s`** (**`2.36×`**) | **`32.3 s`** | **`111.5 /hr`** (**`1.76×`**) | **`4.38 GiB`** (**`-50.2%`**) |
| **RTX PRO 6000** | `PD-L1 Varlen` (`[60,100]`, 4t, `sc=2`) | `b972681` | `280.2 s` | `663.6 s` | `126.5 s` | `28.5 /hr` | `8.85 GiB` |
| | | `v1.0.0` | `285.1 s` (`0.98×`) | `582.0 s` (`1.14×`) | `97.8 s` | `36.8 /hr` (`1.29×`) | `8.85 GiB` |
| | | `v1.0.1` | `118.3 s` (`2.37×`) | `299.2 s` (`2.22×`) | `59.5 s` | `60.5 /hr` (`2.13×`) | `4.83 GiB` (`-45.4%`) |
| | | `v1.0.2` | `91.5 s` (`3.06×`) | `241.1 s` (`2.75×`) | `48.9 s` | `73.7 /hr` (`2.59×`) | `4.82 GiB` (`-45.6%`) |
| | | `v1.0.3` | `90.0 s` (`3.11×`) | `233.8 s` (`2.84×`) | `47.1 s` | `76.5 /hr` (`2.69×`) | `4.84 GiB` (`-45.3%`) |
| | | **`v1.1.1`** | **`85.3 s`** (**`3.29×`**) | **`217.9 s`** (**`3.05×`**) | **`43.4 s`** | **`82.9 /hr`** (**`2.91×`**) | **`4.81 GiB`** (**`-45.6%`**) |
| **RTX PRO 6000** | `IL-2R Receptor` (`457 aa`, 2t, `sc=2`) | `b972681` | `665.5 s` | `1,112.8 s` | `445.1 s` | `8.1 /hr` | `32.81 GiB` |
| | | `v1.0.0` | `437.9 s` (`1.52×`) | `683.9 s` (`1.63×`) | `244.1 s` | `14.8 /hr` (`1.82×`) | `21.10 GiB` (`-35.7%`) |
| | | `v1.0.1` | `315.3 s` (`2.11×`) | `559.5 s` (`1.99×`) | `242.5 s` | `14.8 /hr` (`1.84×`) | `13.10 GiB` (`-60.1%`) |
| | | `v1.0.2` | `248.7 s` (`2.68×`) | `440.4 s` (`2.53×`) | `189.5 s` | `19.0 /hr` (`2.35×`) | `12.79 GiB` (`-61.0%`) |
| | | `v1.0.3` | `245.6 s` (`2.71×`) | `435.1 s` (`2.56×`) | `187.8 s` | `19.2 /hr` (`2.37×`) | `9.60 GiB` (`-70.7%`) |
| | | **`v1.1.1`** | **`242.7 s`** (**`2.74×`**) | **`431.5 s`** (**`2.58×`**) | **`187.0 s`** | **`19.2 /hr`** (**`2.38×`**) | **`9.60 GiB`** (**`-70.7%`**) |
| **H100 80GB PCIe** (`350 W` active) | `PD-L1 Fixed` (`179 aa`, 3t, `sc=10`) | `b972681` | `268.4 s` | `413.3 s` | `71.2 s` | `50.5 /hr` | `8.71 GiB` |
| | | `v1.0.0` | `236.7 s` (`1.13×`) | `336.7 s` (`1.23×`) | `48.7 s` | `73.9 /hr` (`1.46×`) | `8.71 GiB` |
| | | `v1.0.1` | `121.5 s` (`2.21×`) | `221.0 s` (`1.87×`) | `48.7 s` | `73.9 /hr` (`1.46×`) | `4.72 GiB` (`-45.9%`) |
| | | `v1.0.2` | `113.2 s` (`2.37×`) | `211.5 s` (`1.95×`) | `48.2 s` | `74.7 /hr` (`1.48×`) | `4.70 GiB` (`-46.1%`) |
| | | `v1.0.3` | `116.1 s` (`2.31×`) | `217.9 s` (`1.90×`) | `49.9 s` | `72.1 /hr` (`1.43×`) | `4.32 GiB` (`-50.4%`) |
| | | **`v1.1.1`** | **`102.9 s`** (**`2.61×`**) | **`196.1 s`** (**`2.11×`**) | **`46.0 s`** | **`78.3 /hr`** (**`1.55×`**) | **`4.35 GiB`** (**`-50.1%`**) |
| **H100 80GB PCIe** | `PD-L1 Varlen` (`[60,100]`, 4t, `sc=2`) | `b972681` | `273.5 s` | `673.1 s` | `131.5 s` | `27.4 /hr` | `8.76 GiB` |
| | | `v1.0.0` | `243.3 s` (`1.12×`) | `574.8 s` (`1.17×`) | `108.9 s` | `33.0 /hr` (`1.21×`) | `8.76 GiB` |
| | | `v1.0.1` | `141.5 s` (`1.93×`) | `361.7 s` (`1.86×`) | `72.3 s` | `49.8 /hr` (`1.82×`) | `4.74 GiB` (`-45.9%`) |
| | | `v1.0.2` | `108.9 s` (`2.51×`) | `296.9 s` (`2.27×`) | `61.6 s` | `58.4 /hr` (`2.13×`) | `8.72 GiB` |
| | | `v1.0.3` | `108.1 s` (`2.53×`) | `296.2 s` (`2.27×`) | `61.8 s` | `58.3 /hr` (`2.13×`) | `4.66 GiB` (`-46.9%`) |
| | | **`v1.1.1`** | **`97.4 s`** (**`2.81×`**) | **`265.8 s`** (**`2.53×`**) | **`55.5 s`** | **`64.9 /hr`** (**`2.37×`**) | **`4.71 GiB`** (**`-46.2%`**) |
| **H100 80GB PCIe** | `IL-2R Receptor` (`457 aa`, 2t, `sc=2`) | `b972681` | `659.3 s` | `1,095.9 s` | `433.8 s` | `8.3 /hr` | `32.72 GiB` |
| | | `v1.0.0` | `493.3 s` (`1.34×`) | `795.6 s` (`1.38×`) | `299.5 s` | `12.0 /hr` (`1.45×`) | `20.71 GiB` (`-36.7%`) |
| | | `v1.0.1` | `395.3 s` (`1.67×`) | `722.7 s` (`1.52×`) | `325.6 s` | `11.1 /hr` (`1.33×`) | `12.72 GiB` (`-61.1%`) |
| | | `v1.0.2` | `333.3 s` (`1.98×`) | `605.7 s` (`1.81×`) | `270.3 s` | `13.3 /hr` (`1.60×`) | `12.70 GiB` (`-61.2%`) |
| | | `v1.0.3` | `336.9 s` (`1.96×`) | `611.2 s` (`1.79×`) | `272.5 s` | `13.2 /hr` (`1.59×`) | `9.57 GiB` (`-70.7%`) |
| | | **`v1.1.1`** | **`328.3 s`** (**`2.01×`**) | **`602.5 s`** (**`1.82×`**) | **`273.0 s`** | **`13.2 /hr`** (**`1.59×`**) | **`9.85 GiB`** (**`-69.9%`**) |
| **A100 80GB PCIe** (`300 W`) | `PD-L1 Fixed` (`179 aa`, 3t, `sc=10`) | `b972681` | `285.7 s` | `473.4 s` | `92.6 s` | `38.9 /hr` | `8.54 GiB` |
| | | `v1.0.0` | `252.3 s` (`1.13×`) | `381.1 s` (`1.24×`) | `63.1 s` | `57.1 /hr` (`1.47×`) | `8.53 GiB` |
| | | `v1.0.1` | `129.6 s` (`2.21×`) | `259.0 s` (`1.83×`) | `63.3 s` | `56.8 /hr` (`1.46×`) | `4.53 GiB` (`-47.0%`) |
| | | `v1.0.2` | `124.5 s` (`2.30×`) | `255.9 s` (`1.85×`) | `64.3 s` | `56.0 /hr` (`1.44×`) | `4.51 GiB` (`-47.1%`) |
| | | `v1.0.3` | `124.5 s` (`2.29×`) | `253.4 s` (`1.87×`) | `63.8 s` | `56.4 /hr` (`1.45×`) | `4.14 GiB` (`-51.6%`) |
| | | **`v1.1.1`** | **`118.3 s`** (**`2.42×`**) | **`243.4 s`** (**`1.95×`**) | **`61.7 s`** | **`58.3 /hr`** (**`1.50×`**) | **`4.14 GiB`** (**`-51.5%`**) |
| **A100 80GB PCIe** | `PD-L1 Varlen` (`[60,100]`, 4t, `sc=2`) | `b972681` | `302.0 s` | `783.6 s` | `158.7 s` | `22.7 /hr` | `8.59 GiB` |
| | | `v1.0.0` | `260.1 s` (`1.16×`) | `633.4 s` (`1.24×`) | `122.6 s` | `29.4 /hr` (`1.29×`) | `8.57 GiB` |
| | | `v1.0.1` | `155.8 s` (`1.94×`) | `422.3 s` (`1.86×`) | `87.7 s` | `41.0 /hr` (`1.81×`) | `8.55 GiB` |
| | | `v1.0.2` | `116.0 s` (`2.60×`) | `346.5 s` (`2.26×`) | `75.8 s` | `47.5 /hr` (`2.09×`) | `4.53 GiB` (`-47.3%`) |
| | | `v1.0.3` | `116.9 s` (`2.58×`) | `342.4 s` (`2.29×`) | `74.5 s` | `48.3 /hr` (`2.13×`) | `4.50 GiB` (`-47.6%`) |
| | | **`v1.1.1`** | **`110.6 s`** (**`2.73×`**) | **`322.4 s`** (**`2.43×`**) | **`70.0 s`** | **`51.4 /hr`** (**`2.27×`**) | **`4.46 GiB`** (**`-48.1%`**) |
| **A100 80GB PCIe** | `IL-2R Receptor` (`457 aa`, 2t, `sc=2`) | `b972681` | `911.7 s` | `1,621.1 s` | `705.6 s` | `5.1 /hr` | `32.55 GiB` |
| | | `v1.0.0` | `617.8 s` (`1.48×`) | `1,045.0 s` (`1.55×`) | `423.6 s` | `8.5 /hr` (`1.67×`) | `20.53 GiB` (`-36.9%`) |
| | | `v1.0.1` | `489.9 s` (`1.86×`) | `913.5 s` (`1.77×`) | `421.6 s` | `8.5 /hr` (`1.67×`) | `12.53 GiB` (`-61.5%`) |
| | | `v1.0.2` | `422.3 s` (`2.16×`) | `788.4 s` (`2.06×`) | `364.2 s` | `9.9 /hr` (`1.94×`) | `12.51 GiB` (`-61.5%`) |
| | | `v1.0.3` | `414.3 s` (`2.20×`) | `765.4 s` (`2.12×`) | `349.7 s` | `10.3 /hr` (`2.02×`) | `9.14 GiB` (`-71.9%`) |
| | | **`v1.1.1`** | **`403.2 s`** (**`2.26×`**) | **`754.3 s`** (**`2.15×`**) | **`349.9 s`** | **`10.3 /hr`** (**`2.02×`**) | **`9.36 GiB`** (**`-71.3%`**) |
| **L40 48GB** (`300 W`) | `PD-L1 Fixed` (`179 aa`, 3t, `sc=10`) | `b972681` | `353.2 s` | `545.0 s` | `94.4 s` | `38.1 /hr` | `8.55 GiB` |
| | | `v1.0.0` | `300.6 s` (`1.17×`) | `418.7 s` (`1.30×`) | `57.6 s` | `62.5 /hr` (`1.64×`) | `8.54 GiB` |
| | | `v1.0.1` | `145.1 s` (`2.43×`) | `259.7 s` (`2.10×`) | `56.1 s` | `64.1 /hr` (`1.68×`) | `4.54 GiB` (`-47.0%`) |
| | | `v1.0.2` | `135.7 s` (`2.60×`) | `250.8 s` (`2.17×`) | `56.6 s` | `63.6 /hr` (`1.67×`) | `4.52 GiB` (`-47.1%`) |
| | | `v1.0.3` | `137.6 s` (`2.57×`) | `258.4 s` (`2.11×`) | `59.0 s` | `61.0 /hr` (`1.60×`) | `4.14 GiB` (`-51.5%`) |
| | | **`v1.1.1`** | **`129.7 s`** (**`2.72×`**) | **`242.7 s`** (**`2.25×`**) | **`55.5 s`** | **`64.8 /hr`** (**`1.70×`**) | **`4.11 GiB`** (**`-51.9%`**) |
| **L40 48GB** | `PD-L1 Varlen` (`[60,100]`, 4t, `sc=2`) | `b972681` | `365.0 s` | `910.8 s` | `179.6 s` | `20.0 /hr` | `8.59 GiB` |
| | | `v1.0.0` | `315.3 s` (`1.16×`) | `743.2 s` (`1.23×`) | `139.7 s` | `25.8 /hr` (`1.29×`) | `8.58 GiB` |
| | | `v1.0.1` | `176.0 s` (`2.07×`) | `451.0 s` (`2.02×`) | `90.6 s` | `39.7 /hr` (`1.98×`) | `8.56 GiB` |
| | | `v1.0.2` | `131.2 s` (`2.78×`) | `356.6 s` (`2.55×`) | `74.0 s` | `48.7 /hr` (`2.43×`) | `8.54 GiB` |
| | | `v1.0.3` | `133.2 s` (`2.74×`) | `359.6 s` (`2.53×`) | `74.5 s` | `48.4 /hr` (`2.41×`) | `4.63 GiB` (`-46.1%`) |
| | | **`v1.1.1`** | **`123.0 s`** (**`2.97×`**) | **`337.1 s`** (**`2.70×`**) | **`70.4 s`** | **`51.1 /hr`** (**`2.55×`**) | **`4.50 GiB`** (**`-47.6%`**) |
| **L40 48GB** | `IL-2R Receptor` (`457 aa`, 2t, `sc=2`) | `b972681` | `1,287.0 s` | `2,291.7 s` | `1,000.5 s` | `3.6 /hr` | `33.21 GiB` |
| | | `v1.0.0` | `840.5 s` (`1.53×`) | `1,426.2 s` (`1.61×`) | `582.3 s` | `6.2 /hr` (`1.72×`) | `21.20 GiB` (`-36.2%`) |
| | | `v1.0.1` | `671.1 s` (`1.92×`) | `1,255.9 s` (`1.82×`) | `582.8 s` | `6.2 /hr` (`1.72×`) | `13.19 GiB` (`-60.3%`) |
| | | `v1.0.2` | `552.2 s` (`2.33×`) | `1,029.4 s` (`2.23×`) | `474.9 s` | `7.6 /hr` (`2.11×`) | `13.52 GiB` (`-59.3%`) |
| | | `v1.0.3` | `556.3 s` (`2.31×`) | `1,037.0 s` (`2.21×`) | `478.4 s` | `7.5 /hr` (`2.09×`) | `10.48 GiB` (`-68.4%`) |
| | | **`v1.1.1`** | **`549.8 s`** (**`2.34×`**) | **`1,033.7 s`** (**`2.22×`**) | **`481.6 s`** | **`7.5 /hr`** (**`2.08×`**) | **`10.67 GiB`** (**`-67.9%`**) |

*(Notes: On two-trajectory `IL-2R` runs, warm throughput reflects the single second trajectory; on four-trajectory variable-length `PD-L1` runs, the three warm trajectories have different binder lengths (`63`, `70`, `94` aa) with within-run cycle spreads of `20.4%–36.6%` in `v1.0.3`.)*

### Release-to-Release Nuances (`v1.0.2 → v1.0.3`)

`v1.0.3` focuses on memory-policy calibration, eliminating BFC pool fragmentation via native `cuda_async` pooling, and unlocking 16–24 GB consumer GPUs and 48 GB server capacity (`L40` `896 → 1,280 aa`) while preserving 100% verbatim upstream BindCraft2 math (`loss.py`, `filters.py`, `sequence_optimization.py` untouched). Where `v1.0.3` trades a small constant allocator tax on small server workloads, the tradeoffs are recorded explicitly below:

| Observation (`v1.0.2 → v1.0.3`) | Detail |
| --- | --- |
| **Small `179 aa` warm validation (`cuda_async` per-call overhead)** | `cuda_async` adds a constant `~18–35 ms` per-call pool overhead on short `179 aa` 3-recycle refolds (`+7.8%` to `+18.4%`: `150.5 → 178.1 ms` RTX, `220.2 → 237.6 ms` H100, `308.8 → 332.8 ms` A100, `250.4 → 271.9 ms` L40), dropping to `≤ 2.1%` at `457–617 aa` (and `-2.1%` to `-3.2%` faster on A100 `457–617 aa`). Users prioritizing small-target micro-latency over VRAM headroom can export `XLA_PYTHON_CLIENT_ALLOCATOR=default` before launch. |
| **Server `H100` & `L40` campaign wall times vs. VRAM drop** | All 5 fast-kernel campaigns on **RTX PRO 6000** (`-1.2%` to `-3.0%`) and all 3 campaigns on **A100 PCIe** (`-1.0%` to `-2.9%`) got slightly faster. On **H100** and **L40**, `PD-L1 Fixed` wall time ticked up `+3.0%` (`211.5 → 217.9 s` H100; `250.8 → 258.4 s` L40) and `IL-2R` `+0.7%–+0.9%` in exchange for **`-22.4%` to `-46.6%` lower campaign NVML VRAM** (`H100` varlen `8.72 → 4.66 GiB`, `L40` varlen `8.54 → 4.63 GiB`, `IL-2R` `-22.4%` to `-27.0%`) and **`L40`'s `896 → 1,280 aa` unchunked unlock**. |
| **Supplemental `PD-L1 + scFv` (`RTX PRO 6000`)** | 2nd-trajectory rate moved `27.5 → 25.7 /hr` (`-6.4%`, total wall `+3.9%` vs. `v1.0.2`, still `2.23×` upstream) while NVML peak dropped **`-21.0%`** (`8.79 → 6.95 GiB`, `-58.7%` vs. upstream). |
| **XLA GEMM autotuner basin check (`P0-B` randomized GPU control)** | In a 32-run randomized CUDA 13 single-step parity control on RTX PRO 6000 (`16` `cuda_async` vs. `16` stock `default` BFC, `model_1_ptm` padded gradient cosine), `cuda_async` observed `4/16` autotuner-basin dips vs. `1/16` on `default` BFC (two-sided Fisher `p = 0.333`, `0/5` revert triggers); unmodified `v1.0.2` (`742d454`) on `default` BFC reproduced the identical basin (`0.9124`), and `XLA_FLAGS=--xla_gpu_autotune_level=0` was `4/4` bit-exact across both allocators. |
| **Qualification scope** | `v1.0.3` `cuda_async` defaults were qualified on single-GPU Linux CUDA 13 hosts (`16–96 GB`). CUDA 12, MIG, restricted vGPU, and physical multi-GPU topologies remain unqualified; export `XLA_PYTHON_CLIENT_ALLOCATOR=default` before launch on hosts lacking CUDA stream-ordered memory pools. |

---

## 2. Consumer 16 GB & 24 GB NVIDIA GPUs (`RTX 5080` & `RTX 4090`, `v1.0.3` vs. `v1.0.2`)

![TurboCraft2 v1.0.3 vs. v1.0.2 on physical 16 GB RTX 5080 and 24 GB RTX 4090 consumer GPUs: unchunked step speedups, OOM-to-PASS unlocks up to 640 aa, and 140-round campaign wall-time gains](../.assets/turbocraft2_consumer_gpus_light.svg)

Matched same-GPU CUDA 13 benchmarks (`jax==0.11.2`, `cuequivariance==0.14.0`) compared **`v1.0.2` (`742d454`, `default` BFC)** directly against **`v1.0.3` (`412af84`, `cuda_async`)** on physical consumer **RTX 5080 (`15.92 GiB` usable, driver `580.95.05`, Ryzen 7 7700)** and **RTX 4090 (`23.99 GiB` usable, driver `595.99.02`, EPYC 7532)** cards (`10/10` passing campaign pairs `design_hash`-paired, `7/7` `v1.0.3` cold-vs-reload self-paired, **`0` new OOMs**, **`6` `OOM → PASS` unlocks**; raw JSON in [`benchmarks/ledger/supplemental/consumer_16gb_24gb_v103.json`](https://github.com/cytokineking/TurboCraft2/blob/v1.0.3/benchmarks/ledger/supplemental/consumer_16gb_24gb_v103.json)).

### Per-Step Ladder (`subbatch_size="auto"`, `v1.0.2 → v1.0.3`)

| Consumer GPU | Complex Length (`N`) | Design Step (`grad`: `v1.0.2 → v1.0.3`) | Design `subbatch` & NVML Peak | 3-Rec Refold (`val`: `v1.0.2 → v1.0.3`) | Val `subbatch` & NVML Peak |
| --- | --- | --- | --- | --- | --- |
| **RTX 5080** (`16 GB`) | `179 aa` | `0.31 → 0.31 s` (`1.00×`) | `full → full` · `2.48 → 1.82 GiB` (`-0.66`) | `0.24 → 0.28 s` (`0.87×`) | `full → full` · `1.46 → 1.02 GiB` |
| **RTX 5080** (`16 GB`) | `320 aa` | `0.97 → 0.97 s` (`1.00×`) | `full → full` · `5.48 → 3.51 GiB` (`-1.97`) | `0.74 → 0.78 s` (`0.95×`) | `full → full` · `1.46 → 1.18 GiB` |
| **RTX 5080** (`16 GB`) | **`457 aa`** | `4.56 → 2.80 s` (**`1.63×`**) | **`256 → full`** · `10.48 → 6.79 GiB` (**`-3.69`**) | `3.15 → 2.25 s` (**`1.40×`**) | **`256 → full`** · `2.46 → 1.52 GiB` |
| **RTX 5080** (`16 GB`) | **`480 aa`** | `4.55 → 2.80 s` (**`1.63×`**) | **`256 → full`** · `10.48 → 6.79 GiB` (**`-3.69`**) | `3.14 → 2.24 s` (**`1.40×`**) | **`256 → full`** · `2.46 → 1.52 GiB` |
| **RTX 5080** (`16 GB`) | **`512 aa`** | **`OOM → 3.76 s PASS`** | **`OOM → 256`** · `9.89 GiB` | `3.67 → 2.46 s` (**`1.49×`**) | **`256 → full`** · `4.47 → 1.49 GiB` (**`-2.98`**) |
| **RTX 4090** (`24 GB`) | `179–480 aa` | `1.00×` (`0.34→0.35` … `2.84→2.85 s`) | `full → full` · `-0.66` to **`-3.69 GiB`** (`11.34 → 7.65` at `480`) | `0.86×` (`179`) … `0.98×` (`480`) | `full → full` · `-0.41` to `-0.91 GiB` |
| **RTX 4090** (`24 GB`) | **`544 aa`** | **`OOM → 3.75 s PASS`** | **`OOM → full`** · `9.34 GiB` (**`-9.61`** vs. crash) | `4.18 → 2.83 s` (**`1.48×`**) | **`256 → full`** · `4.43 → 1.58 GiB` (**`-2.85`**) |
| **RTX 4090** (`24 GB`) | **`608 aa`** | **`OOM → 4.87 s PASS`** | **`OOM → full`** · `11.01 GiB` (**`-7.70`** vs. crash) | `5.62 → 3.63 s` (**`1.55×`**) | **`256 → full`** · `4.43 → 1.77 GiB` (**`-2.66`**) |
| **RTX 4090** (`24 GB`) | **`640 aa`** | **`OOM → 5.40 s PASS`** | **`OOM → full`** · `12.18 GiB` (**`-6.67`** vs. crash) | `6.15 → 4.04 s` (**`1.52×`**) | **`256 → full`** · `4.43 → 1.90 GiB` (**`-2.54`**) |

### End-to-End 140-Round Consumer Campaigns (`v1.0.2 → v1.0.3`, Cold & Cached Reload)

| Consumer GPU | Campaign (`140 rounds`) | Cold Wall (`v1.0.2 → v1.0.3`) | Cold 1st Traj (`T1`) | Cold Warm Rate | Cold Peak NVML | Cached Reload (`v1.0.2 → v1.0.3`) |
| --- | --- | --- | --- | --- | --- | --- |
| **RTX 5080** (`16 GB`) | `PD-L1 Fixed` (`179 aa`, 3t) | `186.0 → 172.4 s` (**`1.08×`**) | `100.4 → 84.6 s` (**`1.19×`**) | `85.0 → 83.0 /hr` | `4.51 → 4.14 GiB` | `148.5 → 146.0 s` (`1.02×`, T1 `1.07×`) |
| **RTX 5080** (`16 GB`) | `PD-L1 Varlen` (`[60,100]`, 4t) | `310.9 → 277.5 s` (**`1.12×`**, `-33.4 s`) | `101.7 → 85.1 s` (**`1.20×`**) | `52.0 → 56.6 /hr` (**`+8.8%`**) | `4.53 → 4.53 GiB` | `225.1 → 218.8 s` (`1.03×`, T1 `1.07×`) |
| **RTX 5080** (`16 GB`) | **`IL-2R Receptor`** (`457 aa`, 2t) | **`OOM → 822.6 s PASS`** | **`441.5 s`** | **`9.5 /hr`** | `11.98 → 9.36 GiB` | **`782.7 s`** (`9.5 /hr` · `9.03 GiB`) |
| **RTX 4090** (`24 GB`) | `PD-L1 Fixed` (`179 aa`, 3t) | `283.9 → 246.7 s` (**`1.15×`**, `-37.2 s`) | `188.7 → 148.4 s` (**`1.27×`**) | `77.5 → 75.1 /hr` | `4.48 → 4.17 GiB` | `188.9 → 180.1 s` (`1.05×`, T1 `1.13×`) |
| **RTX 4090** (`24 GB`) | **`PD-L1 Varlen`** (`[60,100]`, 4t) | `507.1 → 397.4 s` (**`1.28×`**, **`-109.7 s`**) | `192.4 → 150.9 s` (**`1.27×`**) | `34.7 → 44.5 /hr` (**`+28.0%`**) | `4.50 → 4.50 GiB` | `293.9 → 261.7 s` (**`1.12×`**, `-32.2 s`) |
| **RTX 4090** (`24 GB`) | `IL-2R Receptor` (`457 aa`, 2t) | `929.3 → 881.4 s` (**`1.05×`**, `-47.8 s`) | `538.2 → 489.2 s` (**`1.10×`**) | `9.3 → 9.2 /hr` | `13.38 → 10.47 GiB` (`-2.91`) | `829.0 → 814.4 s` (`1.02×`, `-3.47 GiB`) |
| **RTX 4090** (`24 GB`) | **`hIL2R_large`** (`544 aa`, 2t) | **`OOM → 1,122.7 s PASS`** | **`608.6 s`** | **`7.0 /hr`** (`full`) | `17.31 → 11.88 GiB` (`-5.43`) | **`1,056.5 s`** (`7.1 /hr` · `10.73 GiB`) |

---

## 3. Antibody (`VHH` & `scFv`) & Hero-GPU Supplemental Campaigns (`RTX PRO 6000`)

![Antibody VHH and scFv paired campaign speedups and peak GPU memory reductions on RTX PRO 6000](../.assets/turbocraft2_antibody_light.svg)

All three antibody rows below come strictly from the paired supplemental antibody ledger ([`benchmarks/ledger/supplemental/antibody_rtx_pro_6000.json`](https://github.com/cytokineking/TurboCraft2/blob/v1.1.1/benchmarks/ledger/supplemental/antibody_rtx_pro_6000.json)): `b972681` and `v1.0.1` were measured together on the same RTX PRO 6000 hardware class, and `v1.0.2`, `v1.0.3`, and `v1.1.1` ran on Split-Canary-qualified RTX PRO 6000 hosts with 3/3 verified 1:1 `design_hash` pairing (the primary `v1.1.1` RTX PRO 6000 ledger also recorded an independent `pdl1_vhh` run at `109.8 s` T1 / `169.1 s` wall / `62.6 /hr` (`3.31×`) / `5.11 GiB`). Validation runs two multimer checkpoints on both the target-bound complex and binder-alone states. Because each antibody launch runs two trajectories, the warm rate reflects the second trajectory (`PD-L1 + VHH` full two-trajectory throughput is `41.8 /hr` supplemental / `42.6 /hr` primary, up from `14.2 /hr` upstream).

| Supplemental Case (`140 rounds`, RTX PRO 6000) | `b972681` | `v1.0.2` | `v1.0.3` | **`v1.1.1`** | Key Takeaway (`v1.1.1` vs. `b972681`) |
| --- | --- | --- | --- | --- | --- |
| **`PD-L1 + VHH`** (`242/244 aa`, 2t, `sc=4`) | 1st `311.8 s` · Wall `505.5 s` · 2nd `18.9 /hr` · `8.83 GiB` | 1st `121.6 s` · Wall `186.6 s` · 2nd `57.0 /hr` · `5.42 GiB` | 1st `122.9 s` · Wall `187.3 s` · 2nd `57.4 /hr` · `5.10 GiB` | **1st `112.6 s` (`2.77×`) · Wall `172.2 s` (`2.94×`) · 2nd `62.3 /hr` (`3.30×`) · `5.10 GiB`** | **`2.94×` wall & `3.30×` 2nd-traj rate** (`-8.1%` wall vs. `v1.0.3`) & **`-42%` peak memory** |
| **`PD-L1 + scFv`** (`338/342 aa`, 2-chain H+L, 2t, `sc=4`) | 1st `449.4 s` · Wall `757.1 s` · 2nd `11.8 /hr` · `16.82 GiB` | 1st `193.5 s` · Wall `326.8 s` · 2nd `27.5 /hr` · `8.79 GiB` | 1st `197.3 s` · Wall `339.5 s` · 2nd `25.7 /hr` · `6.95 GiB` | **1st `186.0 s` (`2.42×`) · Wall `323.2 s` (`2.34×`) · 2nd `26.6 /hr` (`2.25×`) · `6.92 GiB`** | **`2.34×` wall & `2.25×` 2nd-traj speedup** (`-4.8%` vs. `v1.0.3`) & **`-59%` peak memory** |
| **`IL-2R + VHH`** (`514/516 aa`, receptor+VHH, 2t, `sc=4`) | 1st `719.7 s` · Wall `1,375.2 s` · 2nd `5.5 /hr` · `21.64 GiB` | 1st `326.4 s` · Wall `603.2 s` · 2nd `13.1 /hr` · `13.84 GiB` | 1st `331.8 s` · Wall `609.8 s` · 2nd `13.0 /hr` · `11.74 GiB` | **1st `321.2 s` (`2.24×`) · Wall `595.5 s` (`2.31×`) · 2nd `13.2 /hr` (`2.40×`) · `11.73 GiB`** | **`2.31×` wall & `2.40×` 2nd-traj rate** (`-2.4%` vs. `v1.0.3`) & **`-46%` peak memory** |
| **`PD-L1 Default Workers`** (`workers_per_gpu="auto"`, 6t, `sc=2`) | `436.0 s` wall (`6` workers) · `49.5 /hr` · `37.17 GiB` | `233.8 s` wall (`1` worker, `1.87×`) · `92.4 /hr` · `4.79 GiB` | `229.8 s` wall (`1` worker, `1.90×`) · `94.0 /hr` · `4.48 GiB` | **`216.6 s` wall (`1` worker, `2.01×`) · `99.7 /hr` · `4.42 GiB`** | Single-worker `v1.1.1` beats upstream's 6-worker default by **`2.01×`** at **`88.1%` (`8.4×`) lower peak memory** |
| **`PD-L1 Fallback Check`** (`fast_kernels=false`, 1t, `sc=2`) | *(Not matched — `pdl1_fixed` uses 3t, `sc=10`)* | 1st `246.2 s` · `8.79 GiB` | 1st `250.7 s` · `4.79 GiB` | **1st `238.7 s` · `4.75 GiB`** | Functional fallback verification (`design_hash` match; `cuda_async` cuts fallback NVML `-46.0%`) |

---

## 4. Startup, Persistent Cache & `turbocraft2 warmup`

![Launch-to-exit wall-clock cold-start and warm-cache breakdown on RTX PRO 6000](../.assets/turbocraft2_cold_breakdown_light.svg)

`turbocraft2 warmup <settings.json>` pre-compiles a campaign's design, ProteinMPNN, and validation executables into JAX's persistent on-disk cache. In **`v1.1.1`**, one-time `warmup` completes in **`75.7–109.5 s`** (**`20%–31%`** faster than `v1.0.1`'s `104.7–136.8 s`, at `3.2–3.4 GiB` NVML peak).

Because JAX's persistent disk cache also accelerates repeat launches on upstream `b972681`, the table below keeps the two repeat-launch paths separate:
- **Run B (repeat launch after a previous design):** `v1.1.1` finishes its first trajectory in **`49.5–89.8 s`** (**`1.67×–1.82×`** vs. cached upstream).
- **Run C (repeat launch after explicit `turbocraft2 warmup`, excluding upfront warmup cost):** `v1.1.1` finishes its first trajectory in **`52.8–94.4 s`** (**`1.64×–1.71×`** vs. cached upstream).

Across every Run B and Run C invocation, monitoring confirmed a **net change of `0` cache files `≥ 1 MiB`** (`425–427` cache hits in Run B; `372` cache hits and `55` small misses in Run C, vs. `718` hits in cached upstream).

| GPU SKU (`PD-L1 Fixed`, 1-Traj Subprocess) | `b972681` Empty Cache | `b972681` Repeat (Run B) | **`v1.1.1` Repeat After Design (Run B)** | Run B vs. Cached `b972681` | One-Time `v1.1.1` `warmup` | **`v1.1.1` After `warmup` (Run C, excl. warmup)** |
| --- | --- | --- | --- | --- | --- | --- |
| **RTX PRO 6000** | `257.9 s` | `90.1 s` (`718` hits) | **`49.5 s`** (`425` hits) | **`1.82×`** | **`75.7 s`** | **`52.8 s`** (`372` hits · **`1.71×`** vs. cached) |
| **H100 80GB PCIe** | `268.4 s` | `121.1 s` (`718` hits) | **`71.6 s`** (`427` hits) | **`1.69×`** | **`81.0 s`** | **`73.9 s`** (`372` hits · **`1.64×`** vs. cached) |
| **A100 80GB PCIe** | `285.7 s` | `142.4 s` (`718` hits) | **`85.4 s`** (`427` hits) | **`1.67×`** | **`81.6 s`** | **`86.9 s`** (`372` hits · **`1.64×`** vs. cached) |
| **L40 48GB** | `353.2 s` | `159.1 s` (`718` hits) | **`89.8 s`** (`427` hits) | **`1.77×`** | **`109.5 s`** | **`94.4 s`** (`372` hits · **`1.69×`** vs. cached) |

---

## 5. Largest Tested Unchunked Complexes (Single Design Step)

![Unchunked memory scaling and tested size frontier across RTX PRO 6000, H100 PCIe, A100 PCIe, and L40 48GB](../.assets/turbocraft2_capacity_light.svg)

To measure physical single-step headroom without attention chunking, Tier 3 probes one forced-unchunked design gradient step (`subbatch_size=None`, `model_1_multimer_v3`) across total complex lengths `N ∈ {179, 457, 617, 768, 896, 1024, 1152, 1280}` (target + binder residues). Note that `1,280 aa` was the highest rung tested across all four server cards (passing rungs establish a lower bound; unattempted higher rungs were not measured).

- **`L40 48GB` jumped `896 → 1,280 aa` (`+384 aa` / `+42.9%` vs. `v1.0.2`, `+107%` vs. upstream's `617 aa`):** Eliminating BFC pool bloat via `cuda_async` unlocked `1,024 aa` (`28.72 GiB` NVML), `1,152 aa` (`35.07 GiB`), and **`1,280 aa`** (`42.56 GiB` JAX / `43.93 GiB` NVML, `36.35 s/step`) inside `44.99 GiB` usable VRAM with zero OOMs.
- **20.1%–50.9% lower NVML process peak across every server capacity rung:** At `1,280 aa`, process peak drops `71.99 → 43.36 GiB` (**`-39.8%`**) on RTX PRO 6000, `60.06 → 43.27 GiB` (**`-28.0%`**) on H100, and `59.91 → 40.73 GiB` (**`-32.0%`**) on A100 (`30.77 s/step`, `-4.2%` faster than `v1.0.2`).
- **`RTX PRO 6000` runs `1,280 aa` at `13.23 s/step`** (`42.56 GiB` JAX / `43.36 GiB` NVML) — faster than upstream `b972681` ran `896 aa` (`14.89 s/step` at `41.09 GiB` JAX / `72.96 GiB` NVML).

| GPU SKU (Usable VRAM) | Release | `N=617` | `N=768` | `N=896` | `N=1024` | `N=1152` | `N=1280` | Longest Tested OK (Step Time · Process Peak) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **RTX PRO 6000** (`95.59 GiB`) | `b972681` | `18.10` | `28.07` | `41.09` | **OOM** (`64.7 GiB` req) | — | — | `896 aa` (`14.89 s` · `72.96 GiB`) |
| **RTX PRO 6000** (`95.59 GiB`) | `v1.0.1` | `11.00` | `15.63` | `21.11` | `27.42` | `34.57` | `42.55` | `1,280 aa*` (`18.60 s` · `72.01 GiB`) |
| **RTX PRO 6000** (`95.59 GiB`) | `v1.0.2` | `10.98` | `15.61` | `21.10` | `27.42` | `34.58` | `42.59` | `1,280 aa*` (`13.24 s` · `71.99 GiB`) |
| **RTX PRO 6000** (`95.59 GiB`) | **`v1.0.3`** | `10.95` | `15.59` | `21.07` | **`27.39`** | **`34.56`** | **`42.56`** | **`1,280 aa*`** (**`13.23 s`** · **`43.36 GiB`**) |
| **H100 80GB PCIe** (`79.65 GiB`) | `b972681` | `18.41` | `28.51` | `41.69` | **OOM** (`68.0 GiB` req) | — | — | `896 aa` (`13.60 s` · `70.50 GiB`) |
| **H100 80GB PCIe** (`79.65 GiB`) | `v1.0.1` | `11.08` | `15.76` | `21.27` | `27.64` | `34.84` | `42.90` | `1,280 aa*` (`27.72 s` · `60.06 GiB`) |
| **H100 80GB PCIe** (`79.65 GiB`) | `v1.0.2` | `10.98` | `15.63` | `21.11` | `27.44` | `34.60` | `42.59` | `1,280 aa*` (`22.90 s` · `60.06 GiB`) |
| **H100 80GB PCIe** (`79.65 GiB`) | **`v1.0.3`** | `10.95` | `15.60` | `21.09` | **`27.41`** | **`34.58`** | **`42.56`** | **`1,280 aa*`** (**`22.95 s`** · **`43.27 GiB`**) |
| **A100 80GB PCIe** (`80.00 GiB`) | `b972681` | `18.68` | `28.91` | `42.24` | **OOM** (`60.8 GiB` req) | — | — | `896 aa` (`20.72 s` · `60.41 GiB`) |
| **A100 80GB PCIe** (`80.00 GiB`) | `v1.0.1` | `11.39` | `16.20` | `21.88` | `28.42` | `35.84` | Guard refusal | `1,152 aa` (`26.56 s` · `59.91 GiB`) |
| **A100 80GB PCIe** (`80.00 GiB`) | `v1.0.2` | `10.35` | `14.74` | `19.91` | `25.89` | `32.67` | `40.24` | `1,280 aa*` (`32.11 s` · `59.91 GiB`) |
| **A100 80GB PCIe** (`80.00 GiB`) | **`v1.0.3`** | `10.33` | `14.71` | `19.88` | **`25.86`** | **`32.64`** | **`40.21`** | **`1,280 aa*`** (**`30.77 s`** · **`40.73 GiB`**) |
| **L40 48GB** (`44.99 GiB`) | `b972681` | `18.79` | **OOM** (`30.8 GiB` req) | — | — | — | — | `617 aa` (`14.26 s` · `34.46 GiB`) |
| **L40 48GB** (`44.99 GiB`) | `v1.0.1` | `11.50` | `16.38` | Graph err* | Guard refusal | — | — | `768 aa` (`12.38 s` · `20.49 GiB`) |
| **L40 48GB** (`44.99 GiB`) | `v1.0.2` | `10.94` | `15.59` | `21.06` | Guard refusal | — | — | `896 aa` (`14.64 s` · `33.78 GiB`) |
| **L40 48GB** (`44.99 GiB`) | **`v1.0.3`** | `10.91` | **`15.56`** | **`21.03`** | **`27.35`** | **`33.57`** | **`42.56`** | **`1,280 aa*`** (**`36.35 s`** · **`43.93 GiB`**) |

*Values in the `N=617..1280` columns are JAX allocator peak (`GiB`); the rightmost column lists warm single-step time and sampled process peak (`NVML`). In `v1.1.1`, default `subbatch_size="auto"` now runs unchunked (`auto_unchunked_eligible=true`) up to **`896–960 aa`** on 48 GB GPUs (`L40/L40S`), **`1,024 aa`** on 80 GB GPUs (`A100/H100`), and **`1,280 aa`** on 96 GB GPUs (`RTX PRO 6000`).*

---

## 6. Per-Step AlphaFold 2 Microbenchmarks & First-Use Compile Overhead (Tier 1)

![Per-step AlphaFold 2 warm design, warm candidate refold, and first-use validation compile speedups across RTX PRO 6000, H100, A100, and L40](../.assets/turbocraft2_cuda_scaling_light.svg)

Isolated subprocess probes measure one warm design step (`model_1_multimer_v3`, 1 recycle, `dropout=False`), one warm candidate refold (`model_4_multimer_v3`, 3 recycles), and estimated first-use compile overhead (`cold first call − warm median`). Since `v1.0.2`, `pad_design_chains` pads total complex length to a multiple of `32` (`192 / 480 / 640` for `179 / 457 / 617 aa` inputs, whereas earlier releases padded the binder chain separately to `179 / 483 / 643`; validation uses `192 / 480 / 640` across all versions). Across all four server NVIDIA GPUs, `v1.1.1` accelerates warm design steps **`1.50×–2.40×`**, warm 3-recycle refolds **`1.63×–2.31×`**, first-use design compile **`1.38×–1.98×`**, and first-use 3-recycle validation compile **`3.56×–4.28×`**, while lowering design-step JAX peak **`19%–45%`**:

| GPU SKU | Complex Size (`N`) | Warm Design Step (`b972681 → v1.1.1`) | Design Compile Est. (`b972681 → v1.1.1`) | Warm 3-Rec Refold (`b972681 → v1.1.1`) | Val Compile Est. (`b972681 → v1.1.1`) | Design Step JAX Peak |
| --- | --- | --- | --- | --- | --- | --- |
| **RTX PRO 6000** | Small (`179 aa`) | `348.5 → 203.6 ms` (**`1.71×`**) | `50.1 → 29.1 s` (**`1.72×`**) | `314.4 → 160.5 ms` (**`1.96×`**) | `48.6 → 12.9 s` (**`3.76×`**) | `1.62 → 1.32 GiB` (`-19%`) |
| **RTX PRO 6000** | Medium (`457 aa`) | `3,337.7 → 1,402.8 ms` (**`2.38×`**) | `55.0 → 30.9 s` (**`1.78×`**) | `2,109.7 → 1,040.6 ms` (**`2.03×`**) | `52.7 → 13.4 s` (**`3.93×`**) | `9.54 → 6.30 GiB` (`-34%`) |
| **RTX PRO 6000** | Large (`617 aa`) | `6,561.9 → 2,735.7 ms` (**`2.40×`**) | `62.0 → 31.3 s` (**`1.98×`**) | `4,836.9 → 2,093.5 ms` (**`2.31×`**) | `56.7 → 13.2 s` (**`4.28×`**) | `18.10 → 10.95 GiB` (`-39%`) |
| **H100 80GB PCIe** | Small (`179 aa`) | `431.8 → 287.5 ms` (**`1.50×`**) | `49.7 → 31.3 s` (**`1.59×`**) | `390.3 → 216.6 ms` (**`1.80×`**) | `47.3 → 13.1 s` (**`3.61×`**) | `1.62 → 1.32 GiB` (`-19%`) |
| **H100 80GB PCIe** | Medium (`457 aa`) | `3,150.7 → 2,003.7 ms` (**`1.57×`**) | `54.3 → 30.4 s` (**`1.79×`**) | `2,325.1 → 1,425.1 ms` (**`1.63×`**) | `49.8 → 13.1 s` (**`3.80×`**) | `9.43 → 6.31 GiB` (`-33%`) |
| **H100 80GB PCIe** | Large (`617 aa`) | `5,926.6 → 3,741.9 ms` (**`1.58×`**) | `56.0 → 31.3 s` (**`1.79×`**) | `5,144.4 → 2,656.5 ms` (**`1.94×`**) | `53.0 → 13.4 s` (**`3.96×`**) | `18.41 → 10.95 GiB` (`-41%`) |
| **A100 80GB PCIe** | Small (`179 aa`) | `595.7 → 387.8 ms` (**`1.54×`**) | `46.2 → 33.5 s` (**`1.38×`**) | `515.1 → 304.8 ms` (**`1.69×`**) | `46.8 → 12.8 s` (**`3.67×`**) | `1.62 → 1.31 GiB` (`-19%`) |
| **A100 80GB PCIe** | Medium (`457 aa`) | `5,204.7 → 2,585.2 ms` (**`2.01×`**) | `50.7 → 33.2 s` (**`1.53×`**) | `3,465.0 → 1,895.7 ms` (**`1.83×`**) | `50.5 → 13.0 s` (**`3.90×`**) | `9.76 → 6.03 GiB` (`-38%`) |
| **A100 80GB PCIe** | Large (`617 aa`) | `9,291.6 → 4,837.2 ms` (**`1.92×`**) | `56.9 → 34.1 s` (**`1.67×`**) | `7,508.6 → 3,482.6 ms` (**`2.16×`**) | `55.0 → 13.2 s` (**`4.16×`**) | `18.68 → 10.33 GiB` (`-45%`) |
| **L40 48GB** | Small (`179 aa`) | `588.1 → 350.5 ms` (**`1.68×`**) | `63.9 → 40.1 s` (**`1.59×`**) | `538.3 → 241.7 ms` (**`2.23×`**) | `58.3 → 16.4 s` (**`3.56×`**) | `1.62 → 1.31 GiB` (`-19%`) |
| **L40 48GB** | Medium (`457 aa`) | `7,388.5 → 3,502.4 ms` (**`2.11×`**) | `69.6 → 42.6 s` (**`1.63×`**) | `5,325.3 → 2,652.6 ms` (**`2.01×`**) | `66.4 → 18.3 s` (**`3.63×`**) | `9.76 → 6.30 GiB` (`-35%`) |
| **L40 48GB** | Large (`617 aa`) | `14,271.5 → 6,762.6 ms` (**`2.11×`**) | `77.6 → 42.3 s` (**`1.83×`**) | `10,968.5 → 5,193.8 ms` (**`2.11×`**) | `72.4 → 18.4 s` (**`3.93×`**) | `18.79 → 10.91 GiB` (`-42%`) |

---

## 7. Apple Silicon M5 Max Metal (`128 GB Unified`, `v1.0.1` Ledger)

Because `v1.0.2–v1.0.3` changes target NVIDIA CUDA, Apple Silicon numbers below come from the `v1.0.1` Metal Epoch-1 ledger (`metal-jax0.11.2-metaljax0.11.9-e1`, `metaljax==0.11.9+fbc4`), comparing `fast_kernels=true` (M5 NAX Flash Triangle Attention + 1-dispatch Metal LayerNorm + PG4 TriMul + Metal Threefry + `unchunked_max_len=1024`) against matched same-commit `fast_kernels=false` portable Metal (`unchunked_max_len=384`; Metal compatibility helpers remain active in both arms).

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

## 8. Methodology, Implementation Notes & Historical Studies

### Frozen Stack-Epoch Standard & Split-Canary Host Qualification

All official benchmarks are executed by [`benchmarks/suite.py`](https://github.com/cytokineking/TurboCraft2/blob/v1.1.1/benchmarks/suite.py), persisted as raw JSON provenance under [`benchmarks/ledger/`](https://github.com/cytokineking/TurboCraft2/tree/v1.1.1/benchmarks/ledger), and rendered directly to SVG by [`benchmarks/plot.py`](https://github.com/cytokineking/TurboCraft2/blob/v1.1.1/benchmarks/plot.py):

- **Locked CUDA 13 Runtime Stack (`cuda13-jax0.11.2-cueq0.14.0-e1`):** One non-editable, dependencies-only Python 3.12 virtualenv shared across detached git worktrees (`b972681`, `v1.0.0`, `v1.0.1`, `v1.0.2`, `v1.0.3`, `v1.1.1`), enforcing exact versions `jax==0.11.2`, `jaxlib==0.11.2`, `jax-cuda13-plugin==0.11.2`, `jax-cuda13-pjrt==0.11.2`, `cuequivariance==0.14.0`, `cuequivariance-jax==0.14.0`, `cuequivariance-ops-cu13==0.14.0`, and `cuequivariance-ops-jax-cu13==0.14.0` on NVIDIA R580+ CUDA 13 drivers.
- **4-Cache Hermetic Isolation:** Every cold invocation runs inside a fresh temporary isolation root pinning separate `XDG_CACHE_HOME`, `JAX_COMPILATION_CACHE_DIR`, `TRITON_CACHE_DIR`, and `CUDA_CACHE_PATH` directories and stripping `BC2_*`, `JAX_*`, `XLA_FLAGS`, `PYTHONOPTIMIZE`, and editable import finders.
- **Operational Timing Definitions:** "First trajectory" (`ttfd_s`) is measured on a monotonic wall clock from subprocess launch to the trajectory-2 header marker (or campaign-done marker on 1-trajectory runs). "Warm throughput" averages the remaining cycles (`T2..TN`). Campaign peak GPU memory is sampled externally at 50 ms intervals across the process tree via `pynvml`; capacity curves report JAX allocator peak alongside sampled process peak. On `H100 PCIe`, the SKU bucket filename contains `300w` from the initial classification bucket while hardware telemetry recorded `310 W` default and `350 W` active power limit identically across all arms.
- **Split-Canary Host Qualification:** Each single-arm host ran a 6-metric Canary probe against the frozen `v1.0.0` (`2ddb1e2`) anchor (`small_179` grad/val + `medium_457` grad, GPU latency & compile time; `GREEN` within `|ln ratio| ≤ 0.03` GPU / `≤ 0.05` compile, `AMBER` within `|ln ratio| ≤ 0.08` GPU (`-7.7%` to `+8.3%`) / `≤ 0.15` compile (`-13.9%` to `+16.2%`), `RED` abort beyond):
  - **`v1.1.1` (Single-Arm Split-Canary):** `A100 PCIe` qualified **6/6 `GREEN`** (`0.9947×–1.0064×` GPU; `1.0110×–1.0475×` compile). `H100 PCIe` (`5/6` GREEN: `3/3` GPU `0.9796×–1.0112×`, one compile `0.9295× [faster]`), `RTX PRO 6000` (`4/6` GREEN: `0.9569× [faster] / 1.0021× / 1.0030×` GPU; `1.0039×–1.0777×` compile), and `L40 48GB` (`3/3` GPU GREEN `0.9934×–1.0284×`; `1.0736×–1.1439×` compile) qualified `AMBER`.
  - **`v1.0.3` (Single-Arm Split-Canary):** `L40 48GB` (ECC enabled, `44.99 GiB` usable) qualified **6/6 `GREEN`** (`1.0130× / 1.0108× / 0.9966×` GPU; `1.0170× / 0.9693× / 1.0462×` compile). `RTX PRO 6000` (`5/6` GREEN: `0.9486× [faster] / 0.9941× / 0.9931×` GPU; `1.0024×–1.0394×` compile), `H100 PCIe` (`5/6` GREEN: `1.0125× / 1.0023× / 1.0123×` GPU; `0.9375× [faster] / 1.0339× / 1.0124×` compile), and `A100 PCIe` (`300 W` Threadripper PRO 5955WX, `4/6` GREEN: `0.9957× / 0.9938× / 0.9980×` GPU within `0.6%`; `1.0148×–1.1231×` compile) qualified `AMBER`.
  - **`v1.0.2` (Single-Arm Split-Canary):** All four NVIDIA GPUs qualified `AMBER` overall with 12/12 GPU latency probes `GREEN` (`≤ 2.5%` max drift) and one compile probe in the AMBER band per card (`0.9425×–1.0919×`).
  - **`v1.0.1`:** `RTX PRO 6000`, `A100 PCIe`, and `L40` paired `v1.0.0`/`v1.0.1` on the same host (retrospective GPU ratios `0.9853×–1.0070×`); `H100 PCIe` gated `AMBER` (`1.0035×–1.0350×` GPU, `0.9061×` small grad compile).
- **140-Round Integrity & Derived Metadata Note:** Every campaign verifies `1_Trajectories/<design>/losses.csv` (`50 screen / 25 refine / 45 anneal / 5 harden / 15 mutate`, strict `1..N` integer round indices), exact `2_Refolded/!_Refolded.csv` candidate counts, and ordered `design_hash` sequences across versions. Note that the stored `v1.0.2` JSONs recorded derived `grad_padded_len` and `auto_unchunked_eligible` metadata using the pre-`v1.0.2` binder-only formula (`179 / 483 / 643 / 771 / 1027`), whereas `v1.0.3` JSONs record the exact complex-aligned padded lengths (`192 / 480 / 640 / 768 / 1024`).

### What Each Release Changed (Implementation Summary)

- **`v1.0.0`:** Core NVIDIA CUDA fused-kernel acceleration (`cuEquivariance` Flash Triangle Attention, PG4 Triangle Multiplication, compiled inner loops) and `workers_per_gpu="auto"` defaulting to `1` when `fast_kernels=true`.
- **`v1.0.1`:** Rolled-recycle `jax.lax.scan` on CUDA validation (`num_recycle >= 2`; design gradient path keeps `scan_recycles=False`), background validation precompilation, fixed-batch `jax.vmap` ProteinMPNN sampling, asynchronous gradient steps, and `turbocraft2 warmup`.
- **`v1.0.2` (NVIDIA CUDA):**
  - **Fused Pallas Triton BF16 LayerNorm (`bindcraft/_pallas_cuda.py`):** Single-pass FP32 centered-variance forward kernel for power-of-2 channel widths (`64 / 128 / 256 / 512`), saving `(mean, rstd)` on differentiable calls, paired with a Pallas Triton `dx` backward kernel and split pure-JAX FP32 parameter reductions (`dscale`/`doffset`) that XLA dead-code-eliminates when differentiating sequence inputs only. Controlled via **`BC2_CUDA_LN_IMPL=pallas|stock`** (default `pallas`).
  - **Complex-Aligned Padding & Layout (`bindcraft/af2.py`, `bindcraft/_accel_cuda.py`):** `pad_design_chains` aligns total complex length to `length_bucket_size` (`32`), improving `N % 8` alignment for `cuEquivariance` Flash Triangle Attention and sharing buckets across variable binder lengths.
  - **No-Remat Intermediate Recycles (`bindcraft/af2.py`):** Disables checkpoint rematerialization (`effective_remat = False`) on no-grad intermediate recycle passes (`intermediate_recycle=True`) while keeping outer Evoformer checkpointing on the final gradient pass.
  - **Dead-Dropout Bypass & Post-Transpose TriMul Bias:** Statically skips inactive `ThreeFry` dropout RNG when dropout is disabled, and folds PG4 TriMul bias after transpose.
  - **State-Cascaded Early-Exit Validation (`bindcraft/MPNN_stage.py`):** Under multi-state production filters, evaluates the primary state first and exits early when mandatory filters or provable ensemble bounds fail before folding secondary states (inactive under relaxed benchmark filters).
  - **TriMul & GEMM defaults kept from prior engineering ablations:** `--xla_gpu_enable_triton_gemm=false` remains default; PG4 TriMul remains default (`BC2_CUDA_TRI_MUL_IMPL=pg4`, with `cueq` and validation-only `val_cueq` available as opt-ins).
- **`v1.0.3` (NVIDIA CUDA — Memory Policy, `cuda_async` Pooling & Consumer GPU Unlocks):**
  - **100% Upstream BindCraft2 Math Preserved:** Zero edits to `bindcraft/loss.py`, `bindcraft/filters.py`, `bindcraft/sequence_optimization.py`, `bindcraft/trajectory.py`, or `bindcraft/design_workers.py`. The entire `bindcraft/` diff vs. `v1.0.2` is restricted to 5 runtime/memory/scheduling modules (`__init__.py`, `_accel_cuda.py`, `af/alphafold/model/mapping.py`, `af2.py`, `campaign.py`).
  - **Native `cuda_async` Pooling & Lazy Release Threshold (`bindcraft/__init__.py`, `bindcraft/_accel_cuda.py`):** Defaults native Linux NVIDIA CUDA hosts to `XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async` alongside `XLA_PYTHON_CLIENT_PREALLOCATE=false`, eliminating BFC multi-region fragmentation and pool bloat (`-20%` to `-57%` NVML across capacity rungs and campaigns, unlocking `1,280 aa` on `L40 48GB`). Inside AF2 workers, lazily raises `CU_MEMPOOL_ATTR_RELEASE_THRESHOLD` to the worker's safe VRAM budget (disable via `BC2_CUDA_ASYNC_RELEASE_THRESHOLD=0`) while keeping parent launchers near `0.4 GiB` and respecting co-tenant VRAM. Export `XLA_PYTHON_CLIENT_ALLOCATOR=default` before launch to opt out on restricted vGPU/MIG/pre-R460 hosts.
  - **Recalibrated Unchunked Tiers & `predict()` OOM Ladder (`bindcraft/_accel_cuda.py`, `bindcraft/af2.py`):** Splits design (`CUDA_UNCHUNKED_TIERS_GIB`: `480 aa` at `11.25 GiB`, `640 aa` at `17.0 GiB`, `768 aa` at `22.0 GiB`, `1,024 aa` at `42.0 GiB`) and inference (`CUDA_INFERENCE_UNCHUNKED_TIERS_GIB`: `512 aa` at `8.0 GiB`, `640 aa` at `10.5 GiB`, `768 aa` at `14.5 GiB`, `1,024 aa` at `22.0 GiB`) tiers so 16–24 GB consumer GPUs and 48–80 GB server GPUs run unchunked when physical VRAM fits, backed by `predict()`'s OOM fallback ladder (`full → 256 → 128 → 64`) and thread-safe learned-subbatch reconciliation.
  - **Self-Attention Subbatch Aliasing Fix (`bindcraft/af/alphafold/model/mapping.py`):** Preserves `q_data is m_data` object identity when `sharded_apply` slices identical self-attention inputs so subbatched paths dispatch identically to full paths.
  - **Tiered Background Compilation & Bucket Deduplication (`bindcraft/campaign.py`):** Lowers the background-compile VRAM gate below `18 GiB` in size-tiered steps (`≥ 11.5 GiB` for `≤ 320 aa` validation warmup, `≥ 16.0 GiB` for `≤ 320 aa` next-bucket and `≤ 640 aa` validation warmup, `≥ 28.0 GiB` for `> 320 aa` next-bucket, `≥ 40.0 GiB` for `> 640 aa`) and deduplicates padded binder-length buckets across variable-length trajectories, cutting cold campaign wall time by up to `109.7 s` (`1.28×`) on 24 GB GPUs and `33.4 s` (`1.12×`) on 16 GB GPUs.
  - **Batched `jax.vmap` Trajectory Moonshot (Investigated & Closed NO-GO):** Evaluated single-process `B=2` / `B=4` `jax.vmap(sequence_gradients)` on RTX PRO 6000 and 24–48 GB VRAM budgets (`0.80×–1.00×` aggregate throughput because single-trajectory fused kernels already saturate GPU compute) and explicitly declined to ship it.
- **`v1.1.0` (Native Mol-1 Co-Folding Validation & Ranking):** Added orthogonal Mol-1 validation (`--mol1`, `turbocraft2 mol1-rank`) via native `cf-af3` (`colabfold-cuda` / `colabfold-metal`) with cached target-only MSAs, modality-aware templates, and a `2.5 Å` pose-RMSD gate (AF2 design/validation kernels unchanged from `v1.0.3`).
- **`v1.1.1` (Pipeline Latency, Scoring JITs, Background MPNN & Higher Unchunked Tiers):**
  - **Cached prediction fast-path (`bindcraft/af2.py`):** Short-circuits `resolve_subbatch_size()` at `<= 384 aa` and caches per-shape defaults in `predict()`, eliminating repeated synchronous `nvidia-smi` subprocess queries under `cuda_async` (`−93%` calls on `PD-L1`, cutting `179 aa` validation latency `8%–11%` across all four server GPUs).
  - **Isolated scoring & gather JITs (`bindcraft/filters.py`, `bindcraft/af2.py`, `bindcraft/MPNN_stage.py`):** Jitted `anchored_interface_tm_scores` / `_interface_pdae_summary` (removing intermediate device sync), jitted `_LazyMetricsDict._gather_1d/_gather_2d`, and restricted `best_reachable_ensemble` to active bounded filters (`−212` cold compiles on variable-length `PD-L1`, `0.0` real-AF2 diff, leaving `loss.py` and `sequence_optimization.py` untouched).
  - **Pure-abstract background ProteinMPNN precompilation (`bindcraft/proteinmpnn.py`, `bindcraft/campaign.py`):** Compiles existing 32-aa MPNN signatures via `jax.ShapeDtypeStruct` + `.lower().compile()` in the background scheduler without mutating RNG keys or changing seeded decoding order (including LRU-eviction re-queue and fully-held peptide padding alignment).
  - **Higher auto-unchunked VRAM tiers & complex-aligned worker buckets (`bindcraft/_accel_cuda.py`, `bindcraft/design_workers.py`):** Qualified `(32.0, 896)`, `(33.5, 960)`, and `(64.0, 1280)` grad tiers plus `(64.0, 1280)` inference tier in full resident campaigns (`48 GB L40S` `896/960 aa`: `−11% to −12%` wall, `−6.8 to −7.6 GiB` NVML; `96 GB RTX PRO 6000` `1,280 aa`: `−14%` wall, `−12.8 GiB` NVML, `0` fallbacks), and aligned multi-worker length partitioning to complex length.
  - **Pallas LN & PG4 TriMul kernel audit:** Verified both shipped defaults win warm `grad` (`−3.3% to −9.9%`), warm `val` (`−6.1% to −10.4%`), and cold compile (`−36% to −41%`) on TC2's 32-aligned padded shapes (`192/480/640`) with `0.988–0.996` 48-layer Evoformer `grad_cos` vs. FP32, so both remain enabled.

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

Accordingly, `workers_per_gpu="auto"` defaults to **`1`** when `fast_kernels=true` (`7` when `fast_kernels=false`), delivering **`99.7 traj/hr` at `4.42 GiB`** (`v1.1.1`) vs. upstream 6-worker's **`49.5 traj/hr` at `37.17 GiB`** on the paired `PD-L1` default-worker benchmark in Section 3.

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

### Automated Verification Coverage (`v1.1.1`)

- **All 4 Server NVIDIA CUDA 13 GPUs (`RTX PRO 6000`, `H100 PCIe`, `A100 PCIe`, `L40 48GB`):** `bindcraft.selfcheck.report('cuda13', shipped_only=True, check_backend=True)` PASS, `--qualify-cuda` (cuEq attention + default PG4 selftest) PASS, and `100%` 1:1 `design_hash` pairing (`4/4` Hero + `3/3` Antibody + `3/3` per card) recorded in every canonical `v1.1.1` ledger JSON.
- **Physical Consumer 16 GB (`RTX 5080`) & 24 GB (`RTX 4090`) GPUs (`v1.0.3`):** `10/10` passing campaign pairs `design_hash`-paired, `7/7` cold-vs-reload self-paired, `0` new OOMs, and `6` `OOM → PASS` unlocks recorded in [`benchmarks/ledger/supplemental/consumer_16gb_24gb_v103.json`](https://github.com/cytokineking/TurboCraft2/blob/v1.1.1/benchmarks/ledger/supplemental/consumer_16gb_24gb_v103.json).
- **Automated Test Suites (`v1.1.1`):** `363 passed, 21 skipped, 0 failed` (`JAX_PLATFORMS=cpu pytest`), and `94 passed, 0 failed` live in-process CUDA 13 pytest on RTX PRO 6000 (`native cuda_async`).

---

## 9. Reproducing Benchmarks & Switching Kernels

### Reproducing the Official Epoch-Ledger Suite

To preserve Split-Canary host qualification and 1:1 `design_hash` pairing in a scratch directory, copy the frozen `b972681` and `v1.0.0` reference ledgers into the scratch directory before running a single-arm reproduction:

```bash
# 1. Seed a scratch ledger with the frozen upstream (b972681) and Canary anchor (v1.0.0) JSONs
EPOCH="cuda13-jax0.11.2-cueq0.14.0-e1"
mkdir -p "/tmp/tc2_repro_ledger/epochs/${EPOCH}"
cp -R "benchmarks/ledger/epochs/${EPOCH}/b972681" "/tmp/tc2_repro_ledger/epochs/${EPOCH}/"
cp -R "benchmarks/ledger/epochs/${EPOCH}/v1.0.0"  "/tmp/tc2_repro_ledger/epochs/${EPOCH}/"

# 2. Run the core Epoch-1 tiers for v1.1.1 (add --hero-extras for pdl1_vhh, pdl1_auto_workers, and pdl1_fast_off;
#    pdl1_scfv, il2r_vhh, and consumer 16/24 GB suites live in benchmarks/ledger/supplemental/)
python -m benchmarks.suite \
  --arms v1.1.1=v1.1.1 \
  --tiers canary,micro,campaign,capacity \
  --abort-on-red \
  --qualify-cuda \
  --ledger-dir /tmp/tc2_repro_ledger \
  --params-dir /path/to/alphafold_params

# 3. Regenerate all 16 light/dark SVGs and Markdown summary from benchmarks/ledger/
python -m benchmarks.plot --ledger-dir benchmarks/ledger --out-dir docs/.assets --emit-markdown
```

### Toggling Accelerated Kernels, Allocator & Pre-Compiling with `warmup`

```bash
# Pre-compile a campaign's executables once into the persistent cache
turbocraft2 warmup examples/pdl1.json

# Accelerated default (fast_kernels=true, cuda_async on native Linux CUDA)
turbocraft2 design examples/il2_receptor.json --core benchmark --set 'project_folder=results/il2r_fast'

# Baseline kernels & legacy worker policy (fast_kernels=false)
turbocraft2 design examples/il2_receptor.json --core benchmark --set fast_kernels=false --set 'project_folder=results/il2r_base'
# Equivalent environment variable: BC2_FAST_KERNELS=0

# Optional pre-import CUDA allocator opt-out (for restricted vGPU/MIG/pre-R460 hosts or small-target micro-latency)
XLA_PYTHON_CLIENT_ALLOCATOR=default turbocraft2 design examples/pdl1.json

# Optional CUDA LayerNorm fallback (default: pallas)
BC2_CUDA_LN_IMPL=stock turbocraft2 design examples/pdl1.json
```

- On Apple Silicon Macs, Metal backend compatibility helpers remain active when `fast_kernels=false`.
- `design_hash` stays canonical across `fast_kernels=true|false` so `--core benchmark` A/B runs and `resume: true` campaigns pair 1:1, while settings and checkpoint sizes are recorded in `campaign_metadata.json`.
- For additional GPU worker and memory settings, see [GPU and memory controls](installation.md#gpu-and-memory-controls).

---

## 10. Campaign Throughput: Empirical Trajectory Early Exit (`v1.2.0`, Default `safe`)

All kernel and pipeline benchmarks in Sections 1–9 run under `--core benchmark`, which explicitly sets `early_exit: "off"` so every trajectory executes all 140 rounds losslessly. On top of those measured `2.34×–3.30×` lossless engine gains, `v1.2.0` enables empirical trajectory early exit (**`--early-exit safe`**) by default (full specification in [early_exit.md](early_exit.md)).

![TurboCraft2 v1.2.0 early-exit compute funnel showing 82.1% baseline unsuccessful GPU hours, reclaimed safe and balanced compute, and fixed-budget campaign odds](../.assets/turbocraft2_early_exit_funnel_light.svg)

### Stacked Projected Throughput (RTX PRO 6000 Engine × Frozen `v1` Early Exit)

| Workload (RTX PRO 6000) | Lossless Engine (`off`) | `+ safe` *(default)* | `+ balanced` | Early-Exit Basis |
| --- | ---: | ---: | ---: | --- |
| **`PD-L1 + VHH`** *(warm rate)* | `3.30×` (`62.3 /hr`) | **`3.85×`** (`72.7 /hr`) | **`4.08×`** (`76.9 /hr`) | `1,843`-traj full-trace `VHH` (`164/164` safe & balanced) |
| **`PD-L1` varlen** (`[60–100 aa]`) | `3.05×` | **`3.18×`** | **`3.43×`** | `17,524`-traj historical non-FT `binder` (`598/598` safe, `0` elite lost) |
| **`PD-L1 + scFv`** (`338–342 aa`) | `2.34×` | **`2.54×`** | **`2.63×`** | `608`-traj full-trace `scFv` (`101/101` safe, `100/101` balanced) |
| **`IL-2R` receptor** (`457 aa`) | `2.58×` | **`2.70×`** | **`2.90×`** | `17,524`-traj historical non-FT `binder` (`598/598` safe, `0` elite lost) |

### Active-Corpus Modeled Compute Replay (`v1` Frozen Policy)

Replaying the frozen `v1` policy (with all `v1` eligibility bypasses active) over the common active 7-modality full-trace corpus (`114` campaigns, `5,523` trajectories, `695` winners, `283` elite `i_pTM ≥ 0.80`, `21` targets):

| Metric (Active 7-modality corpus, `5,523` trajectories) | `off` | `safe` *(default)* | `balanced` |
| --- | ---: | ---: | ---: |
| Trajectories pruned early | `0.0%` | **`21.3%`** | **`28.3%`** |
| Modeled GPU-hours (stage + refold sum) | `127.85 h` | **`117.04 h`** | **`111.91 h`** |
| Modeled compute saved | — | **`8.46%`** | **`12.47%`** |
| Accepted designs retained | `695 / 695` | **`695 / 695`** (`0.00%` loss) | **`693 / 695`** (`0.29%` loss) |
| Elite `i_pTM ≥ 0.80` designs retained | `283 / 283` | **`283 / 283`** (`100%`) | **`282 / 283`** (`99.6%`) |
| Actual `rank == 1` (`i_pDAE`) campaigns retained | `97 / 97` | **`97 / 97`** | **`97 / 97`** |
| Projected accepted designs / GPU-hour | `5.44 /hr` | **`5.94 /hr` (`+9.2%`)** | **`6.19 /hr` (`+13.9%`)** |
| Projected elite (`≥ 0.80`) designs / GPU-hour | `2.21 /hr` | **`2.42 /hr` (`+9.2%`)** | **`2.52 /hr` (`+13.8%`)** |

- **Model scope:** Modeled GPU-hours sum recorded stage durations and candidate reprediction times, prorate `screen` duration at intra-screen checkpoints (`M35`/`M40`), and charge one speculative asynchronous gradient step (`k+1`). Full-process launch and XLA compilation are amortized across long campaigns and not part of per-trajectory stage sums.
- **Sensitivity checks:** Restricting to the `109` strictly `v1`-eligible campaigns (`5,299` trajectories, `650` winners) yields `8.77%` safe (`650/650`, `+9.6%` hits/hr) and `12.93%` balanced (`648/650`, `+14.5%` hits/hr). Excluding the single Wave 1 L4 campaign (`113` RTX 5090 campaigns, `5,475` trajectories) yields `8.41%` safe and `12.23%` balanced.
- **Fixed-budget resampling (`2,000` paired draws, seed `42`, `20` average baseline attempts/campaign across `114` active campaigns):** Reinvesting pruned compute lifts mean `P(≥ 1 accepted design)` from **`68.3%` (`off`) → `70.5%` (`safe`) → `71.4%` (`balanced`)**, and `P(≥ 1 elite i_pTM ≥ 0.80)` from **`38.4%` (`off`) → `39.6%` (`safe`) → `40.4%` (`balanced`)**.
- Full per-modality tables, early-to-final `Spearman ρ` correlation, target-grouped cross-validation (`400/401` safe / `394/401` balanced across `21` targets), and the `30,566`-trajectory historical boundary-gate cross-check live in **[early_exit.md](early_exit.md)**.
