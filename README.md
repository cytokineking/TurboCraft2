# TurboCraft2

**Up to 3.85×–4.08× projected VHH throughput (3.30× lossless kernel speed), 3.05×–3.43× PD-L1 campaigns, up to 71% lower GPU memory, 16–24 GB consumer GPU unlocks, Apple Silicon Metal, native Mol-1 validation, and crash-safe resume.**

TurboCraft2 is an independent accelerated fork maintained by **[Ariax Bio, LLC](https://www.ariax.bio)** and derived from **[BindCraft2](https://github.com/PacesaLab/BindCraft2)** (`b972681`). It preserves full BindCraft2 workflow, preset, and CLI compatibility while accelerating design, compilation, trajectory pruning, and validation on NVIDIA CUDA (12 & 13) GPUs and Apple Silicon Macs (Metal backend ported from [FreeBindCraft](https://github.com/cytokineking/FreeBindCraft); see [NOTICE](NOTICE)).

[Quickstart](#quickstart) · [Early Exit](#empirical-trajectory-early-exit-default-safe) · [Mol-1 Validation](#mol-1-co-folding-validation--ranking) · [Benchmarks](#benchmarks) · [Changelog](#changelog) · [Acknowledgements](#acknowledgements) · [License](#license) · [Upstream BindCraft2 Guide](#upstream-bindcraft2-guide)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/.assets/turbocraft2_hero_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/.assets/turbocraft2_hero_light.svg">
  <img alt="TurboCraft2 v1.2.0 vs. upstream BindCraft2 (b972681): up to 4.08x projected VHH throughput (3.30x lossless engine + early exit), early-exit accepted and elite i_pTM >= 0.80 gains across 7 modalities, and unchunked memory and step-speed scaling to 1,280 aa" src="docs/.assets/turbocraft2_hero_light.svg">
</picture>

- **Up to 3.85×–4.08× VHH throughput & 3.05×–3.43× PD-L1 campaigns:** Paired lossless kernels already deliver **3.30×** warm `VHH` (`62.3` vs. `18.9 traj/hr`), **3.05×** variable-length `PD-L1` (`3.6` vs. `11.1 min`), **2.58×** `IL-2R` (`7.2` vs. `18.5 min`), and **2.34×** `scFv` on RTX PRO 6000. Stacking `v1.2.0` default **`--early-exit safe`** (or **`balanced`**) projects **`3.85×–4.08×`** on `VHH`, **`3.18×–3.43×`** on `PD-L1`, **`2.70×–2.90×`** on `IL-2R`, and **`2.54×–2.63×`** on `scFv`.
- **Default-on empirical early exit calibrated across 36,313 trajectories:** Reclaims dead-end GPU hours before downstream optimization and ProteinMPNN refolding—lifting both accepted and **elite (`i_pTM ≥ 0.80`) hits per GPU-hour** by **`+9.2%`** (`safe`, `695/695` winners, `283/283` elite, `97/97` `#1` retained) to **`+13.9%`** (`balanced`, `+13.8%` elite, up to **`+23.3%`** on `VHH` and **`+26.1%`** elite on `ARP`). Canonical `--core benchmark` stays `early_exit: "off"`.
- **Up to 71% lower VRAM & unchunked scaling up to 1,280 aa:** Native `cuda_async` pooling drops `IL-2R` peak VRAM from **32.5–33.2 → 9.4–10.7 GiB**, runs unchunked up to **960 aa** on 48 GB GPUs and **1,280 aa** on 96 GB GPUs, and turns **`OOM → PASS`** on 16 GB RTX 5080 (`IL-2R 457 aa`) and 24 GB RTX 4090 (`hIL2R_large 544 aa`, `≤ 640 aa` unchunked).
- **Apple Silicon Metal, native Mol-1 validation & crash-safe resume:** Runs natively on macOS arm64 (`M5 Max`: 4t `PD-L1` in **10.8 min**, `≤ 1,024 aa` unchunked), ships zero-PyTorch **[Mol-1](https://github.com/molence/Mol-1)** co-folding (`--mol1` / `turbocraft2 mol1-rank`), and uses `flock`-backed claims + atomic commits for instant, zero-friction campaign resume (`<2 s` no-op on completed runs).

---

## Quickstart

From a `TurboCraft2` checkout on Linux (NVIDIA CUDA 12/13) or macOS (Apple Silicon arm64), start in a clean terminal without an active Python or Conda environment:

```bash
bash install.sh
source .venv/bin/activate
```

`install.sh` auto-detects `cuda13`, `cuda12`, or `metal`, installs both `turbocraft2` and `bindcraft` CLI entrypoints, fetches AF2 weights, and builds native `cf-af3` + Mol-1 weights by default (opt out with `--no-mol1` or `--no-weights`). See the [installation guide](docs/source/installation.md) for clusters, containers, and GPU controls.

If you prefer not to manage local GPUs, TurboCraft2 is also available as a hosted runner on [Ariax Bio](https://www.ariax.bio/resources/faster-bindcraft-and-bindcraft2) ([project setup guide](https://www.ariax.bio/docs/bindcraft2-project-setup)).

### Run your first design

```bash
turbocraft2 design examples/pdl1.json                              # 10 accepted PD-L1 binders -> results/pdl1/
turbocraft2 design examples/pdl1.json --modality VHH --humanize \
  --set 'project_folder=results/pdl1_vhh'                          # humanized VHH binders
turbocraft2 warmup examples/pdl1.json                              # optional: pre-compile CUDA XLA cache once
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
turbocraft2 design examples/pdl1.json --modality VHH

# Higher throughput (balanced): +23.3% VHH, +23.7% ARP (+26.1% elite), +12.6% historical non-FT binder
turbocraft2 design examples/pdl1.json --modality VHH --early-exit balanced

# Counterfactual audit log (early_exit_shadow.jsonl) or lossless parity (also used by --core benchmark)
turbocraft2 design examples/pdl1.json --modality VHH --early-exit shadow
turbocraft2 design examples/pdl1.json --modality VHH --early-exit off
```

- **Higher accepted & elite (`i_pTM ≥ 0.80`) hit rates per GPU-hour:** Early refine `G = max(S, R)` tracks final accepted `i_pTM` across every calibrated modality (`Spearman ρ = +0.43` to `+0.55`, all nominal `p < 0.002`; elite winners run `+0.03` to `+0.06` higher median `G`). While the elite share within accepted designs stays steady at **`40.7%`**, reinvesting pruned compute lifts fixed-budget odds (`2,000` paired draws, `20` avg baseline attempts) from **`68.3% → 70.5% → 71.4%`** for `≥ 1` accepted hit and **`38.4% → 39.6% → 40.4%`** for `≥ 1` elite `i_pTM ≥ 0.80` hit.
- **Automatic guardrails:** `large_binder`, multistate/detarget/conformational runs, custom scaffolds, custom stage rounds, and relaxed `i_pTM < 0.70` filters (such as `examples/pdl1_vhh.json`, which sets `min_iptm_final: 0.6`) automatically bypass early exit and run complete trajectories. See **[docs/source/early_exit.md](docs/source/early_exit.md)** for the full frozen `v1` gate map, per-modality gains, target-grouped cross-validation, and shadow auditing.

### Mol-1 co-folding validation & ranking

Orthogonal **[Mol-1](https://github.com/molence/Mol-1)** ([Molence Bio](https://www.molence.com), Apache-2.0) validation runs through Sergey Ovchinnikov's native `cf-af3` binary ([`colabfold-cuda`](https://github.com/sokrypton/colabfold-cuda) / [`colabfold-metal`](https://github.com/sokrypton/colabfold-metal), Beerware) — installed by default via `install.sh` (or run `bash scripts/install_mol1.sh` standalone).

```bash
# Validate & rank accepted designs live during a campaign (updates 3_Ranked/!_Ranked.csv)
turbocraft2 design examples/pdl1.json --mol1

# Post-hoc validation, offline mode (--no-msa), or candidate rescue without loading JAX
turbocraft2 mol1-rank results/pdl1
turbocraft2 mol1-rank results/pdl1 --table candidates --top 50 --no-msa
```

- **Target-only MSA + modality-aware templates:** Caches one target-only ColabFold MSA per campaign (`≥ 15 aa`, never sending binders; `--no-msa` for offline, `--msa-server URL` for custom MMseqs2) alongside structural templates (Slot 0 target; Slot 1 CDR-stripped framework for `VHH`/`scFv`/`Fab`/`ARP`; AF3 JSON `bondedAtomPairs` for `cyclic_peptide`).
- **Full Mol-1 defaults & interface pose gate:** Runs 20 trunk passes (`recycles=19`) × 5 mean-aggregated samples (~13–16 s/design at 401 aa on RTX PRO 6000), ranking inside `3_Ranked/!_Ranked.csv` (preserving `BC2_Rank`) by `Mol1_i_pTM`. Poses are verified against the BindCraft2 complex by fitting backbone atoms (`N, CA, C, O`) on the reference target epitope (`< 10 Å` heavy-atom) and requiring binder interface backbone RMSD `Mol1_iB_RMSD ≤ 2.5 Å` (`< 8 Å` binder patch; tunable via `--max-rmsd`), native contact recall `Mol1_Fnat ≥ 0.50` (`< 5 Å` heavy-atom pairs), and epitope backbone RMSD `Mol1_Epitope_RMSD ≤ 2.5 Å` (`--no-pose-gate` disables the gate; see [Mol-1 validation](docs/source/outputs.md#mol-1-validation)).
- **VRAM-safe execution:** Scores inline right after acceptance when single-worker VRAM headroom permits (with `--memory` capping), automatically handing off tight or multi-worker GPUs to post-worker catch-up after JAX exits.

---

## Benchmarks

Paired 140-round lossless kernel campaigns (`--core benchmark`, which explicitly sets `early_exit: "off"`, `workers_per_gpu=1`, identical seeds and binder lengths) comparing **TurboCraft2** (`v1.1.1` / `v1.2.0` — AF2 kernels are unchanged in `v1.2.0`) against **upstream BindCraft2 (`b972681`)** ([raw ledgers](benchmarks/ledger/)):

| NVIDIA GPU | First Fixed PD-L1 Trajectory (Empty Cache) | 4 Variable-Length PD-L1 Trajectories (Total Wall) | IL-2R Campaign (`457 aa`, 2t Wall · Warm Rate) | IL-2R Peak GPU Memory | Longest Tested Unchunked Step |
| --- | --- | --- | --- | --- | --- |
| **RTX PRO 6000** (`96 GB`) | `257.9 → 91.8 s` (**`2.81×`**) | `11.1 → 3.6 min` (**`3.05×`**) | `18.5 → 7.2 min` (**`2.58×`**) · `19.2 /hr` | `32.8 → 9.6 GiB` (**`-71%`**) | `896 → 1,280 aa*` |
| **NVIDIA H100 PCIe** (`80 GB`) | `268.4 → 102.9 s` (**`2.61×`**) | `11.2 → 4.4 min` (**`2.53×`**) | `18.3 → 10.0 min` (**`1.82×`**) · `13.2 /hr` | `32.7 → 9.8 GiB` (**`-70%`**) | `896 → 1,280 aa*` |
| **NVIDIA A100 PCIe** (`80 GB`) | `285.7 → 118.3 s` (**`2.42×`**) | `13.1 → 5.4 min` (**`2.43×`**) | `27.0 → 12.6 min` (**`2.15×`**) · `10.3 /hr` | `32.5 → 9.4 GiB` (**`-71%`**) | `896 → 1,280 aa*` |
| **NVIDIA L40** (`48 GB`) | `353.2 → 129.7 s` (**`2.72×`**) | `15.2 → 5.6 min` (**`2.70×`**) | `38.2 → 17.2 min` (**`2.22×`**) · `7.5 /hr` | `33.2 → 10.7 GiB` (**`-68%`**) | `617 → 1,280 aa*` |

*\*`1,280 aa` was the largest unchunked step tested.*

### Consumer 16 GB & 24 GB GPUs (`RTX 5080` & `RTX 4090`, `v1.0.3` vs. `v1.0.2`)

- **RTX 5080 (`16 GB`):** `457–480 aa` steps **`1.63×` faster** (`-3.69 GiB`), **`OOM → PASS`** on `512 aa` grad and full `IL-2R` (`457 aa`) campaigns, and `1.08×–1.12×` faster cold `PD-L1` campaigns.
- **RTX 4090 (`24 GB`):** **`OOM → PASS`** unchunked on `544 / 608 / 640 aa` steps and full `hIL2R_large` (`544 aa`) campaigns, `1.48×–1.55×` faster `544–640 aa` validation, and **`1.28×` faster** (`-109.7 s`) cold variable-length `PD-L1`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/.assets/turbocraft2_consumer_gpus_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/.assets/turbocraft2_consumer_gpus_light.svg">
  <img alt="TurboCraft2 v1.0.3 vs v1.0.2 on physical 16 GB RTX 5080 and 24 GB RTX 4090 consumer GPUs: unchunked step speedups, OOM-to-PASS unlocks up to 640 aa, and end-to-end 140-round campaign wall-time gains" src="docs/.assets/turbocraft2_consumer_gpus_light.svg">
</picture>

### Apple Silicon (Metal, `M5 Max 128 GB`)

Fixed `PD-L1` (`179 aa`): **`26.8 /hr`** warm (`153.2 s` first trajectory) · Variable-length `PD-L1` (4t): **`10.8 min`** total (`23.4 /hr` warm) · `IL-2R` (`457 aa`): **`3.4 /hr`** warm · Unchunked single step: **`≤ 1,024 aa`** (`33.7 GiB`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/.assets/turbocraft2_apple_silicon_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/.assets/turbocraft2_apple_silicon_light.svg">
  <img alt="TurboCraft2 v1.0.1 Apple Silicon M5 Max Metal step latencies, speedups vs matched portable Metal baseline, 140-round campaign throughput, and 1,024 aa unchunked single-step capacity" src="docs/.assets/turbocraft2_apple_silicon_light.svg">
</picture>

Full multi-release tables, VHH/scFv antibody runs, cache/`warmup` timings, parity checks, early-exit compute analysis, and reproduction commands live in **[docs/source/benchmarks.md](docs/source/benchmarks.md)** and **[docs/source/early_exit.md](docs/source/early_exit.md)**.

---

## Changelog

### What's new in v1.2.0 — Default-safe empirical early exit, crash-safe resume & runtime simplification
- **Default-on empirical trajectory early exit (`--early-exit safe|balanced|shadow|off`, default `safe`):** Calibrated across `36,313` trajectories (`5,747` full per-step traces across `121` campaigns / `21` targets / `8` modalities + `30,566` historical stage-boundary trajectories across `201` campaigns). Reclaims `8.5%` (`safe`, `695/695` winners, `283/283` elite `≥ 0.80`, `97/97` `#1` retained) to `12.5%` (`balanced`, `693/695` winners, `282/283` elite) of GPU compute—projecting **`+9.2%` to `+13.9%`** accepted and **`+9.2%` to `+13.8%`** elite hits/GPU-hr overall (**`+16.6% / +23.3%`** on `VHH` for **`3.85×–4.08×`** stacked throughput, **`+16.7% / +23.7%`** accepted & **`+26.1%`** elite on `ARP`, **`+4.5% / +12.6%`** on historical non-FT `binder`). Automatically bypasses `large_binder`, multistate, custom scaffolds/rounds, and relaxed filters; `--core benchmark` remains `early_exit: "off"`.
- **Crash-safe `flock` claims & instant resume (`campaign_output.py`, `campaign.py`, `_mol1.py`, `mol1_rank.py`):** Replaced fragile PID/timestamp stale-claim heuristics with OS-reclaimed `fcntl.flock` locks under `.claims/`, added `<2 s` no-op resume on completed campaigns, atomic `.partial` structure/CSV/metadata writes, cross-worker sequence reservation deduplication, and manifest-owned Mol-1 cleanup.
- **Runtime & cache simplification (`af2.py`, `campaign.py`, `_gpu_env.py`, `filters.py`, `settings.py`):** Eliminated startup SHA-256 checkpoint hashing (now records checkpoint sizes in canonical format-2 `campaign_metadata.json`), unified AF2 base-shape locking with a bounded LRU cache, moved shape planning into the model layer, and stripped unnecessary JAX imports from `_gpu_env`.

<details>
<summary><strong>v1.1.1</strong> — Pipeline fast-path, scoring JITs, background MPNN &amp; higher unchunked tiers</summary>

- **Cached prediction fast-path & complex-aligned worker buckets (`af2.py`, `design_workers.py`):** Eliminated repeated `nvidia-smi` budget queries on cached predictions (`−93%` calls on `PD-L1`, cutting `179 aa` validation latency `8%–11%`) and aligned multi-worker length buckets by padded complex length. End-to-end `PD-L1` campaigns speed up another **3%–10%** vs. `v1.0.3` (**`3.05×`** variable-length `PD-L1`, **`3.30×`** warm `VHH`, **`2.01×`** single-worker default vs. upstream's 6 workers).
- **Isolated scoring JITs & background ProteinMPNN precompilation (`filters.py`, `af2.py`, `MPNN_stage.py`, `proteinmpnn.py`, `campaign.py`):** Jitted interface `i_pDAE` and lazy metric gathers, pruned unnecessary reachability math (**`−212`** cold compiles on variable-length `PD-L1`), and added pure-abstract background ProteinMPNN precompilation preserving bit-exact seeded decoding order.
- **Expanded auto-unchunked VRAM tiers (`_accel_cuda.py`):** Raised default `subbatch_size="auto"` ceilings to **`896–960 aa`** on 48 GB GPUs (`L40/L40S`: **−11% to −12%** campaign wall, **−6.8 to −7.6 GiB** NVML) and **`1,280 aa`** on 96 GB GPUs (`RTX PRO 6000`: **−14%** wall, **−12.8 GiB** NVML) with zero OOM fallbacks.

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
- **[colabfold-cuda](https://github.com/sokrypton/colabfold-cuda)** and **[colabfold-metal](https://github.com/sokrypton/colabfold-metal)** (Sergey Ovchinnikov, Beerware) — native CUDA and Apple Silicon Metal `cf-af3` inference engines (plus [`af3-any-model`](https://huggingface.co/sokrypton/af3-any-model) quantized weights and the ColabFold MMseqs2 MSA API).
- **[FreeBindCraft](https://github.com/cytokineking/FreeBindCraft)** and **[metaljax](https://github.com/cytokineking/metaljax)** (upstream [eterevsky/metaljax](https://github.com/eterevsky/metaljax)) — Apple Silicon Metal backend and CUDA/Metal acceleration utilities.
- **[NVIDIA cuEquivariance](https://github.com/NVIDIA/cuEquivariance)** — accelerated CUDA triangle-attention and triangle-multiplication kernels.

---

## License

TurboCraft2 is **source-available and free for academic research and internal commercial R&D and production** (including biotech and pharmaceutical drug discovery on your own hardware or private cloud), subject to each license's full terms. Under the **[Ariax Bio Source-Available License 1.0](LICENSE)** (`LicenseRef-AriaxBio-SAL-1.0`), Ariax Bio also permits internally operated contracted design/CRO work (where the operator controls execution, exercises material scientific or professional judgment, prevents client access to the running environment, and delivers Outputs) and claims no ownership, royalties, or restrictions in Outputs (and upstream BindCraft2 permits delivering design outputs).

TurboCraft2 is an independent fork maintained by **Ariax Bio, LLC**, derived from [BindCraft2](https://github.com/PacesaLab/BindCraft2) (`b972681`), and is not affiliated with or endorsed by the University of Zurich or the upstream BindCraft2 authors (`"BindCraft2"` is a trademark of the University of Zurich). Ariax Bio, LLC's additions and modifications are governed by **[LICENSE](LICENSE)** (`Ariax Bio Source-Available License 1.0`), while the upstream BindCraft2 codebase remains governed by the verbatim **BindCraft2 Source-Available License ([LICENSES/BindCraft2-SAL.txt](LICENSES/BindCraft2-SAL.txt))**. Each component's terms apply to the material it covers, and any use restricted by either license (such as providing third parties with hosted, API, agentic, or on-demand execution, or commercial-platform, BYOC/BYOL, or fee-licensed offerings) requires separate written commercial authorization from each licensor whose restriction that use triggers (for Ariax Bio, LLC: `licensing@ariax.bio`). This summary does not replace the full license texts; full provenance and third-party license texts are in [NOTICE](NOTICE) and [LICENSES/](LICENSES/).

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
