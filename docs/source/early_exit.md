# Empirical Trajectory Early Exit (`v1`)

In standard BindCraft2 campaigns, **`82.1%` of GPU hours go to trajectories that never yield an accepted design**, while stock `screen` and `refine` filters stop only **`2.3%`** of that compute. Starting in **`v1.2.0`**, TurboCraft2 enables empirical trajectory early exit (**`--early-exit safe`**) by default to terminate low-scoring AlphaFold 2 trajectories early and reinvest those GPU hours into fresh attempts.

Calibrated across **`5,747` full per-step trajectories** (`121` campaigns, `21` targets, `19` productive, `8` modalities, `757` accepted designs) and cross-checked on stage-boundary gates across **`30,566` historical trajectories** (`201` filter-matched campaigns, `796` accepted designs) — **`36,313` trajectories total**:

| Mode | Active-7 trajectories stopped | Accepted winners kept | Elite (`i_pTM ≥ 0.80`) kept | `#1` (`i_pDAE`) kept | Modeled compute saved | Projected hits / GPU-hr | Projected elite (`≥ 0.80`) / GPU-hr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `off` | `0.0%` | `695 / 695` | `283 / 283` | `97 / 97` | — | `5.44 /hr` | `2.21 /hr` |
| `shadow` | `0.0%` *(audit log)* | `695 / 695` | `283 / 283` | `97 / 97` | — | `5.44 /hr` | `2.21 /hr` |
| **`safe`** *(default)* | **`21.3%`** | **`695 / 695`** (`100%`) | **`283 / 283`** (`100%`) | **`97 / 97`** | **`8.5%`** | **`5.94 /hr` (`+9.2%`)** | **`2.42 /hr` (`+9.2%`)** |
| **`balanced`** | **`28.3%`** | **`693 / 695`** (`99.7%`) | **`282 / 283`** (`99.6%`) | **`97 / 97`** | **`12.5%`** | **`6.19 /hr` (`+13.9%`)** | **`2.52 /hr` (`+13.8%`)** |

- **Default `safe` for real campaigns; `off` for `--core benchmark`:** Standard design campaigns run with `early_exit: "safe"` by default for near-lossless compute reclamation. Canonical `--core benchmark` explicitly sets `early_exit: "off"` so kernel and pipeline benchmarks remain 100% lossless.
- **Automatic guardrails:** Uncalibrated modalities (`large_binder`), multistate/detarget/conformational runs, custom scaffolds, custom stage budgets, and relaxed `i_pTM < 0.70` filters automatically bypass early exit and run complete trajectories.
- **Computational acceptance metrics:** All retention and throughput metrics below measure computationally accepted BindCraft2 designs (passing stock AF2 validation filters), not experimentally confirmed affinities.

---

## 1. Why Early Exit Works: The Compute Funnel

Across the `5,523` full-trace trajectories in the 7 active modalities (`127.85` baseline GPU-hours), only `17.9%` (`22.92 h`, `695` trajectories) produce accepted designs. The remaining **`82.1%` (`104.94 h`)** end in failure—mostly in late optimization and refolding (`MPNN/refold` `22.6%`, `final` `17.5%`, `anneal` `15.4%`, `mutate` `13.3%`, `harden` `11.0%`), while stock `screen` (`1.8%`) and `refine` (`0.6%`) filters stop only **`2.3%` (`2.95 h`)** early.

![TurboCraft2 v1.2.0 early-exit compute funnel showing 82.1% baseline unsuccessful GPU hours, reclaimed safe and balanced compute, and fixed-budget campaign odds](../.assets/turbocraft2_early_exit_funnel_light.svg)

Reclaiming dead-end compute before `anneal`, `harden`, `mutate`, and `ProteinMPNN` refolding shifts total active-7 compute from **`127.85 h → 117.04 h`** (`safe`, `−8.5%`) and **`111.91 h`** (`balanced`, `−12.5%`) while reinvesting those GPU hours directly into fresh trajectories—lifting both overall accepted hit rate and elite `i_pTM ≥ 0.80` hit rate per GPU-hour without relaxing any acceptance filter.

---

## 2. Usage & Modes

Early exit runs in **`safe`** mode by default. Override it on the CLI or in your campaign JSON:

```bash
# Default (safe): conservative pruning, zero winner loss in replay
turbocraft2 design examples/pdl1.json --modality VHH --set 'project_folder=results/pdl1_vhh_safe'

# Higher throughput (balanced): up to +23.3% VHH, +23.7% ARP (+26.1% elite), +12.6% historical non-FT binder
turbocraft2 design examples/pdl1.json --modality VHH --early-exit balanced --set 'project_folder=results/pdl1_vhh_bal'

# Counterfactual audit mode (runs full trajectories, logs safe/balanced decisions to early_exit_shadow.jsonl)
turbocraft2 design examples/pdl1.json --modality VHH --early-exit shadow --set 'project_folder=results/pdl1_vhh_shadow'

# Disable early exit for lossless upstream parity (also forced by --core benchmark)
turbocraft2 design examples/pdl1.json --modality VHH --early-exit off --set 'project_folder=results/pdl1_vhh_off'
```

Or in a campaign JSON file:

```json
{
  "early_exit": "balanced"
}
```

> **Note on example presets:** Start from `examples/pdl1.json --modality VHH` rather than `examples/pdl1_vhh.json` when testing active early exit; `examples/pdl1_vhh.json` sets a relaxed `min_iptm_final: 0.6` below the `0.70` calibration floor, so early exit automatically bypasses it.

`early_exit` is excluded from `design_hash`, so trajectories remain paired across modes when resuming or running controlled comparisons.

---

## 3. Frozen `v1` Policy Table & Gate Definitions

Policy revision `EARLY_EXIT_POLICY_VERSION = "v1"` defines three calibrated modality families and auto-bypasses `large_binder` and uncalibrated configurations:

![Frozen v1 early-exit gate map across modalities and Spearman correlation between early G i_pTM and final accepted i_pTM](../.assets/turbocraft2_early_exit_gates_light.svg)

| Modality family | Calibrated stage budget `(screen, refine, anneal, harden, mutate)` | `safe` *(default)* rule | `balanced` rule |
| --- | --- | --- | --- |
| **Fixed scaffolds** (`VHH`, `scFv`, `Fab`, `ARP`) | `(50, 25, 45, 5, 15)` | `M35 < 0.30` or `G < 0.50` | `M35 < 0.40` or `G < 0.55` |
| **Peptides** (`peptide`, `cyclic_peptide`) | `(50, 75, 45, 5, 15)` | `M35 < 0.30` or `G < 0.55` | `M40 < 0.42` or `G < 0.60` |
| **De novo miniprotein** (`binder`, `36–199 aa`) | `(50, 25, 45, 5, 15)` | `(S < 0.20 & Ps < 0.70)` or `(G < 0.35 & Pr < 0.70)` | `S < 0.20` or `G < 0.40` |
| **`large_binder`** (`≥ 200 aa`) | — | **Bypassed** | **Bypassed** |

### Metric & Execution Semantics

- **`Mk` (intra-screen checkpoint):** Running maximum single-target `i_pTM` across consumed `screen` updates `1..k` (`M35` through update 35, `M40` through update 40). Tracking the running maximum protects against transient optimization dips. Under TurboCraft2's asynchronous gradient loop (`fast_kernels=true`), the device transfer at step `k` overlaps with one speculative step (`k+1`), which is charged in all modeled compute calculations below.
- **`S` and `Ps` (screen boundary):** The measured stock `screen` stage-gate `i_pTM` and binder `pLDDT` returned by `judge_stage()` on the selected screen round.
- **`R` and `Pr` (refine boundary):** The measured stock `refine` stage-gate `i_pTM` and binder `pLDDT` returned by `judge_stage()` on the selected refine round.
- **`G = max(S, R)` (refine gate):** Requires both `S` and `R` to be finite; takes the maximum of the two stage-gate `i_pTM` values so trajectories that peaked at `screen` and dipped transiently during `refine` are protected.
- **Strict inequalities & fail-open behavior:** Every gate uses strict `<`. Missing or non-finite (`NaN`/`Inf`) measurements—including a partial non-finite prefix before checkpoint `k`—fail open and never trigger an exit.
- **Stock-filter precedence:** Intra-screen checkpoints (`M35`, `M40`) run during `screen` before the stock screen filter. Boundary gates (`screen_gate`, `refine_gate`) evaluate **only if** the corresponding stock stage filter passed; if stock `screen` or `refine` already rejected the trajectory, early exit does not run.
- **Non-nesting note for peptides:** On fixed scaffolds and `binder`, `balanced` is strictly more aggressive than `safe`. On `peptide` and `cyclic_peptide`, `safe` evaluates step 35 (`M35 < 0.30`) while `balanced` waits until step 40 (`M40 < 0.42`), so the two modes are not strictly nested per trajectory (`5` trajectories in the calibration corpus stopped by `safe` survive `balanced`).

---

## 4. Eligibility Guardrails & Automatic Bypasses

When a campaign falls outside the calibrated operating envelope, early exit **automatically bypasses** (recording the bypass reason in the campaign header and `!_Trajectories.csv`) and runs complete lossless trajectories instead of applying uncalibrated thresholds.

| Configuration | Status in `v1` | Notes |
| --- | --- | --- |
| Shipped `VHH`, `scFv`, `Fab`, `ARP`, `peptide`, `cyclic_peptide`, `binder` | **Active** | Requires exact calibrated stage rounds, single target (`objective: "target"`), `design_recycles == 1`, `target_flexibility == 0`, and enabled lower-bound acceptance `i_pTM >= 0.70` & `min_iptm_final >= 0.70`. |
| `forced_targeting: true` on `VHH`, `scFv`, `ARP`, `binder` | **Active** | Each exercised across ≥ 2 productive targets in calibration. |
| `forced_targeting: true` on `Fab`, `peptide`, `cyclic_peptide` | **Bypassed** | Only 1 productive FT target in calibration; FT peptides saved ~9–14 s total across calibration runs. |
| `hard_target: true` & Desperation Rung `0–1` | **Active** | Rung 1 enables `hard_target: true` (validation-only); Desperation Rung `2+` (`target_flexibility > 0` or `design_recycles != 1`) automatically bypasses. |
| `humanize`, `termini_accessible`, `protease_stable` | **Active** | Exercised across calibration runs; audit with `--early-exit shadow` on unusual targets if desired. |
| `disulfide_staple`, `mixed_topology` | **Bypassed** | Thin calibration evidence (`n = 1` winner each). |
| `large_binder` (`250–600 aa`) | **Bypassed** | Saved `0.00%` on 6/7 calibration campaigns. |
| Multi-target, detarget, `homo_oligomer`, `multidomain`, `induced_fit`, `fold_switch`, manual `binder_shapes`, FASTA/disordered target cropping, custom scaffolds, `large_complex_initialization`, `parameter_sweep`, `trajectory_only`, active `autotune` overrides, custom stage rounds, or beta-sheet reoptimization budget changes | **Bypassed** | Automatically detected from effective resolved settings (including `BINDCRAFT_BINDER_LENGTHS` overrides and `filters.i_pTM.prediction_state` applicability). |

> **Note on custom overrides:** `binder` admits lengths `36–199 aa` and peptides `5–35 aa` (calibration directly exercised `60–150 aa` binders and `10–18 aa` peptides). Use `--early-exit shadow` or `--early-exit off` when combining with heavily customized design-model schedules or dropout overrides.

---

## 5. Calibration Research & Quality Analysis (`36,313` Trajectories)

### 5.1 Per-Modality Throughput & Retention (`v1` Replay)

The frozen `v1` thresholds were finalized across three calibration cohorts of full per-step telemetry (`121` campaigns, `5,747` trajectories, `757` accepted designs across `21` targets, `19` productive; per-step histories recorded to ~6 significant digits in `*_losses.csv`, unrounded stage-gate JSON, and 2-decimal `!_Ranked.csv`).

Across the common **active 7-modality denominator** (`114` campaigns, `5,523` trajectories, `695` accepted designs, `283` elite `i_pTM ≥ 0.80`, `127.85 h` baseline compute, respecting all `v1` eligibility bypasses):

| Modality | Campaigns | Trajectories | Winners (`≥0.80`) | `safe` stopped / kept | `safe` hits/hr (`≥0.80`/hr) | `balanced` stopped / kept | `balanced` hits/hr (`≥0.80`/hr) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ARP` | 11 | 544 | `53` (`12`) | `26.3%` · `53/53` | **`+16.7%`** (`+16.7%`) | `33.5%` · `52/53` (`12/12`) | **`+23.7%`** (**`+26.1%`**) |
| `VHH` | 34 | 1,843 | `164` (`33`) | `26.6%` · `164/164` | **`+16.6%`** (`+16.6%`) | `32.2%` · `164/164` (`33/33`) | **`+23.3%`** (**`+23.3%`**) |
| `scFv` | 19 | 608 | `101` (`37`) | `17.6%` · `101/101` | **`+8.3%`** (`+8.3%`) | `23.2%` · `100/101` (`36/37`) | **`+12.3%`** (`+10.4%`) |
| `cyclic_peptide` | 10 | 528 | `74` (`49`) | `33.0%` · `74/74` | **`+7.7%`** (`+7.7%`) | `47.5%` · `74/74` (`49/49`) | **`+10.7%`** (`+10.7%`) |
| `peptide` | 13 | 672 | `94` (`45`) | `27.5%` · `94/94` | **`+6.9%`** (`+6.9%`) | `36.9%` · `94/94` (`45/45`) | **`+9.7%`** (`+9.7%`) |
| `Fab` | 9 | 288 | `83` (`35`) | `9.7%` · `83/83` | **`+3.4%`** (`+3.4%`) | `13.9%` · `83/83` (`35/35`) | **`+6.9%`** (`+6.9%`) |
| `binder` *(full-trace cohorts 1–3)* | 18 | 1,040 | `126` (`72`) | `4.7%` · `126/126` | **`+2.5%`** (`+2.5%`) | `10.4%` · `126/126` (`72/72`) | **`+5.3%`** (`+5.3%`) |
| *`binder` (historical non-FT, §5.5)* | *—* | *17,524* | *`598`* | *`598/598`* | ***`+4.5%`*** *(`+4.5%`)* | *`595/598` (`0` elite lost)* | ***`+12.6%`*** *(**`+13.2%`**)* |
| **Active 7 modalities (total)** | **114** | **5,523** | **`695` (`283`)** | **`21.3%` · `695/695`** | **`+9.2%`** (`+9.2%`) | **`28.3%` · `693/695`** | **`+13.9%`** (`+13.8%`) |
| *Strictly `v1`-eligible subset (excl. 5 bypassed runs)* | *109* | *5,299* | *`650` (`253`)* | *`22.2%` · `650/650`* | *`+9.6%` (`+9.6%`)* | *`29.5%` · `648/650`* | *`+14.5%` (`+14.4%`)* |
| `large_binder` *(bypassed)* | 7 | 224 | `62` (`48`) | `0.0%` · `62/62` | `0.0%` | `0.0%` · `62/62` | `0.0%` |
| **All 8 modalities** | **121** | **5,747** | **`757` (`331`)** | **`20.5%` · `757/757`** | **`+7.6%`** (`+7.6%`) | **`27.2%` · `755/757`** | **`+11.3%`** (`+11.3%`) |

Key details on the active-7 replay:

- **The two `balanced` losses:** Both occurred at `M35 < 0.40` on late-rising cohort-3 trajectories: `hIL-2Rβ` `ARP` (`M35 = 0.323`, `S = 0.642`, `R = 0.778`, accepted `i_pTM = 0.74`) and `IL-6` humanized `scFv` (`M35 = 0.332`, `S = 0.387`, `R = 0.821`, accepted `i_pTM = 0.80`).
- **Rank-1 and elite retention:** Both `safe` and `balanced` keep **`97/97`** actual `rank == 1` (`i_pDAE`) designs across all productive active campaigns. At recorded acceptance `i_pTM ≥ 0.80`, `safe` keeps **`283/283`** (`100%`) and `balanced` keeps **`282/283`** (`99.6%`).
- **Target & hardware sensitivity:** Excluding the single cohort-1 L4 campaign (`113` RTX 5090 campaigns, `5,475` attempts) gives `8.41%` safe and `12.23%` balanced savings. Excluding the zero-hit `GM-CSF` target shifts fixed-scaffold savings modestly (`VHH`: `14.24% → 13.50%` safe, `18.93% → 18.13%` balanced; `ARP`: `14.34% → 13.16%` safe, `20.70% → 19.21%` balanced) and peptides slightly more (`peptide`: `6.41% → 4.79%` safe, `8.86% → 7.35%` balanced; `cyclic_peptide`: `7.19% → 5.78%` safe, `9.70% → 8.36%` balanced).

### 5.2 Elite (`i_pTM ≥ 0.80`) Throughput, Quality Correlation & Fixed-Budget Odds

Early exit improves high-confidence output through **throughput amplification** while preserving the elite distribution of accepted designs:

- **Elite fraction inside the accepted pool stays flat at `40.7%`:** Across active-7 campaigns, `283/695` (`40.72%`) accepted designs reach `i_pTM ≥ 0.80` in both `off` and `safe` modes (`40.69%` in `balanced`). On `ARP` and historical non-FT `binder`, `balanced` drops only sub-`0.80` hits (`0` elite losses), pushing elite throughput slightly above overall hit-rate gain (`+26.1%` vs `+23.7%` on `ARP`; `+13.2%` vs `+12.6%` on historical non-FT `binder`).
- **Early refine `G` strongly tracks final accepted `i_pTM`:** Across all `695` active-7 winners, `Spearman ρ(G, final accepted i_pTM)` ranges from **`+0.43` to `+0.55`** across every calibrated modality (all nominal `p < 0.002`), and elite `≥ 0.80` winners sit **`+0.03` to `+0.06`** higher in median early `G` than `< 0.75` winners:

| Modality | `Spearman ρ(G, accepted i_pTM)` | Nominal `p`-value | Median `G` (`i_pTM ≥ 0.80`) | Median `G` (`i_pTM < 0.75`) |
| --- | ---: | ---: | ---: | ---: |
| `peptide` | `+0.55` | `7.9 × 10⁻⁹` | `0.84` | `0.78` |
| `binder` | `+0.53` | `1.9 × 10⁻¹⁰` | `0.85` | `0.81` |
| `VHH` | `+0.52` | `6.5 × 10⁻¹³` | `0.83` | `0.78` |
| `scFv` | `+0.52` | `2.8 × 10⁻⁸` | `0.85` | `0.80` |
| `Fab` | `+0.51` | `1.1 × 10⁻⁶` | `0.85` | `0.79` |
| `cyclic_peptide` | `+0.43` | `1.1 × 10⁻⁴` | `0.86` | `0.84` |
| `ARP` | `+0.43` | `1.4 × 10⁻³` | `0.85` | `0.80` |

- **Fixed-budget campaign odds (`2,000` paired draws, seed `42`, `20` average baseline attempts/campaign across `114` active campaigns):** Reinvesting saved compute under a fixed GPU-time budget lifts mean `P(≥ 1 accepted design)` from **`68.3%` (`off`) → `70.5%` (`safe`, `+2.2 pp`) → `71.4%` (`balanced`, `+3.1 pp`)**, and lifts `P(≥ 1 elite i_pTM ≥ 0.80)` from **`38.4%` → `39.6%` (`+1.3 pp`) → `40.4%` (`+2.0 pp`)**.

### 5.3 Prospective Evaluation of Pre-Cohort-3 Rules (Why `v1` Dropped `M20`/`M32`)

Before freezing `v1`, earlier rules calibrated on cohorts 1–2 were tested prospectively on cohort 3 (`54` campaigns, `2,416` trajectories, `315` winners, including `5` unseen targets `HER2-D4`, `CTLA-4`, `IL-6`, `MDM2`, and `hIL-2Rβ` contributing `1,472` trajectories and `249` winners):

| Prospective pre-cohort-3 test | `safe` retained | `balanced` retained | Modeled savings (cohort 3) |
| --- | ---: | ---: | ---: |
| All cohort-3 winners (`315`) | `309/315` (`1.90%` loss) | `306/315` (`2.86%` loss) | `11.62%` safe / `14.90%` balanced |
| Five unseen cohort-3 targets (`249`) | `243/249` (`2.41%` loss) | `240/249` (`3.61%` loss) | — |

**100% of those prospective losses occurred at early intra-screen checkpoints (`M20`/`M32`/`M35`)**, while **`0/757`** cohorts 1–3 winners violated their refine gate `G`. Dropping `M20`/`M32` and waiting until `M35` (fixed scaffolds / safe peptides) or `M40` (balanced peptides) eliminated the early-pruning failure mode while preserving nearly all compute savings.

### 5.4 Five-Fold Target-Grouped Cross-Validation (Fixed Scaffolds)

To test generalization of threshold selection across unseen targets (`21` targets, `3,283` fixed-scaffold trajectories, `401` winners), five target-grouped folds re-ran grid selection on 4 folds and evaluated on the held-out target fold:

| Held-out evaluation (fixed scaffolds, 21 targets) | `safe` | `balanced` |
| --- | ---: | ---: |
| 5-fold target-grouped retention | **`400/401`** (`0.25%` loss) | **`394/401`** (`1.75%` loss) |
| 5-fold target-grouped modeled savings | `10.02%` | `15.81%` |
| Leave-one-target-out (LOTO) losses / savings | `1` loss (`10.10%` saved) | `7` losses (`15.26%` saved) |

On novel or especially challenging target topologies, expect small non-zero winner loss (~`0.25%` safe / ~`1–2%` balanced on fixed scaffolds) in exchange for `10%–23%` more attempts per GPU-hour.

### 5.5 External Boundary-Gate Cross-Check (`30,566` Historical Trajectories)

As an independent cross-check on **stage-boundary gates (`S`, `Ps`, `G`, `Pr`)**, the frozen `v1` rules were evaluated across `201` filter-matched historical campaigns (`30,566` trajectories, `796` accepted designs):

| Historical matched population | Trajectories | Winners | `safe` kept | `balanced` kept | Approx. `safe` saved (`hits/hr`) | Approx. `balanced` saved (`hits/hr`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **All matched campaigns** | 30,566 | 796 | **`796/796`** | `793/796` (`99.6%`) | — | — |
| All matched `binder` | 24,594 | 683 | **`683/683`** | `680/683` (`99.6%`) | `3.57%` (`+3.7%`) | `9.58%` (`+10.1%`) |
| — Non-FT `binder` | 17,524 | 598 | **`598/598`** | `595/598` (`0` elite lost) | `4.33%` (**`+4.5%`**) | `11.63%` (**`+12.6%`** / **`+13.2%` elite**) |
| — Forced-targeting `binder` | 7,070 | 85 | **`85/85`** | `85/85` | `1.75%` (`+1.8%`) | `4.65%` (`+4.9%`) |
| Other matched modalities | 5,972 | 113 | **`113/113`** | `113/113` | — | — |

Notes on this cross-check:

- Because `binder` uses **only boundary gates (`S`, `Ps`, `G`, `Pr`)** and no intra-screen checkpoints, this `24,594`-trajectory historical `binder` dataset exercises the complete `v1` `binder` policy. It shows why realistic lower-hit-rate `binder` campaigns (`3.4%` hit rate vs `12.1%` in cohorts 1–3) realize substantially higher savings (`+4.5%` safe / `+12.6%` balanced hits/hr, with `0` elite `≥ 0.80` losses—all `3` balanced losses had accepted `i_pTM` `0.75`, `0.78`, `0.79`, and `2` of the `3` were well-folded late-dockers saved by `safe`'s `pLDDT < 0.70` guard).
- For fixed scaffolds and peptides, the historical records store stage-boundary metrics (`S`, `Ps`, `R`, `Pr`) without per-step histories, so they validate `G` while `M35`/`M40` rely on the `5,747`-trajectory full-trace dataset. Savings estimates use stage-cost fractions (`0.395` screen / `0.56` refine / `1.0` full).

---

## 6. Shadow Mode, Outputs, Resume & Adaptive Campaigns

### `early_exit_shadow.jsonl` Format

Running `--early-exit shadow` executes complete trajectories unmodified and appends one strict JSON object per trajectory to `<project_folder>/early_exit_shadow.jsonl` (under a POSIX file lock) with full-precision float measurements:

```json
{
  "policy_version": "v1",
  "design": "design_l125_...",
  "hash": "...",
  "trajectory": 1,
  "length": 125,
  "modality_family": "vhh",
  "early_exit_requested": "shadow",
  "early_exit_effective": "shadow",
  "early_exit_bypass_reason": "",
  "desperation_rung": 0,
  "active_autotune": false,
  "terminated": "",
  "trajectory_iptm": 0.782413,
  "accepted_count": 1,
  "accepted_iptms": [0.814921],
  "best_accepted_iptm": 0.814921,
  "design_s": 42.18,
  "refold_s": 11.04,
  "compiled": false,
  "stage_durations_s": {"screen": 14.9, "refine": 7.6, "anneal": 13.8, "harden": 1.6, "mutate": 4.2},
  "shadow": {
    "screen_checkpoints": {"35": 0.612345},
    "stock_screen_passed": true,
    "stock_refine_passed": true,
    "screen_iptm": 0.684102,
    "screen_plddt": 0.891234,
    "refine_iptm": 0.751889,
    "refine_plddt": 0.912004,
    "max_sr_iptm": 0.751889,
    "decisions": {
      "safe": {"triggered": false, "stage": null, "gate": null, "value": null, "threshold": null, "reason": null},
      "balanced": {"triggered": false, "stage": null, "gate": null, "value": null, "threshold": null, "reason": null}
    }
  }
}
```

- **Bypassed shadow runs:** When a campaign triggers an eligibility bypass in `shadow` mode, `early_exit_effective` is `"bypassed"`, `early_exit_bypass_reason` explains why, and `"shadow"` is `null`.
- **Active mode columns:** In `safe`, `balanced`, or `shadow` modes, `1_Trajectories/!_Trajectories.csv` records `early_exit_requested`, `early_exit_effective`, `early_exit_bypass_reason`, `early_exit_gate`, `early_exit_value`, and `early_exit_threshold`. In `off` mode, no extra columns are added.

### Resuming Campaigns Across Modes

- Resuming a stopped campaign always works cleanly (`resume: true` by default) regardless of whether you keep or change `--early-exit`. The CSV writer aligns columns automatically across mixed `off` / `safe` / `balanced` / `shadow` histories.
- If the requested `--early-exit` mode differs from the last committed row in `1_Trajectories/!_Trajectories.csv`, TurboCraft2 prints a non-blocking note; **previously pruned trajectories are not re-run**.
- Because `early_exit_shadow.jsonl` is appended after trajectory and accepted-design writes, reconcile shadow analyses by `hash` if a worker was killed mid-commit.

### Interaction with `autotune` and `desperation`

- **`autotune`:** Stage rejection statistics exclude trajectories terminated by empirical early exit for that stage so pruning does not inflate stage step budgets. If `autotune` applies parameter overrides, early exit automatically bypasses while overrides are active.
- **`desperation`:** Early exit stays active at Desperation Rung `0` and Rung `1` (`hard_target: true`, which modifies validation only), and automatically bypasses at Rung `2+` (`target_flexibility > 0` or `design_recycles != 1`).
