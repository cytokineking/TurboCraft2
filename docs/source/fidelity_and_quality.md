# Mathematical Fidelity, Design Quality & Stereochemistry Validation

TurboCraft2 `v2.0.0` accelerates AlphaFold 2 design and validation with **exact 16-bit `BF16×BF16→FP32` AriaxFormers kernels** and **IEEE-FP32 StructureModule / IPA** — never lossy precision downgrades, surrogate models, or skipped optimization rounds. Across a true IEEE-FP32 forward+backward oracle audit (`L = 192–768 aa`), paired `cf-af2` vs. stock JAX cross-scoring (`n = 138`), **five head-to-head A/B campaigns totaling `1,648` trajectories across four modalities** (`--early-exit off`), and **`14,757` FP64-audited structures**, TurboCraft2 matches or improves numerical fidelity, design yield, orthogonal Mol-1 validation, and covalent stereochemistry. *(For throughput, `L = 200–800` step scaling, and complex-size benchmarks, see [benchmarks.md](benchmarks.md).)*

![TurboCraft2 v2.0.0 numerical fidelity, multi-modality head-to-head parity, and FP64 covalent stereochemistry scorecard across 116 oracle runs, 138 cross-scored designs, 1,648 A/B trajectories, and 14,757 audited CIFs](../.assets/turbocraft2_fidelity_quality_light.svg)

- **Closer to true IEEE-FP32 gradients than stock `BindCraft2 v1.0.4`:** On `dropout=False` forward+backward (`L = 192–768`), TurboCraft2's default `AFM_SM_TF32=0` path cuts mean gradient error **`2.86×`** (`4.55 → 1.59`) and worst-case spikes **`8.28×`** (`40.67 → 4.91`), eliminating the `40×` `L = 384` STE spike observed in stock `BindCraft2` (`b972681`).
- **Near-identical validator scores and 100% ensemble-filter concordance (`cf-af2` vs. stock JAX):** Paired scoring across all `138` accepted PD-L1 designs (`276/276` folds, `0` fallbacks) matches stock JAX to **`r = 0.9993` (`pLDDT`)**, **`0.027–0.034 Å` median Cα RMSD**, and **`100.0%` (`138/138`) filter concordance**.
- **Full multi-modality parity & zero structural failures:** Across `1,648` A/B trajectories (`de novo` miniproteins, canonical `VHH` antibodies, `477 aa` 2-chain `hIL2R`, and non-helical `β`-sheet binders) and **`14,757` FP64-audited CIFs (`2,949,365` non-Gly residues)**, TurboCraft2 recorded **`0` D-isomer inversions**, **`0` non-finite atoms**, and **`0` catastrophic collapses** (vs. **`2`** `60k–79k`-clash collapses in stock `BindCraft2`).

---

## Two-Level Fidelity Validation Framework

Because 140-step hallucination trajectories are chaotic and amplify floating-point rounding order after step 1, rigorous accelerator validation separates two distinct questions:

1. **Level 1 — Deterministic Same-Input & IEEE-FP32 Oracle Parity (Sections 1–2):** Given bit-identical inputs, weights, and sequence logits, how closely do `TurboCraft2 v2.0.0` (native AriaxFormers + `cf-af2`) and pristine upstream `BindCraft2 v1.0.4` (`b972681`, stock JAX) match a **pure IEEE-FP32 reference oracle** on forward predictions, coordinates, and backward input gradients — and does `cf-af2` introduce any scoring or filter bias?
2. **Level 2 — Stochastic 140-Step Multi-Modality Campaign Equivalence (Sections 3–4):** Under identical presets, targets, seeds, and `--early-exit off`, do full end-to-end campaigns yield equivalent accepted rates, AF2 and orthogonal **[Mol-1](https://github.com/molence/Mol-1)** (`cf-af3`) metric distributions, sequence/structural diversity, and FP64 covalent stereochemistry across distinct protein-design modalities?

All comparative studies below run pristine upstream `PacesaLab/BindCraft2` at commit **`b972681f4910fd4e343f06b70d6b86cde0b22896`** (`ariax-formers` absent, cuDNN Flash ON). Campaign 0 and Study #1 ran on tagged `TurboCraft2 v2.0.0` (`f0e6adf2a71a6116aaf6a1df8d7457d0b13471b8`, `ariax-formers==1.0.0`), while Studies #2, #3A, and #3B ran on the `v2.0.0` base with updated 32 GB VRAM management and the `ariax-formers @ f8b5bef` `trunk_ops.py` headroom fix (`BC2_CUDA_FP8=0`, `AFM_SM_TF32=0`, `--early-exit off`).

---

## 1. IEEE-FP32 Oracle Forward + Backward Gradient Parity (Study #1A)

**Protocol (`1× NVIDIA RTX PRO 6000 Blackwell`, `96 GB`, `600 W`):** Frozen `hPDL1` target (`115 aa`) paired with deterministic random binder logits at `L_binder ∈ {77, 141, 269, 397, 653}` (`L_total ∈ {192, 256, 384, 512, 768}`, exact multiples of 16 and 32). Each length evaluates three optimization states (`stage1_soft`: `temp=1.0`, `stage2_sharp`: `temp=0.1`, `stage3_ste`: `one_hot_weight=1.0, temp=0.01`) on `model_1_multimer_v3` (`num_recycle=1`, `dropout=False` for all `5` lengths plus `dropout=True` for `n=9` fixtures), and `val4` validation (`model_1_ptm`, `num_recycle=3`, `dropout=False`).

- **Pure IEEE-FP32 oracle (`BC2-FP32`):** `bfloat16=False`, `jax_default_matmul_precision="highest"`, `NVIDIA_TF32_OVERRIDE=0`, `attention_backend="chunked"` (verified `runner_bfloat16={False}`, `param_dtypes=['float32']` to `L=768`).
- **Engines tested:** **`BC2-Stock`** (`b972681`, default BF16/TF32), **`TC2-Exact`** (`v2.0.0` default `AFM_SM_TF32=0`), and **`TC2-SM-TF32`** (causal ablation with `AFM_SM_TF32=1`). All **`4 × 29 = 116`** evaluations completed with `finite=True` and `0` OOMs.

| Cohort | Engine | `n` | Cα RMSD med (max) Å | `\|Δloss\|` med (max) | `\|ΔpLDDT\|` med | `\|Δi_pTM\|` med | `\|Δi_pAE\|` med | `grad_cos` med (mean) | `grad_rel_l2` med (mean / max) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `F+B`, `d=False` | `BC2-Stock` | `15` | `14.46 (31.08)` | `0.430 (5.463)` | `0.00690` | `0.00084` | `0.00157` | `+0.062 (+0.185)` | `1.220 (4.55 / 40.67)` |
| `F+B`, `d=False` | **`TC2-Exact` (`SM_TF32=0`)** | `15` | `14.14 (31.41)` | **`0.234`** `(6.200)` | `0.00712` | `0.00142` | `0.00261` | **`+0.158 (+0.283)`** | **`1.046 (1.59 / 4.91)`** |
| `F+B`, `d=False` | `TC2-SM-TF32` (`SM_TF32=1`) | `15` | `14.11 (30.96)` | `0.233 (6.090)` | `0.00681` | `0.00143` | `0.00254` | `+0.027 (+0.196)` | `1.592 (5.25 / 32.55)` |
| `F+B`, `d=True`* | `BC2-Stock` | `9` | `10.80 (18.15)` | `0.142 (4.633)` | `0.00312` | `0.00072` | `0.00118` | `+0.158 (+0.071)` | `1.443 (5.25 / 33.55)` |
| `F+B`, `d=True`* | `TC2-Exact` | `9` | `10.43 (21.32)` | `0.320 (5.636)` | `0.00423` | `0.00391` | `0.00764` | `−0.059 (+0.034)` | `3.078 (5.42 / 17.70)` |
| `F+B`, `d=True`* | `TC2-SM-TF32` | `9` | `10.51 (21.25)` | `0.305 (5.686)` | `0.00446` | `0.00364` | `0.00749` | `+0.259 (+0.078)` | `1.506 (3.36 / 9.57)` |
| `val4` (`d=False`) | `BC2-Stock` | `5` | `7.73 (24.88)` | — | `0.00128` | `0.00072` | `0.00066` | — | — |
| `val4` (`d=False`) | **`TC2-Exact`** | `5` | **`3.64`** `(24.26)` | — | **`0.00080`** | `0.00100` | **`0.00035`** | — | — |
| `val4` (`d=False`) | `TC2-SM-TF32` | `5` | `4.41 (24.29)` | — | `0.00173` | `0.00092` | `0.00047` | — | — |

*\*`dropout=True` receives identical JAX `PRNGKey` inputs, but native CUDA vs. JAX/cuDNN dropout draw layouts are not mask-for-mask paired.*

- **Head-to-head wins vs. `BC2-FP32` oracle:** On `F+B (d=False, n=15)`, `TC2-Exact` beats `BC2-Stock` on **`grad_rel_l2` (`10/15`)**, **`grad_cos` (`9/15`)**, and **`|Δloss|` (`9/15`)**, and beats `BC2-Stock` **`5/5`** on `val4 |ΔpLDDT|`.
- **Causal `AFM_SM_TF32=0 → 1` ablation:** Switching StructureModule GEMMs from IEEE-FP32 to TF32 immediately degrades `F+B (d=False)` parity — median `grad_cos` drops **`+0.158 → +0.027`**, max `grad_rel_l2` jumps **`4.91 → 32.55`**, and `TC2-Exact` beats `TC2-SM-TF32` **`10/15`** on `grad_rel_l2` and `grad_max_abs`, validating `AFM_SM_TF32=0` as the default.
- **Stage-3 gradient-spike example (`L384_stage3_ste_d0`, oracle `|g| = 12.39`):**

| Engine | Cα RMSD vs. FP32 | `\|g\|` | `grad_cos` | `grad_rel_l2` |
| --- | ---: | ---: | ---: | ---: |
| `BC2-Stock` | `15.33 Å` | **`495.90`** (`40×` spike) | `−0.6237` | **`40.671`** |
| **`TC2-Exact`** | `19.93 Å` | **`9.28`** | **`+0.9477`** | **`0.376`** |
| `TC2-SM-TF32` | `19.95 Å` | `42.78` | `+0.6308` | `2.928` |

**Why `TC2-Exact` tracks IEEE-FP32 closer:** AriaxFormers keeps `StructureModule` and `IPA` projections/geometry in **full 23-bit IEEE-FP32** (`AFM_SM_TF32=0`), keeps attention bias, online softmax, and LayerNorm reductions in **unquantized FP32**, and runs Evoformer matmuls in exact `BF16×BF16→FP32`. By contrast, stock JAX/cuDNN permits TF32 rounding in selected FP32 ops and BF16 attention-bias casts that amplify near steep straight-through estimator (STE) boundaries. *(Note: On floppy unfolded random-coil initializations at `L ≥ 384`, oracle `pLDDT ≈ 0.35–0.55`, all three BF16 engines diverge `Cα RMSD 5.72–31.41 Å` [`dropout=False`] from pure FP32, lowering absolute `grad_cos`; on well-aligned fixtures like `L192_stage3_ste_d0` [RMSD `0.35–0.50 Å`], all three match FP32 at `grad_cos = +0.995` to `+1.000`.)*

---

## 2. Validator Calibration (`cf-af2` vs. Stock JAX, Study #1B) & Repeatability (Study #1C)

### 2.1 Paired `cf-af2 --no-fp8` vs. Stock JAX AF2 (`n = 138` Accepted Designs)

All `70` TC2 + `68` BC2 accepted designs from the variable-length PD-L1 campaign were scored identically against `hPDL1` (`115 aa`, `model_1_ptm` + `model_2_ptm`, `num_recycle=3`, `dropout=False`) on both interchain-masked `cf-af2 --no-fp8` (**`276/276` folds, `0` JAX fallbacks**) and stock JAX AF2 `b972681`.

| Metric (`Δ = cf-af2 − jax-af2`) | Mean Δ `[95% CI]` | Median Δ | MAE | Max `\|Δ\|` | Pearson `r` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pLDDT` | `+0.00036 [+0.00014, +0.00059]` | `+0.00045` | `0.00087` | `0.00664` | **`0.9993`** |
| `i_pTM` | `+0.00101 [+0.00036, +0.00165]` | `+0.00062` | `0.00180` | `0.03528` | **`0.9946`** |
| `pTM` | `+0.00079 [+0.00051, +0.00107]` | `+0.00064` | `0.00112` | `0.01347` | **`0.9973`** |
| `i_pAE` | `−0.00083 [−0.00133, −0.00033]` | `−0.00062` | `0.00149` | `0.02673` | **`0.9960`** |
| `i_pDAE` | `+0.00066 [−0.00083, +0.00215]` | `+0.00025` | `0.00389` | `0.08199` | **`0.9947`** |
| `Backbone_Clashes` | `0.00000` | `0.00000` | `0.00000` | `0.00000` | — |
| `Interface_Residues` | `+0.036 [−0.035, +0.108]` | `0.0` | `0.167` | `2.0` | `0.9896` |
| `Binder_RMSD` (Å) | `−0.0043 [−0.0101, +0.0014]` | `+0.0003` | `0.0125` | `0.2443` | `0.9987` |

- **Coordinate parity:** Median Kabsch Cα RMSD (`cf-af2` vs. JAX) is **`0.0341 Å`** on `model_1_ptm` (p95 `0.23 Å`) and **`0.0270 Å`** on `model_2_ptm` (p95 `0.08 Å`).
- **Filter concordance:** **`100.0%` (`138/138`)** agreement on both Complex-5 and All-7 filters (McNemar `p = 1.0`; **`98.55%`** with borderline per-model gates, 1 symmetric flip per engine).
- **No differential arm bias:** Rescoring *both* arms on a single engine preserves the variable-length PD-L1 length-adjusted `pLDDT` delta almost identically — **`+0.01267`** (original 5090 CSVs, `HC3 p = 0.0345`), **`+0.01236`** (both on stock JAX, `p = 0.0406`, rank-ANCOVA `p = 0.0054`), and **`+0.01215`** (both on `cf-af2 --no-fp8`, `p = 0.0419`). Validator delta accounts for **`0.000311` pLDDT** (`~2.46%`). Per-arm `pLDDT` deltas are `+0.00024` (TC2) vs. `+0.00049` (BC2).

### 2.2 Same-Engine Repeatability (Study #1C)

Fixed-length `100 aa` PD-L1 (`campaign_seed=0`, `workers_per_gpu=1`, `trajectory_only=true`, `max_trajectories=5`, `resume=false`, `--early-exit off`):

| Engine Pair | `losses.csv` Bit-Identical | First Divergence Step | Pass/Fail Agree | Passed (`r1 / r2`) | Passing Seq Match |
| --- | ---: | --- | ---: | ---: | ---: |
| `BC2 v1.0.4` (`r1` vs. `r2`) | **`5/5` (`700/700` steps)** | Never | `5/5` (`100%`) | `4/5 / 4/5` | `4/4` (`100%`) |
| `TC2 v2.0.0` (`r1` vs. `r2`) | `0/5` | **Step 2 (`4/5`), Step 3 (`1/5`)** | `2/5` (`40%`) | `1/5 / 2/5` | `0/3` (`0%`) |

Every `TC2` trajectory matches verbatim at **step 1** and diverges at **step 2 or 3**, consistent with floating-point reduction order in the native CUDA attention backward (`atomicAdd` FP32 bias-gradient accumulation in `triattn_sm120a_v6.cuh`). Accordingly, TurboCraft2 is evaluated via **multi-campaign distributional parity** (Level 2) rather than bit-identical multi-step replay; an optional deterministic reduction path is a straightforward future kernel option.

---

## 3. Multi-Target & Multi-Modality Campaign A/B Studies (`1,648` Trajectories)

All five head-to-head campaigns used matched scientific settings and GPU hardware (`--early-exit off` on TC2; stock termination on BC2), shared AF2 weights, and shared target-only Mol-1 MSAs across paired arms (`250+250 + 250+250 + 100+68 + 120+120 + 120+120 = 1,648` A/B trajectories).

| Campaign (`TC2 v2.0.0` vs. `BC2 v1.0.4`) | Hardware | Hall. Pass `TC2 vs BC2` | Accepted `TC2 vs BC2` (`Δ [95% CI]`, `p`) | Mol-1 `ok`/traj (`ok`/acc) | Unfavorable Mol-1 (`iB>10 Å` / `Fnat<0.5`) | Diversity (`unique`, cluster/entropy) |
| --- | --- | --- | --- | --- | --- | --- |
| **PD-L1 Fixed `100 aa`** (`250/arm`, `0.00 aa` skew) | `4×RTX 5090` | `52.4% vs 48.4%` (`McNemar p=0.41`) | **`36.4% vs 32.8%`** (`+3.6 [-4.7, +11.8] pp`, `p=0.45`) | **`30.8% vs 27.2%`** (`84.6% vs 82.9%`) | `3/91 vs 4/82` / `4/91 vs 5/82` | `100%` (`91/91 vs 82/82`), `H=3.90 vs 3.93` bits |
| **PD-L1 Varlen `60–180 aa`** (`250/arm`, `+9.9 aa` skew) | `8×RTX 5090` | `44.8% vs 44.4%` (`Fisher p=1.00`) | `28.0% vs 27.2%` (`+0.8 pp`, adj `p=0.99`) | `24.0% vs 22.4%` (`85.7% vs 82.4%`) | `5/70 vs 1/68` / `5/70 vs 2/68` | `100%` (`70/70 vs 68/68`) |
| **`hIL2R 477 aa`** (`100 vs 68`, 2-chain concave) | `4×PRO 6000 WS` | **`54.0% vs 29.4%`** (`Fisher p=0.0025`; matched-68 `McNemar p=0.0201`) | **`1.0% vs 0.0%`** (`1/100 vs 0/68`, `p=1.00`) | **`1/100 vs 0/68`** (`i_pTM=0.915`) | `0/1` (`iB=1.72 Å`, `Fnat=0.904`) | `1/1` *(descriptive)* |
| **`VHH-PDL1` Canonical** (`120/arm`, CDR graft) | `4×RTX 5090` | `65.8% vs 72.5%` (`Fisher p=0.33`) | `31.7% vs 35.8%` (`−4.2 [-15.9, +7.7] pp`, `p=0.59`) | **`20.8% vs 21.7%`** (`65.8% vs 60.5%`) | `4/38 vs 5/43` / `7/38 vs 6/43` | `100%`, `id80=37 vs 37`, `id70=4 vs 4` |
| **`β`-Sheet / Mixed `100 aa`** (`120/arm`, `0.00 aa` skew) | `4×RTX 5090` | `62.5% vs 55.0%` (`Fisher p=0.29`) | **`1.7% vs 0.0%`** (`2/120 vs 0/120`, `p=0.50`) | **`2/120 vs 0/120`** (`0.90 / 0.89`) | `0/2` (`iB=1.63/1.40 Å`, `Fnat=0.82/0.80`) | `2/2`, pairwise id `0.21` |

*Zero non-finite CSV cells occurred across any arm or table; zero `has_clash` Mol-1 failures occurred in any campaign.*

### 3.1 Fixed-Length `100 aa` PD-L1 (Study #2) & Variable-Length PD-L1 (Pilot)

- **Why we paired fixed `100 aa`:** In the initial variable-length `8×RTX 5090` pilot (`examples/pdl1.json`, `60–180 aa`), target-aware 16-residue vs. 32-residue bucketing produced a **`+9.9 aa` length skew** (`111.8` vs. `101.9 aa`), and `4/8` TC2 workers with launcher-estimated lengths of `272–320 aa` (actual gradient buckets `256–304 aa`) hit 32 GB VRAM contention. Length-adjusted OLS/HC3 ANCOVA showed accepted `pLDDT` **`+0.0127 [+0.0009, +0.0244]`** (`HC3 p=0.034`, rank-ANCOVA `p=0.0038`, stratified `p=0.0031`; Holm-adjusted across 20 endpoints: `0.091` raw / `0.075` rank-adjusted), while `i_pTM` (`+0.0096`, `p=0.133`) and `Mol1_i_pTM` (`+0.0240`, `p=0.252`, rank `p=0.048`) were directionally favorable.
- **Study #2 (`L = 100 aa`, `250/250` identical hashes, `0.00 aa` skew, VRAM-fixed):** Eliminating both length skew and 32 GB contention (`0` OOMs, `0` fallbacks, `0` chunked routes, **`≥ 5.19 GiB` free VRAM** [`5,316 MiB`] across all 4 GPUs) yielded **no significant differences across all `33` non-constant endpoints** (`BH-FDR q ≥ 0.10`; lowest `q = 0.1015` on `Target_RMSD`, all confidence/interface metrics `q ≥ 0.6130`):

| Study #2 Accepted Metric (`n=91` TC2 vs. `n=82` BC2) | `BC2 v1.0.4` med (mean) | `TC2 v2.0.0` med (mean) | Welch `Δ [95% CI]` | MWU `p` | BH-FDR `q` |
| --- | ---: | ---: | --- | ---: | ---: |
| `pLDDT` | `0.910 (0.905)` | `0.910 (0.909)` | `+0.0040 [−0.0041, +0.0121]` | `0.374` | `0.819` |
| `i_pTM` | `0.800 (0.804)` | `0.800 (0.799)` | `−0.0049 [−0.0154, +0.0056]` | `0.468` | `0.819` |
| `Mol1_i_pTM` | `0.895 (0.847)` | **`0.910 (0.860)`** | `+0.0128 [−0.0251, +0.0507]` | `0.244` | `0.731` |
| `Mol1_Binder_pLDDT` | `0.876 (0.863)` | **`0.884 (0.874)`** | `+0.0113 [−0.0047, +0.0272]` | `0.065` | `0.613` |
| `AF2_pLDDT − Mol1_Binder_pLDDT` | `0.037 (0.042)` | `0.025 (0.035)` | `−0.0072 [−0.0229, +0.0086]` | `0.117` | `0.613` |
| `Mol1_iB_RMSD` (Å) | `1.310 (2.726)` | `1.400 (2.154)` | `−0.571 [−1.907, +0.764]` | `0.820` | `0.868` |
| `Mol1_Fnat` | `0.804 (0.759)` | `0.804 (0.764)` | `+0.0047 [−0.0473, +0.0567]` | `0.688` | `0.819` |

- **Diversity & topology parity (`Study #2`):** `91/91` vs. `82/82` unique sequences, pairwise 3-mer Jaccard median `0.0326` vs. `0.0275` (`0.00%` `> 0.3`), helix/sheet/loop `76.7/0.8/22.4%` vs. `77.6/1.0/21.4%`.

### 3.2 Large 2-Chain Concave Target `hIL2R 477 aa` (Study #3A)

- **Hard 2-chain target (`examples/il2_receptor.json`, `387` resolved target aa + `90 aa` fixed binder = `477 aa`, padded `480`):** On `4×RTX PRO 6000 WS` (`450 W`), TC2 completed `100/100` trajectories (`0` OOMs/fallbacks, `0` non-finite CSV cells) vs. `68` trajectories completed in the `BC2` arm (matched-hash comparisons below pair `traj 1–66, 72, 73` directly).
- **Higher hallucination pass rate on exact matched hashes:** Across all completed runs, TC2 passed **`54/100` (`54.0%`)** vs. BC2 **`20/68` (`29.4%`)** (`Δ = +24.6 pp [+9.4, +38.0]`, Fisher `p = 0.00251`). On the **exact `68` matched hashes** (`traj 1–66, 72, 73`), TC2 passed **`35/68` (`51.5%`)** vs. BC2 **`20/68` (`29.4%`)** (**McNemar exact `p = 0.0201`**, `both=9`, `TC2_only=26`, `BC2_only=11`, `neither=22`). Refolded candidates (`n=540` vs. `188`) matched on `i_pTM` (`0.17` vs. `0.17`, `q=0.905`) while showing higher `pLDDT` (`0.84` vs. `0.82`, `q=0.0031`) and lower `Surface_Hydrophobicity` (`0.28` vs. `0.30`, `q=0.00016`).
- **Accepted & Mol-1 validated winner (`n=1` vs. `0`, descriptive):** Trajectory `#52` (`cb2922450df0e04f`) passed hallucination in both arms; TC2's MPNN redesign (`design_l90_cb2922450df0e04f_seq0`) cleared all filters (`AF2 i_pTM=0.80, pLDDT=0.85, 2 chains, 22 interface residues`) and passed **Mol-1 `status=ok` (`5/5` samples, `Mol-1 has_clash=0`)** at **`Mol1_i_pTM = 0.915`**, **`Mol1_Binder_pLDDT = 0.905`**, **`Mol1_pTM = 0.940`**, **`iB_RMSD = 1.72 Å`**, **`Epitope_RMSD = 0.61 Å`**, and **`Fnat = 0.904`**.

### 3.3 Canonical `VHH-PDL1` CDR Grafting & Non-Helical / `β`-Sheet De Novo (Study #3B)

Both modalities ran `120` trajectories/arm on `4×RTX 5090` (`0` OOMs, `0` fallbacks, `0` chunked routes, `0` tracebacks).

- **Canonical `VHH-PDL1` (CDR grafting):** Removing the upstream `Framework_Packing_Fraction <= 0.4` override in `examples/pdl1_vhh.json` (which rejected `100%` of `1,567` refolds in the initial pilot because all generated VHHs measured `FPF = 0.50–1.00`) restored canonical yields across both arms: **`38/120` (`31.7%`)** vs. **`43/120` (`35.8%`)** accepted (`Fisher p = 0.585`), **`Mol-1 OK / accepted`: `25/38` (`65.8%`, `Fisher p = 0.652`) vs. `26/43` (`60.5%`)** (`20.8%` vs. `21.7%` per trajectory, `Fisher p = 1.000`). Both arms retained **`100%`** `Scaffold_Sequence_Retained_Fraction`, **`100%`** exact `FW1` (`20 aa`) and `FW4` (`10 aa`) motifs, and **`100%`** intact disulfides (`0` free Cys). All non-constant accepted AF2/Mol-1 metrics had **`BH-FDR q ≥ 0.239`** (`pLDDT 0.921 vs 0.912`, `i_pTM 0.734 vs 0.722`, `Mol1_i_pTM 0.727 vs 0.703`, `clusters_id80 = 37 vs 37`).
- **Non-helical / `β`-sheet de novo (`L = 100 aa`, `0.00 aa` skew):** TC2 produced **`2/120` (`1.7%`)** accepted designs vs. **`0/120` (`0.0%`)** in BC2 (`Fisher p = 0.498`); both (`design_l100_552603234c13f516_seq0` and `design_l100_e6b3594f272438c3_seq0`, pairwise identity `0.21`, `0` Cys) are **true `β`-sheet interfaces** validated by Mol-1 (`5/5` pose pass, `Mol-1 has_clash=0`):
  - `552603234c13f516_seq0`: `Interface_BetaSheet = 0.82` (`Interface_Helix = 0.0`), `AF2 i_pTM = 0.78`, **`Mol1_i_pTM = 0.90`**, `iB_RMSD = 1.63 Å`, `Fnat = 0.821`.
  - `e6b3594f272438c3_seq0`: `Interface_BetaSheet = 0.78` (`Interface_Helix = 0.0`), `AF2 i_pTM = 0.79`, **`Mol1_i_pTM = 0.89`**, `iB_RMSD = 1.40 Å`, `Fnat = 0.797`.

---

## 4. Strict FP64 Covalent Stereochemistry Across `14,757` CIF Audits

Saved trajectories, refolded complexes, available monomer cohorts, ranked designs (`3_Ranked/`), and one top Mol-1 prediction per accepted design (`3_Ranked/mol1/`) were audited strictly in **FP64** (`stereo_fp64.py`).

- **Grand total audited:** **`14,757` cohort audits (`2,949,365` non-Gly residues)** across all 5 A/B campaigns (`12,097` CIFs, `2,473,781` non-Gly residues) plus the initial `250`-traj TC2-only VHH pilot (`2,660` CIFs, `475,584` non-Gly residues) — **`14,362` unique CIFs** (`2,864,728` unique non-Gly residues) excluding the `395` `3_Ranked/` copies duplicated from `2_Refolded/`.
- **Zero inversions or NaNs everywhere:** **`0` D-isomer inversions** and **`0` non-finite live atoms** across all `14,757` cohort audits.
- **Zero catastrophic collapses in `TC2` vs. `2` in `BC2`:** Stock `BindCraft2 v1.0.4` suffered one extreme atomic collapse in **both** PD-L1 campaigns (`79,401` inter-chain clashes / `18.11 Å` max `|Δ(C–N)|` in Varlen; `60,387` inter-chain clashes / `21.60 Å` max `|Δ(C–N)|` / `34` `cis`-nonPro in Fixed-100 `be80f78ecac8c439`), whereas `TC2 v2.0.0` had **`0`** collapses (worst raw inter-chain clashes `888–1,788`; max `|Δ(C–N)|` `1.33–4.94 Å`).

| Study / Cohort | Arm (`n`) | `D-inv / Non-fin` | `C–N` MAE med (mean / LOWO) Å | `C–N >12σ` | `cis`-nonPro (`twisted ω`) | Rama fav / out (`%`) | Inter-chain clashes med (tot / max) |
| --- | --- | :---: | --- | ---: | ---: | --- | --- |
| **PD-L1 Varlen** — Raw Traj (`full`) | `BC2` (`250`) | `0 / 0` | `0.0464 (0.0867 / 0.0650)` | `5.65%` | `39` (`300`) | `89.19 / 1.61` | `26 (94,010 / 79,401)` |
| **PD-L1 Varlen** — Raw Traj (`full`) | **`TC2`** (`250`)* | `0 / 0` | `0.0470 (0.0701 / 0.0688)` | `5.92%` | **`1` (`198`)** | **`89.35 / 1.43`** | **`25 (19,051 / 1,402)`** |
| **PD-L1 Varlen** — Accepted (`full`) | `BC2 / TC2` (`68 / 70`) | `0 / 0` | `0.0382 / 0.0381` (mean) | `0.22% / 0.26%` | `0 (7) / 0 (5)` | `90.52/0.75 vs 90.70/0.66` | `10 / 11` (med) |
| **PD-L1 Varlen** — Mol-1 (`full`) | `BC2 / TC2` (`68 / 70`) | `0 / 0` | `0.0123 / 0.0120` (mean) | **`0.00% / 0.00%`** | **`0 (0) / 0 (0)`** | `92.23/0.53 vs 92.35/0.57` | `3 / 3` (med) |
| **PD-L1 Fixed-100** — Raw Traj (`full`) | `BC2` (`250`) | `0 / 0` | `0.0473 (0.0849 / 0.0673)` | `5.82%` | `35` (`352`) | `89.03 / 1.75` | `25 (75,953 / 60,387)` |
| **PD-L1 Fixed-100** — Raw Traj (`full`) | **`TC2`** (`250`) | `0 / 0` | **`0.0458 (0.0649 / 0.0627)`** | **`4.60%`** | **`5` (`164`)** | **`89.61 / 1.31`** | **`24 (15,006 / 1,142)`** |
| **PD-L1 Fixed-100** — Accepted (`full`) | `BC2 / TC2` (`82 / 91`) | `0 / 0` | `0.0382 / 0.0391` (med) | `0.27% / 0.18%` | `0 (15) / 0 (1)` | `90.52/0.72 vs 90.66/0.63` | `10 / 10` (med) |
| **PD-L1 Fixed-100** — Mol-1 (`full`) | `BC2 / TC2` (`82 / 91`) | `0 / 0` | `0.0124 / 0.0122` (med) | **`0.00% / 0.00%`** | **`0 (0) / 0 (0)`** | `92.24/0.58 vs 92.10/0.63` | `3 / 3` (med) |
| **`hIL2R 477 aa`** — Raw Traj (`binder`) | `BC2` (`68`) | `0 / 0` | `0.0666` (`LOWO 0.1355`) | `21.83%` | `15` (`358`) | `86.36` med (`76.6/7.2`) | `78 (14,546)` |
| **`hIL2R 477 aa`** — Raw Traj (`binder`) | **`TC2`** (`100`) | `0 / 0` | **`0.0552`** (`LOWO 0.1054`) | **`13.39%`** | `14` (`249`) | **`93.18`** med (`84.5/4.3`) | **`45 (13,123)`** |
| **`hIL2R 477 aa`** — Mol-1 (`binder`)† | `TC2` (`1`) | `0 / 0` | **`0.0107`** | **`0.00%`** | **`0 (0)`** | `92.05 / 0.00` | `7` |
| **`VHH-PDL1`** — Raw Traj (`binder`) | `BC2 / TC2` (`120 / 120`) | `0 / 0` | `0.0479 / 0.0492` (med) | `1.10% / 2.01%` | `0 (13) / 0 (17)` | `91.42/0.55 vs 91.29/0.68` | `18 / 20.5` (med) |
| **`VHH-PDL1`** — Accepted (`binder`) | `BC2 / TC2` (`43 / 38`) | `0 / 0` | `0.0365 / 0.0366` (med) | `0.09% / 0.06%` | `0 (0) / 0 (1)` | `92.12/0.46 vs 92.36/0.25` | `14 / 13` (med) |
| **`VHH-PDL1`** — Mol-1 (`binder`) | `BC2 / TC2` (`43 / 38`) | `0 / 0` | `0.0127 / 0.0116` (mean) | **`0.00% / 0.00%`** | `0 (0) / 0 (1)` | `92.03/0.40 vs 91.86/0.21` | `3 / 3` (med) |
| **`β`-Sheet `100 aa`** — Raw Traj (`binder`) | `BC2 / TC2` (`120 / 120`) | `0 / 0` | `0.0428 / 0.0438` (med) | `7.49% / 8.01%` | `5 (111) / 0 (109)` | `88.11/2.37 vs 88.21/1.87` | `25 / 26` (med) |
| **`β`-Sheet `100 aa`** — Mol-1 (`binder`) | `TC2` (`2`) | `0 / 0` | **`0.0182`** (`LOWO 0.0118`) | **`0.00%`** | **`0 (0)`** | `91.33 / 0.51` | `6` (med) |

*\*`TC2` Varlen raw trajectories came from the paired `trajectory_only=true` run. †In `hIL2R` Mol-1 `scope="full"`, `1/474` `C–N >12σ` bond (`7.888 Å`) at chain A `19→20` reflects the real unresolved crystallographic loop gap (missing residues `A51–A56` between `A50` and `A57`) in `hIL2R_beta_gamma.pdb` after continuous renumbering; the binder has `0/89` violations. Refolded complex/monomer cohorts across all studies (plus `2,660` VHH-pilot CIFs) also show `0` D-inversions and `0` non-finite atoms.*

> **Methodological notes:** Heavy-atom clash counts use Bondi radii (`overlap ≥ 0.40 Å`) on raw unrelaxed AF2/Mol-1 coordinates (not hydrogen-placed MolProbity Reduce/Probe). In `PD-L1 Varlen`, removing each arm's single worst raw trajectory reverses the mean clash/C–N gaps (`17,649` TC2 vs. `14,609` BC2; `0.0688` vs. `0.0650 Å`). In `PD-L1 Fixed-100` (where per-structure JSONL records are retained), after symmetric Leave-One-Worst-Out (LOWO) TC2 remained cleaner on **`4/5`** raw metrics: `C–N >12σ` (**`4.33%` vs. `5.45%`**), twisted `ω` (**`136` vs. `204`**), `inter_clashes` (**`13,864` vs. `15,566`**), and `C–N` MAE (**`0.0627` vs. `0.0673 Å`**), while `cis`-nonPro was `2` vs. `1`.

---

## 5. Cross-Backend Parity, Reproducibility & Opt-Out Controls

- **7-backend cross-platform parity (`CUDA` / `Cloud TPU` / `Apple Silicon Metal`):** See [benchmarks.md Section 3](benchmarks.md#3-live-cross-platform-numerical-parity-v200-vs-stock-jax) for live same-host `L = 179` 4-recycle validation parity (`ΔpLDDT ≤ 0.0029`, `Cα RMSD 0.14–0.43 Å`, `all_finite=True`) across RTX PRO 6000, H100 SXM5, RTX 5090, L40S, A100 PCIe, Cloud TPU `v6e-1`, and Apple M5 Max. Throughput, `L = 200–800` step scaling, and complex-size results are also documented in [benchmarks.md](benchmarks.md).
- **Empirical trajectory early exit (`default: safe`):** All A/B studies above ran with `--early-exit off`. For production campaigns, `--early-exit safe` (`36,313`-trajectory calibration, **`695/695` (`100%`)** accepted winners retained, automatically bypassed for uncalibrated modalities, unsupported configurations, or `i_pTM` thresholds below `0.70`) is documented in [early_exit.md](early_exit.md).
- **Exact precision & opt-out controls:**

```bash
# Regenerate the light/dark fidelity & quality summary SVGs
python -m benchmarks.plot_fidelity_v200 --out-dir docs/.assets

# Disable early exit (lossless full 140-round trajectories; also forced by --core benchmark)
turbocraft2 design examples/pdl1.json --early-exit off

# Revert entirely to stock upstream JAX kernels and JAX validation
turbocraft2 design examples/pdl1.json --set fast_kernels=false --early-exit off
# Equivalent env vars: AFM_DISABLE=1 BC2_CUDA_CFAF2_VAL=0
# Default precision guards (already ON by default): BC2_CUDA_FP8=0 AFM_SM_TF32=0
```
