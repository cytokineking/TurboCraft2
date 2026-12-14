# TurboCraft2

**Up to 2.84× faster end-to-end binder design campaigns, up to 3.04× faster on nanobodies, up to 72% lower GPU memory, and major speed & capacity unlocks on 16–24 GB consumer GPUs — on NVIDIA GPUs and Apple Silicon Macs.**

TurboCraft2 is an independent accelerated fork maintained by **Ariax Bio, LLC** and derived from **[BindCraft2](https://github.com/PacesaLab/BindCraft2)** (`b972681`). The BindCraft2 contributors developed the binder design workflow; TurboCraft2 keeps full workflow, preset, and CLI compatibility while accelerating design, compilation, and structure validation on NVIDIA CUDA (12 & 13) GPUs and Apple Silicon Macs (Metal backend ported from [FreeBindCraft](https://github.com/cytokineking/FreeBindCraft); see [NOTICE](NOTICE)).

[Quickstart](#quickstart) · [Benchmarks](#benchmarks) · [License](#license) · [Upstream BindCraft2 Guide](#upstream-bindcraft2-guide) · [Design guide](docs/source/design-guide.md) · [Docs](docs/source/installation.md) · [Citation](#citation-temporary)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/.assets/turbocraft2_hero_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/.assets/turbocraft2_hero_light.svg">
  <img alt="TurboCraft2 v1.0.3 vs. upstream BindCraft2 (b972681): paired 140-round campaign speedups on RTX PRO 6000, longest tested unchunked complexes reaching 1,280 aa across L40, A100, H100, and RTX PRO 6000, and memory and step-speed scaling" src="docs/.assets/turbocraft2_hero_light.svg">
</picture>

- **2.3×–2.8× faster end-to-end binder campaigns:** Across four server NVIDIA GPUs, `v1.0.3` completes four variable-length `PD-L1` trajectories (140 rounds each, 8 candidate refolds) in **3.9–6.0 minutes** instead of 11.1–15.2 minutes (`2.27×–2.84×` faster than upstream). On RTX PRO 6000, a two-trajectory `IL-2R` receptor campaign (`457 aa`) drops from **18.5 to 7.3 minutes** (`2.56×`), and paired `VHH` nanobody / `scFv` antibody campaigns finish **2.23×–2.70× faster** end-to-end (`PD-L1 + VHH`: **3.1 min** vs. **8.4 min**, second trajectory **`57.4 traj/hr`**, **`3.04×`** upstream's `18.9 /hr`).
- **Major 16 GB & 24 GB consumer GPU speed & capacity unlocks (`v1.0.3`):** On physical **RTX 5080 (16 GB)** and **RTX 4090 (24 GB)** cards vs. `v1.0.2`, recalibrated unchunked tiers, native `cuda_async` pooling, and tiered background compilation deliver **`1.40×–1.63×`** faster warm steps (`457–640 aa`), turn **`OOM → PASS`** on full `IL-2R` (`457 aa` on 16 GB), `hIL2R_large` (`544 aa` on 24 GB), `512 aa` design steps (16 GB), and **`544 / 608 / 640 aa`** unchunked design steps (24 GB), and speed up cold multi-trajectory campaigns **`1.08×–1.28×`** (**`-109.7 s`** / **`+28%`** warm throughput on 24 GB variable-length `PD-L1`).
- **68%–72% lower peak GPU memory & 1,280 aa unchunked on all 4 server GPUs:** Native `cuda_async` memory pooling lowers peak GPU memory during the `457 aa` `IL-2R` campaign from **32.5–33.2 GiB to 9.1–10.5 GiB** (**32.8 → 9.6 GiB** on RTX PRO 6000, **22%–27%** lower than `v1.0.2`), and default-worker six-trajectory `PD-L1` runs finish **1.90× faster** using **88% less GPU memory** (`37.2 → 4.5 GiB`, 1 worker vs. 6 upstream workers). Single unchunked design steps (target + binder) now reach **`1,280 residues`** on **all four server GPUs** — unlocking **NVIDIA L40 48 GB** (`896 → 1,280 aa`, `+43%` vs. `v1.0.2`, `+107%` vs. upstream's `617 aa`) alongside RTX PRO 6000 (`13.2 s/step`), H100, and A100.
- **Faster first launch & repeat runs:** From an empty compilation cache, the first fixed-length `PD-L1` trajectory finishes in **93.8–137.6 s** across the four server GPUs (`2.29×–2.75×` faster than upstream; `280.2 → 90.0 s`, `3.11×`, on variable-length `PD-L1` RTX). With a persistent cache, repeat launches complete their first trajectory in **52.0–91.6 s** after a prior run (`1.60×–1.74×` vs. cached upstream) or **54.9–94.1 s** after `turbocraft2 warmup` (`1.55×–1.69×` vs. cached upstream, excluding one-time `77.3–110.7 s` warmup).
- **Native Apple Silicon (Metal) acceleration:** Runs out of the box on macOS arm64 — on an Apple M5 Max (`128 GB`, benchmarked at `v1.0.1`), the same four-trajectory `PD-L1` campaign completes in **10.8 minutes** (`23.4 /hr` warm), fixed `PD-L1` runs at **26.8 /hr** warm, and single unchunked design steps reach **1,024 residues** (`33.7 GiB` peak unified memory).

---

## Quickstart

From the root of a `TurboCraft2` checkout on Linux (NVIDIA CUDA 12/13) or macOS (Apple Silicon arm64), start in a terminal without an active Python or Conda environment:

```bash
bash install.sh
source .venv/bin/activate
```

`install.sh` auto-detects `cuda13`, `cuda12`, or `metal` and verifies the installed backend with `python -m bindcraft.selfcheck`. Both `turbocraft2` and `bindcraft` CLI entrypoints are installed and resolve to the same CLI. See the [installation and running guide](docs/source/installation.md) for clusters, containers, existing environments, and GPU/memory controls.

### Run your first design

```bash
turbocraft2 design examples/pdl1.json
```

The [PD-L1 campaign](examples/pdl1.json) selects the shipped [hPDL1 target](settings/target/hPDL1.json), writes outputs to `results/pdl1/`, and runs until it reaches 10 accepted binders (with no limit on design attempts).

To pre-compile a campaign once into a persistent cache before repeated or multi-worker launches:

```bash
turbocraft2 warmup examples/pdl1.json
```

To design humanized VHH binders against the same target:

```bash
turbocraft2 design examples/pdl1.json --modality VHH --humanize --set 'project_folder=results/pdl1_vhh'
```

---

## Benchmarks

Paired 140-round benchmark campaigns (`--core benchmark`, `workers_per_gpu=1`, identical seeds, binder lengths, and candidate refold counts under relaxed filters) comparing **TurboCraft2 `v1.0.3`** against **upstream BindCraft2 (`b972681`)** on server NVIDIA GPUs. Raw JSON provenance lives in [`benchmarks/ledger/`](benchmarks/ledger/):

| NVIDIA GPU | First Fixed PD-L1 Trajectory (Empty Cache) | 4 Variable-Length PD-L1 Trajectories (Total Wall) | IL-2R Campaign (`457 aa`, 2t Wall · Warm Rate) | IL-2R Peak GPU Memory | Longest Tested Unchunked Step |
| --- | --- | --- | --- | --- | --- |
| **RTX PRO 6000** (`96 GB`) | `257.9 → 93.8 s` (**`2.75×`**) | `11.1 → 3.9 min` (**`2.84×`**) | `18.5 → 7.3 min` (**`2.56×`**) · `19.2 /hr` | `32.8 → 9.6 GiB` (**`-71%`**) | `896 → 1,280 aa*` |
| **NVIDIA H100 PCIe** (`80 GB`) | `268.4 → 116.1 s` (**`2.31×`**) | `11.2 → 4.9 min` (**`2.27×`**) | `18.3 → 10.2 min` (**`1.79×`**) · `13.2 /hr` | `32.7 → 9.6 GiB` (**`-71%`**) | `896 → 1,280 aa*` |
| **NVIDIA A100 PCIe** (`80 GB`) | `285.7 → 124.5 s` (**`2.29×`**) | `13.1 → 5.7 min` (**`2.29×`**) | `27.0 → 12.8 min` (**`2.12×`**) · `10.3 /hr` | `32.5 → 9.1 GiB` (**`-72%`**) | `896 → 1,280 aa*` |
| **NVIDIA L40** (`48 GB`) | `353.2 → 137.6 s` (**`2.57×`**) | `15.2 → 6.0 min` (**`2.53×`**) | `38.2 → 17.3 min` (**`2.21×`**) · `7.5 /hr` | `33.2 → 10.5 GiB` (**`-68%`**) | `617 → 1,280 aa*` |

*\*`1,280 aa` was the largest single unchunked design step tested (target + binder); benchmark runs measure compute speed on matched prescribed work rather than experimental binding success.*

### Consumer 16 GB & 24 GB NVIDIA GPUs (`v1.0.3` vs. `v1.0.2`)

Matched same-GPU CUDA 13 benchmarks on physical **RTX 5080 (16 GB)** and **RTX 4090 (24 GB)** cards (`10/10` passing campaign pairs `design_hash`-paired, `0` new OOMs; raw JSON in [`benchmarks/ledger/supplemental/consumer_16gb_24gb_v103.json`](benchmarks/ledger/supplemental/consumer_16gb_24gb_v103.json)):

- **RTX 5080 (`16 GB`):** `457/480 aa` gradient steps **`1.63×` faster** (`4.56 → 2.80 s`, unchunked, `-3.69 GiB` NVML), `512 aa` grad **`OOM → PASS`** (`9.89 GiB`), full 2-trajectory **`IL-2R` (`457 aa`)** campaign **`OOM → PASS`** (`9.36 GiB` cold / `9.03 GiB` reload, `9.5 /hr`), and `PD-L1` cold campaigns **`1.08×–1.12×` faster** (`1.19×–1.20×` faster first trajectory).
- **RTX 4090 (`24 GB`):** `544 / 608 / 640 aa` gradient steps all **`OOM → PASS` unchunked** (`9.34 / 11.01 / 12.18 GiB`, `-6.7` to `-9.6 GiB` below `v1.0.2`'s OOM crash), `544–640 aa` validation **`1.48×–1.55×` faster**, full **`hIL2R_large` (`544 aa`)** campaign **`OOM → PASS`** (`11.88 GiB` cold, `7.0 /hr`), and `PD-L1` variable-length cold campaign **`1.28×` faster** (`507.1 → 397.4 s`, **`-109.7 s`**, warm rate **`+28%`**).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/.assets/turbocraft2_consumer_gpus_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/.assets/turbocraft2_consumer_gpus_light.svg">
  <img alt="TurboCraft2 v1.0.3 vs v1.0.2 on physical 16 GB RTX 5080 and 24 GB RTX 4090 consumer GPUs: unchunked step speedups, OOM-to-PASS unlocks up to 640 aa, and end-to-end 140-round campaign wall-time gains" src="docs/.assets/turbocraft2_consumer_gpus_light.svg">
</picture>

### Apple Silicon (Metal, benchmarked at `v1.0.1`)

TurboCraft2 also supports macOS arm64 via Metal (`v1.0.2–v1.0.3` changes target NVIDIA CUDA; Apple M5 Max `128 GB` results below come from the `v1.0.1` Metal ledger, comparing accelerated kernels against the same commit with `fast_kernels=false`):

- **140-round campaigns:** `PD-L1` fixed (`179 aa`): `153.2 s` first trajectory, **`26.8 /hr`** warm · `PD-L1` variable-length (4 trajectories): **`10.8 min`** total wall (`23.4 /hr` warm) · `IL-2R` (`457 aa`): **`3.4 /hr`** warm (`12.3 GiB` allocator peak on a `457 aa` step) · Longest tested unchunked single step: **`≤ 1,024 aa`** (`33.7 GiB` unified memory).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/.assets/turbocraft2_apple_silicon_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/.assets/turbocraft2_apple_silicon_light.svg">
  <img alt="TurboCraft2 v1.0.1 Apple Silicon M5 Max Metal step latencies, speedups vs matched portable Metal baseline, 140-round campaign throughput, and 1,024 aa unchunked single-step capacity" src="docs/.assets/turbocraft2_apple_silicon_light.svg">
</picture>

See **[Full benchmark results, methodology & technical notes](docs/source/benchmarks.md)** for `b972681 → v1.0.0 → v1.0.1 → v1.0.2 → v1.0.3` progression, consumer 16 GB & 24 GB tables, paired `VHH` & `scFv` antibody benchmarks, persistent-cache / `warmup` tables, 4-GPU capacity ladders, per-step scaling, numerical parity, and reproduction instructions.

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
