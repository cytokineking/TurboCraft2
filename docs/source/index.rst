.. TurboCraft2 documentation master file.

TurboCraft2 documentation
=========================

TurboCraft2 is an independent hardware-accelerated fork of BindCraft2 delivering **up to 8.6× faster VHH design (10.6× with balanced early exit)**, **up to 13.5×–14.1× faster per-step AF2 scaling vs. BindCraft2 v1.0.0 (4.2×–7.7× vs. v1.0.4)**, and **2×–5× larger complexes (up to 1,920 aa)** — powered by **exact 16-bit AriaxFormers** across **NVIDIA CUDA GPUs**, **Google Cloud TPUs (`v5e`, `v5p`, `v6e`)**, and **Apple Silicon (Metal)** while preserving the exact BindCraft2 design algorithm, weights, and acceptance filters. It combines AlphaFold 2, ProteinMPNN, structural filtering, and native Mol-1 co-folding for de novo miniproteins, scaffolded binders, cyclic peptides, antibody formats, and conformational design.

Explore the documentation below to learn how TurboCraft2 works, choose the right design approach for your project, and get started with your own designs.

.. raw:: html

   <p>
     <a class="bc2-cta-button" href="design-guide.html" title="Learn how BC2 works, choose a design modality, and understand the workflow end to end">Design Guide</a>
     <a class="bc2-cta-button" href="installation.html" title="Install TurboCraft2, check the install, and run campaigns locally, on clusters, or in containers">Installation and Troubleshooting</a>
     <a class="bc2-cta-button" href="benchmarks.html" title="View multi-GPU CUDA, Google Cloud TPU, and Apple Silicon Metal benchmarks, Mol-1 parity, and methodology">Benchmarks</a>
     <a class="bc2-cta-button" href="fidelity_and_quality.html" title="View IEEE-FP32 oracle parity, cf-af2 vs. JAX cross-scoring, multi-modality A/B studies, and FP64 stereochemistry validation">Quality &amp; Fidelity</a>
     <a class="bc2-cta-button" href="early_exit.html" title="Learn how TurboCraft2 empirical early exit (default safe) accelerates accepted and elite i_pTM >= 0.80 design yield across modalities">Early Exit</a>
     <a class="bc2-cta-button" href="reference.html" title="Look up every BC2 setting, its default, and what it controls">Reference Documentation</a>
     <a class="bc2-cta-button" href="outputs.html" title="Understand BC2's output files, measurements, and how to rank and filter designs">Outputs and Measurements</a>
     <a class="bc2-cta-button" href="examples.html" title="Browse worked example campaigns you can run or copy as a starting point">Examples</a>
   </p>
   <style>
     .bc2-cta-button,
     .bc2-cta-button:visited {
       display: inline-block;
       margin: 0.5em 0.5em 1em 0;
       padding: 0.6em 1.4em;
       border-radius: 0.4em;
       background-color: var(--color-brand-primary);
       color: var(--color-background-primary);
       font-weight: 600;
       text-decoration: none;
     }
     .bc2-cta-button:hover,
     .bc2-cta-button:visited:hover {
       background-color: var(--color-brand-content);
       color: var(--color-background-primary);
       text-decoration: none;
     }
   </style>

.. toctree::
   :maxdepth: 2
   :caption: Contents:
   :hidden:

   design-guide
   installation
   benchmarks
   fidelity_and_quality
   early_exit
   reference
   outputs
   examples

