# CUDA Trunk Architecture

TurboCraft2's native CUDA Evoformer, Template, Extra-MSA, and StructureModule trunk kernels now live in the optional **[AriaxFormers](https://github.com/cytokineking/ariax-formers)** package (`ariax-formers`).

TurboCraft2 calls `AriaxFormers` directly through the thin, unpinned adapter layer in [`bindcraft/_engine/`](../bindcraft/_engine/):

- `bindcraft/_engine/__init__.py` — optional discovery, canonical `AFM_*` env alias resolution, pre-JAX backend detection, and `bundled_dir()` resolution.
- `bindcraft/_engine/cuda.py` — lazy CUDA adapter (`ariax_formers.jax` / `ariax_formers.core`) with automatic pure-JAX / cuEquivariance fallback when `ariax-formers` is absent or disabled (`fast_kernels=false`, `AFM_DISABLE=1`, or `AFM_BACKEND=cpu`).
- `bindcraft/_engine/metal.py` — lazy Apple Silicon Metal adapter (`ariax_formers.metal`).
- `bindcraft/_engine/tpu.py` — lazy Google Cloud TPU Pallas adapter (`ariax_formers.tpu`).

For native kernel ABI, dual-DSO (`libariax_formers_core_*.so.3` + `libariax_formers_jax_ffi.so`) packaging, tape planner tiers, and architecture-specific kernel details (`sm_80`/`sm_86`/`sm_89`/`sm_90a`/`sm_120a`), refer to the [`ariax-formers`](https://github.com/cytokineking/ariax-formers) repository documentation.
