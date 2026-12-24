# Third-Party Notices for `bindcraft/cuda_foldjet`

This directory contains zero-PyTorch JAX XLA FFI wrappers (`foldjet_*_ffi.cu`, `foldjet_ops.py`, `build.py`) around CUDA kernels vendored and adapted from **FoldJet Engine** (`CSSB-SNU/foldjet-engine`) and **Anthropic's `uplifting-biomolecular-modeling`** (`f4f62fa6592ae4938d49b1757bea0cfeff9f468e`). No CUTLASS, CuTe, FlashAttention-3 source headers, or PyTorch headers are vendored or required at build or runtime.

## Per-Directory License Summary

| Path | License | Upstream Attribution & Modifications |
|---|---|---|
| `vendor/trimul_sm80/*` | **MIT** | FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`); text in `THIRD_PARTY_LICENSE_FOLDJET_MIT.txt`. Modified in `wide_k1.cuh`/`wide_k1b.cuh` to use explicit mask select (`mask ? val : 0.f`) preventing `NaN * 0` leakage, and in `wide_k3.cuh`/`wide_bwd.cuh` (via FFI wrapper) for optional `add_residual=false` delta-only output and AF2 biases. |
| `vendor/triattn_sm80/*` | **MIT** | FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`); text in `THIRD_PARTY_LICENSE_FOLDJET_MIT.txt`. Used with zero-PyTorch FFI wrapper supporting AF2 `gating_b`/`output_b` biases, device-side all-dead-key guard, and `dW`-stripped backward. |
| `vendor/triattn_sm90/*` (`sm90.cuh`, `triattn_sm90_core.cuh`, `triattn_mod_sm90.cuh`, `triattn_bwd_sm90.cuh`) | **MIT** | FoldJet Engine (`Copyright (c) 2026 Sanggeun Park`); text in `THIRD_PARTY_LICENSE_FOLDJET_MIT.txt`. Raw-PTX Hopper `sm_90a` WGMMA + TMA kernels (no CUTLASS/CuTe/FA3 source code). Stripped PyTorch `ATen`/`c10`/`pybind11` host wrappers; added AF2 `gating_b` backward bias, device-side `any_live` + `row_valid` dead-key/row guards, optional `add_residual` template mode, and `dW`-stripped `tri_gate_bwd_sm90` (skipping `tri_wgrad`/`tri_grad_reduce`/`tri_param_finish`). Algorithmic designs follow FlashAttention-3 (Tri Dao et al., BSD-3-Clause: warpgroup ping-pong / scheduler barriers / RS relabelling), FlashAttention-4 (lazy rescaling), and Anthropic's `triattn_m1` bias-init accumulator. |
| `vendor/trimul_sm90/*` (`tmn_ptx.cuh`, `common/tmn_math.cuh`, `tmn_kernels.cuh`, `save_k3.cuh`, `front_mn_primitives.cuh`, `front_primitives.cuh`, `warp_primitives.cuh`, `common_recompute.cuh`, `ln_recompute.cuh`, `single_output_kernel.cuh`, `single_wg.inc`, `single_b7_joint.cuh`) | **Apache-2.0** | Derived from Anthropic `uplifting-biomolecular-modeling` @ `f4f62fa6592ae4938d49b1757bea0cfeff9f468e` (`Copyright 2026 Anthropic, PBC`, Apache-2.0; full text in `THIRD_PARTY_LICENSE_APACHE2.txt`, upstream `NOTICE` verbatim in `THIRD_PARTY_NOTICE_ANTHROPIC.txt`) and FoldJet Engine's single-direction H100 training extensions (`Copyright (c) 2026 Sanggeun Park`, SPDX `Apache-2.0`). Modified by Ariax Bio (2026) to add AF2 linear biases (`bp`, `bg`, `bo`, `bgo`), optional `add_residual` mode, explicit mask-select `NaN` safety, direct 1D `seq_mask_u8` indexing in `B7`, and `dW`-stripped backward paths (`B1_SAVE_DW=0`, `B7_SAVE_DW=0`). |

## License Texts Included in This Directory
- `THIRD_PARTY_LICENSE_FOLDJET_MIT.txt` — MIT License (FoldJet Engine, Copyright (c) 2026 Sanggeun Park)
- `THIRD_PARTY_LICENSE_APACHE2.txt` — Apache License, Version 2.0
- `THIRD_PARTY_NOTICE_ANTHROPIC.txt` — Anthropic `uplifting-biomolecular-modeling` `NOTICE` (verbatim)

## Runtime / Build Dependencies (Not Redistributed)
- NVIDIA CUDA Toolkit headers & libraries (`cuda.h`, `cuda_runtime.h`, `cuda_bf16.h`, `cublas_v2.h`, `libcudart`, `libcublas`, `libcublasLt` (SM120), `libcuda` driver API for `cuTensorMapEncodeTiled` via `cudaGetDriverEntryPointByVersion`) under the NVIDIA CUDA Toolkit EULA.
- JAX XLA FFI headers (`jax.ffi.include_dir()`, Apache-2.0) at compile time only.
