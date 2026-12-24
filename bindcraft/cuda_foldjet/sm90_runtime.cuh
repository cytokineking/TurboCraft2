// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
#pragma once

#include <cuda_runtime.h>
#include <cudaTypedefs.h>
#include "kernel_runtime.cuh"

namespace tc2_sm90 {
using tc2_fj_runtime::set_smem;
using tc2_fj_runtime::sm_count;

inline PFN_cuTensorMapEncodeTiled_v12000 encoder() {
  // The driver entry point itself is process-wide. C++ serializes first use.
  static const auto fn = [] {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult qr = cudaDriverEntryPointSymbolNotFound;
#if CUDART_VERSION >= 12050
    auto status = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &qr);
#else
    auto status = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &qr);
#endif
    return status == cudaSuccess && qr == cudaDriverEntryPointSuccess
        ? reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p) : nullptr;
  }();
  return fn;
}

}  // namespace tc2_sm90
