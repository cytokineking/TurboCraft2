// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0
#pragma once

#include <cuda_runtime.h>
#include <mutex>
#include <map>
#include <set>
#include <tuple>

namespace tc2_fj_runtime {
// Attribute settings belong to a kernel on a particular device. Publish only
// successful calls so a failed initialization can be retried.
template <typename Kernel>
cudaError_t set_smem(Kernel kernel, int bytes, cudaStream_t stream = nullptr) {
  int device;
  cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess) return status;
  static std::mutex mutex;
  static std::set<std::tuple<int, const void*, int>> initialized;
  const auto key = std::make_tuple(device, reinterpret_cast<const void*>(kernel), bytes);
  std::lock_guard<std::mutex> lock(mutex);
  if (initialized.count(key)) return cudaSuccess;
  if (stream) {
    cudaStreamCaptureStatus capture;
    status = cudaStreamIsCapturing(stream, &capture);
    if (status != cudaSuccess) return status;
    if (capture != cudaStreamCaptureStatusNone) return cudaErrorStreamCaptureUnsupported;
  }
  status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (status == cudaSuccess) initialized.insert(key);
  return status;
}

inline int sm_count(int device, bool strict = false) {
  static std::map<int, int> counts;
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  int& count = counts[device];
  if (count <= 0) {
    int n = 0;
    if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || n <= 0)
      return strict ? 0 : 1;
    count = n;
  }
  return count;
}

// Resolve kernels without opt-in SMEM before the first capture on a device
// with lazy CUDA module loading. No dummy input buffers or launches needed.
template <typename... Kernels>
cudaError_t load_kernels(Kernels... kernels) {
  cudaFuncAttributes attributes{};
  for (const void* kernel : {reinterpret_cast<const void*>(kernels)...}) {
    auto status = cudaFuncGetAttributes(&attributes, kernel);
    if (status != cudaSuccess) return status;
  }
  return cudaSuccess;
}

// XLA may record on a different device or stream from the tracing thread.
// Only publish a capture target after every visible device is ready.
template <typename Init>
int warm_devices(Init init) {
  int original, count;
  cudaError_t err = cudaGetDevice(&original);
  if (err != cudaSuccess) return err;
  err = cudaGetDeviceCount(&count);
  if (err != cudaSuccess || count == 0) return cudaErrorInitializationError;
  for (int dev = 0; dev < count; ++dev) {
    err = cudaSetDevice(dev);
    if (err != cudaSuccess) break;
    err = sm_count(dev, true) > 0 ? init(dev) : cudaErrorInitializationError;
    if (err != cudaSuccess) break;
  }
  cudaError_t restored = cudaSetDevice(original);
  return err == cudaSuccess ? restored : err;
}
}  // namespace tc2_fj_runtime
