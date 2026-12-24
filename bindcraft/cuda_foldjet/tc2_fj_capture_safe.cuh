// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0 AND MIT
// Scoped cuBLAS submission for eager calls and XLA-owned command buffers.
#pragma once

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <array>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <vector>

namespace tc2_fj_runtime {

constexpr size_t kCublasWsBytes = 32ULL << 20;

// The eager pool retains stream affinity. Graph recording instead leases a
// prewarmed handle for submission only. The workspace belongs to the XLA call,
// so concurrent replays never reference a shared handle-owned allocation.
class ScopedCublasHandle {
  struct Slot {
    std::mutex mutex;
    cublasHandle_t handle = nullptr;
  };
  static Slot& slot(int dev, uintptr_t index) {
    static std::mutex mutex;
    static std::map<int, std::array<Slot, 2>> slots;
    std::lock_guard<std::mutex> lock(mutex);
    return slots[dev][index % 2];
  }
  static auto& eager_pool() {
    static std::map<std::pair<int, uintptr_t>, std::vector<cublasHandle_t>> pool;
    return pool;
  }
  static std::mutex& eager_mutex() {
    static std::mutex mutex;
    return mutex;
  }
  static bool bind(cublasHandle_t h, cudaStream_t stream, void* ws) {
    // SetStream resets the workspace, even on a previously bound handle.
    return cublasSetStream(h, stream) == CUBLAS_STATUS_SUCCESS &&
           (!ws || cublasSetWorkspace(h, ws, kCublasWsBytes) == CUBLAS_STATUS_SUCCESS);
  }

 public:
  static cudaError_t warmup(int dev) {
    for (int i = 0; i < 2; ++i) {
      Slot& s = slot(dev, i);
      std::lock_guard<std::mutex> lock(s.mutex);
      if (s.handle) continue;
      cublasHandle_t h = nullptr;
      if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) return cudaErrorInitializationError;
      cudaStream_t stream = nullptr;
      void* ws = nullptr;
      constexpr size_t matrix = 16 * 16 * sizeof(uint16_t);
      cudaError_t err = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
      if (err == cudaSuccess) err = cudaMalloc(&ws, kCublasWsBytes + 3 * matrix);
      if (err == cudaSuccess) {
        auto* a = static_cast<uint8_t*>(ws) + kCublasWsBytes;
        const float alpha = 1.f, beta = 0.f;
        err = cudaMemsetAsync(a, 0, 3 * matrix, stream);
        if (err == cudaSuccess && (!bind(h, stream, ws) ||
            cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 16, 16, 16,
                         &alpha, a, CUDA_R_16BF, 16, a + matrix, CUDA_R_16BF, 16,
                         &beta, a + 2 * matrix, CUDA_R_16BF, 16,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS))
          err = cudaErrorInitializationError;
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
        if (err == cudaSuccess && !bind(h, nullptr, nullptr)) err = cudaErrorInitializationError;
      }
      if (ws && cudaFree(ws) != cudaSuccess) err = cudaErrorInitializationError;
      if (stream && cudaStreamDestroy(stream) != cudaSuccess) err = cudaErrorInitializationError;
      if (err != cudaSuccess) {
        cublasDestroy(h);
        return err;
      }
      s.handle = h;
    }
    return cudaSuccess;
  }

  ScopedCublasHandle(int dev, cudaStream_t stream, void* workspace = nullptr)
      : key_(dev, reinterpret_cast<uintptr_t>(stream)) {
    if (workspace) {
      Slot& s = slot(dev, key_.second >> 4);
      lease_ = std::unique_lock<std::mutex>(s.mutex);
      handle_ = s.handle;
    } else {
      cudaStreamCaptureStatus status;
      if (stream && (cudaStreamIsCapturing(stream, &status) != cudaSuccess ||
                     status != cudaStreamCaptureStatusNone)) return;
      {
        std::lock_guard<std::mutex> lock(eager_mutex());
        auto& handles = eager_pool()[key_];
        if (!handles.empty()) {
          handle_ = handles.back();
          handles.pop_back();
        }
      }
      if (!handle_ && cublasCreate(&handle_) != CUBLAS_STATUS_SUCCESS) return;
    }
    ok_ = handle_ && bind(handle_, stream, workspace);
  }
  ~ScopedCublasHandle() {
    if (handle_ && !lease_.owns_lock()) {
      std::lock_guard<std::mutex> lock(eager_mutex());
      eager_pool()[key_].push_back(handle_);
    }
  }
  ScopedCublasHandle(const ScopedCublasHandle&) = delete;
  ScopedCublasHandle& operator=(const ScopedCublasHandle&) = delete;
  cublasHandle_t get() const { return ok_ ? handle_ : nullptr; }

 private:
  std::pair<int, uintptr_t> key_;
  std::unique_lock<std::mutex> lease_;
  cublasHandle_t handle_ = nullptr;
  bool ok_ = false;
};

}  // namespace tc2_fj_runtime
