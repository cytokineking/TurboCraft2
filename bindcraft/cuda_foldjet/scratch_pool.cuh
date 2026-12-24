// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0 AND MIT
// Per-(device, stream) persistent monotonic scratch allocator and race-free
// cuBLAS handle pool for zero-PyTorch JAX XLA FFI extensions.
#pragma once

#include <cuda_runtime.h>
#include "tc2_fj_capture_safe.cuh"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tc2_fj_runtime {

struct DevStreamKey {
  int dev;
  uintptr_t stream;
  bool operator==(const DevStreamKey& o) const {
    return dev == o.dev && stream == o.stream;
  }
};

struct DevStreamKeyHash {
  size_t operator()(const DevStreamKey& k) const {
    size_t h1 = std::hash<int>{}(k.dev);
    size_t h2 = std::hash<uintptr_t>{}(k.stream);
    return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
  }
};

struct ScratchSlab {
  void* ptr = nullptr;
  size_t bytes = 0;
};

struct StreamScratch {
  std::mutex mutex;
  ScratchSlab ordinary;
};

class ScratchPool {
 public:
  using Lease = std::unique_lock<std::mutex>;

  static ScratchPool& instance() {
    static ScratchPool pool;
    return pool;
  }

  // Entries are stable for the life of the pool. The caller owns the stream
  // lock through the last submission, including on early error returns.
  cudaError_t acquire(int dev, cudaStream_t stream, size_t need, void** out_ptr, Lease& lease) {
    *out_ptr = nullptr;
    if (!need) return cudaSuccess;
    // Graph lifetimes are owned by XLA. Never pin a pool slab by capture ID.
    cudaStreamCaptureStatus status;
    auto err = cudaStreamIsCapturing(stream, &status);
    if (err != cudaSuccess) return err;
    if (status != cudaStreamCaptureStatusNone) return cudaErrorStreamCaptureUnsupported;
    StreamScratch* entry;
    {
      std::lock_guard<std::mutex> guard(mu_);
      entry = &streams_[{dev, reinterpret_cast<uintptr_t>(stream)}];
    }
    lease = Lease(entry->mutex);
    auto& slab = entry->ordinary;
    if (slab.bytes < need) {
      if (need > SIZE_MAX - 255) return cudaErrorInvalidValue;
      const size_t bytes = (need + 255) & ~size_t(255);
      if (slab.ptr) {
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) return err;
        err = cudaFree(slab.ptr);
        if (err != cudaSuccess) return err;
        slab = {};
      }
      void* ptr = nullptr;
      err = cudaMalloc(&ptr, bytes);
      if (err != cudaSuccess) return err;
      slab = {ptr, bytes};
    }
    *out_ptr = slab.ptr;
    return cudaSuccess;
  }

  size_t total_bytes(int dev) {
    size_t total = 0;
    for (const auto& item : snapshot(dev)) {
      auto& entry = *item.second;
      Lease lock(entry.mutex);
      total += entry.ordinary.bytes;
    }
    return total;
  }

  size_t release(int dev) {
    size_t freed = 0;
    int original;
    if (cudaGetDevice(&original) != cudaSuccess) return 0;
    for (const auto& item : snapshot(dev)) {
      auto& entry = *item.second;
      Lease lock(entry.mutex);
      auto& slab = entry.ordinary;
      if (!slab.ptr || cudaSetDevice(item.first.dev) != cudaSuccess) continue;
      auto stream = reinterpret_cast<cudaStream_t>(item.first.stream);
      cudaStreamCaptureStatus status;
      if (cudaStreamIsCapturing(stream, &status) != cudaSuccess ||
          status != cudaStreamCaptureStatusNone) continue;
      if (cudaStreamSynchronize(stream) == cudaSuccess && cudaFree(slab.ptr) == cudaSuccess) {
        freed += slab.bytes;
        slab = {};
      }
    }
    cudaSetDevice(original);
    return freed;
  }

 private:
  using Entries = std::vector<std::pair<DevStreamKey, StreamScratch*>>;
  Entries snapshot(int dev) {
    std::lock_guard<std::mutex> guard(mu_);
    Entries entries;
    for (auto& kv : streams_)
      if (dev < 0 || kv.first.dev == dev) entries.emplace_back(kv.first, &kv.second);
    return entries;
  }

  std::mutex mu_;
  std::unordered_map<DevStreamKey, StreamScratch, DevStreamKeyHash> streams_;
};

struct ScratchArena {
  uint8_t* base = nullptr;
  size_t off = 0;

  explicit ScratchArena(void* p) : base(static_cast<uint8_t*>(p)), off(0) {}

  template <typename T>
  T* alloc(size_t count) {
    off = (off + 255u) & ~size_t(255u);
    T* p = reinterpret_cast<T*>(base + off);
    off += count * sizeof(T);
    return p;
  }

  static size_t align256(size_t bytes) {
    return (bytes + 255u) & ~size_t(255u);
  }
};

}  // namespace tc2_fj_runtime
