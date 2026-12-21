// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>

namespace q4 {
// Ten full-attention layers share one DMA staging area. Host storage has
// identical FP16 bits and head strides. Only written positions are touched.
class KvCache {
 public:
  static constexpr int kLayers = 10;
  static constexpr int kHeads = 2;
  static constexpr size_t kRowBytes = 256 * sizeof(uint16_t);

  bool Init(int capacity, void *key, void *value) {
    if (capacity <= 0 || !key || !value) return false;
    stride_ = size_t(capacity) * kRowBytes;
    staging_[0] = static_cast<uint8_t *>(key);
    staging_[1] = static_cast<uint8_t *>(value);
    host_.reset(new (std::nothrow) uint8_t[kLayers * 2 * kHeads * stride_]);
    return host_ != nullptr;
  }

  void LoadPrefix(int layer, int positions) {
    if (!host_ || !positions) return;
    Copy(layer, 0, positions, true);
    std::atomic_thread_fence(std::memory_order_seq_cst);
  }

  void StoreRows(int layer, int position, int count) {
    if (!host_) return;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    Copy(layer, position, count, false);
  }

 private:
  void Copy(int layer, int position, int count, bool upload) {
    for (int kind = 0; kind < 2; ++kind) {
      auto *bank = host_.get() + (layer * 2 + kind) * kHeads * stride_;
      for (int head = 0; head < kHeads; ++head) {
        size_t offset = head * stride_ + position * kRowBytes;
        auto *cpu = bank + offset;
        auto *dma = staging_[kind] + offset;
        std::memcpy(upload ? dma : cpu, upload ? cpu : dma, count * kRowBytes);
      }
    }
  }

  size_t stride_ = 0;
  uint8_t *staging_[2]{};
  std::unique_ptr<uint8_t[]> host_;
};
}  // namespace q4
