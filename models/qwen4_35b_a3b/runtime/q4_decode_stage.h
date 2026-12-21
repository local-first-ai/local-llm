// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>

#include "q4_acceptance.h"

namespace q4 {

// The graph carries token IDs and FP32 evidence as opaque bytes between
// host stages. The device only copies these packets, without FP16 conversion.
struct DraftPacket {
  int32_t tokens[16];
  DraftEvidence evidence[7];
};
static_assert(sizeof(DraftPacket) <= 256);

struct GraphDraft {
  int width = 0;  // Zero for a supplied block, including AR and prompt lookup.
  int minimum = 2;
  float tau = 0;
  const AcceptanceController *controller = nullptr;
  DraftPolicy policy = DraftPolicy::Confidence;
  AcceptancePlan plan;
  double ms = 0;
};

class DecodeStage {
 public:
  static constexpr int kHeader = 128;
  static constexpr int kCount = 4;
  inline static constexpr const char *names[kCount] = {
      "draft_exchange", "acceptance_exchange", "ple_exchange", "score_exchange"};
  inline static constexpr size_t capacity[kCount] = {256, 262144, 262144, 65536};

  bool Bind(void *data, size_t bytes, int index) {
    if (index < 0 || index >= kCount || !data || bytes != capacity[index] + kHeader * 4) return false;
    words_ = static_cast<uint32_t *>(data);
    return true;
  }
  void Begin(uint32_t gen) {
    std::memset(words_, 0, kHeader * 4);
    __atomic_store_n(words_ + 64, gen, __ATOMIC_RELEASE);
  }
  bool Wait(uint32_t gen, const std::atomic<bool> &finished) const {
    while (__atomic_load_n(words_, __ATOMIC_ACQUIRE) != gen) {
      if (finished.load(std::memory_order_acquire)) return false;
      std::this_thread::yield();
    }
    return __atomic_load_n(words_ + 2, __ATOMIC_ACQUIRE) == 0;
  }
  void *Payload() const { return words_ + kHeader; }
  void Reply(uint32_t gen) { __atomic_store_n(words_ + 32, gen, __ATOMIC_RELEASE); }
  bool Completed(uint32_t gen) const {
    return gen != 0 && __atomic_load_n(words_ + 1, __ATOMIC_ACQUIRE) == gen &&
           __atomic_load_n(words_ + 2, __ATOMIC_ACQUIRE) == 0;
  }

 private:
  uint32_t *words_ = nullptr;
};
}  // namespace q4
