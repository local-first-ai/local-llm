// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

namespace q4 {
// The first 200 replacement roles protect five experts in each layer.
// Slot numbers sent to the accelerator always refer to physical addresses.
class Q4HotSlots {
 public:
  static constexpr int kPerLayer = 5;
  static constexpr int kExperts = 256;

  void Reset(int slots) {
    slots_.resize(slots);
    std::iota(slots_.begin(), slots_.end(), 0);
    roles_ = slots_;
  }
  int Slot(int role) const { return slots_[role]; }
  int Role(int slot) const { return roles_[slot]; }

  template <typename Scores>
  void Promote(int layer, int slot, uint32_t score, const std::vector<int> &tags,
               const Scores &freq) {
    int victim = -1;
    for (int r = layer * kPerLayer; r < (layer + 1) * kPerLayer; ++r) {
      const int g = tags[Slot(r)];
      const uint32_t candidate = g >= 0 && g / kExperts == layer ? freq[g] : 0U;
      if (candidate < score) {
        victim = Slot(r);
        score = candidate;
        if (!score) break;
      }
    }
    if (victim < 0) return;
    std::swap(slots_[roles_[slot]], slots_[roles_[victim]]);
    std::swap(roles_[slot], roles_[victim]);
  }

 private:
  std::vector<int> slots_, roles_;
};
}  // namespace q4
