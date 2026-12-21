// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "q4_reuse_table.h"

namespace q4 {

// Temporal hints only. Row zero is always committed by B=1 and DFlash.
// The remaining rows must wait for verification, even if they look likely.
class CrossToken {
 public:
  static constexpr int kLayers = 40, kExperts = 256, kTop = 8, kRows = 16;
  static constexpr unsigned kThreshold = 102;  // 40% in units of 1/255.

  void Reset() {
    history_.fill(0);
    std::fill(scores_.begin(), scores_.end(), 0);
    rows_.fill(0);
  }

  void Observe(int layer, const int32_t *ids, int rows) {
    // Layer 39 has no full training trace. Use the pooled late-layer band.
    rows_[layer] = rows;
    Advance(layer, ids, 1);
    std::copy_n(ids + kTop, (rows - 1) * kTop, pending_[layer].begin());
  }

  void Commit(int accepted) {
    for (int l = 0; l < kLayers; ++l) {
      const int extra = std::min<int>(accepted, rows_[l]) - 1;
      if (extra > 0) Advance(l, pending_[l].data(), extra);
      rows_[l] = 0;
    }
  }

  const std::vector<uint8_t> &Scores() const { return scores_; }

  // At routing time only the first row is guaranteed to commit. For
  // larger blocks retain some weight on the existing cache-use counts.
  struct Retention {
    const CrossToken *model;
    const std::vector<uint32_t> &freq;

    uint32_t operator[](int g) const {
      if (!model) return freq[g];
      const uint32_t reuse = model->scores_[g];
      // A cache use adds 16 to freq. Give the temporal term 16 times
      // less weight when forecasting a union from the first row alone.
      return 10 * freq[g] + (model->rows_[g / kExperts] > 1 ? 1 : 16) * reuse;
    }
  };

  // The existing probability gates still apply to the reranked logits.
  // Change only the first row of the predictor, never the exact router.
  void Boost(int layer, float *logits) const {
    for (int e = 0; e < kExperts; ++e)
      logits[e] += scores_[layer * kExperts + e] * (0.5f / 255);
  }

  // At most one extra candidate per layer, before Next1 and Early run.
  // Prefer a cheap RAM copy on ties. In-flight work is never duplicated.
  int Candidate(int layer, const std::vector<int> &l1, const std::vector<int> &l2,
                const std::vector<uint8_t> &state) const {
    unsigned best = kThreshold;
    int pick = -1;
    for (int g = layer * kExperts; g < (layer + 1) * kExperts; ++g) {
      const unsigned p = scores_[g];
      if (p < best || l1[g] >= 0 || state[g]) continue;
      if (p == best && pick >= 0 && (l2[pick] >= 0 || l2[g] < 0)) continue;
      best = p;
      pick = g;
    }
    return pick;
  }

 private:
  template <class T>
  void Advance(int layer, const T *ids, int count) {
    auto *h = history_.data() + layer * kExperts;
    for (int e = 0; e < kExperts; ++e) h[e] = uint16_t(unsigned(h[e]) << count);
    for (int r = 0; r < count; ++r)
      for (int k = 0; k < kTop; ++k)
        h[ids[r * kTop + k]] |= 1U << (count - 1 - r);
    const auto *table = kReuseProbability[layer / 8];
    const auto *last = ids + (count - 1) * kTop;
    for (int e = 0; e < kExperts; ++e) {
      int key = __builtin_popcount(h[e] >> 4) * 24 + ((h[e] >> 1) & 7) * 3 +
                (h[e] & 1) + int(e == last[0] || e == last[1]);
      scores_[layer * kExperts + e] = table[key];
    }
  }

  std::array<uint16_t, kLayers * kExperts> history_{};
  std::vector<uint8_t> scores_ = std::vector<uint8_t>(kLayers * kExperts);
  std::array<std::array<uint8_t, (kRows - 1) * kTop>, kLayers> pending_{};
  std::array<int, kLayers> rows_{};
};

}  // namespace q4
