// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

namespace q4 {

// Optional speculative reads only. The exact router never consumes these scores.
// QN1E (pre-attention to L+1) and QN2R (routed to L+2) use little-endian binary16 biases and signed int8 transition rows.
template <bool Preview>
class Q4RouteTable {
 public:
  static constexpr int kLayers = Preview ? 38 : 37, kExperts = 256, kTop = 8;
  static constexpr int kRecord = kExperts * (2 + kExperts);
  static constexpr int kBytes = 4 + kLayers * kRecord;

  bool Load(const std::string &path) {
    table_.clear();
    bias_.clear();
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in || in.tellg() != kBytes) return false;
    in.seekg(0);
    std::vector<uint8_t> data(kBytes);
    if (!in.read(reinterpret_cast<char *>(data.data()), kBytes) ||
        std::memcmp(data.data(), Preview ? "QN1E" : "QN2R", 4)) return false;
    std::vector<float> bias(kLayers * kExperts);
    for (int l = 0; l < kLayers; ++l) {
      for (int e = 0; e < kExperts; ++e) {
        const auto *p = data.data() + 4 + l * kRecord + e * 2;
        const int half = p[0] | (p[1] << 8);
        const int exp = (half >> 10) & 31;
        if (exp == 31) return false;
        const int sig = (half & 1023) + (exp ? 1024 : 0);
        bias[l * kExperts + e] = std::ldexp(float(half & 32768 ? -sig : sig), exp ? exp - 25 : -24);
      }
    }
    table_.swap(data);
    bias_.swap(bias);
    return true;
  }

  // More rows inflate the union score even for weak predictions.
  static float PreviewThreshold(int rows) {
    return rows == 1 ? 0.40f : (rows <= 3 ? 0.50f : 0.60f);
  }

  // Training and inference both use the same per-row, pre-fusion top eight.
  static void EarlyIds(const float *logits, int rows, int32_t *ids) {
    for (int r = 0; r < rows; ++r) {
      int order[kExperts];
      std::iota(order, order + kExperts, 0);
      const float *row = logits + r * kExperts;
      std::partial_sort(order, order + kTop, order + kExperts,
                        [&](int a, int b) { return row[a] > row[b]; });
      std::copy_n(order, kTop, ids + r * kTop);
    }
  }

  bool Loaded() const { return !table_.empty(); }

  // Rank the probability of at least one hit across all rows in a verifier block.
  int Rank(int layer, int rows, const int32_t *ids, int *eids, float *probs) const {
    if (!Loaded() || layer < 0 || layer >= kLayers || rows <= 0) return 0;
    const auto *rec = table_.data() + 4 + layer * kRecord;
    const auto *trans = reinterpret_cast<const int8_t *>(rec + kExperts * 2);
    alignas(64) float miss[kExperts];
    std::fill_n(miss, kExperts, 1.f);
    for (int r = 0; r < rows; ++r) {
      alignas(64) int16_t sums[kExperts] = {};
      for (int k = 0; k < kTop; ++k) {
        int id = ids[r * kTop + k];
        if (unsigned(id) >= kExperts) return 0;
        const auto *v = trans + kExperts * id;
        for (int e = 0; e < kExperts; ++e) sums[e] += v[e];
      }
      for (int e = 0; e < kExperts; ++e) {
        miss[e] *= 1.f - std::clamp(bias_[layer * kExperts + e] + sums[e] * (1.f / 512), 0.f, 1.f);
      }
    }
    int order[kExperts];
    std::iota(order, order + kExperts, 0);
    std::partial_sort(order, order + 32, order + kExperts,
                      [&](int a, int b) { return miss[a] < miss[b]; });
    for (int i = 0; i < 32; ++i) {
      eids[i] = order[i];
      probs[i] = 1.f - miss[order[i]];
    }
    return 32;
  }

 private:
  std::vector<uint8_t> table_;
  std::vector<float> bias_;
};

using Q4Next2 = Q4RouteTable<false>;
using Q4Preview = Q4RouteTable<true>;

}  // namespace q4
