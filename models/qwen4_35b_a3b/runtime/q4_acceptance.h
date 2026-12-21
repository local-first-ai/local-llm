// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "q4_acceptance_weights.h"

namespace q4 {

// The verifier consumes one anchor row plus a prefix of up to five drafts.
// Only the target model can accept a token. The controller selects a width.
enum class DraftPolicy { Confidence, Learned, Cutoff };

struct DraftEvidence {
  int32_t token;
  float probability, gap, entropy, raw_gap;
};

struct AcceptancePlan {
  int width = 0;
  float proposed = 0;  // Expected accepted drafts before truncation, excluding the anchor.
  float selected = 0;  // Same expectation for the selected prefix.
  float reads = 0;
};

class AcceptanceController {
 public:
  static constexpr int kMaxWidth = 6;
  using Input = std::array<float, 17>;

  static Input Features(const DraftEvidence *d, int n, int i) {
    float low = 1.f, sum = 0.f;
    for (int j = 0; j < n; ++j) {
      sum += d[j].probability;
      if (j < i) low = std::min(low, d[j].probability);
    }
    const auto &v = d[i];
    return {v.probability, std::min(v.gap, 10.f) / 4.f, v.entropy / 3.f,
            std::clamp(v.raw_gap, 0.f, 10.f) / 4.f,
            i ? d[i - 1].probability : -1.f, i + 1 < n ? d[i + 1].probability : -1.f,
            low, sum / n, i / 4.f, float(i == 0), float(i == 1), n / 5.f,
            float(v.token < 256), float(v.token < 2048), float(v.token >= 16000),
            float(i && v.token == d[i - 1].token), float(i + 1 < n && v.token == d[i + 1].token)};
  }

  static float Conditional(const Input &x) {
    namespace w = acceptance_weights;
    float z[3] = {w::b2[0], w::b2[1], w::b2[2]};
    for (int j = 0; j < 24; ++j) {
      float h = w::b1[j];
      for (int k = 0; k < 17; ++k) h += w::w1[j][k] * x[k];
      if (h > 0) {
        for (int k = 0; k < 3; ++k) z[k] += w::w2[k][j] * h;
      }
    }
    const float top = std::max({z[0], z[1], z[2]});
    float first = std::exp(z[0] - top);
    return first / (first + std::exp(z[1] - top) + std::exp(z[2] - top));
  }

  // Track only earlier, completed speculative rounds of this request.
  void Observe(int width, uint64_t demand_reads) {
    if (width < 2 || width > kMaxWidth) return;
    float ratio = float(demand_reads) / acceptance_weights::miss[width - 2];
    pressure_ += .25f * (std::clamp(ratio, .25f, 2.f) - pressure_);
  }

  AcceptancePlan Choose(const DraftEvidence *draft, int width, int minimum,
                        DraftPolicy policy = DraftPolicy::Learned) const {
    namespace w = acceptance_weights;
    AcceptancePlan result;
    if (!draft || width < 2 || width > kMaxWidth) return result;
    minimum = std::clamp(minimum, 2, width);
    float best = -1.f, survival = 1.f;
    for (int b = 2; b <= width; ++b) {
      const int i = b - 2;
      survival *= Conditional(Features(draft, width - 1, i));
      result.proposed += survival;
      if (b < minimum) continue;
      float reads = pressure_ * w::miss[i];
      float ms = w::draft_ms + w::verify[i] + w::extra_read_ms * (reads - w::miss[i]);
      float rate = (1.f + result.proposed) / std::max(ms, 1.f);
      const bool choose = policy == DraftPolicy::Cutoff
                              ? (b == minimum || survival >= .56f)
                              : rate > best;
      if (choose) {
        best = rate;
        result.width = b;
        result.selected = result.proposed;
        result.reads = reads;
      }
    }
    return result;
  }

 private:
  float pressure_ = 1.f;
};

}  // namespace q4
