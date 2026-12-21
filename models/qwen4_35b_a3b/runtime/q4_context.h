// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>

namespace q4 {
struct Context {
  static constexpr int kLegacy = 2048;
  static constexpr int k32K = 32768;
  static constexpr int kBlock = 1024;
  static constexpr int kMaxDraftOutput = 4096;
  static constexpr int kTile = 256;
  static constexpr int kMaskStride = 2048;

  static constexpr bool Supported(int capacity) {
    return capacity == kLegacy || capacity == k32K;
  }
  static constexpr int PromptLimit(int capacity, int output) {
    if (!Supported(capacity) || output < 1 || output >= capacity) return 0;
    return capacity == kLegacy ? std::min(kBlock, capacity - output) : capacity - output;
  }
  static std::string Package(int capacity) {
    return "q4-context-" + std::to_string(capacity) + "-v3.msl";
  }

  // End with a near-full block so the draft receives 769..1024 recent
  // tokens for long inputs. All earlier target blocks end on tile boundaries.
  static constexpr int Next(int remaining) {
    if (remaining <= kBlock) return remaining;
    return std::min(kBlock, ((remaining - kBlock + kTile - 1) / kTile) * kTile);
  }

  // Long graphs use absolute KV positions and a small mask for the causal
  // edge. Complete 64-key tiles share a zero row. No history is discarded.
  template <typename Half>
  static void CompactMask(int past, int rows, int padded, Half *out) {
    static_assert(sizeof(Half) == 2);
    for (int r = 0; r < padded; ++r) {
      auto *row = out + r * kMaskStride;
      const int visible = r < rows ? past % 64 + r + 1 : 0;
      std::fill_n(row, visible, static_cast<Half>(0));
      std::fill(row + visible, row + 320, static_cast<Half>(-65504));
      std::fill_n(row + 512, 64, static_cast<Half>(0));
    }
    const uint32_t position = static_cast<uint32_t>(past);
    std::memcpy(out + kMaskStride - 2, &position, sizeof(position));
  }
};
}  // namespace q4
