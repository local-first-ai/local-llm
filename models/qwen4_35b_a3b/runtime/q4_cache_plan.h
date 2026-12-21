// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <vector>
#include "q4_cache_prior.h"

namespace q4 {
// A slot plan is only a prediction of future I/O. It never substitutes an
// expert, changes a router score, or determines which rows get evaluated.
struct CachePlan {
  std::vector<int> dma;
  std::vector<int> ram;
};

inline CachePlan PlanCache(int dma_slots, int ram_slots) {
  CachePlan plan;
  // Keep the first layer in the DMA bank until the first prefill. Its
  // weights would otherwise be copied while the I/O pipeline is starting.
  const int seed = std::clamp(dma_slots, 0, 256);
  const int capacity = std::clamp(ram_slots, 0, 40 * 256 - seed);
  const int head = std::min(capacity, 512 - seed);
  const int per_layer = (capacity - head) / 38;
  const int extra = (capacity - head) % 38;
  for (int id = 0; id < 256; ++id) {
    if (kCacheRank[0][id] < seed) plan.dma.push_back(id);
    else if (kCacheRank[0][id] < seed + head) plan.ram.push_back(id);
  }
  for (int id = 256; id < seed + head; ++id) plan.ram.push_back(id);
  for (int layer = 2; layer < 40; ++layer) {
    const int limit = per_layer + (layer - 2 < extra);
    for (int id = 0; id < 256; ++id) {
      if (kCacheRank[layer][id] < limit) plan.ram.push_back(layer * 256 + id);
    }
  }
  return plan;
}
}  // namespace q4
