// SPDX-License-Identifier: Apache-2.0
// Host-only checks. No accelerator, model files or runtime libraries needed.
#include <array>
#include <cassert>
#include <set>
#include "../runtime/q4_cache_plan.h"

int main() {
  for (const auto &row : q4::kCacheRank) {
    std::set<int> ranks(std::begin(row), std::end(row));
    assert(ranks.size() == 256);
  }
  for (int dma : {0, 1, 240, 256, 384}) {
    // Include the device runs from 5.9 through 7.3 GiB.
    for (int ram : {0, 1, 15, 16, 17, 256, 272, 273, 512, 3786, 3918, 4051, 4382, 4713, 10000, 10240}) {
      auto plan = q4::PlanCache(dma, ram);
      const int seed = std::min(dma, 256);
      assert(plan.dma.size() == static_cast<size_t>(seed));
      assert(plan.ram.size() == static_cast<size_t>(std::min(ram, 10240 - seed)));
      std::set<int> ids;
      std::array<int, 40> counts{};
      for (const auto *bank : {&plan.dma, &plan.ram}) {
        assert(std::is_sorted(bank->begin(), bank->end()));
        for (int id : *bank) {
          assert(id >= 0 && id < 10240);
          assert(ids.insert(id).second);
          ++counts[id / 256];
        }
      }
      for (int id : ids) {
        int layer = id / 256;
        if (layer != 1) assert(q4::kCacheRank[layer][id % 256] < counts[layer]);
      }
      if (seed + ram >= 512) assert(counts[0] == 256 && counts[1] == 256);
    }
  }
}
