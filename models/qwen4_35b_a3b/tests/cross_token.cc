// SPDX-License-Identifier: Apache-2.0
#include "../runtime/q4_cross_token.h"
#include <cassert>
#include <numeric>
#include <random>

int main() {
  using q4::CrossToken;
  CrossToken blocked, single;
  std::mt19937 rng(768);
  int32_t ids[16 * 8];
  int order[256];
  std::iota(order, order + 256, 0);
  for (int step = 0; step < 300; ++step) {
    const int count = 1 + rng() % 16;
    const int kept = 1 + rng() % count;
    for (int r = 0; r < count; ++r) {
      std::shuffle(order, order + 256, rng);
      std::copy_n(order, 8, ids + 8 * r);
    }
    for (int l : {0, 8, 39}) blocked.Observe(l, ids, count);
    for (int r = 0; r < kept; ++r) {
      for (int l : {0, 8, 39}) single.Observe(l, ids + r * 8, 1);
      if (r == 0) assert(blocked.Scores() == single.Scores());
      single.Commit(1);
    }
    blocked.Commit(kept);
    assert(blocked.Scores() == single.Scores());
  }

  single.Reset();
  std::iota(ids, ids + 8, 0);
  std::vector<int> l1(10240, -1), l2(10240, -1);
  std::vector<uint8_t> in_flight(10240, 0);
  auto pick = [&] { return single.Candidate(0, l1, l2, in_flight); };
  assert(pick() == -1);
  for (int t = 0; t < 16; ++t) {
    single.Observe(0, ids, 1);
    single.Commit(1);
    int key = std::min(12, std::max(t - 3, 0)) * 24 + std::min(7, (1 << t) - 1) * 3;
    assert(single.Scores()[0] == q4::kReuseProbability[0][key + 2]);
    assert(single.Scores()[7] == q4::kReuseProbability[0][key + 1]);
  }
  float logits[512] = {};
  single.Boost(0, logits);
  assert(logits[0] > logits[8] && logits[0] <= .5f && logits[256] == 0);
  assert(pick() >= 0);
  const int selected = pick();
  l1[selected] = 4;
  assert(pick() != selected && pick() >= 0);
  int next = pick();
  in_flight[next] = 1;
  assert(pick() != next);
  single.Reset();
  assert(pick() == -1);
}
