// SPDX-License-Identifier: Apache-2.0
#include "../runtime/q4_next2.h"

#include <cassert>
#include <cstdio>

int main(int argc, char **argv) {
  assert(argc == 2);
  using q4::Q4Next2;
  Q4Next2 model;
  std::vector<uint8_t> data(Q4Next2::kBytes);
  auto load = [&] {
    std::ofstream out(argv[1], std::ios::binary);
    out.write(reinterpret_cast<const char *>(data.data()), data.size());
    out.close();
    assert(out);
    return model.Load(argv[1]);
  };
  assert(!load());
  std::memcpy(data.data(), "QN2R", 4);
  const int base = 4 + 36 * Q4Next2::kRecord;
  data[base + 2 * 43 + 1] = 0x34;  // 0.25
  data[base + 512 + 256 * 3 + 43] = 64;
  data[base + 512 + 256 * 5 + 43] = 192;  // -64
  data[base + 512 + 256 * 3 + 17] = 64;
  assert(load());
  int ids[32];
  float scores[32];
  int32_t routes[16] = {0, 1, 2, 3, 4, 6, 7, 8, 0, 1, 2, 5, 6, 7, 8, 9};
  assert(model.Rank(36, 1, routes, ids, scores) == 32);
  assert(ids[0] == 43 && scores[0] == 0.375f);
  assert(ids[1] == 17 && scores[1] == 0.125f);
  assert(model.Rank(36, 2, routes, ids, scores) == 32);
  assert(ids[0] == 43 && scores[0] == 1.f - 0.625f * 0.875f);
  assert(model.Rank(37, 1, routes, ids, scores) == 0);
  routes[0] = 256;
  assert(model.Rank(0, 1, routes, ids, scores) == 0);
  data[base + 1] = 0x7c;  // Infinite bias.
  assert(!load() && !model.Loaded());
  data[base + 1] = 0;
  data.pop_back();
  assert(!load());
  // A pre-attention table has a different horizon, magic and layer count.
  q4::Q4Preview preview;
  assert(preview.PreviewThreshold(1) == 0.40f);
  for (int rows = 2; rows <= 3; ++rows) assert(preview.PreviewThreshold(rows) == 0.50f);
  for (int rows = 4; rows <= 8; ++rows) assert(preview.PreviewThreshold(rows) == 0.60f);
  data.assign(q4::Q4Preview::kBytes, 0);
  std::memcpy(data.data(), "QN2R", 4);
  assert(!load() && !preview.Load(argv[1]));
  std::memcpy(data.data(), "QN1E", 4);
  data[4 + 37 * Q4Next2::kRecord + 512 + 255 * 256 + 5] = 64;
  assert(!load() && preview.Load(argv[1]));
  float logits[512];
  for (int i = 0; i < 256; ++i) {
    logits[i] = float(i);
    logits[256 + i] = float(-i);
  }
  q4::Q4Preview::EarlyIds(logits, 2, routes);
  for (int i = 0; i < 8; ++i) {
    assert(routes[i] == 255 - i && routes[8 + i] == i);
  }
  assert(preview.Rank(37, 2, routes, ids, scores) == 32);
  assert(ids[0] == 5 && scores[0] == 0.125f);
  assert(!preview.Rank(38, 1, routes, ids, scores));
  assert(std::remove(argv[1]) == 0);
}
