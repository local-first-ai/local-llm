// SPDX-License-Identifier: Apache-2.0
#include "q4_ple_cpu.h"

#include <cstdio>

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  using Ple = q4::Q4PleEngine;
  q4::FastCorePool pool;
  Ple ple;
  std::string err;
  if (!ple.Load(argv[1], "", &pool, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  constexpr int length = 1024, tail = 16;
  std::vector<int32_t> ids(length + tail);
  std::vector<float> emb(ids.size() * Ple::kHidden);
  std::vector<__fp16> source(ids.size() * Ple::kHyper);
  uint32_t seed = 41;
  auto sample = [&]() {
    seed = seed * 1664525u + 1013904223u;
    return (int(seed >> 16) - 32768) / 16384.f;
  };
  for (size_t i = 0; i < ids.size(); ++i) ids[i] = i % 255 == 0 ? 248044 : 256 + i;
  for (auto &x : emb) x = sample();
  for (auto &x : source) x = sample();
  auto run = [&](int tile) {
    ple.Reset();
    auto result = source;
    std::vector<float> key, value;
    for (int t = 0; t < length; t += tile) {
      ple.PrepareKeyVal(ids.data() + t, tile, ple.PrevTokens(), key, value, 0,
                        emb.data() + size_t(t) * Ple::kHidden);
      ple.FinishInPlace(ids.data() + t, tile, result.data() + size_t(t) * Ple::kHyper,
                        key, value, true, true);
    }
    ple.ApplyInPlace(ids.data() + length, tail, result.data() + size_t(length) * Ple::kHyper,
                     true, emb.data() + size_t(length) * Ple::kHidden);
    return result;
  };
  auto full = run(length);
  auto tiled = run(256);
  if (std::memcmp(full.data(), tiled.data(), full.size() * sizeof(__fp16))) return 1;
  std::printf("Matched %zu FP16 values including the next %d rows\n", full.size(), tail);
}
