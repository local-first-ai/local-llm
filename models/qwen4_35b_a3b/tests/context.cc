// SPDX-License-Identifier: Apache-2.0
#include "../runtime/q4_context.h"
#include "../runtime/q4_kv_cache.h"
#include <cassert>
#include <vector>

using q4::Context;
using q4::KvCache;

int main() {
  assert(Context::PromptLimit(2048, 192) == 1024);
  assert(Context::PromptLimit(32768, 1024) == 31744);
  assert(Context::PromptLimit(32768, 32) == 32736);
  assert(!Context::PromptLimit(32768, 32768));
  assert(!Context::Supported(4096));
  for (int length = 1; length <= Context::k32K; ++length) {
    int rest = length;
    while (rest > Context::kBlock) {
      const int n = Context::Next(rest);
      assert(n > 0 && n <= Context::kBlock && n % Context::kTile == 0);
      rest -= n;
    }
    assert(rest > 0 && Context::Next(rest) == rest);
    if (length > Context::kBlock) assert(rest > 768);
  }
  std::vector<uint16_t> mask(256 * Context::kMaskStride);
  for (int past : {0, 1, 63, 64, 1024, 2047, 8192, 16383, 32512, 32766}) {
    int rows = std::min(256, Context::k32K - past);
    Context::CompactMask(past, rows, 256, mask.data());
    uint32_t pos = 0;
    std::memcpy(&pos, mask.data() + Context::kMaskStride - 2, 4);
    assert(static_cast<int>(pos) == past);
    for (int r = 0; r < rows; ++r) {
      auto *row = mask.data() + r * Context::kMaskStride;
      for (int k = 0; k < 64; ++k) assert(row[512 + k] == 0);
      for (int k = 0; k < 320; ++k) assert((row[k] == 0) == (k <= past % 64 + r));
    }
  }

  // Simulate layers sharing the same device buffers. The verifier writes
  // sixteen candidates but commits only two before the next request.
  constexpr size_t stride = Context::k32K * KvCache::kRowBytes;
  std::vector<uint8_t> key(2 * stride), value(2 * stride);
  KvCache cache;
  assert(cache.Init(Context::k32K, key.data(), value.data()));
  for (int i = 0; i < 10; ++i) {
    for (int head = 0; head < 2; ++head) {
      std::fill_n(key.data() + head * stride, 16 * KvCache::kRowBytes, 1 + i + 10 * head);
      std::fill_n(value.data() + head * stride, 16 * KvCache::kRowBytes, 50 + i + 10 * head);
    }
    cache.StoreRows(i, 0, 16);
  }
  for (int i = 0; i < 10; ++i) {
    std::fill_n(key.data(), 16 * KvCache::kRowBytes, 0);
    cache.LoadPrefix(i, 2);
    for (int head = 0; head < 2; ++head) {
      assert(key[head * stride + 1023] == 1 + i + 10 * head);
      assert(value[head * stride + 1023] == 50 + i + 10 * head);
    }
    assert(!key[1024]);
  }
}
