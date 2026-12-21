// SPDX-License-Identifier: Apache-2.0
#include "../runtime/q4_weight_layout.h"

#include <cassert>

using namespace q4::layout;

// Only the metadata is needed. Validation must never read tensor contents.
int main() {
  uint8_t lm[256]{};
  const uint32_t header[] = {0x51344C48, 1, 4, 62080, 2048, 128};
  std::memcpy(lm, header, sizeof(header));
  uint64_t size = sizeof(lm);
  for (int i = 0; i < 4; ++i) {
    std::memcpy(lm + 32 + i * 8, &size, 8);
    size += 62080 * 1024;
    std::memcpy(lm + 64 + i * 8, &size, 8);
    size += 62080 * 64;
  }
  std::memcpy(lm + 24, &size, 8);
  LmHead offsets;
  assert(ReadLmHead(lm, size, &offsets));
  assert(!ReadLmHead(lm, 256, &offsets));
  assert(!ReadLmHead(lm, size + 1, &offsets));
  for (int i = 0; i < 8; ++i) {
    auto *field = lm + 32 + i * 8;
    uint64_t saved;
    std::memcpy(&saved, field, 8);
    for (uint64_t bad : {uint64_t(0), size - 64, UINT64_MAX - 63, saved + 1}) {
      std::memcpy(field, &bad, 8);
      assert(!ReadLmHead(lm, size, &offsets));
    }
    std::memcpy(field, &saved, 8);
  }
  std::memcpy(lm + 64, lm + 32, 8);
  assert(!ReadLmHead(lm, size, &offsets));

  uint8_t draft[128 + 79 * 64]{};
  const uint32_t df[] = {0x44463234, 1, 5, 2048, 6144, 16, 2, 128, 5, 248077,
                         8, 128, 2, 16, 47, 32, 19, 23, 27, 31, 35};
  std::memcpy(draft, df, sizeof(df));
  DraftDirectory directory;
  assert(!ReadDraft(draft, 128, &directory));
  assert(!ReadDraft(draft, sizeof(draft) - 1, &directory));
  size = sizeof(draft);
  auto *record = draft + 128;
  auto add = [&](const std::string &name, uint32_t n, uint32_t k = 0) {
    DraftEntry entry{n, k, size, 0, 2};
    if (k) {
      entry.kind = 1;
      size += n * k / 2;
      entry.off1 = size;
      size += n * k / 64;
    } else {
      size += n * 4;
    }
    std::memcpy(record, name.data(), name.size());
    std::memcpy(record + 32, &entry, 32);
    record += 64;
  };
  add("fc", 2048, 10240);
  add("sel_proj", 256, 2048);
  add("hidden_norm", 2048);
  add("final_norm", 2048);
  for (int i = 0; i < 5; ++i) {
    const auto p = "l" + std::to_string(i) + ".";
    for (auto k : {"q", "o"}) add(p + k, 2048, 2048);
    for (auto k : {"k", "v"}) add(p + k, 256, 2048);
    for (auto k : {"gate", "up"}) add(p + k, 6144, 2048);
    add(p + "down", 2048, 6144);
    for (auto k : {"aconv_p", "mconv_p"}) add(p + k, 512, 2048);
    for (auto k : {"in_norm", "post_norm"}) add(p + k, 2048);
    for (auto k : {"q_norm", "k_norm"}) add(p + k, 128);
    for (auto k : {"aconv_b", "mconv_b"}) add(p + k, 8192);
  }
  assert(record == draft + sizeof(draft));
  assert(ReadDraft(draft, size, &directory) && directory.size() == 79);
  assert(!ReadDraft(draft, size - 1, &directory));
  for (size_t i = 128; i < sizeof(draft); i += 64) {
    for (int field : {0, 32, 36, 47, 55, 56}) {
      draft[i + field] ^= 0xff;
      assert(!ReadDraft(draft, size, &directory));
      draft[i + field] ^= 0xff;
    }
  }
  std::memset(draft + 56, 0xff, 8);
  assert(!ReadDraft(draft, size, &directory));
  std::memcpy(draft, df, sizeof(df));
  std::memcpy(draft + 128, draft + 192, 32);
  assert(!ReadDraft(draft, size, &directory));
}
