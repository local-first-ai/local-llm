// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace q4::layout {

// Check offsets before forming any pointers. All version 1 blobs start on
// 64-byte boundaries, and each occupies its own region after the directory.
class Regions {
 public:
  Regions(size_t start, size_t bytes) : start_(start), bytes_(bytes) {}

  bool Add(uint64_t offset, uint64_t length) {
    if (offset < start_ || offset % 64 || offset > bytes_ || length > bytes_ - offset) return false;
    ranges_.emplace_back(offset, offset + length);
    return true;
  }

  bool Disjoint() {
    std::sort(ranges_.begin(), ranges_.end());
    for (size_t i = 1; i < ranges_.size(); ++i) {
      if (ranges_[i].first < ranges_[i - 1].second) return false;
    }
    return true;
  }

 private:
  size_t start_, bytes_;
  std::vector<std::pair<uint64_t, uint64_t>> ranges_;
};

struct LmHead {
  uint64_t packed[4], scales[4];
};

inline bool ReadLmHead(const uint8_t *base, size_t bytes, LmHead *out) {
  constexpr uint32_t header[] = {0x51344C48U, 1, 4, 62080, 2048, 128};
  if (bytes < 256 || std::memcmp(base, header, sizeof(header))) return false;
  uint64_t total;
  std::memcpy(&total, base + 24, 8);
  if (total != bytes) return false;
  std::memcpy(out->packed, base + 32, 32);
  std::memcpy(out->scales, base + 64, 32);
  constexpr size_t elements = 62080 * 2048;
  Regions regions(256, bytes);
  for (int i = 0; i < 4; ++i) {
    if (!regions.Add(out->packed[i], elements / 2) ||
        !regions.Add(out->scales[i], elements / 128 * sizeof(float))) return false;
  }
  return regions.Disjoint();
}

struct DraftEntry {
  uint32_t N, K;
  uint64_t off0, off1, kind;
};
using DraftDirectory = std::unordered_map<std::string, DraftEntry>;

inline bool ReadDraft(const uint8_t *base, size_t bytes, DraftDirectory *out) {
  // Fixed DF24 v1 architecture, 47 W4 matrices and 32 FP32 vectors.
  constexpr uint32_t header[] = {0x44463234U, 1, 5, 2048, 6144, 16, 2, 128, 5, 248077,
                                 8, 128, 2, 16, 47, 32, 19, 23, 27, 31, 35};
  constexpr size_t count = header[14] + header[15];
  constexpr size_t start = 128 + count * 64;
  if (bytes < start || std::memcmp(base, header, sizeof(header))) return false;
  DraftDirectory entries;
  for (size_t i = 0; i < count; ++i) {
    const auto *record = base + 128 + i * 64;
    char name[33]{};
    std::memcpy(name, record, 32);
    DraftEntry entry;
    static_assert(sizeof(entry) == 32);
    std::memcpy(&entry, record + 32, sizeof(entry));
    if (!entries.emplace(name, entry).second) return false;
  }

  Regions regions(start, bytes);
  auto check = [&](const std::string &name, uint32_t n, uint32_t k = 0) {
    auto it = entries.find(name);
    if (it == entries.end()) return false;
    const auto &e = it->second;
    if (e.N != n || e.K != k) return false;
    if (!k) return e.kind == 2 && !e.off1 && regions.Add(e.off0, n * sizeof(float));
    const size_t elements = size_t(n) * k;
    return e.kind == 1 && regions.Add(e.off0, elements / 2) &&
           regions.Add(e.off1, elements / 128 * sizeof(uint16_t));
  };
  if (!check("fc", 2048, 10240) || !check("sel_proj", 256, 2048) ||
      !check("hidden_norm", 2048) || !check("final_norm", 2048)) return false;
  for (int l = 0; l < 5; ++l) {
    const auto p = "l" + std::to_string(l) + ".";
    if (!check(p + "q", 2048, 2048) || !check(p + "k", 256, 2048) ||
        !check(p + "v", 256, 2048) || !check(p + "o", 2048, 2048) ||
        !check(p + "gate", 6144, 2048) || !check(p + "up", 6144, 2048) ||
        !check(p + "down", 2048, 6144) || !check(p + "aconv_p", 512, 2048) ||
        !check(p + "mconv_p", 512, 2048) || !check(p + "in_norm", 2048) ||
        !check(p + "post_norm", 2048) || !check(p + "q_norm", 128) ||
        !check(p + "k_norm", 128) || !check(p + "aconv_b", 8192) ||
        !check(p + "mconv_b", 8192)) return false;
  }
  if (!regions.Disjoint()) return false;
  *out = std::move(entries);
  return true;
}

}  // namespace q4::layout
