// SPDX-License-Identifier: Apache-2.0
#include "../runtime/q4_hot_slots.h"

#include <cassert>
#include <random>

int main() {
  q4::Q4HotSlots bank;
  std::vector<int> tags(240, -1);
  std::vector<uint32_t> freq(40 * 256);
  bank.Reset(240);
  for (int i = 0; i < 5; ++i) {
    tags[i] = i;
    freq[i] = 10 + i;
  }
  tags[200] = 7;
  freq[7] = 10;
  bank.Promote(0, 200, freq[7], tags, freq);
  assert(bank.Slot(0) == 0);  // Ties preserve the current owner.
  freq[7] = 11;
  bank.Promote(0, 200, freq[7], tags, freq);
  assert(bank.Slot(0) == 200 && bank.Slot(200) == 0);
  assert(bank.Role(0) == 200 && bank.Role(200) == 0);
  assert(tags[200] == 7 && tags[0] == 0);

  // A stale slot left by prefill belongs to another layer.
  tags[5] = 0;
  tags[201] = 256;
  bank.Promote(1, 201, 1, tags, freq);
  assert(bank.Slot(5) == 201);
  std::mt19937 rnd(583);
  for (int i = 0; i < 20000; ++i) {
    int layer = rnd() % 40;
    int slot = bank.Slot(200 + rnd() % 40);
    int gid = 256 * layer + rnd() % 256;
    tags[slot] = gid;
    ++freq[gid];
    bank.Promote(layer, slot, freq[gid], tags, freq);
    assert(bank.Role(slot) >= 200 || bank.Role(slot) / 5 == layer);
    for (int j = 0; j < 240; ++j) assert(bank.Slot(bank.Role(j)) == j);
  }
  bank.Reset(240);
  for (int j = 0; j < 240; ++j) assert(bank.Slot(j) == j && bank.Role(j) == j);
}
