// SPDX-License-Identifier: Apache-2.0
#include "../runtime/q4_acceptance.h"

#include <cassert>

int main() {
  using C = q4::AcceptanceController;
  using q4::DraftPolicy;
  C c;
  q4::DraftEvidence d[] = {{9, .75f, 3, 1.5f, -1}, {9, .25f, 12, 0, 15}};
  assert((C::Features(d, 2, 0) == C::Input{
      .75f, .75f, .5f, 0, -1, .25f, 1, .5f, 0, 1, 0, .4f, 1, 1, 0, 0, 1}));
  assert((C::Features(d, 2, 1) == C::Input{
      .25f, 2.5f, 0, 2.5f, .75f, -1, .75f, .5f, .25f, 0, 1, .4f, 1, 1, 0, 1, 0}));
  assert(c.Choose(nullptr, 2, 2).width == 0);
  assert(c.Choose(d, 1, 2).width == 0);
  assert(c.Choose(d, 7, 2).width == 0);
  const auto initial = c.Choose(d, 2, 6);
  assert(initial.width == 2 && initial.reads == 22);
  c.Observe(1, 1000);
  assert(c.Choose(d, 2, 2).reads == initial.reads);
  c.Observe(2, 1000);
  assert(c.Choose(d, 2, 2).reads == 1.25f * initial.reads);
  assert(C{}.Choose(d, 2, 2).reads == initial.reads);

  q4::DraftEvidence block[5];
  for (int i = 0; i < 5; ++i) block[i] = {6000 + i, .99999f, 12, .0001f, 11};
  const auto high = c.Choose(block, 6, 2);
  assert(high.width == 6 && high.selected == high.proposed && high.proposed <= 5.f);
  for (auto &v : block) v = {v.token, .09f, .01f, 2.7f, .03f};
  for (auto policy : {DraftPolicy::Learned, DraftPolicy::Cutoff}) {
    const auto low = c.Choose(block, 6, 1, policy);
    assert(low.width == 2 && low.proposed < high.proposed);
    assert(low.selected > 0 && low.selected < low.proposed);
    assert(c.Choose(block, 6, 4, policy).width == 4);
    assert(c.Choose(block, 6, 9, policy).width == 6);
  }
}
