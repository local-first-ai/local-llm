// SPDX-License-Identifier: Apache-2.0
#include "../runtime/q4_generate_hooks.h"

#include <cassert>

int main() {
  for (bool eos : {false, true}) {
    for (int limit : {1, 16}) {
      for (int cancel : {0, 1, 2}) {
        q4::GenerateHooks hooks;
        std::atomic<bool> stop{false};
        hooks.abort_flag = &stop;
        int prefill = 0, terminal = 0;
        hooks.on_prefill = [&](int, double, int32_t, bool) {
          ++prefill;
          stop.store(cancel == 1);
          return cancel != 2;
        };
        hooks.on_done = [&](const q4::DoneStats &done) {
          ++terminal;
          assert(prefill == 1 && done.aborted == (cancel != 0));
          assert(done.stopped_eos == eos && done.gen_tokens == (eos ? 0 : 1));
          assert(done.steps == 0 && done.prefill_ms == 2.5);
        };
        q4::DoneStats done{};
        const bool finished = q4::FinishAfterPrefill(&hooks, 8, 2.5, 19, eos, limit, true, done);
        assert(finished == (eos || limit == 1 || cancel != 0));
        assert(prefill == 1 && terminal == int(finished));
      }
    }
  }
}
