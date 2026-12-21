// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <vector>

#include "q4_acceptance.h"

namespace q4 {

struct StepStats {
  int step = 0;
  int B = 1;
  int accepted = 0;
  AcceptancePlan acceptance;
  bool is_pld = false;
  double step_ms = 0.0;
  double draft_ms = 0.0;
  double verify_ms = 0.0;
  double inst_tok_s = 0.0;
  double cum_tok_s = 0.0;
  double avg_al = 1.0;
  double l1_pct = 0.0;
  uint64_t ufs = 0;
  bool stopped_eos = false;
  std::vector<int32_t> tokens;
};

struct DoneStats {
  bool use_dflash = true;
  int gen_tokens = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double tok_s = 0.0;
  double avg_al = 1.0;
  int steps = 0;
  double draft_ms = 0.0;
  double ingest_ms = 0.0;
  double verify_ms = 0.0;
  int pld_triggers = 0;
  int pld_acc = 0;
  uint64_t l1_hits = 0;
  uint64_t l2_hits = 0;
  uint64_t ufs = 0;
  double l1_pct = 0.0;
  bool stopped_eos = false;
  bool aborted = false;
};

struct GenerateHooks {
  std::function<bool(int prompt_tokens, double prefill_ms, int32_t first_tok, bool eos)> on_prefill;
  std::function<bool(const StepStats &s)> on_step;
  std::function<void(const DoneStats &d)> on_done;
  const std::atomic<bool> *abort_flag = nullptr;
  int thinking_slots = 0;
};

// The consumer may request Stop while handling the first token. Finish
// immediately even if there is no decode iteration (EOS or one token).
inline bool FinishAfterPrefill(const GenerateHooks *hooks, int prompt_tokens, double ms,
                               int32_t first, bool eos, int max_tokens, bool use_dflash,
                               DoneStats &done) {
  done.aborted = hooks && ((hooks->on_prefill && !hooks->on_prefill(prompt_tokens, ms, first, eos)) ||
                           (hooks->abort_flag && hooks->abort_flag->load(std::memory_order_relaxed)));
  if (!done.aborted && !eos && max_tokens > 1) return false;
  done.use_dflash = use_dflash;
  done.gen_tokens = eos ? 0 : 1;
  done.prefill_ms = ms;
  done.stopped_eos = eos;
  if (hooks && hooks->on_done) hooks->on_done(done);
  return true;
}

}  // namespace q4
