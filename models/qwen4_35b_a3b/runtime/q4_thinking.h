// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "q4_tokenizer.h"

namespace q4 {
// For prompts ending with <think>. The budget includes the closing marker.
// Zero leaves the target output unchanged, including EOS handling.
class ThinkingBudget {
 public:
  explicit ThinkingBudget(int slots) : remaining_(slots) {}

  // Only process the verified prefix. When replacing an output, commit its
  // input row, then resume from the replacement token. Later rows in this
  // burst were conditioned on the old token and must be discarded.
  int Apply(int32_t *tokens, int accepted) {
    for (int i = 0; i < accepted && remaining_ > 0; ++i) {
      if (tokens[i] == Q4Tokenizer::kThinkEndId) {
        remaining_ = 0;
        break;
      }
      if (--remaining_ == 0 || tokens[i] == Q4Tokenizer::kImEndId || tokens[i] == Q4Tokenizer::kEosId) {
        tokens[i] = Q4Tokenizer::kThinkEndId;
        remaining_ = 0;
        return i + 1;
      }
    }
    return accepted;
  }

 private:
  int remaining_;
};
}  // namespace q4
