// SPDX-License-Identifier: Apache-2.0
// Minimal greedy inference on HarmonyOS. Pass a directory of exported assets.
#include "q4_runtime.h"

#include <iostream>

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "Usage: q4-example ASSET_DIRECTORY\n";
    return 2;
  }
  auto model = std::make_unique<q4::Qwen4Runtime>();
  std::string error;
  constexpr bool draft = false;
  if (!model->Load(argv[1], 6.3, draft, /*allow_zero_ple=*/false, /*dummy_experts=*/false, &error)) {
    std::cerr << "Load failed: " << error << '\n';
    return 1;
  }

  // Reset between independent prompts. Keep the model itself loaded.
  model->ResetState();
  const std::vector<int32_t> prompt = {248045, 846, 198, 3710, 369, 220, 17, 10,
                                       17, 30, 248046, 198, 248045, 74455, 198};
  const auto first = model->Prefill(prompt, draft, nullptr, &error);
  if (first < 0) {
    std::cerr << "Prefill failed: " << error << '\n';
    return 1;
  }
  const auto ids = model->Generate(first, 32, draft, 1, q4::Qwen4Runtime::kDefaultDraftTau,
                                   2, prompt, /*use_pld=*/false, 8, 16, nullptr, &error,
                                   /*stop_on_eos=*/true);
  if (!error.empty() || ids.empty()) {
    std::cerr << "Generation failed: " << error << '\n';
    return 1;
  }
  for (auto id : ids) std::cout << id << '\n';
}
