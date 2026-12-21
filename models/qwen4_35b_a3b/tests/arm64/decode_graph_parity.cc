// SPDX-License-Identifier: Apache-2.0
#include "q4_dflash2_cpu.h"
#include "q4_decode_stage.h"

#include <cassert>
#include <vector>

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  const std::string base = std::string(argv[1]) + "/";
  using Engine = q4::Q4DFlash2Engine;
  q4::FastCorePool pool;
  q4::Q4LmHeadI8mm head;
  Engine engine;
  std::string err;
  int fd = open((base + "q4-embed-bf16.bin").c_str(), O_RDONLY);
  constexpr size_t bytes = size_t(Engine::kVocab) * Engine::kHidden * sizeof(uint16_t);
  auto *embed = static_cast<uint16_t *>(mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0));
  close(fd);
  if (embed == MAP_FAILED || !head.Load(base + "q4-lmhead-w4-i8mm.bin", &pool, &err) ||
      !engine.Load(base + "q4-dflash2-qat-v2-w4-i8mm.bin", base + "q4-dflash2-codebooks.bin",
                   embed, &pool, &head, &err)) {
    std::fprintf(stderr, "Cannot load Qwen4 assets %s\n", err.c_str());
    return 2;
  }
  head.LoadXnor(base + "q4-lmhead-xnor1b.bin");
  engine.SetXnorCand(208);
  std::vector<float> context(3 * Engine::kFcIn);
  for (size_t i = 0; i < context.size(); ++i) context[i] = std::sin(i * .123);
  engine.IngestContext(context.data(), 3);
  q4::AcceptanceController controller;
  for (int n = 2; n <= 8; ++n) {
    q4::DraftPacket packet{};
    packet.tokens[0] = 100 + n;
    auto count = engine.Draft(packet.tokens[0], packet.tokens + 1, n, -.78f, 2, nullptr,
                              q4::DraftPolicy::Confidence, nullptr, packet.evidence);
    assert(count == n);
    float prob[8], gap[8];
    for (int i = 0; i < n - 1; ++i) {
      prob[i] = packet.evidence[i].probability;
      gap[i] = packet.evidence[i].raw_gap;
      assert(packet.tokens[i + 1] == packet.evidence[i].token);
    }
    for (auto policy : {q4::DraftPolicy::Confidence, q4::DraftPolicy::Learned, q4::DraftPolicy::Cutoff}) {
      int32_t tokens[8] = {};
      q4::AcceptancePlan original;
      int rows = engine.Draft(packet.tokens[0], tokens, n, -.78f, 2, &controller, policy, &original);
      assert(std::equal(tokens, tokens + n - 1, packet.tokens + 1));
      if (policy == q4::DraftPolicy::Confidence || n > 6) {
        assert(rows == Engine::ConfidenceWidth(n, 2, -.78f, prob, gap));
      } else {
        auto chosen = controller.Choose(packet.evidence, n, 2, policy);
        assert(rows == chosen.width && original.selected == chosen.selected &&
               original.proposed == chosen.proposed && original.reads == chosen.reads);
      }
    }
    std::printf("Matched proposals and three width policies for %d rows\n", n);
  }
  munmap(embed, bytes);
}
