// SPDX-License-Identifier: Apache-2.0
#include "../runtime/q4_decode_stage.h"

#include <cassert>
#include <vector>

int main() {
  using Stage = q4::DecodeStage;
  std::atomic<bool> finished{false};
  for (int i = 0; i < Stage::kCount; ++i) {
    std::vector<uint32_t> mem(Stage::kHeader + Stage::capacity[i] / 4);
    Stage port;
    const size_t size = mem.size() * sizeof(uint32_t);
    assert(!port.Bind(nullptr, size, i));
    assert(!port.Bind(mem.data(), size - 4, i));
    assert(port.Bind(mem.data(), size, i));
    for (uint32_t gen : {1U, 2U, UINT32_MAX}) {
      port.Begin(gen);
      assert(!port.Completed(gen));
      assert(mem[64] == gen && mem[0] == 0 && mem[32] == 0);
      std::thread device([&] {
        mem[Stage::kHeader] = 77;
        __atomic_store_n(mem.data(), gen, __ATOMIC_RELEASE);
        while (__atomic_load_n(mem.data() + 32, __ATOMIC_ACQUIRE) != gen) std::this_thread::yield();
        assert(mem[Stage::kHeader] == 78);
        __atomic_store_n(mem.data() + 1, gen, __ATOMIC_RELEASE);
      });
      const bool ready = port.Wait(gen, finished);
      assert(ready);
      ++*static_cast<uint32_t *>(port.Payload());
      port.Reply(gen);
      device.join();
      assert(port.Completed(gen));
      mem[2] = gen;
      assert(!port.Completed(gen) && !port.Wait(gen, finished));
    }
    finished = true;
    port.Begin(3);
    assert(!port.Wait(3, finished));
    finished = false;
  }
}
