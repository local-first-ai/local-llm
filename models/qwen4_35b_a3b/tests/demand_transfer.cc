// SPDX-License-Identifier: Apache-2.0
#include "../runtime/q4_transfer.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <deque>
#include <thread>

struct Job {
  int l1_slot, l2_slot;
  q4::TransferSlice slice{};
};

int main() {
  constexpr size_t bytes = 1622016;
  q4::DemandTransfers transfers;
  transfers.Reset(240);
  for (int mode = 0; mode < 4; ++mode) {
    transfers.Configure(mode & 1, mode & 2);
    for (int slot : {0, 199, 200, 239}) {
      for (int l2 : {-1, 0, 4050}) {
        std::deque<Job> jobs;
        transfers.Enqueue<bytes>(jobs, Job{slot, l2});
        const bool split = mode & (l2 < 0 ? 2 : 1);
        assert(jobs.size() == (split ? 2 : 1));
        size_t next = 0;
        for (const auto &job : jobs) {
          assert(job.l1_slot == slot && job.l2_slot == l2);
          assert(job.slice.offset == next && job.slice.bytes % 4096 == 0);
          next += job.slice.bytes;
        }
        assert(next == bytes);
        if (split) assert(!jobs.back().slice.Complete());
        assert(jobs.front().slice.Complete());
      }
    }
  }

  // A completing worker can read both writes. Another pinned slot can
  // finish independently even when the previous pair is still in flight.
  for (int trial = 0; trial < 500; ++trial) {
    std::deque<Job> jobs;
    transfers.Enqueue<bytes>(jobs, Job{12, -1});
    transfers.Enqueue<bytes>(jobs, Job{13, 0});
    std::array<int, 4> written{}, publishes{};
    auto finish = [&](int i) {
      written[i] = 1;
      if (jobs[i].slice.Complete()) {
        assert(written[i ^ 1] == 1);
        publishes[i] = 1;
      }
    };
    std::thread worker([&] { finish(0); finish(3); });
    finish(2);
    finish(1);
    worker.join();
    assert(publishes[0] + publishes[1] == 1);
    assert(publishes[2] + publishes[3] == 1);
  }
}
