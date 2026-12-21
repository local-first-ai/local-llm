// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <atomic>
#include <cstddef>
#include <vector>

namespace q4 {

// Each transfer owns a pinned accelerator slot until the layer consumes it.
// Parts share one RAM reference, one mailbox descriptor and one completion.
struct TransferSlice {
  size_t offset = 0;
  size_t bytes = 0;
  std::atomic<int> *pending = nullptr;

  bool Complete() const {
    // The final worker must see every other worker's writes before publishing.
    return !pending || pending->fetch_sub(1, std::memory_order_acq_rel) == 1;
  }
};

class DemandTransfers {
 public:
  void Reset(int slots) { pending_ = std::vector<std::atomic<int>>(slots); }
  void Configure(bool ram, bool storage) { ram_ = ram; storage_ = storage; }

  // The caller holds the demand queue lock while enqueueing both parts.
  template <size_t Bytes, class Job, class Queue>
  void Enqueue(Queue &queue, Job job) {
    static_assert(Bytes % (2 * 4096) == 0, "Both reads need page alignment");
    const bool split = job.l2_slot >= 0 ? ram_ : storage_;
    if (!split) {
      job.slice = {0, Bytes, nullptr};
      queue.push_back(job);
      return;
    }
    auto &count = pending_[job.l1_slot];
    count.store(2, std::memory_order_relaxed);
    job.slice = {0, Bytes / 2, &count};
    queue.push_back(job);
    job.slice.offset = Bytes / 2;
    queue.push_back(job);
  }

 private:
  bool ram_ = false, storage_ = false;
  std::vector<std::atomic<int>> pending_;
};

}  // namespace q4
