// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <ostream>

namespace q4 {

// Each worker has a single-writer buffer. Reset between requests and read
// after the final drain. No file writes or allocations on the decode path.
class IoProfile {
 public:
  static constexpr int kReaders = 6;
  static constexpr int kRam = kReaders;
  static constexpr int kDriver = kRam + 2;
  static constexpr int kLanes = kDriver + 1;
  enum Phase { RamQueue, StorageQueue, Read, Copy, EarlyRouter, Predict, ExactRouter, Dispatch, Remaining, Drain, Phases };
  struct Stamp { int64_t wall, cpu; };

  static int64_t Now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  static int64_t Cpu() {
    struct timespec ts{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts)) return -1;
    return int64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
  }
  static Stamp Start() { return {Now(), Cpu()}; }

  void Reset() {
    for (auto &lane : lanes_) lane = Lane{};
    origin_ = Now();
  }

  void Finish(int lane, Phase phase, Stamp start) {
    auto end = Now();
    auto cpu = start.cpu < 0 ? -1 : Cpu();
    Add(lane, phase, start.wall, end - start.wall, cpu < 0 ? -1 : cpu - start.cpu);
  }

  void Add(int lane, Phase phase, int64_t start, int64_t duration, int64_t cpu) {
    auto &dst = lanes_[lane];
    auto &a = dst.totals[phase];
    ++a.count;
    a.total += duration;
    if (duration > a.peak) {
      a.peak = duration;
      a.cpu = cpu;
      a.start = start - origin_;
    }
    if (duration >= 10000000) {
      ++a.slow;
      if (dst.used < dst.events.size())
        dst.events[dst.used++] = {phase, start - origin_, duration, cpu};
    }
  }

  bool Write(std::ostream &out) const {
    static constexpr const char *names[] = {"ram_queue", "storage_queue", "read", "copy",
                                            "early_router", "predict", "exact_router", "dispatch",
                                            "remaining", "drain"};
    out << "type,lane,phase,count,total_ns,over_10ms,start_ns,elapsed_ns,cpu_ns\n";
    for (int i = 0; i < kLanes; ++i) {
      const auto &lane = lanes_[i];
      for (int p = 0; p < Phases; ++p) {
        const auto &a = lane.totals[p];
        if (a.count)
          out << "summary," << i << ',' << names[p] << ',' << a.count << ',' << a.total
              << ',' << a.slow << ',' << a.start << ',' << a.peak << ',' << a.cpu << '\n';
      }
      for (size_t j = 0; j < lane.used; ++j) {
        const auto &e = lane.events[j];
        out << "event," << i << ',' << names[e.phase] << ",,,," << e.start
            << ',' << e.duration << ',' << e.cpu << '\n';
      }
    }
    return out.good();
  }

 private:
  struct Total {
    int64_t count = 0, total = 0, slow = 0, peak = 0, start = 0, cpu = -1;
  };
  struct Event { Phase phase; int64_t start, duration, cpu; };
  struct alignas(64) Lane {
    std::array<Total, Phases> totals{};
    std::array<Event, 64> events{};
    size_t used = 0;
  };
  int64_t origin_ = 0;
  std::array<Lane, kLanes> lanes_{};
};

}  // namespace q4
