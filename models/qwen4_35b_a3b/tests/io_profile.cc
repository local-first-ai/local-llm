// SPDX-License-Identifier: Apache-2.0
#include "../runtime/q4_io_profile.h"

#include <cassert>
#include <sstream>
#include <thread>
#include <vector>

int main() {
  using Profile = q4::IoProfile;
  Profile p;
  p.Reset();
  std::vector<std::thread> threads;
  for (int i = 0; i < Profile::kLanes; ++i) {
    threads.emplace_back([&, i]() {
      const auto now = Profile::Now();
      for (int j = 0; j < 65; ++j)
        p.Add(i, Profile::Copy, now, 10000000, 25);
      p.Add(i, Profile::Copy, now + 42, 20000000, 100);
      p.Add(i, Profile::RamQueue, now, 9000000, -1);
      p.Finish(i, Profile::Read, Profile::Start());
    });
  }
  for (auto &t : threads) t.join();
  std::ostringstream s;
  assert(p.Write(s));
  std::istringstream input(s.str());
  std::string line;
  int copy = 0, events = 0, queues = 0, reads = 0;
  while (std::getline(input, line)) {
    assert(std::count(line.begin(), line.end(), ',') == 8);
    if (line.find("event,") == 0) {
      ++events;
    } else if (line.find(",copy,") != std::string::npos) {
      assert(line.find(",66,670000000,66,") != std::string::npos);
      assert(line.find(",20000000,100") != std::string::npos);
      ++copy;
    } else if (line.find(",ram_queue,") != std::string::npos) {
      assert(line.find(",1,9000000,0,") != std::string::npos);
      assert(line.find(",9000000,-1") != std::string::npos);
      ++queues;
    } else if (line.find(",read,") != std::string::npos) {
      ++reads;
    }
  }
  assert(copy == Profile::kLanes && queues == copy && reads == copy);
  assert(events == 64 * Profile::kLanes);
  p.Reset();
  std::ostringstream cleared;
  assert(p.Write(cleared) && cleared.str().find("summary") == std::string::npos);
}
