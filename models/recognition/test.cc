// SPDX-License-Identifier: Apache-2.0
#include "recognition.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

using local_llm::recognition::ReadPage;
using local_llm::recognition::Transcribe;

namespace {
template <class Test>
void ExpectError(Test test) {
  try {
    test();
  } catch (const std::runtime_error &) {
    return;
  }
  throw std::logic_error("Invalid input accepted");
}

void CheckSample(const std::string &dir, const std::string &path, bool chinese) {
  // The two pinned test clips have a 44-byte PCM16 mono header.
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  auto size = in.tellg();
  if (size != (chinese ? 178988 : 228908)) throw std::runtime_error("Unexpected sample size");
  std::vector<int16_t> pcm((static_cast<size_t>(size) - 44) / 2);
  in.seekg(44);
  if (!in.read(reinterpret_cast<char *>(pcm.data()), pcm.size() * 2)) throw std::runtime_error("Short WAV");
  auto text = Transcribe(dir, pcm.data(), pcm.size(), chinese, false);
  if (text.find(chinese ? "9点" : "50") == std::string::npos ||
      text.find(chinese ? "5点" : "boy") == std::string::npos)
    throw std::runtime_error("Unexpected transcript");
}
}  // namespace

int main(int argc, char **argv) {
  std::vector<int16_t> silence(16000);
  if (!Transcribe("", silence.data(), silence.size(), false, false).empty()) return 1;
  ExpectError([&] { Transcribe("", nullptr, 100, true, false); });
  ExpectError([&] { Transcribe("", silence.data(), 480001, false, false); });
  uint8_t pixel[4]{};
  ExpectError([&] { ReadPage("", pixel, 0, 1, false); });
  ExpectError([&] { ReadPage("", pixel, 2049, 1, false); });
  ExpectError([&] { ReadPage("", nullptr, 1, 1, false); });
  if (argc == 1) return 0;
  if (argc != 4) {
    std::cerr << "usage: recognition_test [asset-directory en.wav zh.wav]\n";
    return 2;
  }
  CheckSample(argv[1], argv[2], false);
  CheckSample(argv[1], argv[3], true);
  std::vector<uint8_t> blank(640 * 480 * 4, 255);
  if (!ReadPage(argv[1], blank.data(), 640, 480, false).empty()) return 1;
  return 0;
}
