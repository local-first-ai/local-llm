// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace local_llm::recognition {
// Blocking calls. Invoke on a worker and release the graphs on return.
std::string ReadPage(const std::string &dir, const uint8_t *rgba, int width, int height, bool npu);
std::string Transcribe(const std::string &dir, const int16_t *mono16k, size_t samples, bool chinese, bool npu);
}  // namespace local_llm::recognition
