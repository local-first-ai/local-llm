// SPDX-License-Identifier: Apache-2.0
#include "recognition.h"
#include "lite_model.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <numeric>

namespace local_llm::recognition {
namespace {
constexpr int kFrame = 400, kHop = 160, kFFT = 512, kBins = 80;
constexpr int kSteps = 176, kDim = 560, kVocab = 25055;
constexpr float kPi = 3.14159265358979323846f;
using Spectrum = std::array<std::complex<float>, kFFT>;
using Frame = std::array<float, kBins>;

// In-place radix-2 FFT. At 16 kHz a 25 ms frame fits in 512 points.
void Transform(Spectrum &a) {
  for (int i = 1, j = 0; i < kFFT; ++i) {
    int bit = kFFT >> 1;
    while (j & bit) { j ^= bit; bit >>= 1; }
    j ^= bit;
    if (i < j) std::swap(a[i], a[j]);
  }
  for (int n = 2; n <= kFFT; n *= 2) {
    auto root = std::polar(1.f, -2 * kPi / n);
    for (int start = 0; start < kFFT; start += n) {
      std::complex<float> factor = 1;
      for (int j = start; j < start + n / 2; ++j) {
        auto u = a[j], v = a[j + n / 2] * factor;
        a[j] = u + v;
        a[j + n / 2] = u - v;
        factor *= root;
      }
    }
  }
}

struct Filterbank {
  std::array<float, kFrame> window{};
  std::array<std::vector<std::pair<int, float>>, kBins> filters;
  Filterbank() {
    for (int i = 0; i < kFrame; ++i) window[i] = .54f - .46f * std::cos(2 * kPi * i / (kFrame - 1));
    auto mel = [](float hz) { return 1127.f * std::log1p(hz / 700.f); };
    float low = mel(20), delta = (mel(8000) - low) / (kBins + 1);
    for (int b = 0; b < kBins; ++b) {
      for (int j = 0; j < kFFT / 2; ++j) {
        float w = 1 - std::abs((mel(j * 16000.f / kFFT) - low) / delta - (b + 1));
        if (w > 0) filters[b].emplace_back(j, w);
      }
    }
  }

  Frame Extract(const int16_t *pcm) const {
    float mean = std::accumulate(pcm, pcm + kFrame, 0.f) / kFrame;
    Spectrum a{};
    for (int j = 0; j < kFrame; ++j) {
      float prior = pcm[std::max(0, j - 1)] - mean;
      a[j] = (pcm[j] - mean - .97f * prior) * window[j];
    }
    Transform(a);
    Frame f{};
    for (int b = 0; b < kBins; ++b) {
      float sum = 0;
      for (auto [index, weight] : filters[b]) sum += weight * std::norm(a[index]);
      f[b] = std::log(std::max(sum, 1.1920929e-7f));
    }
    return f;
  }
};

// Prefer a quiet boundary when the utterance exceeds one graph window.
size_t Chunk(const int16_t *pcm, size_t remaining) {
  if (remaining <= 160000) return remaining;
  size_t end = 160000;
  double best = 1e30;
  for (size_t i = 160000; i >= 112000; i -= kHop) {
    double power = 0;
    for (size_t j = i - 480; j < std::min(i + 480, remaining); ++j) power += double(pcm[j]) * pcm[j];
    if (power < best) { best = power; end = i; }
  }
  return end;
}
}  // namespace

std::string Transcribe(const std::string &dir, const int16_t *pcm, size_t samples, bool chinese, bool npu) {
  if (!pcm || samples > 480000) throw std::runtime_error("Invalid audio length");
  if (samples < 1600 || std::all_of(pcm, pcm + samples, [](int16_t v) { return v == 0; })) return "";
  std::array<float, kDim * 7> config{};
  if (!std::ifstream(dir + "/frontend.bin", std::ios::binary).read(reinterpret_cast<char *>(config.data()),
                                                                  sizeof(config)))
    throw std::runtime_error("Missing speech features");
  auto tokens = Dictionary(dir + "/speech.txt", kVocab);
  LiteModel encoder, decoder;
  encoder.Load(dir + "/encoder", npu, 2);
  decoder.Load(dir + "/decoder", false, 2);
  Filterbank bank;
  std::string text;
  while (samples >= kFrame) {
    size_t n = Chunk(pcm, samples);
    int frames = 1 + (n - kFrame) / kHop;
    int steps = (frames + 5) / 6;
    std::vector<Frame> f(frames);
    for (int i = 0; i < frames; ++i) f[i] = bank.Extract(pcm + i * kHop);
    float *x = encoder.Input(kSteps * kDim);
    float *valid = encoder.Input(kSteps, 1);
    std::fill_n(x, kSteps * kDim, 0.f);
    std::fill_n(valid, kSteps, 0.f);
    std::fill_n(valid, steps + 4, 1.f);
    std::copy_n(config.data() + kDim * (chinese ? 2 : 3), kDim, x);
    std::copy_n(config.data() + kDim * 4, kDim * 3, x + kDim);
    for (int t = 0; t < steps; ++t) {
      for (int j = 0; j < kDim; ++j) {
        int frame = std::clamp(6 * t + j / kBins - 3, 0, frames - 1);
        x[(t + 4) * kDim + j] = (f[frame][j % kBins] + config[j]) * config[kDim + j];
      }
    }
    constexpr size_t hidden = kSteps * 512;
    std::copy_n(encoder.Predict(hidden), hidden, decoder.Input(hidden));
    std::copy_n(valid, kSteps, decoder.Input(kSteps, 1));
    const float *logits = decoder.Predict(kSteps * kVocab);
    int last = 0;
    for (int i = 4; i < steps + 4; ++i) {
      auto row = logits + i * kVocab;
      int id = int(std::max_element(row, row + kVocab) - row);
      if (id > 2 && id != last && tokens[id].compare(0, 2, "<|") != 0) text += tokens[id];
      last = id;
    }
    samples -= n;
    pcm += n;
  }
  return text;
}
}  // namespace local_llm::recognition
