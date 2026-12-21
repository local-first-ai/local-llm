// SPDX-License-Identifier: Apache-2.0
#include "recognition.h"
#include "lite_model.h"
#include <algorithm>
#include <cmath>

namespace local_llm::recognition {
namespace {
constexpr int kSide = 960, kWidth = 640, kHeight = 48, kClasses = 6625;
struct Box { int left, top, right, bottom; };

// DB regions are shrunk by the detector. Restore a margin before recognizing
// each region. PDF pages arrive upright and in reading orientation.
std::vector<Box> Regions(const float *prob) {
  std::vector<uint8_t> mask(kSide * kSide);
  for (int i = 0; i < kSide * kSide; ++i) mask[i] = prob[i] > 0.30f;
  std::vector<Box> result;
  std::vector<int> queue;
  for (int i = 0; i < kSide * kSide; ++i) {
    if (!mask[i]) continue;
    int x0 = kSide, x1 = 0, y0 = kSide, y1 = 0;
    float score = 0;
    mask[i] = 0;
    queue.clear();
    queue.push_back(i);
    for (size_t j = 0; j < queue.size(); ++j) {
      int pos = queue[j], x = pos % kSide, y = pos / kSide;
      score += prob[pos];
      x0 = std::min(x0, x); x1 = std::max(x1, x);
      y0 = std::min(y0, y); y1 = std::max(y1, y);
      for (int yy = std::max(0, y - 1); yy <= std::min(kSide - 1, y + 1); ++yy) {
        for (int xx = std::max(0, x - 1); xx <= std::min(kSide - 1, x + 1); ++xx) {
          int next = yy * kSide + xx;
          if (mask[next]) { mask[next] = 0; queue.push_back(next); }
        }
      }
    }
    if (queue.size() < 12 || score < 0.58f * queue.size() || x1 - x0 < 3 || y1 - y0 < 2) continue;
    int pad = std::max(2, int(0.65f * std::min(y1 - y0 + 1, x1 - x0 + 1)));
    result.push_back({x0 - pad, y0 - pad, x1 + pad + 1, y1 + pad + 1});
    if (result.size() > 256) throw std::runtime_error("Too many text regions");
  }
  std::sort(result.begin(), result.end(), [](Box a, Box b) { return a.top < b.top; });
  for (size_t i = 0; i < result.size();) {
    size_t j = i + 1;
    while (j < result.size() && result[j].top - result[i].top < (result[i].bottom - result[i].top) / 2) ++j;
    std::sort(result.begin() + i, result.begin() + j, [](Box a, Box b) { return a.left < b.left; });
    i = j;
  }
  return result;
}

void Resize(const uint8_t *src, int w, int h, Box crop, float *dst, int cols, int rows, bool detector) {
  const int stride = detector ? kSide : kWidth;
  const int plane = stride * (detector ? kSide : kHeight);
  constexpr float mean[] = {0.485f, 0.456f, 0.406f}, deviation[] = {0.229f, 0.224f, 0.225f};
  std::fill_n(dst, 3 * plane, 0.f);
  for (int y = 0; y < rows; ++y) {
    float sy = std::clamp(crop.top + (y + .5f) * (crop.bottom - crop.top) / rows - .5f, 0.f, float(h - 1));
    int iy = int(sy), iy2 = std::min(h - 1, iy + 1);
    float dy = sy - iy;
    for (int x = 0; x < cols; ++x) {
      float sx = std::clamp(crop.left + (x + .5f) * (crop.right - crop.left) / cols - .5f, 0.f, float(w - 1));
      int ix = int(sx), ix2 = std::min(w - 1, ix + 1);
      float dx = sx - ix;
      for (int c = 0; c < 3; ++c) {
        auto row = [&](int yy) {
          auto p = src + yy * w * 4 + 2 - c;  // RGBA -> BGR
          return p[4 * ix] * (1 - dx) + p[4 * ix2] * dx;
        };
        float v = ((1 - dy) * row(iy) + dy * row(iy2)) / 255.f;
        dst[c * plane + y * stride + x] = detector ? (v - mean[c]) / deviation[c] : v * 2 - 1;
      }
    }
  }
}

std::string Decode(const float *prob, const std::vector<std::string> &chars) {
  std::string text;
  int prev = 0, count = 0;
  float score = 0;
  for (int t = 0; t < kWidth / 8; ++t, prob += kClasses) {
    int id = int(std::max_element(prob, prob + kClasses) - prob);
    if (id && id != prev) {
      text += chars[id - 1];
      score += prob[id];
      ++count;
    }
    prev = id;
  }
  return score >= .5f * count ? text : "";
}
}  // namespace

std::string ReadPage(const std::string &dir, const uint8_t *rgba, int width, int height, bool npu) {
  if (!rgba || width < 1 || height < 1 || width > 2048 || height > 2048)
    throw std::runtime_error("Invalid page size");
  float scale = float(kSide) / std::max(width, height);
  std::vector<Box> regions;
  {
    LiteModel det;
    det.Load(dir + "/det", npu);
    Resize(rgba, width, height, {0, 0, width, height}, det.Input(3 * kSide * kSide),
           std::min(kSide, int(width * scale + .5f)), std::min(kSide, int(height * scale + .5f)), true);
    regions = Regions(det.Predict(kSide * kSide));
  }
  if (regions.empty()) return "";
  auto chars = Dictionary(dir + "/characters.txt", kClasses - 1);
  LiteModel rec;
  rec.Load(dir + "/rec", false);
  std::string result;
  for (Box b : regions) {
    Box crop{int(b.left / scale), int(b.top / scale), int(b.right / scale), int(b.bottom / scale)};
    int cols = std::clamp(kHeight * (crop.right - crop.left) / (crop.bottom - crop.top), 1, kWidth);
    Resize(rgba, width, height, crop, rec.Input(3 * kHeight * kWidth), cols, kHeight, false);
    std::string line = Decode(rec.Predict(kWidth / 8 * kClasses), chars);
    if (!line.empty()) result += line + "\n";
  }
  return result;
}
}  // namespace local_llm::recognition
