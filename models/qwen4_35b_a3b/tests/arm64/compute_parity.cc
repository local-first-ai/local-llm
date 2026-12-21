// SPDX-License-Identifier: Apache-2.0
// Supply the two reference headers under reference/ on the compiler include path.
#include "q4_lmhead_i8mm.h"
#include "q4_predictors_i8mm.h"

#define Q4LmHeadI8mm ReferenceHead
#define Q4PredictorEngine ReferencePredictor
#include "reference/q4_lmhead_i8mm.h"
#include "reference/q4_predictors_i8mm.h"
#undef Q4LmHeadI8mm
#undef Q4PredictorEngine

#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char **argv) {
  if (argc != 3) {
    std::fprintf(stderr, "Usage: compute-parity LM_HEAD Q4P2\n");
    return 2;
  }
  q4::FastCorePool pool;
  q4::Q4LmHeadI8mm head;
  q4::ReferenceHead original;
  q4::Q4PredictorEngine pred;
  q4::ReferencePredictor reference;
  std::string err;
  if (!head.Load(argv[1], &pool, &err) || !original.Load(argv[1], &pool, &err) ||
      !pred.Load(argv[2], &err) || !reference.Load(argv[2], &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  uint32_t seed = 17;
  for (int rows : {1, 2, 3, 4, 5, 6, 7, 8, 16}) {
    std::vector<__fp16> hidden(rows * head.kHidden);
    for (size_t i = 0; i < hidden.size(); ++i) {
      seed = seed * 1664525u + 1013904223u;
      hidden[i] = float(int(seed >> 16) - 32768) / (i % 2 ? 4096.f : 8192.f);
    }
    std::vector<float> a(rows * head.kVocab), b(a.size());
    std::vector<int32_t> x(rows), y(rows);
    original.ForwardVerify(hidden.data(), rows, x.data(), a.data());
    head.ForwardVerify(hidden.data(), rows, y.data(), b.data());
    if (x != y || std::memcmp(a.data(), b.data(), a.size() * sizeof(float))) {
      std::fprintf(stderr, "Full scores differ at %d rows\n", rows);
      return 1;
    }
    head.ForwardVerify(hidden.data(), rows, y.data());
    if (x != y) {
      std::fprintf(stderr, "Argmax differs at %d rows\n", rows);
      return 1;
    }
    if (rows <= pred.kMaxM) {
      const size_t bytes = rows * pred.kExperts * sizeof(float);
      for (int layer = 0; layer < 40; ++layer) {
        if (!pred.PredictEarly(layer, hidden.data(), rows, a.data()) ||
            !reference.PredictEarly(layer, hidden.data(), rows, b.data()) ||
            std::memcmp(a.data(), b.data(), bytes)) {
          std::fprintf(stderr, "Early mismatch at %d rows, layer %d\n", rows, layer);
          return 1;
        }
        if (layer == 39) break;
        int32_t ids[64];
        float weights[64];
        for (int i = 0; i < rows * 8; ++i) {
          ids[i] = (17 * i + layer) & 255;
          weights[i] = .125f;
        }
        pred.PredictNext1And2(layer, hidden.data(), rows, a.data(), nullptr, ids, weights);
        reference.PredictNext1And2(layer, hidden.data(), rows, b.data(), nullptr, ids, weights);
        if (std::memcmp(a.data(), b.data(), bytes)) {
          std::fprintf(stderr, "Next1 mismatch at %d rows, layer %d\n", rows, layer);
          return 1;
        }
      }
    }
    std::printf("Matched %zu LM scores for %d rows\n", a.size(), rows);
  }
  return 0;
}
