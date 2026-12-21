// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __OHOS__
#include <mindspore/model.h>
#include "kirin_model.h"
#define LOCAL_LLM_MS(api) OH_AI_##api
#else
#include <include/c_api/model_c.h>
#define LOCAL_LLM_MS(api) MS##api
#endif

namespace local_llm::recognition {
inline std::vector<std::string> Dictionary(const std::string &path, size_t count) {
  std::ifstream in(path);
  std::vector<std::string> lines;
  std::string line;
  while (lines.size() <= count && std::getline(in, line)) lines.push_back(line);
  if (lines.size() != count) throw std::runtime_error("Invalid vocabulary");
  return lines;
}

// The device and desktop C APIs use different symbol prefixes. Build takes
// ownership of the context, which in turn owns its device info.
class LiteModel {
 public:
  LiteModel() = default;
  LiteModel(const LiteModel &) = delete;
  LiteModel &operator=(const LiteModel &) = delete;
  ~LiteModel() { if (model_) LOCAL_LLM_MS(ModelDestroy)(&model_); }

  void Load(const std::string &file, bool npu, size_t inputs = 1) {
#ifdef __OHOS__
    if (npu) {
      kirin_.Load(file + ".omc", inputs);
      return;
    }
    constexpr auto cpu = OH_AI_DEVICETYPE_CPU;
    constexpr auto type = OH_AI_MODELTYPE_MINDIR;
#else
    if (npu) throw std::runtime_error("Kirin requires HarmonyOS");
    constexpr auto cpu = kMSDeviceTypeCPU;
    constexpr auto type = kMSModelTypeMindIR;
#endif
    model_ = LOCAL_LLM_MS(ModelCreate)();
    if (!model_) throw std::runtime_error("Model allocation");
    auto ctx = LOCAL_LLM_MS(ContextCreate)();
    if (!ctx) throw std::runtime_error("Context allocation");
    auto device = LOCAL_LLM_MS(DeviceInfoCreate)(cpu);
    if (!device) {
      LOCAL_LLM_MS(ContextDestroy)(&ctx);
      throw std::runtime_error("Device allocation");
    }
    LOCAL_LLM_MS(ContextSetThreadNum)(ctx, 4);
    LOCAL_LLM_MS(ContextAddDeviceInfo)(ctx, device);
    if (LOCAL_LLM_MS(ModelBuildFromFile)(model_, (file + ".ms").c_str(), type, ctx) != 0)
      throw std::runtime_error("Model build");
    inputs_ = LOCAL_LLM_MS(ModelGetInputs)(model_);
    if (inputs_.handle_num != inputs) throw std::runtime_error("Input count");
  }

  float *Input(size_t elements, size_t index = 0) {
#ifdef __OHOS__
    if (!model_) return kirin_.Input(elements, index);
#endif
    auto t = Tensor(inputs_, index, elements);
    auto data = static_cast<float *>(LOCAL_LLM_MS(TensorGetMutableData)(t));
    if (!data) throw std::runtime_error("Input storage");
    return data;
  }

  const float *Predict(size_t elements) {
#ifdef __OHOS__
    if (!model_) return kirin_.Predict(elements);
#endif
    LOCAL_LLM_MS(TensorHandleArray) outputs{};
    if (LOCAL_LLM_MS(ModelPredict)(model_, inputs_, &outputs, nullptr, nullptr) != 0)
      throw std::runtime_error("Inference failed");
    auto data = static_cast<const float *>(LOCAL_LLM_MS(TensorGetData)(Tensor(outputs, 0, elements)));
    if (!data) throw std::runtime_error("Output storage");
    return data;
  }

 private:
  static LOCAL_LLM_MS(TensorHandle) Tensor(LOCAL_LLM_MS(TensorHandleArray) a, size_t index, size_t elements) {
#ifdef __OHOS__
    constexpr auto fp32 = OH_AI_DATATYPE_NUMBERTYPE_FLOAT32;
#else
    constexpr auto fp32 = kMSDataTypeNumberTypeFloat32;
#endif
    if (index >= a.handle_num || !a.handle_list) throw std::runtime_error("Tensor count");
    auto t = a.handle_list[index];
    if (!t || LOCAL_LLM_MS(TensorGetDataType)(t) != fp32 ||
        LOCAL_LLM_MS(TensorGetDataSize)(t) != elements * sizeof(float))
      throw std::runtime_error("Unexpected tensor layout");
    return t;
  }
#ifdef __OHOS__
  KirinModel kirin_;
#endif
  LOCAL_LLM_MS(ModelHandle) model_ = nullptr;
  LOCAL_LLM_MS(TensorHandleArray) inputs_{};
};
}  // namespace local_llm::recognition
#undef LOCAL_LLM_MS
