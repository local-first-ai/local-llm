// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "backend/nnrt/nnrt_graph.h"
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace local_llm::recognition {
namespace nnrt = mslite::backend::nnrt;

// Load a complete, static graph via MindSpore Lite's Lite LLM NNRT backend.
// Never silently select the first device or count a CPU retry as an NPU run.
class KirinModel {
 public:
  void Load(const std::string &path, size_t count) {
    static std::mutex init;
    {
      std::lock_guard<std::mutex> lock(init);
      if (!nnrt::NNRTWrapper::GetInstance()) throw std::runtime_error("NNRT unavailable");
    }
    const auto &api = nnrt::NNRTWrapper::GetApi();
    const size_t *ids = nullptr;
    uint32_t n = 0;
    if (api.NNDevice_GetAllDevicesID(&ids, &n) || !ids) throw std::runtime_error("No NNRT devices");
    nnrt::NnrtGraphSource source;
    source.model_path = path;
    const std::string speech = "/encoder.omc";
    if (path.size() >= speech.size() && path.compare(path.size() - speech.size(), speech.size(), speech) == 0) {
      source.weight_entry = "SubGraph_0.weight";
      source.weight_dir = path.substr(0, path.size() - speech.size());
    }
    for (uint32_t i = 0; i < n; ++i) {
      const char *name = nullptr;
      if (api.NNDevice_GetName(ids[i], &name) || !name || !std::strstr(name, "HIAI_F")) continue;
      source.device_id = ids[i];
      if (!graph_.Build(source)) throw std::runtime_error("NPU graph build");
      break;
    }
    if (!graph_.executor()) throw std::runtime_error("Kirin accelerator unavailable");
    size_t nin = 0, nout = 0;
    if (api.Executor_GetInputCount(graph_.executor(), &nin) || nin != count ||
        api.Executor_GetOutputCount(graph_.executor(), &nout) || nout != 1)
      throw std::runtime_error("Unexpected NPU graph signature");
    for (size_t i = 0; i < count; ++i) {
      auto desc = api.Executor_CreateInputTensorDesc(graph_.executor(), i);
      if (!desc) throw std::runtime_error("NPU input descriptor");
      int32_t *shape = nullptr, dtype = 0;
      size_t rank = 0, size = 0;
      bool ok = !api.TensorDesc_GetDataType(desc, &dtype) && dtype == kOhNnFloat32 &&
                !api.TensorDesc_GetShape(desc, &shape, &rank) && nnrt::TensorElementCount(shape, rank, &size);
      auto tensor = ok ? graph_.CreateInputTensor(i, shape, rank, dtype, size * sizeof(float)) : nullptr;
      api.TensorDesc_Destroy(&desc);
      if (!tensor) throw std::runtime_error("NPU input allocation");
      inputs_.push_back(tensor);
      sizes_.push_back(size);
    }
    int32_t type = 0;
    auto output = graph_.CreateOutputTensor(0, nullptr, 0, kOhNnFloat32, false, &type, &elements_);
    if (!output || type != kOhNnFloat32) throw std::runtime_error("NPU output allocation");
    outputs_.push_back(output);
  }

  float *Input(size_t elements, size_t index) {
    if (index >= inputs_.size() || sizes_[index] != elements) throw std::runtime_error("NPU input size");
    return Buffer(inputs_[index], elements);
  }

  const float *Predict(size_t elements) {
    if (elements != elements_) throw std::runtime_error("NPU output size");
    if (!graph_.Run(inputs_, outputs_)) throw std::runtime_error("NPU inference");
    return Buffer(outputs_[0], elements);
  }

 private:
  float *Buffer(NN_Tensor *tensor, size_t elements) {
    auto p = graph_.GetTensorBuffer(tensor, elements * sizeof(float));
    if (!p) throw std::runtime_error("NPU tensor storage");
    return reinterpret_cast<float *>(p);
  }
  nnrt::NnrtGraph graph_;
  std::vector<NN_Tensor *> inputs_, outputs_;
  std::vector<size_t> sizes_;
  size_t elements_ = 0;
};
}  // namespace local_llm::recognition
