#pragma once
// Self-contained HarmonyOS NNRT/HIAI session & .msl package reader for Qwen4-35B-A3B on Kirin 9050 Pro.
// Zero MindSpore/Protobuf dependencies; supports zero-copy shared NN_Tensor* DMA handles across graphs!

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include <neural_network_runtime/neural_network_core.h>

namespace q4 {

struct MslSlice {
  const uint8_t *data = nullptr;
  size_t size = 0;
};

class MslReader {
 public:
  ~MslReader() { Close(); }

  bool Open(const std::string &path, std::string *err = nullptr) {
    Close();
    fd_ = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) { if (err) *err = "cannot open msl: " + path; return false; }
    struct stat st{};
    if (fstat(fd_, &st) != 0 || st.st_size < 24) {
      if (err) *err = "invalid msl size: " + path;
      Close(); return false;
    }
    size_ = static_cast<size_t>(st.st_size);
    void *p = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (p == MAP_FAILED) { if (err) *err = "mmap failed: " + path; Close(); return false; }
    base_ = static_cast<const uint8_t *>(p);

    if (std::memcmp(base_, ".MSL", 4) != 0) {
      if (err) *err = "bad msl magic: " + path; Close(); return false;
    }
    uint32_t ver = 0, kv_cnt = 0, res_cnt = 0;
    std::memcpy(&ver, base_ + 4, 4);
    std::memcpy(&kv_cnt, base_ + 8, 4);
    std::memcpy(&res_cnt, base_ + 12, 4);
    if (ver != 1U) { if (err) *err = "unsupported msl ver"; Close(); return false; }

    size_t pos = 24;
    for (uint32_t i = 0; i < kv_cnt; ++i) {
      if (pos + 4 > size_) return false;
      uint32_t klen = 0, vtype = 0, vlen = 0;
      std::memcpy(&klen, base_ + pos, 4); pos += 4 + klen;
      if (pos + 8 > size_) return false;
      std::memcpy(&vtype, base_ + pos, 4);
      std::memcpy(&vlen, base_ + pos + 4, 4);
      pos += 8 + vlen;
    }
    for (uint32_t i = 0; i < res_cnt; ++i) {
      if (pos + 88 > size_) return false;
      char name[65] = {};
      std::memcpy(name, base_ + pos, 64);
      uint64_t off = 0, sz = 0;
      std::memcpy(&off, base_ + pos + 64, 8);
      std::memcpy(&sz, base_ + pos + 72, 8);
      pos += 88;
      if (off + sz > size_) return false;
      entries_[std::string(name)] = MslSlice{base_ + off, static_cast<size_t>(sz)};
    }
    return true;
  }

  MslSlice Get(const std::string &name) const {
    auto it = entries_.find(name);
    if (it != entries_.end()) return it->second;
    // Also allow basename suffix match
    for (const auto &kv : entries_) {
      if (kv.first.size() >= name.size() &&
          kv.first.compare(kv.first.size() - name.size(), name.size(), name) == 0) {
        return kv.second;
      }
    }
    return {};
  }

  void Close() {
    if (base_) { munmap(const_cast<uint8_t *>(base_), size_); base_ = nullptr; }
    if (fd_ >= 0) { close(fd_); fd_ = -1; }
    size_ = 0;
    entries_.clear();
  }

 private:
  int fd_ = -1;
  const uint8_t *base_ = nullptr;
  size_t size_ = 0;
  std::unordered_map<std::string, MslSlice> entries_;
};

struct DmaBuf {
  NN_Tensor *tensor = nullptr;
  void *data = nullptr;
  size_t bytes = 0;
  bool owned = false;
};

class NnrtContext {
 public:
  ~NnrtContext() {
    for (auto *t : owned_tensors_) OH_NNTensor_Destroy(&t);
    owned_tensors_.clear();
    if (foundation_) { dlclose(foundation_); foundation_ = nullptr; }
  }

  bool Init(std::string *err = nullptr) {
    if (ready_) return true;
    foundation_ = dlopen("libhiai_foundation.so", RTLD_NOW | RTLD_LOCAL);
    if (!foundation_) { if (err) *err = std::string("dlopen libhiai_foundation.so: ") + dlerror(); return false; }
    const size_t *ids = nullptr;
    uint32_t count = 0;
    if (OH_NNDevice_GetAllDevicesID(&ids, &count) != OH_NN_SUCCESS || !ids || count == 0) {
      if (err) *err = "OH_NNDevice_GetAllDevicesID failed"; return false;
    }
    device_id_ = ids[0];
    for (uint32_t i = 0; i < count; ++i) {
      const char *nm = nullptr;
      if (OH_NNDevice_GetName(ids[i], &nm) == OH_NN_SUCCESS && nm && std::strstr(nm, "HIAI_F")) {
        device_id_ = ids[i];
        break;
      }
    }
    ready_ = true;
    return true;
  }

  size_t DeviceId() const { return device_id_; }
  void *Foundation() const { return foundation_; }

  // Allocate a standalone shared DMA NN_Tensor (0.0 MiB duplicate DMA when bound to multiple executors!)
  DmaBuf AllocDma(OH_NN_DataType dtype, const std::vector<int32_t> &shape, const char *name = "buf", std::string *err = nullptr) {
    DmaBuf b;
    NN_TensorDesc *desc = OH_NNTensorDesc_Create();
    if (!desc) { if (err) *err = "CreateTensorDesc failed"; return b; }
    OH_NNTensorDesc_SetDataType(desc, dtype);
    OH_NNTensorDesc_SetFormat(desc, OH_NN_FORMAT_NONE);
    OH_NNTensorDesc_SetShape(desc, shape.data(), shape.size());
    OH_NNTensorDesc_SetName(desc, name);
    size_t expected = 0;
    OH_NNTensorDesc_GetByteSize(desc, &expected);
    NN_Tensor *t = OH_NNTensor_Create(device_id_, desc);
    OH_NNTensorDesc_Destroy(&desc);
    if (!t) {
      if (err) *err = std::string("OH_NNTensor_Create failed for ") + name + " (" + std::to_string(expected) + " B)";
      return b;
    }
    void *ptr = OH_NNTensor_GetDataBuffer(t);
    size_t actual = 0;
    OH_NNTensor_GetSize(t, &actual);
    if (!ptr || actual < expected) {
      OH_NNTensor_Destroy(&t);
      if (err) *err = std::string("bad DMA buffer for ") + name;
      return b;
    }
    owned_tensors_.push_back(t);
    b.tensor = t;
    b.data = ptr;
    b.bytes = expected;
    b.owned = true;
    total_dma_bytes_ += expected;
    return b;
  }

  void ReleaseDma(DmaBuf &buffer) {
    auto it = std::find(owned_tensors_.begin(), owned_tensors_.end(), buffer.tensor);
    if (it == owned_tensors_.end()) return;
    OH_NNTensor_Destroy(&*it);
    owned_tensors_.erase(it);
    total_dma_bytes_ -= buffer.bytes;
    buffer = {};
  }

  size_t TotalAllocatedDmaBytes() const { return total_dma_bytes_; }

 private:
  bool ready_ = false;
  size_t device_id_ = 0;
  void *foundation_ = nullptr;
  std::vector<NN_Tensor *> owned_tensors_;
  size_t total_dma_bytes_ = 0;
};

class NnrtGraph {
 public:
  ~NnrtGraph() { Release(); }

  bool LoadOmc(NnrtContext *ctx, const void *omc_bytes, size_t omc_size, const std::string &tag, std::string *err = nullptr) {
    ctx_ = ctx;
    tag_ = tag;
    if (!omc_bytes || omc_size == 0) { if (err) *err = "empty omc: " + tag; return false; }
    OH_NNCompilation *comp = OH_NNCompilation_ConstructWithOfflineModelBuffer(omc_bytes, omc_size);
    if (!comp) { if (err) *err = "ConstructWithOfflineModelBuffer failed: " + tag; return false; }
    OH_NNCompilation_SetDevice(comp, ctx->DeviceId());
    OH_NNCompilation_SetPerformanceMode(comp, OH_NN_PERFORMANCE_EXTREME);
    OH_NNCompilation_SetPriority(comp, OH_NN_PRIORITY_HIGH);
    using SetAsyncFn = OH_NN_ReturnCode (*)(OH_NNCompilation *, bool);
    auto set_async = reinterpret_cast<SetAsyncFn>(dlsym(ctx->Foundation(), "HMS_HiAIOptions_SetAsyncModeEnable"));
    if (set_async) set_async(comp, false);
    if (OH_NNCompilation_Build(comp) != OH_NN_SUCCESS) {
      OH_NNCompilation_Destroy(&comp);
      if (err) *err = "OH_NNCompilation_Build failed: " + tag;
      return false;
    }
    exec_ = OH_NNExecutor_Construct(comp);
    OH_NNCompilation_Destroy(&comp);
    if (!exec_) { if (err) *err = "OH_NNExecutor_Construct failed: " + tag; return false; }
    return true;
  }

  // Bind all inputs & outputs. Any input present in `external` reuses that exact NN_Tensor* (0 B extra DMA!).
  // Any output present in `output_alias_in` aliases the named input NN_Tensor* (in-place state update!).
  // `canonical_out_names` (in exact ONNX output order) shields against Kirin OMG renaming output tensor names.
  bool BindTensors(const std::unordered_map<std::string, NN_Tensor *> &external,
                   const std::unordered_map<std::string, std::string> &output_alias_in = {},
                   const std::vector<std::string> &canonical_out_names = {},
                   std::string *err = nullptr) {
    size_t n_in = 0, n_out = 0;
    if (OH_NNExecutor_GetInputCount(exec_, &n_in) != OH_NN_SUCCESS ||
        OH_NNExecutor_GetOutputCount(exec_, &n_out) != OH_NN_SUCCESS) {
      if (err) *err = "GetInputCount/OutputCount failed: " + tag_;
      return false;
    }
    if (!canonical_out_names.empty() && canonical_out_names.size() != n_out) {
      if (err) *err = "output count mismatch for " + tag_ + ": got " + std::to_string(n_out) +
                      ", expected " + std::to_string(canonical_out_names.size());
      return false;
    }
    in_tensors_.resize(n_in, nullptr);
    out_tensors_.resize(n_out, nullptr);

    for (size_t i = 0; i < n_in; ++i) {
      NN_TensorDesc *desc = OH_NNExecutor_CreateInputTensorDesc(exec_, i);
      const char *raw_nm = nullptr;
      OH_NNTensorDesc_GetName(desc, &raw_nm);
      std::string nm = raw_nm ? raw_nm : ("in_" + std::to_string(i));
      size_t sz = 0;
      OH_NNTensorDesc_GetByteSize(desc, &sz);

      NN_Tensor *t = nullptr;
      auto it = external.find(nm);
      if (it != external.end() && it->second != nullptr) {
        t = it->second;
      } else {
        t = OH_NNTensor_Create(ctx_->DeviceId(), desc);
        if (!t) {
          OH_NNTensorDesc_Destroy(&desc);
          if (err) *err = "alloc input failed: " + tag_ + "/" + nm + " (" + std::to_string(sz) + " B)";
          return false;
        }
        owned_.push_back(t);
        local_dma_bytes_ += sz;
      }
      OH_NNTensorDesc_Destroy(&desc);
      in_tensors_[i] = t;
      in_names_.push_back(nm);
      in_map_[nm] = DmaBuf{t, OH_NNTensor_GetDataBuffer(t), sz, false};
    }

    for (size_t i = 0; i < n_out; ++i) {
      NN_TensorDesc *desc = OH_NNExecutor_CreateOutputTensorDesc(exec_, i);
      const char *raw_nm = nullptr;
      OH_NNTensorDesc_GetName(desc, &raw_nm);
      std::string nm = raw_nm ? raw_nm : ("out_" + std::to_string(i));
      std::string cname = (i < canonical_out_names.size()) ? canonical_out_names[i] : nm;
      size_t sz = 0;
      OH_NNTensorDesc_GetByteSize(desc, &sz);

      NN_Tensor *t = nullptr;
      auto find_alias = [&](const std::string &key) {
        auto ait = output_alias_in.find(key);
        if (ait != output_alias_in.end()) {
          auto iit = in_map_.find(ait->second);
          if (iit != in_map_.end()) return iit->second.tensor;
        }
        return static_cast<NN_Tensor *>(nullptr);
      };
      t = find_alias(cname);
      if (!t) t = find_alias(nm);
      if (!t) {
        auto eit = external.find(cname);
        if (eit != external.end() && eit->second != nullptr) t = eit->second;
      }
      if (!t) {
        auto eit = external.find(nm);
        if (eit != external.end() && eit->second != nullptr) t = eit->second;
      }
      if (!t) {
        t = OH_NNTensor_Create(ctx_->DeviceId(), desc);
        if (!t) {
          OH_NNTensorDesc_Destroy(&desc);
          if (err) *err = "alloc output failed: " + tag_ + "/" + cname + " (" + std::to_string(sz) + " B)";
          return false;
        }
        owned_.push_back(t);
        local_dma_bytes_ += sz;
      }
      OH_NNTensorDesc_Destroy(&desc);
      out_tensors_[i] = t;
      out_cnames_.push_back(cname);
      DmaBuf db{t, OH_NNTensor_GetDataBuffer(t), sz, false};
      out_map_[nm] = db;
      out_map_[cname] = db;
    }
    return true;
  }

  void MakeIoOverride(const std::unordered_map<std::string, NN_Tensor *> &overrides,
                      std::vector<NN_Tensor *> &in_out, std::vector<NN_Tensor *> &out_out) const {
    in_out = in_tensors_;
    out_out = out_tensors_;
    for (size_t i = 0; i < in_names_.size(); ++i) {
      auto it = overrides.find(in_names_[i]);
      if (it != overrides.end() && it->second != nullptr) in_out[i] = it->second;
    }
    for (size_t i = 0; i < out_cnames_.size(); ++i) {
      auto it = overrides.find(out_cnames_[i]);
      if (it != overrides.end() && it->second != nullptr) out_out[i] = it->second;
    }
  }

  // The caller owns this external tensor. Only rebind between executions.
  void BindExternalInput(const std::string &name, const DmaBuf &buffer) {
    auto it = in_map_.find(name);
    if (it == in_map_.end()) return;
    for (size_t i = 0; i < in_names_.size(); ++i) {
      if (in_names_[i] == name) in_tensors_[i] = buffer.tensor;
    }
    it->second = {buffer.tensor, buffer.data, buffer.bytes, false};
  }

  bool Run(std::string *err = nullptr) {
    OH_NN_ReturnCode rc = OH_NNExecutor_RunSync(
        exec_, in_tensors_.data(), in_tensors_.size(), out_tensors_.data(), out_tensors_.size());
    if (rc != OH_NN_SUCCESS) {
      if (err) *err = "RunSync failed (" + tag_ + "): rc=" + std::to_string(rc);
      return false;
    }
    return true;
  }

  bool RunWith(const std::vector<NN_Tensor *> &ins, const std::vector<NN_Tensor *> &outs,
               std::string *err = nullptr) {
    OH_NN_ReturnCode rc = OH_NNExecutor_RunSync(
        exec_, const_cast<NN_Tensor **>(ins.data()), ins.size(),
        const_cast<NN_Tensor **>(outs.data()), outs.size());
    if (rc != OH_NN_SUCCESS) {
      if (err) *err = "RunSync(With) failed (" + tag_ + "): rc=" + std::to_string(rc);
      return false;
    }
    return true;
  }

  DmaBuf In(const std::string &nm) const {
    auto it = in_map_.find(nm);
    return (it != in_map_.end()) ? it->second : DmaBuf{};
  }
  DmaBuf Out(const std::string &nm) const {
    auto it = out_map_.find(nm);
    return (it != out_map_.end()) ? it->second : DmaBuf{};
  }
  const std::unordered_map<std::string, DmaBuf> &Inputs() const { return in_map_; }
  const std::unordered_map<std::string, DmaBuf> &Outputs() const { return out_map_; }
  size_t LocalDmaBytes() const { return local_dma_bytes_; }

  void Release() {
    for (auto *t : owned_) OH_NNTensor_Destroy(&t);
    owned_.clear();
    if (exec_) { OH_NNExecutor_Destroy(&exec_); exec_ = nullptr; }
    in_tensors_.clear(); out_tensors_.clear();
    in_names_.clear(); out_cnames_.clear();
    in_map_.clear(); out_map_.clear();
  }

 private:
  NnrtContext *ctx_ = nullptr;
  std::string tag_;
  OH_NNExecutor *exec_ = nullptr;
  std::vector<NN_Tensor *> in_tensors_, out_tensors_, owned_;
  std::vector<std::string> in_names_, out_cnames_;
  std::unordered_map<std::string, DmaBuf> in_map_, out_map_;
  size_t local_dma_bytes_ = 0;
};

}  // namespace q4
