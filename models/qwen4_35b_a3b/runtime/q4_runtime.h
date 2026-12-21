#pragma once
// Qwen4-35B-A3B 4-Bit Lossless High-Performance Runtime for HarmonyOS Kirin 9050 Pro NPU.
// Shared core header used by both the CLI/TCP binary (`q4-chat`) and the HarmonyOS N-API
// phone app library (`libqwen4_napi.so`).
//
// Features:
//   - Zero-duplicate-DMA shared NN_Tensor* resident + state + 240-slot L1 expert bank
//   - Elastic --ram-gb CPU-RAM expert pool (0..10 GB) with 6-thread O_DIRECT preloading & L2 recycling
//   - Blocked layer-outer prefill (S=256 chunks + Mega_S4_v1 -> 1 UFS read per unique expert + 4x batch)
//   - Layer 39 last-token-only MoE skip during prefill (100% lossless)
//   - Exact CPU Layer-1 PLE engine (async deduplicated UFS pread + NEON S8 + dilated conv1d + rollback)
//   - Single-launch S=16 DFlash2 verify whole-graph (Layer 0 -> PLE -> Layers 1..39 + Final HC + EarlyRouter LES)
//   - Zero-DMA, zero-heap ARMv8.6 I8MM W4-G128 LM head + RadixArk DFlash2 + Viterbi CandidateSelector

#include <arm_neon.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "q4_dflash2_cpu.h"
#include "q4_context.h"
#include "q4_generate_hooks.h"
#include "q4_decode_stage.h"
#include "q4_expert_pool.h"
#include "q4_i8mm_pool.h"
#include "q4_lmhead_i8mm.h"
#include "q4_nnrt.h"
#include "q4_ple_cpu.h"
#include "q4_predictors_i8mm.h"
#include "q4_thinking.h"

namespace q4 {

struct JsonTensorEntry {
  uint64_t offset = 0;
  uint64_t nbytes = 0;
};

// Minimal zero-dependency parser for q4-resident-l510.json
inline std::unordered_map<std::string, JsonTensorEntry> ParseResidentJson(const std::string &path) {
  std::unordered_map<std::string, JsonTensorEntry> out;
  std::ifstream ifs(path);
  if (!ifs) return out;
  std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  size_t pos = text.find("\"tensors\"");
  if (pos == std::string::npos) return out;
  pos = text.find('{', pos);
  while (pos != std::string::npos) {
    size_t q1 = text.find('"', pos + 1);
    if (q1 == std::string::npos) break;
    size_t q2 = text.find('"', q1 + 1);
    if (q2 == std::string::npos) break;
    std::string key = text.substr(q1 + 1, q2 - q1 - 1);
    if (key == "total_bytes") break;
    size_t ob = text.find('{', q2);
    size_t cb = text.find('}', ob);
    if (ob == std::string::npos || cb == std::string::npos) break;
    std::string body = text.substr(ob, cb - ob + 1);
    auto extract_u64 = [&](const char *field) -> uint64_t {
      size_t p = body.find(field);
      if (p == std::string::npos) return 0;
      p = body.find(':', p);
      return std::strtoull(body.c_str() + p + 1, nullptr, 10);
    };
    JsonTensorEntry e{extract_u64("\"offset\""), extract_u64("\"nbytes\"")};
    if (e.nbytes > 0) out[key] = e;
    pos = cb + 1;
  }
  return out;
}

inline bool PreadAll(int fd, void *dst, size_t nbytes, off_t off) {
  uint8_t *p = static_cast<uint8_t *>(dst);
  size_t done = 0;
  while (done < nbytes) {
    ssize_t r = pread(fd, p + done, nbytes - done, off + static_cast<off_t>(done));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    done += static_cast<size_t>(r);
  }
  return true;
}

inline void BuildRopeTable(int pos0, int S, __fp16 *cos_out, __fp16 *sin_out) {
  // Partial RoPE dim=64, theta=1e7 -> [1, S, 64] FP16 where [0..31] == [32..63]
  for (int t = 0; t < S; ++t) {
    double pos = static_cast<double>(pos0 + t);
    for (int i = 0; i < 32; ++i) {
      double inv = 1.0 / std::pow(10000000.0, (2.0 * i) / 64.0);
      double ang = pos * inv;
      __fp16 c = static_cast<__fp16>(std::cos(ang));
      __fp16 s = static_cast<__fp16>(std::sin(ang));
      cos_out[t * 64 + i] = c;
      cos_out[t * 64 + 32 + i] = c;
      sin_out[t * 64 + i] = s;
      sin_out[t * 64 + 32 + i] = s;
    }
  }
}

inline void BuildCausalMask(int valid_past, int S, int padded_S, __fp16 *mask_out) {
  // mask_out: [padded_S, 2048] FP16, 0.0 = visible, -65504.0 = masked
  const __fp16 zero_h = static_cast<__fp16>(0.0f);
  const __fp16 neg_h = static_cast<__fp16>(-65504.0f);
  for (int r = 0; r < padded_S; ++r) {
    __fp16 *row = mask_out + size_t(r) * 2048;
    int vis_end = (r < S) ? std::min(2048, valid_past + r + 1) : 0;
    for (int k = 0; k < vis_end; ++k) row[k] = zero_h;
    for (int k = vis_end; k < 2048; ++k) row[k] = neg_h;
  }
}

inline void PrintF16Stats(const char *tag, const __fp16 *p, size_t n) {
  double sum2 = 0.0, mn = 1e30, mx = -1e30;
  size_t nans = 0, infs = 0;
  for (size_t i = 0; i < n; ++i) {
    float v = static_cast<float>(p[i]);
    if (std::isnan(v)) { ++nans; continue; }
    if (std::isinf(v)) { ++infs; continue; }
    sum2 += double(v) * double(v);
    if (v < mn) mn = v;
    if (v > mx) mx = v;
  }
  std::fprintf(stderr, "[DBG] %-20s n=%zu l2=%.4f min=%.4f max=%.4f nan=%zu inf=%zu | [%.4f %.4f %.4f %.4f]\n",
               tag, n, std::sqrt(sum2), mn, mx, nans, infs,
               n > 0 ? float(p[0]) : 0.0f, n > 1 ? float(p[1]) : 0.0f,
               n > 2 ? float(p[2]) : 0.0f, n > 3 ? float(p[3]) : 0.0f);
}

class Qwen4Runtime {
 public:
  static constexpr int kLayers = 40;
  static constexpr int kHidden = 2048;
  static constexpr int kHyper = 8192;
  static constexpr int kVocab = 248320;
  static constexpr int kBankSlots = 240;
  // The maximum is a ceiling. Penalize uncertain later positions to
  // avoid loading experts for draft rows the target is likely to reject.
  static constexpr int kDefaultBlockSize = 6;
  static constexpr float kDefaultDraftTau = -0.78f;

  ~Qwen4Runtime() {
    if (embed_base_) munmap(const_cast<uint16_t *>(embed_base_), embed_bytes_);
    if (embed_fd_ >= 0) close(embed_fd_);
  }

  // Exclusive access is required. Suspend only between complete requests.
  void ReleaseIdleWeights(size_t bytes) {
    size_t released = 0;
    for (auto &input : resident_inputs_) {
      if (released >= bytes) break;
      if (input.buffer.tensor) {
        BindResident(input.name, {});
        ctx_.ReleaseDma(input.buffer);
      }
      released += input.bytes;
    }
  }

  bool RestoreIdleWeights(const std::string &dir) {
    int fd = -1;
    for (auto &input : resident_inputs_) {
      if (input.buffer.tensor) continue;
      if (fd < 0) fd = open((dir + "/q4-resident-l510.bin").c_str(), O_RDONLY | O_CLOEXEC);
      if (fd < 0) return false;
      auto b = ctx_.AllocDma(input.type, input.shape, input.name.c_str());
      if (!b.tensor || b.bytes != input.bytes || !PreadAll(fd, b.data, b.bytes, input.offset)) {
        if (b.tensor) ctx_.ReleaseDma(b);
        close(fd);
        return false;
      }
      input.buffer = b;
      BindResident(input.name, b);
    }
    if (fd >= 0) close(fd);
    return true;
  }

  bool IsLoaded() const { return loaded_; }

  bool Load(const std::string &assets_dir, double ram_gb, bool load_dflash,
            bool allow_zero_ple, bool dummy_experts, std::string *err,
            const std::string &pred_override = "", const std::string &dflash_override = "") {
    const bool extended = capacity_ != Context::kLegacy;
    if (extended) decode_graph_ = true;
    // Leave room for the 64 MiB staging area within the device DMA budget.
    const int slots = extended ? 208 : kBankSlots;
    loaded_ = false;
    auto t0 = std::chrono::steady_clock::now();
    pool_.EnsureStarted();
    if (!ctx_.Init(err)) return false;

    // 1. mmap BF16 embed_tokens (970 MiB, 0 MB heap!)
    {
      std::string ep = assets_dir + "/q4-embed-bf16.bin";
      embed_fd_ = open(ep.c_str(), O_RDONLY | O_CLOEXEC);
      if (embed_fd_ < 0) { *err = "cannot open embed: " + ep; return false; }
      struct stat st{};
      if (fstat(embed_fd_, &st) || st.st_size != static_cast<off_t>(kVocab) * kHidden * 2) {
        if (err) *err = "invalid embedding table size";
        return false;
      }
      embed_bytes_ = static_cast<size_t>(st.st_size);
      void *p = mmap(nullptr, embed_bytes_, PROT_READ, MAP_PRIVATE, embed_fd_, 0);
      if (p == MAP_FAILED) { *err = "mmap embed failed"; return false; }
      embed_base_ = static_cast<const uint16_t *>(p);
    }

    // 2. Load Resident Weights into SHARED NN_Tensor* DMA buffers (1,078 MiB, ZERO duplication!)
    auto res_meta = ParseResidentJson(assets_dir + "/q4-resident-l510.json");
    if (res_meta.empty()) { *err = "failed to parse q4-resident-l510.json"; return false; }
    int res_fd = open((assets_dir + "/q4-resident-l510.bin").c_str(), O_RDONLY | O_CLOEXEC);
    if (res_fd < 0) { *err = "cannot open q4-resident-l510.bin"; return false; }

    struct BankSpec { const char *json_key; const char *graph_name; OH_NN_DataType dt; std::vector<int32_t> shape; };
    const std::vector<BankSpec> specs = {
      {"hc_norm",      "hc_norm",      OH_NN_FLOAT16, {81, 8192}},
      {"hc_down_hi",   "hc_down_hi",   OH_NN_INT8,    {81, 1048576}},
      {"hc_down_lo",   "hc_down_lo",   OH_NN_FLOAT16, {81, 524288}},
      {"hc_down_sc",   "hc_down_sc",   OH_NN_INT8,    {81, 2, 64, 256}},
      {"hc_up_hi",     "hc_up_hi",     OH_NN_INT8,    {81, 1048576}},
      {"hc_up_lo",     "hc_up_lo",     OH_NN_FLOAT16, {81, 524288}},
      {"hc_up_sc",     "hc_up_sc",     OH_NN_INT8,    {81, 64, 2, 256}},
      {"hc_inject_w",  "hc_inject_w",  OH_NN_FLOAT16, {80, 4, 8192}},
      {"router_w",     "router_w",     OH_NN_FLOAT16, {40, 256, 2048}},
      {"sh_gu_w",      "sh_gu_w",      OH_NN_INT8,    {40, 1048576}},
      {"sh_gu_sc",     "sh_gu_sc",     OH_NN_INT8,    {40, 8, 16, 256}},
      {"sh_dn_w",      "sh_dn_w",      OH_NN_INT8,    {40, 524288}},
      {"sh_dn_sc",     "sh_dn_sc",     OH_NN_INT8,    {40, 16, 4, 256}},
      {"sh_sig_w",     "sh_sig_w",     OH_NN_FLOAT16, {40, 16, 2048}},
      {"lin_qkv_w",    "lin_qkv_w",    OH_NN_INT8,    {30, 8388608}},
      {"lin_qkv_sc",   "lin_qkv_sc",   OH_NN_INT8,    {30, 64, 16, 256}},
      {"lin_z_w",      "lin_z_w",      OH_NN_INT8,    {30, 4194304}},
      {"lin_z_sc",     "lin_z_sc",     OH_NN_INT8,    {30, 32, 16, 256}},
      {"lin_out_w",    "lin_out_w",    OH_NN_INT8,    {30, 4194304}},
      {"lin_out_sc",   "lin_out_sc",   OH_NN_INT8,    {30, 16, 32, 256}},
      {"lin_a_w",      "lin_a_w",      OH_NN_FLOAT16, {30, 32, 2048}},
      {"lin_b_w",      "lin_b_w",      OH_NN_FLOAT16, {30, 32, 2048}},
      {"lin_conv_w",   "lin_conv_w",   OH_NN_FLOAT16, {30, 8192, 1, 4}},
      {"lin_dt_bias",  "lin_dt_bias",  OH_NN_FLOAT16, {30, 32}},
      {"lin_a_log",    "lin_a_log_bits", OH_NN_FLOAT16, {30, 64}},
      {"lin_lin_norm", "lin_norm",     OH_NN_FLOAT16, {30, 128}},
      {"full_q_w",     "full_q_w",     OH_NN_INT8,    {10, 8388608}},
      {"full_q_sc",    "full_q_sc",    OH_NN_INT8,    {10, 64, 16, 256}},
      {"full_k_w",     "full_k_w",     OH_NN_INT8,    {10, 524288}},
      {"full_k_sc",    "full_k_sc",    OH_NN_INT8,    {10, 4, 16, 256}},
      {"full_v_w",     "full_v_w",     OH_NN_INT8,    {10, 524288}},
      {"full_v_sc",    "full_v_sc",    OH_NN_INT8,    {10, 4, 16, 256}},
      {"full_o_w",     "full_o_w",     OH_NN_INT8,    {10, 4194304}},
      {"full_o_sc",    "full_o_sc",    OH_NN_INT8,    {10, 16, 32, 256}},
      {"full_q_norm",  "full_q_norm",  OH_NN_FLOAT16, {10, 256}},
      {"full_k_norm",  "full_k_norm",  OH_NN_FLOAT16, {10, 256}},
    };

    for (const auto &sp : specs) {
      auto it = res_meta.find(sp.json_key);
      if (it == res_meta.end()) { close(res_fd); *err = std::string("missing resident key: ") + sp.json_key; return false; }
      DmaBuf b = ctx_.AllocDma(sp.dt, sp.shape, sp.graph_name, err);
      if (!b.tensor || b.bytes != it->second.nbytes) {
        close(res_fd);
        *err = std::string("DMA size mismatch for ") + sp.graph_name + ": " + std::to_string(b.bytes) + " vs " + std::to_string(it->second.nbytes);
        return false;
      }
      if (!PreadAll(res_fd, b.data, b.bytes, static_cast<off_t>(it->second.offset))) {
        close(res_fd);
        if (err) *err = std::string("incomplete resident tensor: ") + sp.json_key;
        return false;
      }
      shared_ext_[sp.graph_name] = b.tensor;
      // Only immutable inputs can be discarded between requests. Retain the
      // file offsets, never a second in-memory copy of the weights.
      if (b.bytes >= (80u << 20))
        resident_inputs_.push_back({sp.graph_name, sp.dt, sp.shape, off_t(it->second.offset), b.bytes, b});
    }
    close(res_fd);

    // Shared persistent state and L1 expert bank.
    auto add_shared = [&](const char *nm, OH_NN_DataType dt, const std::vector<int32_t> &sh, DmaBuf *out = nullptr) -> bool {
      DmaBuf b = ctx_.AllocDma(dt, sh, nm, err);
      if (!b.tensor) return false;
      std::memset(b.data, 0, b.bytes);
      shared_ext_[nm] = b.tensor;
      if (out) *out = b;
      return true;
    };
    if (!add_shared("dummy_f16", OH_NN_FLOAT16, {1}) ||
        !add_shared("past_conv_state", OH_NN_FLOAT16, {30, 1, 8192, 4}, &st_conv_) ||
        !add_shared("past_rec_state_bits", OH_NN_FLOAT16, {30, 1, 32, 128, 256}, &st_rec_) ||
        !add_shared("past_key", OH_NN_FLOAT16, {extended ? 1 : 10, 1, 2, capacity_, 256}, &st_k_) ||
        !add_shared("past_value", OH_NN_FLOAT16, {extended ? 1 : 10, 1, 2, capacity_, 256}, &st_v_) ||
        !add_shared("packed_weights", OH_NN_UINT8, {slots, static_cast<int32_t>(Q4ExpertPool::kExpBytes)}, &l1_bank_)) {
      return false;
    }

    if (extended && !kv_.Init(capacity_, st_k_.data, st_v_.data)) {
      if (err) *err = "could not allocate host KV history";
      return false;
    }

    // 3. Load all 3 .msl packages (Prefill Resident, Mega_S4_v1, DFlash Whole LES)
    MslReader res_msl, mega_msl, dfw_msl;
    const auto ranked = assets_dir + "/q4-ranked-v1.msl";
    if (decode_graph_ && profile_cores_) {
      if (err) *err = "the decode graph does not include per-core counters";
      return false;
    }
    const auto verifier = extended ? assets_dir + "/" + Context::Package(capacity_) :
        decode_graph_ ? assets_dir + "/q4-decode-v1.msl" :
        profile_cores_ ? assets_dir + "/q4-count-v1.msl" :
        access(ranked.c_str(), R_OK) == 0 ? ranked : assets_dir + "/q4-dflash-whole-240-les.msl";
    if (!res_msl.Open(assets_dir + "/q4-prefill-resident-s256.msl", err) ||
        (!extended && !mega_msl.Open(assets_dir + "/q4-mega-s4-240.msl", err)) ||
        !dfw_msl.Open(verifier, err)) {
      return false;
    }

    auto load_g = [&](NnrtGraph &g, MslReader &r, const std::string &omc,
                      const std::unordered_map<std::string, NN_Tensor *> &ext,
                      const std::unordered_map<std::string, std::string> &alias = {},
                      const std::vector<std::string> &canon_out = {}) -> bool {
      auto sl = r.Get(omc);
      if (!sl.data) { *err = "missing omc in msl: " + omc; return false; }
      if (!g.LoadOmc(&ctx_, sl.data, sl.size, omc, err)) return false;
      if (!g.BindTensors(ext, alias, canon_out, err)) return false;
      if (extended && &g == &g_whole1_39_s16_ && g.In("packed_weights").bytes != l1_bank_.bytes) {
        if (err) *err = "expert bank size does not match the decode graph";
        return false;
      }
      if (extended && (&g == &g_full256_ || &g == &g_whole1_39_s16_)) {
        const size_t rows = &g == &g_full256_ ? 256 : 16;
        if (g.In("past_key").bytes != st_k_.bytes || g.In("past_value").bytes != st_v_.bytes ||
            g.In("kvcache_mask").bytes != rows * Context::kMaskStride * sizeof(__fp16)) {
          if (err) *err = "context graph does not match the selected KV cache";
          return false;
        }
      }
      std::fprintf(stderr, "  [DMA] %s: local=%.2f MiB (cum_shared=%.2f MiB)\n",
                   omc.c_str(), g.LocalDmaBytes() / 1048576.0, ctx_.TotalAllocatedDmaBytes() / 1048576.0);
      return true;
    };

    // Share Prefill S=256 activation I/O tensors across g_lin256_, g_full256_ (saves ~22 MiB DMA!)
    std::unordered_map<std::string, NN_Tensor *> pref_ext = shared_ext_;
    auto add_pref = [&](const char *nm, OH_NN_DataType dt, const std::vector<int32_t> &sh) -> bool {
      DmaBuf b = ctx_.AllocDma(dt, sh, nm, err);
      if (!b.tensor) return false;
      pref_ext[nm] = b.tensor;
      return true;
    };
    if (!add_pref("hyper_in", OH_NN_FLOAT16, {1, 256, 8192}) ||
        !add_pref("hyper_mid", OH_NN_FLOAT16, {1, 256, 8192}) ||
        !add_pref("attn_hc_mixed", OH_NN_FLOAT16, {1, 256, 2048}) ||
        !add_pref("moe_hc_hdown_inj", OH_NN_FLOAT16, {1, 256, 272}) ||
        !add_pref("moe_hc_mixed", OH_NN_FLOAT16, {1, 256, 2048}) ||
        !add_pref("router_logits", OH_NN_FLOAT16, {1, 256, 256}) ||
        !add_pref("shared_out", OH_NN_FLOAT16, {1, 256, 2048})) {
      return false;
    }

    // Exact ONNX output lists in index order (100% immune to Kirin OMG output tensor renaming!)
    const std::vector<std::string> lin256_outs = {
      "hyper_mid", "attn_hc_mixed", "moe_hc_hdown_inj", "moe_hc_mixed",
      "router_logits", "shared_out", "present_conv_state", "present_rec_state_bits"
    };
    const std::vector<std::string> full256_outs = {
      "hyper_mid", "attn_hc_mixed", "moe_hc_hdown_inj", "moe_hc_mixed",
      "router_logits", "shared_out", "present_key", "present_value"
    };
    const std::vector<std::string> layer0_outs = {
      "l0_early_report", "l0_conv_prev_out", "l0_gdn_prev_out", "l0_report", "l0_hyper_next"
    };
    std::vector<std::string> whole1_39_outs;
    whole1_39_outs.reserve(142);
    for (int l = 1; l < kLayers; ++l) {
      std::string lp = "l" + std::to_string(l) + "_";
      for (int k = 0; k < 5; ++k) {
        if (Q4DFlash2Engine::kCaptureLayers[k] == l) whole1_39_outs.push_back(lp + "attn_hc_mixed");
      }
      whole1_39_outs.push_back(lp + "early_report");
      if (l % 4 != 3) {
        whole1_39_outs.push_back(lp + "conv_prev_out");
        whole1_39_outs.push_back(lp + "gdn_prev_out");
      }
      whole1_39_outs.push_back(lp + "report");
    }
    whole1_39_outs.push_back("final_hc_mixed");

    if (!load_g(g_lin256_, res_msl, "q4_linear_s256.omc", pref_ext,
                {{"present_conv_state", "past_conv_state"}, {"present_rec_state_bits", "past_rec_state_bits"}},
                lin256_outs) ||
        !load_g(g_full256_, extended ? dfw_msl : res_msl, "q4_full_s256.omc", pref_ext,
                {{"present_key", "past_key"}, {"present_value", "past_value"}},
                full256_outs) ||
        !load_g(g_hcfinal1_, res_msl, "q4_hc_final_s1.omc", shared_ext_, {}, {"final_hc_mixed"})) {
      return false;
    }

    std::unordered_map<std::string, NN_Tensor *> mega_ext = {{"packed", l1_bank_.tensor}};
    if (!load_g(g_mega_, extended ? dfw_msl : mega_msl, extended ? "mega_s4_208.omc" : "mega_s4_240.omc",
                mega_ext, {}, {"output"})) return false;
    if (g_mega_.In("packed").bytes != l1_bank_.bytes) {
      if (err) *err = "expert bank size does not match the prefill graph";
      return false;
    }

    if (decode_graph_) {
      auto outputs = layer0_outs;
      outputs.pop_back();
      outputs.insert(outputs.end(), whole1_39_outs.begin(), whole1_39_outs.end() - 1);
      outputs.push_back("target_ids");
      if (!load_g(g_whole1_39_s16_, dfw_msl, "q4_decode_step.omc", shared_ext_, {}, outputs)) return false;
      auto &g = g_whole1_39_s16_;
      if (!g.In("step_command").data || !g.Out("target_ids").data ||
          g.In("step_command").bytes != 64 || g.Out("target_ids").bytes != 64) {
        if (err) *err = "bad decode graph command or output size";
        return false;
      }
      for (int i = 0; i < DecodeStage::kCount; ++i) {
        auto buf = g.In(DecodeStage::names[i]);
        if (!stages_[i].Bind(buf.data, buf.bytes, i)) {
          if (err) *err = std::string("bad decode graph buffer ") + DecodeStage::names[i];
          return false;
        }
      }
    } else if (!load_g(g_layer0_s16_, dfw_msl, "q4_layer0_s16.omc", shared_ext_, {}, layer0_outs) ||
        !load_g(g_whole1_39_s16_, dfw_msl, "q4_layers1_39_whole_s16.omc", shared_ext_, {}, whole1_39_outs)) {
      return false;
    }

    for (int l = 0; l < kLayers; ++l) {
      const auto &graph = l == 0 && !decode_graph_ ? g_layer0_s16_ : g_whole1_39_s16_;
      const auto ctl = graph.In("l" + std::to_string(l) + "_control");
      if (ctl.bytes < Q4ExpertPool::kControlWords * sizeof(uint32_t)) {
        if (err) *err = "incompatible expert mailbox";
        return false;
      }
    }

    size_t local_dma = g_lin256_.LocalDmaBytes() + g_full256_.LocalDmaBytes() +
                       g_hcfinal1_.LocalDmaBytes() + g_mega_.LocalDmaBytes() +
                       g_layer0_s16_.LocalDmaBytes() + g_whole1_39_s16_.LocalDmaBytes();
    total_dma_bytes_ = ctx_.TotalAllocatedDmaBytes() + local_dma;

    // 4. Load CPU PLE, LM Head, DFlash2, and Elastic Expert Pool!
    std::string ple_table = allow_zero_ple ? "" : (assets_dir + "/q4-ple-i8.bin");
    if (!ple_.Load(assets_dir + "/q4-ple-proj.bin", ple_table, &pool_, err)) return false;
    if (!lm_head_.Load(assets_dir + "/q4-lmhead-w4-i8mm.bin", &pool_, err)) return false;
    if (load_dflash) {
      lm_head_.LoadXnor(assets_dir + "/q4-lmhead-xnor1b.bin");
      std::string df_path = dflash_override;
      if (df_path.empty()) {
        struct stat st_df{};
        if (stat((assets_dir + "/q4-dflash2-qat-v2-w4-i8mm.bin").c_str(), &st_df) == 0) {
          df_path = assets_dir + "/q4-dflash2-qat-v2-w4-i8mm.bin";
        } else if (stat((assets_dir + "/q4-dflash2-qat-w4-i8mm.bin").c_str(), &st_df) == 0) {
          df_path = assets_dir + "/q4-dflash2-qat-w4-i8mm.bin";
        } else {
          df_path = assets_dir + "/q4-dflash2-w4-i8mm.bin";
        }
      }
      if (!dflash2_.Load(df_path, assets_dir + "/q4-dflash2-codebooks.bin",
                         embed_base_, &pool_, &lm_head_, err)) return false;
    }
    std::string exp_path = dummy_experts ? "" : (assets_dir + "/q4-experts-s4-l510.bin");
    if (!exp_pool_.Init(exp_path, static_cast<uint8_t *>(l1_bank_.data), slots, ram_gb, err)) {
      return false;
    }
    // Load multi-horizon INT8 MoE predictors (auto-prefers v2 Q4P2 if present, or explicit --pred-file!)
    std::string pred_err;
    bool pred_ok = false;
    if (!pred_override.empty()) {
      pred_ok = predictors_.Load(pred_override, &pred_err);
    } else {
      pred_ok = predictors_.Load(assets_dir + "/q4-predictors-v2-i8.bin", &pred_err) ||
                predictors_.Load(assets_dir + "/q4-predictors-i8.bin", &pred_err);
    }
    if (pred_ok) {
      exp_pool_.SetPredictorEngine(&predictors_, true);
    }
    if (!exp_pool_.PreloadRanked()) {
      if (err) *err = "expert preload failed";
      return false;
    }

    load_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    loaded_ = true;
    std::fprintf(stderr, "[Qwen4] LOADED in %.1f ms | Allocated DMA=%.1f MiB (shared=%.1f + local=%.1f)\n",
                 load_ms_, total_dma_bytes_ / 1048576.0,
                 ctx_.TotalAllocatedDmaBytes() / 1048576.0, local_dma / 1048576.0);
    return true;
  }

  void SetDebug(bool d) { debug_ = d; }
  // Select before Load. Extended packages include matching prefill
  // attention and decode graphs with one shared full-precision KV bank.
  bool SetContext(int capacity) {
    if (loaded_ || !Context::Supported(capacity)) return false;
    capacity_ = capacity;
    return true;
  }
  int Capacity() const { return capacity_; }
  void EnableDecodeGraph() { decode_graph_ = true; }  // Call before Load.
  void SetDraftPolicy(DraftPolicy policy) { draft_policy_ = policy; }
  void SetXnorCand(int c) { dflash2_.SetXnorCand(c); }
  void SetPauseDmaNpu(bool v) { pause_dma_npu_ = v; }
  void SetPrefillUfsThreads(int n) { pf_ufs_threads_ = std::clamp(n, 1, 6); }
  void SplitDemand(bool ram, bool storage) { exp_pool_.SplitDemand(ram, storage); }
  void SetEarlyCaps(int l2_cap, int ufs_cap) { exp_pool_.SetEarlyCaps(l2_cap, ufs_cap); }
  bool ConfigureDecodeIo(int readers, bool profile) {
    return exp_pool_.ConfigureDecodeIo(readers, profile);
  }
  bool WriteIoProfile(std::ostream &out) const { return exp_pool_.WriteIoProfile(out); }
  void ConfigureCrossToken(bool replace, bool prefetch) {
    exp_pool_.ConfigureCrossToken(replace, prefetch);
  }
  void SetPredictorConfig(bool enable, int next1_ufs, int next2_ufs, int max_spec_ufs = 2) {
    exp_pool_.SetPredictorEngine(&predictors_, enable);
    exp_pool_.SetNextCaps(next1_ufs, next2_ufs, max_spec_ufs);
  }
  void SetProbThresholds(float early_l2_p, float early_ufs_p, float next1_p, float next2_p) {
    exp_pool_.SetProbThresholds(early_l2_p, early_ufs_p, next1_p, next2_p);
  }
  void ResetState() {
    std::memset(st_conv_.data, 0, st_conv_.bytes);
    std::memset(st_rec_.data, 0, st_rec_.bytes);
    // Extended attention reads only committed positions. The next prompt
    // starts at zero and overwrites every KV entry before it can be read.
    if (capacity_ == Context::kLegacy) {
      std::memset(st_k_.data, 0, st_k_.bytes);
      std::memset(st_v_.data, 0, st_v_.bytes);
    }
    ple_.Reset();
    dflash2_.Reset();
    // Keep resident expert bytes, but let the new request determine
    // eviction priority. Short prompts skip the bulk EndPrefill reset.
    exp_pool_.ResetFreq();
    exp_pool_.ResetStats();
    pending_df_n_ = 0;
    seq_pos_ = 0;
    verify_gen_ += 100;  // strictly monotonic across warm multi-turn requests
    prev_commit_k_ = 0;
  }
  double LoadMs() const { return load_ms_; }
  bool SetPreview(const std::string &path, int cap, float threshold) {
    return (cap == 0 || predictors_.HasEarlyLayers(Q4Preview::kLayers)) &&
           exp_pool_.SetPreview(path, cap, threshold);
  }
  // Optional caller-owned [38,1024,8] early IDs for calibration.
  bool CaptureEarly(uint8_t *ids) {
    if (ids && !predictors_.HasEarlyLayers(Q4Preview::kLayers)) return false;
    early_ids_ = ids;
    return true;
  }
  bool LoadNext2(const std::string &path) {
    return predictors_.Loaded() && exp_pool_.LoadNext2(path);
  }
  // Caller owns the [39,1024,8] exact route IDs or [40,256] histogram.
  void CaptureRoutes(uint8_t *ids) { exp_pool_.CaptureRoutes(ids); }
  void CountRoutes(int32_t *counts) { exp_pool_.CountRoutes(counts); }
  // Select before Load. Only the diagnostic graph publishes counters.
  void EnableCoreProfile() { profile_cores_ = true; }

  bool WriteCoreProfile(std::ostream &out, int step) const {
    if (!profile_cores_) return false;
    for (int l = 1; l < kLayers; ++l) {
      auto buf = g_whole1_39_s16_.In("l" + std::to_string(l) + "_control");
      // One private, cache-line-aligned record per AI core, after routing data.
      constexpr size_t offset = 4608, stride = 32;
      if (!buf.data || buf.bytes < (offset + 4 * stride) * sizeof(uint32_t)) return false;
      auto *ctl = static_cast<const volatile uint32_t *>(buf.data);
      for (int core = 0; core < 4; ++core) {
        auto *v = ctl + offset + core * stride;
        if (v[0] != verify_gen_ || ctl[32] != verify_gen_) return false;
        out << "core 0 " << step << ' ' << l << ' ' << core << ' ' << ctl[32]
            << ' ' << ctl[3] << ' ' << ctl[33];
        for (int j = 0; j < 9; ++j) out << ' ' << v[j];
        out << '\n';
      }
    }
    return out.good();
  }

  double LastPrefillMs() const { return last_pf_ms_; }
  double TotalDmaMiB() const { return total_dma_bytes_ / 1048576.0; }
  static bool IsEosToken(int32_t id) { return id == 248046 || id == 248044; }

  // Embed `token_ids[0..S-1]` -> `hyper_fp16[S, 8192]` (4 identical streams!)
  void EmbedToHyper(const int32_t *token_ids, int S, __fp16 *hyper_out) const {
    for (int t = 0; t < S; ++t) {
      const uint16_t *src = embed_base_ + size_t(token_ids[t]) * kHidden;
      __fp16 row[kHidden];
      for (int i = 0; i < kHidden; ++i) {
        uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
        float f; std::memcpy(&f, &bits, 4);
        row[i] = static_cast<__fp16>(f);
      }
      __fp16 *dst = hyper_out + size_t(t) * kHyper;
      for (int s = 0; s < 4; ++s) std::memcpy(dst + s * kHidden, row, kHidden * sizeof(__fp16));
    }
  }

  // =========================================================================
  // Prefill: Layer-Outer S=256 chunks for prefix + S<=16 whole-graph for tail!
  // Returns Step-0 greedy token ID (or -1 on error / -2 if aborted).
  // =========================================================================
  int32_t Prefill(const std::vector<int32_t> &prompt_ids, bool capture_dflash_ctx,
                  float *step0_logits_out = nullptr, std::string *err = nullptr,
                  const std::atomic<bool> *abort_flag = nullptr,
                  const std::function<void(int, int)> &progress = {}) {
    const size_t limit = capacity_ == Context::kLegacy ? Context::kBlock : capacity_;
    if (seq_pos_ != 0 || prompt_ids.empty() || prompt_ids.size() > limit ||
        std::any_of(prompt_ids.begin(), prompt_ids.end(), [](int32_t id) { return id < 0 || id >= kVocab; })) {
      if (err) *err = "invalid prompt length, token or state (reset before prefill)";
      return -1;
    }
    const auto start = std::chrono::steady_clock::now();
    const int total = static_cast<int>(prompt_ids.size());
    int32_t first = -1;
    for (int offset = 0; offset < total;) {
      const int count = Context::Next(total - offset);
      const bool final = offset + count == total;
      // Target attention, recurrence and PLE persist across blocks. Only
      // the draft model starts at the last block. Its guesses are verified
      // against the complete target history.
      first = PrefillBlock(prompt_ids.data() + offset, count, final, final && capture_dflash_ctx,
                           step0_logits_out, err, abort_flag);
      if (first < 0) return first;
      offset += count;
      if (progress && !final) progress(offset, total);
    }
    last_pf_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return first;
  }

 private:
  void AttentionMask(int past, int rows, int padded, __fp16 *data) const {
    if (capacity_ == Context::kLegacy) BuildCausalMask(past, rows, padded, data);
    else Context::CompactMask(past, rows, padded, data);
  }

  int32_t PrefillBlock(const int32_t *ids, int S_total, bool final, bool capture_dflash_ctx,
                       float *step0_logits_out, std::string *err, const std::atomic<bool> *abort_flag) {
    const auto t_all0 = std::chrono::steady_clock::now();
    const int base = seq_pos_;
    const int n_full_chunks = S_total / 256;
    const int S_bulk = n_full_chunks * 256;
    const int S_tail = S_total - S_bulk;

    double t_lin_npu_ms = 0.0, t_full_npu_ms = 0.0, t_res_cp_ms = 0.0, t_ple_ms = 0.0, t_df_ctx_ms = 0.0, t_lm_ms = 0.0;
    int32_t next_tok = 0;

    // 1. Bulk prefix (S_bulk = 256 * n_full_chunks) via Layer-Outer S=256 + Mega_S4_v1!
    if (S_bulk > 0) {
      std::vector<__fp16> hyper(size_t(S_bulk) * kHyper);

      std::vector<float> pf_ple_emb;
      std::thread ple_prefetch_thr([&]() {
        const int64_t *init_ctx = ple_.PrevTokens();
        std::vector<int64_t> rids(size_t(S_bulk) * Q4PleEngine::kHeads);
        ple_.ComputeRowIds(ids, S_bulk, init_ctx, rids.data());
        pf_ple_emb.resize(size_t(S_bulk) * kHidden);
        ple_.FetchEmbeddings(rids.data(), S_bulk, pf_ple_emb.data());
      });

      EmbedToHyper(ids, S_bulk, hyper.data());
      exp_pool_.ResetPrefillBgStream();
      // Each chunk has been copied to DMA before its residual returns.
      // Merge reads each residual vector before storing that same vector.
      // The first chunk of a new layer waits for the previous background
      // merge before publishing any residuals for that layer.
      auto &hyper_mid = hyper;
      std::vector<__fp16> moe_hdown_inj(size_t(S_bulk) * 272);
      std::vector<__fp16> router_logits(size_t(S_bulk) * 256);
      std::vector<__fp16> shared_out(size_t(S_bulk) * kHidden);
      auto *mega_hidden_dma = static_cast<__fp16 *>(g_mega_.In("hidden").data);

      // Every error path joins its active workers before this guard runs.
      struct PendingIngest {
        Q4DFlash2Engine *engine = nullptr;
        ~PendingIngest() { if (engine) engine->DiscardBulkIngest(); }
      } ingest;
      int lin_idx = 0, full_idx = 0;
      for (int l = 0; l < kLayers; ++l) {
        if (abort_flag && abort_flag->load(std::memory_order_relaxed)) {
          exp_pool_.EndPrefill();
          if (ple_prefetch_thr.joinable()) ple_prefetch_thr.join();
          return -2;
        }
        if (l == 1) {
          auto tp0 = std::chrono::steady_clock::now();
          ple_prefetch_thr.join();
          std::vector<float> pf_ple_key, pf_ple_val;
          // N-gram lookups are already complete for the entire prompt.
          // Commit each tile in order so the next one sees all nine taps.
          const bool pf_stream = S_bulk >= 512;
          for (int t = 0; t < S_bulk; t += 256) {
            ple_.PrepareKeyVal(ids + t, 256, ple_.PrevTokens(), pf_ple_key, pf_ple_val, 0,
                               pf_ple_emb.data() + size_t(t) * kHidden);
            if (t == 0 && pf_stream) {
              exp_pool_.BeginPrefillStream(pf_ufs_threads_);
              exp_pool_.RecyclePrefillLayerL2(0);
            }
            ple_.FinishInPlace(ids + t, 256, hyper.data() + size_t(t) * kHyper,
                               pf_ple_key, pf_ple_val, /*commit=*/true, /*use_big3=*/pf_stream);
          }
          std::vector<float>().swap(pf_ple_emb);
          t_ple_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        }

        const bool is_full = (l % 4 == 3);
        const bool last_only = (l == kLayers - 1 && S_tail == 0);
        NnrtGraph &rg = is_full ? g_full256_ : g_lin256_;
        int a_idx = is_full ? full_idx++ : lin_idx++;

        if (is_full) kv_.LoadPrefix(a_idx, base);
        int df_slot = -1;
        if (capture_dflash_ctx) {
          for (int k = 0; k < 5; ++k) if (Q4DFlash2Engine::kCaptureLayers[k] == l) df_slot = k;
        }

        if (df_slot == 0) {
          dflash2_.BeginBulkIngest(S_bulk);
          ingest.engine = &dflash2_;
        }
        for (int c = 0; c < n_full_chunks; ++c) {
          const int t0 = c * 256;
          auto tc0 = std::chrono::steady_clock::now();
          exp_pool_.SetDmaPause(true);
          if (c == 0 && exp_pool_.HasPrefillBgMerge()) {
            std::memcpy(rg.In("hyper_in").data, hyper.data(), 256ULL * kHyper * 2);
          } else {
            const size_t nbytes = 256ULL * kHyper * 2;
            uint8_t *dst = static_cast<uint8_t *>(rg.In("hyper_in").data);
            const uint8_t *src = reinterpret_cast<const uint8_t *>(hyper.data() + size_t(t0) * kHyper);
            pool_.RunBig3(static_cast<int>(nbytes / 4096), 64, [&](int, int p0, int p1) {
              std::memcpy(dst + size_t(p0) * 4096, src + size_t(p0) * 4096, size_t(p1 - p0) * 4096);
            });
          }
          int32_t s_attn[8] = {a_idx, 256, 0, 0, 0, 0, 0, 0};
          int32_t s_moe[8]  = {l, 0, 0, 0, 0, 0, 0, 0};
          int32_t s_hc1[8]  = {40 + l, 0, 0, 0, 0, 0, 0, 0};
          std::memcpy(rg.In("sel_attn").data, s_attn, 32);
          std::memcpy(rg.In("sel_moe").data, s_moe, 32);
          std::memcpy(rg.In("sel_hc1").data, s_hc1, 32);
          if (is_full) {
            BuildRopeTable(base + t0, 256, static_cast<__fp16 *>(rg.In("rope_cos").data),
                           static_cast<__fp16 *>(rg.In("rope_sin").data));
            AttentionMask(base + t0, 256, 256, static_cast<__fp16 *>(rg.In("kvcache_mask").data));
          }
          if (!pause_dma_npu_) exp_pool_.SetDmaPause(false);
          auto tn0 = std::chrono::steady_clock::now();
          t_res_cp_ms += std::chrono::duration<double, std::milli>(tn0 - tc0).count();
          const bool kicked_df_bg = (capture_dflash_ctx && (c > 0 || !exp_pool_.HasPrefillBgMerge()));
          if (kicked_df_bg) dflash2_.KickBgIngestSlice();
          if (!rg.Run(err)) {
            if (kicked_df_bg) pool_.WaitBgBig2();
            exp_pool_.SetDmaPause(false);
            exp_pool_.EndPrefill();
            if (ple_prefetch_thr.joinable()) ple_prefetch_thr.join();
            return -1;
          }
          if (kicked_df_bg) {
            pool_.WaitBgBig2();
            dflash2_.PostBgIngestSlice();
          }
          auto tn1 = std::chrono::steady_clock::now();
          double dt_npu = std::chrono::duration<double, std::milli>(tn1 - tn0).count();
          if (is_full) t_full_npu_ms += dt_npu; else t_lin_npu_ms += dt_npu;

          if (c == 0) exp_pool_.WaitPrefillBgMerge();
          // Optional calibration only. Read the same pre-attention representation
          // as EarlyRouter, without retaining full hidden states in the trace.
          if (early_ids_ && S_bulk == 1024 && l < Q4Preview::kLayers) {
            const auto *attn = static_cast<const __fp16 *>(rg.Out("attn_hc_mixed").data);
            constexpr int m = Q4PredictorEngine::kMaxM;
            alignas(64) __fp16 x[m * kHidden];
            float scores[m * Q4Preview::kExperts];
            int32_t ids[m * Q4Preview::kTop];
            for (int i = 0; i < 256; i += m) {
              std::memcpy(x, attn + i * kHidden, sizeof(x));
              if (!predictors_.PredictEarly(l, x, m, scores)) continue;
              Q4Preview::EarlyIds(scores, m, ids);
              std::copy_n(ids, m * Q4Preview::kTop, early_ids_ + (l * 1024 + t0 + i) * Q4Preview::kTop);
            }
          }
          auto tcp0 = std::chrono::steady_clock::now();
          exp_pool_.SetDmaPause(true);
          if (last_only) {
            if (c == n_full_chunks - 1) {
              const int lr = S_bulk - 1;
              std::memcpy(hyper_mid.data() + size_t(lr) * kHyper,
                          static_cast<const __fp16 *>(rg.Out("hyper_mid").data) + 255ULL * kHyper, kHyper * 2);
              std::memcpy(mega_hidden_dma + size_t(lr) * kHidden,
                          static_cast<const __fp16 *>(rg.Out("moe_hc_mixed").data) + 255ULL * kHidden, kHidden * 2);
              std::memcpy(shared_out.data() + size_t(lr) * kHidden,
                          static_cast<const __fp16 *>(rg.Out("shared_out").data) + 255ULL * kHidden, kHidden * 2);
              std::memcpy(moe_hdown_inj.data() + size_t(lr) * 272,
                          static_cast<const __fp16 *>(rg.Out("moe_hc_hdown_inj").data) + 255ULL * 272, 272 * 2);
              std::memcpy(router_logits.data() + size_t(lr) * 256,
                          static_cast<const __fp16 *>(rg.Out("router_logits").data) + 255ULL * 256, 256 * 2);
            }
          } else {
            const auto *d_hm = static_cast<const __fp16 *>(rg.Out("hyper_mid").data);
            const auto *d_mi = static_cast<const __fp16 *>(rg.Out("moe_hc_mixed").data);
            const auto *d_sh = static_cast<const __fp16 *>(rg.Out("shared_out").data);
            const auto *d_in = static_cast<const __fp16 *>(rg.Out("moe_hc_hdown_inj").data);
            const auto *d_rt = static_cast<const __fp16 *>(rg.Out("router_logits").data);
            const auto *d_at = (df_slot >= 0) ? static_cast<const __fp16 *>(rg.Out("attn_hc_mixed").data) : nullptr;
            pool_.RunBig3(256, 16, [&](int, int r0, int r1) {
              const size_t nrows = size_t(r1 - r0);
              std::memcpy(hyper_mid.data() + size_t(t0 + r0) * kHyper, d_hm + size_t(r0) * kHyper, nrows * kHyper * 2);
              std::memcpy(mega_hidden_dma + size_t(t0 + r0) * kHidden, d_mi + size_t(r0) * kHidden, nrows * kHidden * 2);
              std::memcpy(shared_out.data() + size_t(t0 + r0) * kHidden, d_sh + size_t(r0) * kHidden, nrows * kHidden * 2);
              std::memcpy(moe_hdown_inj.data() + size_t(t0 + r0) * 272, d_in + size_t(r0) * 272, nrows * 272 * 2);
              std::memcpy(router_logits.data() + size_t(t0 + r0) * 256, d_rt + size_t(r0) * 256, nrows * 256 * 2);
              if (d_at) {
                float *slot_base = dflash2_.BulkSlotBuf();
                for (int r = r0; r < r1; ++r) {
                  const __fp16 *ai = d_at + size_t(r) * kHidden;
                  float *dst = slot_base + size_t(t0 + r) * kHidden;
                  for (int d = 0; d < kHidden; d += 8) {
                    float16x8_t v = vld1q_f16(ai + d);
                    vst1q_f32(dst + d,     vcvt_f32_f16(vget_low_f16(v)));
                    vst1q_f32(dst + d + 4, vcvt_f32_f16(vget_high_f16(v)));
                  }
                }
              }
            });
            exp_pool_.SetDmaPause(false);
            if (c == 0 && n_full_chunks > 1) {
              exp_pool_.KickPrefillChunk0Prefetch(l, router_logits.data(), 256, &pool_);
            }
          }
          exp_pool_.SetDmaPause(false);
          t_res_cp_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tcp0).count();
        }
        if (is_full) kv_.StoreRows(a_idx, base, S_bulk);
        if (df_slot >= 0) {
          auto tdf0 = std::chrono::steady_clock::now();
          dflash2_.CommitBulkSlotReady(df_slot);
          t_df_ctx_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tdf0).count();
        }

        if (debug_ && l == 0) {
          PrintF16Stats("pf_l0_attn_in[0]", static_cast<const __fp16 *>(rg.Out("attn_hc_mixed").data), kHidden);
          PrintF16Stats("pf_l0_hyper_mid[0]", hyper_mid.data(), kHyper);
          PrintF16Stats("pf_l0_moe_in[0]", mega_hidden_dma, kHidden);
          PrintF16Stats("pf_l0_shared[0]", shared_out.data(), kHidden);
          PrintF16Stats("pf_l0_router[0]", router_logits.data(), 256);
          PrintF16Stats("pf_l0_hdown_inj[0]", moe_hdown_inj.data(), 272);
          PrintF16Stats("pf_l0_inj4[0]", moe_hdown_inj.data() + 256, 8);
        }
        const bool overlap_merge = (!debug_ && l >= 1 && l < kLayers - 1 && !last_only && S_bulk > 256);
        if (!exp_pool_.RunPrefillLayer(l, S_bulk, /*moe_in_f16=*/nullptr, router_logits.data(),
                                       shared_out.data(), hyper_mid.data(), moe_hdown_inj.data(),
                                       &pool_, &g_mega_, hyper.data(), last_only, overlap_merge, err)) {
          exp_pool_.EndPrefill();
          if (ple_prefetch_thr.joinable()) ple_prefetch_thr.join();
          return -1;
        }
        if (debug_ && (l == 0 || l == 1 || l == 39)) {
          char tag[32]; std::snprintf(tag, sizeof(tag), "pf_l%d_hyper_next[0]", l);
          PrintF16Stats(tag, hyper.data(), kHyper);
          std::snprintf(tag, sizeof(tag), "pf_l%d_hyper_next[L]", l);
          PrintF16Stats(tag, hyper.data() + size_t(S_bulk - 1) * kHyper, kHyper);
        }
      }
      exp_pool_.EndPrefill();
      if (ple_prefetch_thr.joinable()) ple_prefetch_thr.join();
      if (!CheckReads(err)) return -1;
      seq_pos_ = base + S_bulk;
      if (!final) return 0;

      if (S_tail == 0) {
        int32_t s_fin[8] = {80, 0, 0, 0, 0, 0, 0, 0};
        std::memcpy(g_hcfinal1_.In("sel_final").data, s_fin, 32);
        std::memcpy(g_hcfinal1_.In("hyper_in").data, hyper.data() + size_t(S_bulk - 1) * kHyper, kHyper * 2);
        if (!g_hcfinal1_.Run(err)) return -1;
        if (debug_) PrintF16Stats("pf_final_hc_mixed", static_cast<const __fp16 *>(g_hcfinal1_.Out("final_hc_mixed").data), kHidden);
        auto tlm0 = std::chrono::steady_clock::now();
        lm_head_.ForwardVerify(static_cast<const __fp16 *>(g_hcfinal1_.Out("final_hc_mixed").data),
                               1, &next_tok, step0_logits_out);
        t_lm_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tlm0).count();
      }
      if (capture_dflash_ctx) {
        pending_df_n_ = S_bulk;
        ingest.engine = nullptr;  // FinishBulkIngest owns the remaining work.
      }
    }

    // 2. Tail tokens (S_tail > 0) via S=16 Whole-Graph!
    if (S_tail > 0) {
      if (capture_dflash_ctx && pending_df_n_ > 0) {
        dflash2_.FinishBulkIngest();
        pending_df_n_ = 0;
      }
      std::vector<float> ctx_5l(capture_dflash_ctx ? 16 * Q4DFlash2Engine::kFcIn : 0);
      int done = 0;
      while (done < S_tail) {
        if (abort_flag && abort_flag->load(std::memory_order_relaxed)) return -2;
        int b = std::min(16, S_tail - done);
        bool is_last = (done + b == S_tail);
        if (!RunVerifyBlock(ids + S_bulk + done, b, prev_commit_k_,
                            is_last ? &next_tok : nullptr, capture_dflash_ctx ? ctx_5l.data() : nullptr,
                            is_last ? step0_logits_out : nullptr, err, /*last_only=*/true)) {
          return -1;
        }
        ple_.CommitSpeculative(b);
        if (capture_dflash_ctx) dflash2_.IngestContext(ctx_5l.data(), b);
        prev_commit_k_ = b;
        seq_pos_ += b;
        done += b;
      }
    }

    double tot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all0).count();
    last_pf_ms_ = tot_ms;
    const auto &st = exp_pool_.Stats();
    std::fprintf(stderr,
        "[Prefill S=%d] total=%.1f ms (res_npu=%.1f [lin=%.1f full=%.1f] res_cp=%.1f ple=%.1f moe_io=%.1f moe_npu=%.1f merge_fin=%.1f df_ctx=%.1f lm=%.1f) | "
        "L1=%llu L2=%llu UFS=%llu bg_ufs=%llu\n",
        S_total, tot_ms, t_lin_npu_ms + t_full_npu_ms, t_lin_npu_ms, t_full_npu_ms,
        t_res_cp_ms, t_ple_ms, st.ufs_io_ms, st.npu_moe_ms, st.merge_ms, t_df_ctx_ms, t_lm_ms,
        (unsigned long long)st.l1_hits, (unsigned long long)st.l2_hits, (unsigned long long)st.ufs_reads,
        (unsigned long long)exp_pool_.BgStreamHits());
    std::fflush(stderr);
    return next_tok;
  }

 private:
  static void InitControls(NnrtGraph &g, int l0, int l1, int actualB, int commit_prev, uint32_t gen) {
    int lin_i = 0, full_i = 0;
    for (int l = 0; l < l0; ++l) { if (l % 4 == 3) ++full_i; else ++lin_i; }
    for (int l = l0; l < l1; ++l) {
      int a_idx = (l % 4 == 3) ? full_i++ : lin_i++;
      std::string lp = "l" + std::to_string(l) + "_";
      int32_t s_attn[8] = {a_idx, actualB, commit_prev, l, 0, 0, 0, 0x5134};
      int32_t s_hc1[8]  = {40 + l, actualB, 0, 0, 0, 0, 0, 0};
      std::memcpy(g.In(lp + "sel_attn").data, s_attn, 32);
      std::memcpy(g.In(lp + "sel_hc1").data, s_hc1, 32);
      auto *ctl = static_cast<uint32_t *>(g.In(lp + "control").data);
      ctl[0] = 0; ctl[1] = 0; ctl[2] = 0; ctl[3] = 0;
      ctl[32] = gen; ctl[33] = static_cast<uint32_t>(actualB);
      static_cast<uint32_t *>(g.Out(lp + "early_report").data)[0] = 0;
      static_cast<uint32_t *>(g.Out(lp + "report").data)[0] = 0;
    }
    if (l1 == kLayers) {
      int32_t s_fin[8] = {80, actualB, 0, 0, 0, 0, 0, 0};
      std::memcpy(g.In("sel_final_hc").data, s_fin, 32);
    }
  }

  static void CaptureContext(NnrtGraph &g, int actualB, float *ctx_5l_out) {
    if (ctx_5l_out) {
      for (int k = 0; k < 5; ++k) {
        std::string nm = "l" + std::to_string(Q4DFlash2Engine::kCaptureLayers[k]) + "_attn_hc_mixed";
        const auto *src = static_cast<const __fp16 *>(g.Out(nm).data);
        for (int r = 0; r < actualB; ++r) {
          float *dst = ctx_5l_out + size_t(r) * Q4DFlash2Engine::kFcIn + k * kHidden;
          for (int d = 0; d < kHidden; ++d) dst[d] = static_cast<float>(src[r * kHidden + d]);
        }
      }
    }
  }

  // Execute one heterogeneous graph. The device requests the following
  // stages in dependency order. Only the graph's final IDs reach generation.
  bool RunDecodeStep(int32_t *tokens, int &rows, int commit_prev, GraphDraft &draft,
                     int32_t *argmax_out, float *ctx, float *logits, std::string *err, bool last_only) {
    auto &g = g_whole1_39_s16_;
    if (rows < 1 || rows > 16 || draft.width < 0 || draft.width == 1 ||
        draft.width > Q4DFlash2Engine::kBlockSize || (draft.width && rows != 1)) {
      if (err) *err = "invalid decode graph width";
      return false;
    }
    if (++verify_gen_ == 0) ++verify_gen_;
    const uint32_t gen = verify_gen_;
    for (auto &stage : stages_) stage.Begin(gen);
    auto *cmd = g.In("step_command").data;
    std::memset(cmd, 0, 64);
    std::memcpy(cmd, tokens, rows * sizeof(int32_t));
    InitControls(g, 0, kLayers, rows, commit_prev, gen);
    exp_pool_.SetAbort(false);
    std::atomic<bool> finished{false};
    bool served = false;
    int32_t expected[16] = {};
    auto serve = [&] {
      PinToCpu(FastCorePool::kMainCpu);
      if (!stages_[0].Wait(gen, finished)) return;
      DraftPacket packet{};
      std::memcpy(packet.tokens, stages_[0].Payload(), sizeof(packet.tokens));
      if (std::memcmp(packet.tokens, cmd, 64)) return;
      using Clock = std::chrono::steady_clock;
      auto elapsed = [](Clock::time_point t) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
      };
      auto td = Clock::now();
      if (draft.width) {
        static_assert(Q4DFlash2Engine::kBlockSize == 8);
        dflash2_.Draft(packet.tokens[0], packet.tokens + 1, draft.width, draft.tau, draft.minimum,
                       nullptr, DraftPolicy::Confidence, nullptr, packet.evidence);
      }
      std::memset(stages_[0].Payload(), 0, 256);
      std::memcpy(stages_[0].Payload(), &packet, sizeof(packet));
      stages_[0].Reply(gen);

      if (!stages_[1].Wait(gen, finished)) return;
      if (std::memcmp(stages_[1].Payload(), &packet, sizeof(packet))) return;
      std::memcpy(&packet, stages_[1].Payload(), sizeof(packet));
      if (draft.width) {
        if (draft.controller) {
          draft.plan = draft.controller->Choose(packet.evidence, draft.width, draft.minimum, draft.policy);
          rows = draft.plan.width;
        } else {
          float prob[8], gap[8];
          for (int j = 0; j < draft.width - 1; ++j) {
            prob[j] = packet.evidence[j].probability;
            gap[j] = packet.evidence[j].raw_gap;
          }
          rows = Q4DFlash2Engine::ConfidenceWidth(draft.width, draft.minimum, draft.tau, prob, gap);
        }
        if (rows < 2 || rows > draft.width) return;
        std::memcpy(tokens, packet.tokens, rows * sizeof(int32_t));
        draft.ms = elapsed(td);
        InitControls(g, 0, kLayers, rows, commit_prev, gen);
      }
      auto *hyper = static_cast<__fp16 *>(stages_[1].Payload());
      std::memset(hyper, 0, 16ULL * kHyper * 2);
      EmbedToHyper(packet.tokens, rows, hyper);
      BuildRopeTable(seq_pos_, rows, static_cast<__fp16 *>(g.In("rope_cos").data),
                     static_cast<__fp16 *>(g.In("rope_sin").data));
      AttentionMask(seq_pos_, rows, 16, static_cast<__fp16 *>(g.In("kvcache_mask").data));
      std::thread lookup([&] {
        ple_.PrepareKeyVal(packet.tokens, rows, ple_.PrevTokens(), verify_key_, verify_value_, 2);
      });
      auto start = Clock::now();
      stages_[1].Reply(gen);
      exp_pool_.ServeMailboxLayers(&g, 0, 1, gen, rows, true);
      lookup.join();
      if (!stages_[2].Wait(gen, finished)) return;
      v_l0_ms_ += elapsed(start);
      start = Clock::now();
      ple_.FinishInPlace(packet.tokens, rows, static_cast<__fp16 *>(stages_[2].Payload()),
                         verify_key_, verify_value_, false);
      v_ple_ms_ += elapsed(start);
      start = Clock::now();
      kv_.LoadPrefix(0, seq_pos_);
      stages_[2].Reply(gen);
      exp_pool_.ServeMailboxLayers(&g, 1, kLayers, gen, rows, false,
                                   capacity_ == Context::kLegacy ? nullptr : &kv_, seq_pos_);
      if (!stages_[3].Wait(gen, finished)) return;
      v_w1_39_ms_ += elapsed(start);
      start = Clock::now();
      PinToCpu(FastCorePool::kMainCpu);
      if (argmax_out || logits) {
        auto *hidden = static_cast<const __fp16 *>(stages_[3].Payload());
        int first = last_only ? rows - 1 : 0;
        lm_head_.ForwardVerify(hidden + first * kHidden, rows - first, expected, logits);
      }
      std::memcpy(stages_[3].Payload(), expected, sizeof(expected));
      stages_[3].Reply(gen);
      v_lm_ms_ += elapsed(start);
      served = true;
    };
    std::thread driver([&] {
      serve();
      if (!served && !finished.load(std::memory_order_acquire)) {
        // A failed copy must not leave the executor polling an unserved
        // expert request. Cancel expert work before releasing stage gates.
        for (int l = 0; l < kLayers; ++l) {
          auto *ctl = static_cast<uint32_t *>(g.In("l" + std::to_string(l) + "_control").data);
          __atomic_store_n(ctl + 1, 1U, __ATOMIC_RELEASE);
        }
        for (auto &stage : stages_) stage.Reply(gen);
      }
    });

    bool ok = g.Run(err);
    finished.store(true, std::memory_order_release);
    exp_pool_.SetAbort(true);
    driver.join();
    exp_pool_.SetAbort(false);
    if (!ok) return false;
    for (int i = 0; i < DecodeStage::kCount; ++i) {
      if (!stages_[i].Completed(gen)) {
        if (err) *err = std::string("incomplete graph stage ") + DecodeStage::names[i];
        return false;
      }
    }
    auto *ids = g.Out("target_ids").data;
    if (!served || std::memcmp(ids, expected, sizeof(expected))) {
      if (err) *err = "invalid graph token transfer";
      return false;
    }
    if (!CheckReads(err)) return false;
    if (argmax_out) std::memcpy(argmax_out, ids, (last_only ? 1 : rows) * sizeof(int32_t));
    CaptureContext(g, rows, ctx);
    return true;
  }

 public:
  // Verify a supplied block using the selected graph backend.
  // =========================================================================
  bool RunVerifyBlock(const int32_t *tokens, int actualB, int commit_prev,
                      int32_t *argmax_out, float *ctx_5l_out, float *logits_out, std::string *err,
                      bool last_only = false) {
    if (actualB < 1 || actualB > 16 || actualB > capacity_ - seq_pos_) {
      if (err) *err = "verify block exceeds the context window";
      return false;
    }
    if (decode_graph_) {
      int32_t block[16] = {};
      if (actualB < 1 || actualB > 16) return false;
      std::copy_n(tokens, actualB, block);
      GraphDraft fixed;
      return RunDecodeStep(block, actualB, commit_prev, fixed, argmax_out, ctx_5l_out, logits_out, err, last_only);
    }
    const uint32_t gen = ++verify_gen_;
    std::memset(g_layer0_s16_.In("hyper_in").data, 0, 16ULL * kHyper * 2);
    EmbedToHyper(tokens, actualB, static_cast<__fp16 *>(g_layer0_s16_.In("hyper_in").data));
    if (debug_) PrintF16Stats("v_embed_last", static_cast<const __fp16 *>(g_layer0_s16_.In("hyper_in").data) + size_t(actualB - 1) * kHyper, kHyper);
    InitControls(g_layer0_s16_, 0, 1, actualB, commit_prev, gen);

    auto &dec_ple_key = verify_key_;
    auto &dec_ple_val = verify_value_;
    std::thread ple_pref([&]() {
      ple_.PrepareKeyVal(tokens, actualB, ple_.PrevTokens(), dec_ple_key, dec_ple_val, /*bg_threads=*/2);
    });

    auto tv0 = std::chrono::steady_clock::now();
    exp_pool_.SetAbort(false);
    std::thread mb0([&]() { exp_pool_.ServeMailboxLayers(&g_layer0_s16_, 0, 1, gen, actualB, /*keep_next_after=*/true); });
    bool ok0 = g_layer0_s16_.Run(err);
    if (!ok0) exp_pool_.SetAbort(true);
    mb0.join();
    ple_pref.join();
    if (!ok0 || !CheckReads(err)) return false;
    auto tv1 = std::chrono::steady_clock::now();
    v_l0_ms_ += std::chrono::duration<double, std::milli>(tv1 - tv0).count();

    std::memcpy(g_whole1_39_s16_.In("hyper_in").data, g_layer0_s16_.Out("l0_hyper_next").data, 16ULL * kHyper * 2);
    if (debug_) PrintF16Stats("v_l0_out_last", static_cast<const __fp16 *>(g_whole1_39_s16_.In("hyper_in").data) + size_t(actualB - 1) * kHyper, kHyper);
    ple_.FinishInPlace(tokens, actualB, static_cast<__fp16 *>(g_whole1_39_s16_.In("hyper_in").data),
                       dec_ple_key, dec_ple_val, /*commit=*/false);
    if (debug_) PrintF16Stats("v_ple_out_last", static_cast<const __fp16 *>(g_whole1_39_s16_.In("hyper_in").data) + size_t(actualB - 1) * kHyper, kHyper);
    auto tv2 = std::chrono::steady_clock::now();
    v_ple_ms_ += std::chrono::duration<double, std::milli>(tv2 - tv1).count();

    BuildRopeTable(seq_pos_, actualB,
                   static_cast<__fp16 *>(g_whole1_39_s16_.In("rope_cos").data),
                   static_cast<__fp16 *>(g_whole1_39_s16_.In("rope_sin").data));
    AttentionMask(seq_pos_, actualB, 16, static_cast<__fp16 *>(g_whole1_39_s16_.In("kvcache_mask").data));
    InitControls(g_whole1_39_s16_, 1, kLayers, actualB, commit_prev, gen);

    exp_pool_.SetAbort(false);
    std::thread mb1([&]() { exp_pool_.ServeMailboxLayers(&g_whole1_39_s16_, 1, kLayers, gen, actualB); });
    bool ok1 = g_whole1_39_s16_.Run(err);
    if (!ok1) exp_pool_.SetAbort(true);
    mb1.join();
    if (!ok1 || !CheckReads(err)) return false;
    auto tv3 = std::chrono::steady_clock::now();
    v_w1_39_ms_ += std::chrono::duration<double, std::milli>(tv3 - tv2).count();

    CaptureContext(g_whole1_39_s16_, actualB, ctx_5l_out);
    if (debug_) PrintF16Stats("v_final_hc_last", static_cast<const __fp16 *>(g_whole1_39_s16_.Out("final_hc_mixed").data) + size_t(actualB - 1) * kHidden, kHidden);
    // Prompt tokens already have known successors. Only score the final
    // prompt row. Decode still verifies every proposed token.
    if (argmax_out || logits_out) {
      const auto *hidden = static_cast<const __fp16 *>(g_whole1_39_s16_.Out("final_hc_mixed").data);
      const int first = last_only ? actualB - 1 : 0;
      lm_head_.ForwardVerify(hidden + first * kHidden, actualB - first, argmax_out, logits_out);
    }
    auto tv4 = std::chrono::steady_clock::now();
    v_lm_ms_ += std::chrono::duration<double, std::milli>(tv4 - tv3).count();
    return true;
  }

  // =========================================================================
  // Full Generation Loop (Supports DFlash2 B=2..8, Exact AR B=1, Streaming, EOS Stop & Abort)
  // =========================================================================
  using StreamEmitFn = std::function<bool(const std::string &json_line)>;

  std::vector<int32_t> Generate(int32_t first_tok, int max_tokens, bool use_dflash, int block_size,
                                float dflash_tau, int dflash_min_b,
                                const std::vector<int32_t> &prompt_ids, bool use_pld, int pld_min_match, int pld_max_b,
                                std::vector<float> *audit_logits, std::string *err,
                                bool stop_on_eos = false, const StreamEmitFn &emit = nullptr,
                                const GenerateHooks *hooks = nullptr) {
    if (max_tokens < 1 || max_tokens > capacity_ - seq_pos_ + 1 ||
        (use_dflash && max_tokens > Context::kMaxDraftOutput)) {
      if (err) *err = "requested generation exceeds the context window";
      return {};
    }
    pld_min_match = std::clamp(pld_min_match, 1, 16);
    pld_max_b = std::clamp(pld_max_b, 1, 16);
    ThinkingBudget thinking(hooks ? hooks->thinking_slots : 0);
    thinking.Apply(&first_tok, 1);
    std::vector<int32_t> out = {first_tok};
    bool stopped_eos = (stop_on_eos && IsEosToken(first_tok));
    if (emit) {
      char buf[256];
      std::snprintf(buf, sizeof(buf),
                    "{\"event\":\"prefill\",\"prompt_tokens\":%zu,\"prefill_ms\":%.1f,\"first_tok\":%d,\"eos\":%s}",
                    prompt_ids.size(), last_pf_ms_, first_tok, stopped_eos ? "true" : "false");
      if (!emit(buf)) return out;
    }
    DoneStats early{};
    if (FinishAfterPrefill(hooks, static_cast<int>(prompt_ids.size()), last_pf_ms_, first_tok,
                           stopped_eos, max_tokens, use_dflash, early)) {
      if (emit) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "{\"event\":\"done\",\"mode\":\"%s\",\"gen_tokens\":%d,\"decode_ms\":0.0,\"tok_s\":0.0,"
                      "\"avg_al\":1.0,\"steps\":0,\"ingest_ms\":0.0,\"l1_pct\":0.0,\"ufs\":0,\"stopped_eos\":%s,\"aborted\":%s}",
                      use_dflash ? "dflash2" : "ar", early.gen_tokens,
                      stopped_eos ? "true" : "false", early.aborted ? "true" : "false");
        emit(buf);
      }
      return out;
    }

    std::vector<int32_t> history;
    history.reserve(prompt_ids.size() + size_t(max_tokens) + 16);
    history.insert(history.end(), prompt_ids.begin(), prompt_ids.end());
    history.push_back(first_tok);

    exp_pool_.ResetStats();
    AcceptanceController controller;
    const bool predict_length = use_dflash && draft_policy_ != DraftPolicy::Confidence &&
                                block_size <= AcceptanceController::kMaxWidth;
    exp_pool_.BeginCrossToken(!use_dflash);
    exp_pool_.ResetIoProfile();
    dflash2_.ResetTimers();
    v_l0_ms_ = v_ple_ms_ = v_w1_39_ms_ = v_lm_ms_ = 0.0;
    auto t0 = std::chrono::steady_clock::now();
    int verify_steps = 0;
    int pld_triggers = 0, pld_acc_toks = 0;
    double t_draft_ms = 0.0, t_verify_ms = 0.0, t_ingest_ms = 0.0;
    std::vector<float> ctx_5l(use_dflash ? 16 * Q4DFlash2Engine::kFcIn : 0);
    int32_t cur_tok = first_tok;
    bool sink_closed = false;
    bool user_aborted = false;

    auto is_aborted = [&]() -> bool {
      return hooks && hooks->abort_flag && hooks->abort_flag->load(std::memory_order_relaxed);
    };

    // 100%-lossless Suffix / Prompt-Lookup Matcher (PLD)
    auto try_pld_draft = [&](int32_t *draft_dst, int max_draft) -> int {
      const int n = static_cast<int>(history.size());
      if (!use_pld || max_draft < 2 || n < pld_min_match + 2) return 0;
      const int32_t last = history[n - 1];
      int best_len = pld_min_match - 1;
      int best_pos = -1;
      const int max_cmp = std::min(16, n - 1);
      for (int i = n - 3; i >= pld_min_match - 1; --i) {
        if (history[i] != last) continue;
        int mlen = 1;
        while (mlen < max_cmp && mlen <= i && history[i - mlen] == history[n - 1 - mlen]) ++mlen;
        if (mlen > best_len) {
          best_len = mlen;
          best_pos = i;
          if (best_len >= 12) break;
        }
      }
      if (best_pos < 0) return 0;
      int avail = (n - 1) - best_pos;
      int cap_draft = (best_len >= 7) ? max_draft : std::min(max_draft, 3);
      int nd = std::min(cap_draft, avail);
      if (nd < 2) return 0;
      for (int k = 0; k < nd; ++k) draft_dst[k] = history[best_pos + 1 + k];
      return nd;
    };

    if (use_dflash && pending_df_n_ > 0) {
      if (debug_) { std::fprintf(stderr, "[DBG] DFlash2 FinishBulkIngest(%d)...\n", pending_df_n_); std::fflush(stderr); }
      auto ti0 = std::chrono::steady_clock::now();
      dflash2_.FinishBulkIngest();
      t_ingest_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
      pending_df_n_ = 0;
    }

    while (static_cast<int>(out.size()) < max_tokens && !stopped_eos && !sink_closed) {
      if (is_aborted()) {
        user_aborted = true;
        break;
      }
      auto t_step0 = std::chrono::steady_clock::now();
      double step_draft_ms = 0.0, step_verify_ms = 0.0;
      int rem = max_tokens - static_cast<int>(out.size());
      int B = 1;
      int32_t verify_in[16];
      verify_in[0] = cur_tok;
      bool step_is_pld = false;
      AcceptancePlan plan;
      GraphDraft draft;
      const uint64_t previous_reads = predict_length ? exp_pool_.Stats().ufs_reads : 0;

      if (use_dflash && rem > 1) {
        exp_pool_.PrefetchLayer0FromEmbed(embed_base_, &cur_tok, 1);
        int pld_nd = try_pld_draft(verify_in + 1, std::min(pld_max_b, rem) - 1);
        if (pld_nd >= 2) {
          B = 1 + pld_nd;
          step_is_pld = true;
          ++pld_triggers;
        } else {
          int want_B = std::min(block_size, rem);
          if (decode_graph_) {
            draft.width = std::clamp(want_B, 2, Q4DFlash2Engine::kBlockSize);
            draft.tau = dflash_tau;
            draft.minimum = dflash_min_b;
            draft.controller = predict_length ? &controller : nullptr;
            draft.policy = draft_policy_;
          } else {
            auto td0 = std::chrono::steady_clock::now();
            B = dflash2_.Draft(cur_tok, verify_in + 1, want_B, dflash_tau, dflash_min_b,
                                predict_length ? &controller : nullptr, draft_policy_, &plan);
            step_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            t_draft_ms += step_draft_ms;
          }
        }
      }

      if (is_aborted()) {
        user_aborted = true;
        break;
      }

      int32_t target_out[16] = {};
      std::vector<float> step_logits;
      if (audit_logits) step_logits.resize(size_t(std::max(B, draft.width)) * kVocab);

      auto tv0 = std::chrono::steady_clock::now();
      if (verify_steps) exp_pool_.StartCrossPrefetch();
      auto *ctx = use_dflash ? ctx_5l.data() : nullptr;
      auto *scores = audit_logits ? step_logits.data() : nullptr;
      bool verified = decode_graph_
          ? RunDecodeStep(verify_in, B, prev_commit_k_, draft, target_out, ctx, scores, err, false)
          : RunVerifyBlock(verify_in, B, prev_commit_k_, target_out, ctx, scores, err);
      if (!verified) {
        exp_pool_.EndCrossToken();
        return out;
      }
      step_verify_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
      if (decode_graph_) {
        plan = draft.plan;
        step_draft_ms = draft.ms;
        t_draft_ms += step_draft_ms;
        step_verify_ms -= step_draft_ms;
      }
      t_verify_ms += step_verify_ms;
      ++verify_steps;
      if ((verify_steps % 24) == 0) exp_pool_.DecayDecodeFreq();

      if (plan.width) controller.Observe(B, exp_pool_.Stats().ufs_reads - previous_reads);

      // Exact lossless speculative verification!
      int accepted = 1;
      while (accepted < B && target_out[accepted - 1] == verify_in[accepted]) {
        ++accepted;
      }
      accepted = thinking.Apply(target_out, accepted);
      if (stop_on_eos) {
        for (int k = 0; k < accepted; ++k) {
          if (IsEosToken(target_out[k])) {
            accepted = k + 1;
            break;
          }
        }
      }
      exp_pool_.CommitCrossToken(accepted);
      if (step_is_pld) pld_acc_toks += accepted;
      if (audit_logits) {
        for (int k = 0; k < accepted && static_cast<int>(out.size()) + k < max_tokens; ++k) {
          audit_logits->insert(audit_logits->end(),
                               step_logits.begin() + size_t(k) * kVocab,
                               step_logits.begin() + size_t(k + 1) * kVocab);
        }
      }
      std::vector<int32_t> step_emitted;
      step_emitted.reserve(accepted);
      for (int k = 0; k < accepted && static_cast<int>(out.size()) < max_tokens; ++k) {
        int32_t tk = target_out[k];
        if (stop_on_eos && IsEosToken(tk)) {
          stopped_eos = true;
          break;
        }
        out.push_back(tk);
        history.push_back(tk);
        step_emitted.push_back(tk);
      }
      cur_tok = out.back();

      if (debug_) {
        std::fprintf(stderr, "[DBG] step=%d B=%d accepted=%d pld=%d seq_pos=%d tok=%d\n",
                     verify_steps, B, accepted, step_is_pld ? 1 : 0, seq_pos_ + accepted, cur_tok);
        std::fflush(stderr);
      }
      ple_.CommitSpeculative(accepted);
      if (use_dflash && !stopped_eos) {
        auto ti0 = std::chrono::steady_clock::now();
        dflash2_.IngestContext(ctx_5l.data(), accepted);
        t_ingest_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
      }
      prev_commit_k_ = accepted;
      seq_pos_ += accepted;

      if (emit || (hooks && hooks->on_step)) {
        double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
        double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        int gen_so_far = static_cast<int>(out.size()) - 1;
        const auto &st_now = exp_pool_.Stats();
        uint64_t tot_e = std::max<uint64_t>(1, st_now.l1_hits + st_now.l2_hits + st_now.ufs_reads);
        double inst_tps = step_emitted.size() * 1000.0 / std::max(step_ms, 1.0);
        double cum_tps = gen_so_far * 1000.0 / std::max(elapsed_ms, 1.0);
        double avg_al_now = double(gen_so_far) / std::max(verify_steps, 1);
        double l1_pct_now = 100.0 * st_now.l1_hits / tot_e;

        if (emit) {
          std::ostringstream oss;
          oss << "{\"event\":\"step\",\"step\":" << verify_steps
              << ",\"B\":" << B
              << ",\"accepted\":" << static_cast<int>(step_emitted.size())
              << ",\"pld\":" << (step_is_pld ? 1 : 0)
              << ",\"step_ms\":" << std::fixed;
          oss.precision(1);
          oss << step_ms << ",\"draft_ms\":" << step_draft_ms
              << ",\"verify_ms\":" << step_verify_ms
              << ",\"inst_tok_s\":";
          oss.precision(2);
          oss << inst_tps << ",\"cum_tok_s\":" << cum_tps
              << ",\"avg_al\":" << avg_al_now
              << ",\"l1_pct\":";
          oss.precision(1);
          oss << l1_pct_now
              << ",\"ufs\":" << st_now.ufs_reads
              << ",\"eos\":" << (stopped_eos ? "true" : "false");
          if (plan.width) {
            oss << ",\"expected_drafts\":" << plan.proposed
                << ",\"expected_verified_drafts\":" << plan.selected
                << ",\"predicted_demand_reads\":" << plan.reads;
          }
          oss << ",\"tokens\":[";
          for (size_t i = 0; i < step_emitted.size(); ++i) {
            if (i) oss << ",";
            oss << step_emitted[i];
          }
          oss << "]}";
          if (!emit(oss.str())) {
            sink_closed = true;
            break;
          }
        }
        if (hooks && hooks->on_step) {
          StepStats ss{};
          ss.step = verify_steps;
          ss.B = B;
          ss.acceptance = plan;
          ss.accepted = static_cast<int>(step_emitted.size());
          ss.is_pld = step_is_pld;
          ss.step_ms = step_ms;
          ss.draft_ms = step_draft_ms;
          ss.verify_ms = step_verify_ms;
          ss.inst_tok_s = inst_tps;
          ss.cum_tok_s = cum_tps;
          ss.avg_al = avg_al_now;
          ss.l1_pct = l1_pct_now;
          ss.ufs = st_now.ufs_reads;
          ss.stopped_eos = stopped_eos;
          ss.tokens = std::move(step_emitted);
          if (!hooks->on_step(ss)) {
            sink_closed = true;
            break;
          }
        }
      }
    }

    double tot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    exp_pool_.EndCrossToken();
    int gen_n = static_cast<int>(out.size()) - 1;
    const auto &st = exp_pool_.Stats();
    uint64_t tot_exp = std::max<uint64_t>(1, st.l1_hits + st.l2_hits + st.ufs_reads);
    if (st.temporal_ram || st.temporal_storage)
      std::fprintf(stderr, "[Cross-token] queued RAM=%llu storage=%llu routed=%llu\n",
                   (unsigned long long)st.temporal_ram, (unsigned long long)st.temporal_storage,
                   (unsigned long long)st.temporal_needed);
    double tps = (gen_n * 1000.0) / std::max(tot_ms, 1e-3);
    double avg_al = double(gen_n) / std::max(verify_steps, 1);
    double l1_pct = 100.0 * st.l1_hits / tot_exp;
    std::fprintf(stderr,
        "[Decode %s] %d tok in %.1f ms = %.2f tok/s | steps=%d avg_AL=%.2f pld=%d(acc=%d) | draft=%.1f (%.1f/st [lay=%.1f attn=%.1f lm=%.1f vit=%.1f]) ingest=%.1f "
        "verify=%.1f [l0=%.1f ple=%.1f w1_39=%.1f (we=%.1f wx=%.1f hl2=%.1f wrem=%.1f) lm=%.1f] | L1=%llu L2=%llu UFS=%llu early=%llu(hit=%llu) n1=%llu(hit=%llu) n2=%llu(hit=%llu)\n",
        use_dflash ? "DFlash2" : "AR-B1", gen_n, tot_ms, tps,
        verify_steps, avg_al, pld_triggers, pld_acc_toks,
        t_draft_ms, t_draft_ms / std::max(verify_steps, 1),
        dflash2_.LayersMs(), dflash2_.AttnMs(), dflash2_.LmMs(), dflash2_.VitMs(), t_ingest_ms,
        t_verify_ms, v_l0_ms_, v_ple_ms_, v_w1_39_ms_,
        st.dec_wait_early_ms, st.dec_wait_exact_ms, st.dec_help_l2_ms, st.dec_wait_rem_ms,
        v_lm_ms_,
        (unsigned long long)st.l1_hits, (unsigned long long)st.l2_hits,
        (unsigned long long)st.ufs_reads, (unsigned long long)st.early_prefetches,
        (unsigned long long)st.early_hits,
        (unsigned long long)st.next1_prefetches, (unsigned long long)st.next1_hits,
        (unsigned long long)st.next2_prefetches, (unsigned long long)st.next2_hits);
    const auto &last = st.last;
    std::fprintf(stderr, "[Last expert] ready=%u ram=%u early_ram=%u storage=%u early_storage=%u next=%u\n",
                 last[ExpertStats::Ready], last[ExpertStats::RamDemand], last[ExpertStats::RamEarly],
                 last[ExpertStats::StorageDemand], last[ExpertStats::StorageEarly], last[ExpertStats::StorageNext]);
    if (st.preview_queued) {
      std::fprintf(stderr, "[Preview] queued=%llu canceled=%llu direct_hits=%llu\n",
                   (unsigned long long)st.preview_queued, (unsigned long long)st.preview_canceled,
                   (unsigned long long)st.preview_needed);
    }
    if (emit && !sink_closed) {
      char buf[512];
      std::snprintf(buf, sizeof(buf),
                    "{\"event\":\"done\",\"mode\":\"%s\",\"gen_tokens\":%d,\"decode_ms\":%.1f,\"tok_s\":%.2f,"
                    "\"avg_al\":%.2f,\"steps\":%d,\"draft_ms\":%.1f,\"ingest_ms\":%.1f,\"verify_ms\":%.1f,"
                    "\"pld_triggers\":%d,\"pld_acc\":%d,\"l1_hits\":%llu,\"l2_hits\":%llu,\"ufs\":%llu,"
                    "\"l1_pct\":%.1f,\"stopped_eos\":%s,\"aborted\":%s}",
                    use_dflash ? "dflash2" : "ar", gen_n, tot_ms, tps, avg_al, verify_steps,
                    t_draft_ms, t_ingest_ms, t_verify_ms, pld_triggers, pld_acc_toks,
                    (unsigned long long)st.l1_hits, (unsigned long long)st.l2_hits,
                    (unsigned long long)st.ufs_reads, l1_pct,
                    stopped_eos ? "true" : "false", user_aborted ? "true" : "false");
      emit(buf);
    }
    if (hooks && hooks->on_done && !sink_closed) {
      DoneStats ds{};
      ds.use_dflash = use_dflash;
      ds.gen_tokens = gen_n;
      ds.prefill_ms = last_pf_ms_;
      ds.decode_ms = tot_ms;
      ds.tok_s = tps;
      ds.avg_al = avg_al;
      ds.steps = verify_steps;
      ds.draft_ms = t_draft_ms;
      ds.ingest_ms = t_ingest_ms;
      ds.verify_ms = t_verify_ms;
      ds.pld_triggers = pld_triggers;
      ds.pld_acc = pld_acc_toks;
      ds.l1_hits = st.l1_hits;
      ds.l2_hits = st.l2_hits;
      ds.ufs = st.ufs_reads;
      ds.l1_pct = l1_pct;
      ds.stopped_eos = stopped_eos;
      ds.aborted = user_aborted;
      hooks->on_done(ds);
    }
    return out;
  }

 private:
  std::vector<float> verify_key_, verify_value_;
  bool CheckReads(std::string *err) const {
    if (exp_pool_.ReadsOk() && ple_.ReadsOk()) return true;
    if (err) *err = "incomplete expert or PLE read";
    return false;
  }

  FastCorePool pool_;
  NnrtContext ctx_;
  struct ResidentInput {
    std::string name;
    OH_NN_DataType type;
    std::vector<int32_t> shape;
    off_t offset;
    size_t bytes;
    DmaBuf buffer;
  };
  std::vector<ResidentInput> resident_inputs_;
  void BindResident(const std::string &name, const DmaBuf &buffer) {
    shared_ext_[name] = buffer.tensor;
    for (auto *graph : {&g_lin256_, &g_full256_, &g_hcfinal1_, &g_mega_, &g_layer0_s16_, &g_whole1_39_s16_})
      graph->BindExternalInput(name, buffer);
  }

  std::unordered_map<std::string, NN_Tensor *> shared_ext_;
  KvCache kv_;
  DmaBuf st_conv_, st_rec_, st_k_, st_v_, l1_bank_;
  NnrtGraph g_lin256_, g_full256_, g_moefin256_, g_hcfinal1_, g_mega_, g_layer0_s16_, g_whole1_39_s16_;
  Q4PleEngine ple_;
  Q4LmHeadI8mm lm_head_;
  bool decode_graph_ = false;
  DecodeStage stages_[DecodeStage::kCount];
  DraftPolicy draft_policy_ = DraftPolicy::Confidence;
  Q4DFlash2Engine dflash2_;
  uint8_t *early_ids_ = nullptr;
  Q4PredictorEngine predictors_;
  Q4ExpertPool exp_pool_;
  int embed_fd_ = -1;
  const uint16_t *embed_base_ = nullptr;
  size_t embed_bytes_ = 0;
  size_t total_dma_bytes_ = 0;
  double load_ms_ = 0.0;
  double last_pf_ms_ = 0.0;
  double v_l0_ms_ = 0.0, v_ple_ms_ = 0.0, v_w1_39_ms_ = 0.0, v_lm_ms_ = 0.0;
  int pending_df_n_ = 0;
  int seq_pos_ = 0;
  int capacity_ = Context::kLegacy;
  bool profile_cores_ = false;
  uint32_t verify_gen_ = 10;
  int prev_commit_k_ = 0;
  bool loaded_ = false;
  bool debug_ = false;
  bool pause_dma_npu_ = false;
  int pf_ufs_threads_ = 6;
};

}  // namespace q4
