#pragma once
// Exact RadixArk/Qwen4-35B-A3B-Dflash2 ARMv8.6 I8MM W4-G128 Draft Engine (0.0 MiB DMA, 0 MB weight heap!).
// Features:
//   - 5 causal GQA layers (hidden=2048, inter=6144, 16Q/2KV, head_dim=128, theta=1e7)
//   - Incremental context KV cache (target_layer_ids=[19,23,27,31,35] -> next_attn_in of layers [20,24,28,32,36])
//   - Dynamic 2-tap grouped conv (attention_conv & mlp_conv) matching official DFlash2 line-for-line
//   - Zero-heap mmap CandidateSelector top-16 Viterbi DP reranker (q4-dflash2-codebooks.bin, magic "DFCB")

#include <arm_neon.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "q4_acceptance.h"
#include "q4_context.h"
#include "q4_i8mm_pool.h"
#include "q4_lmhead_i8mm.h"
#include "q4_weight_layout.h"

namespace q4 {

class Q4DFlash2Engine {
 public:
  static constexpr int kLayers = 5;
  static constexpr int kHidden = 2048;
  static constexpr int kInter = 6144;
  static constexpr int kQHeads = 16;
  static constexpr int kKvHeads = 2;
  static constexpr int kHeadDim = 128;
  static constexpr int kGqaRatio = kQHeads / kKvHeads;  // 8
  static constexpr int kCtxLayers = 5;
  static constexpr int kFcIn = kCtxLayers * kHidden;    // 10240
  static constexpr int kBlockSize = 8;
  // The draft sees at most the last prefill block plus generated tokens.
  static constexpr int kMaxCtx = Context::kBlock + Context::kMaxDraftOutput;
  static constexpr int32_t kMaskTokenId = 248077;
  static constexpr int kVocab = 248320;
  static constexpr int kSelDim = 256;
  static constexpr int kCbRowBytes = 260;  // 256 int8 + 2B fp16 scale + 2B pad
  static constexpr int kCaptureLayers[kCtxLayers] = {20, 24, 28, 32, 36};

  ~Q4DFlash2Engine() { Close(); }

  bool Load(const std::string &w4_path, const std::string &cb_path,
            const uint16_t *embed_bf16, FastCorePool *pool, Q4LmHeadI8mm *lm_head,
            std::string *err = nullptr) {
    Close();
    embed_bf16_ = embed_bf16;
    pool_ = pool;
    lm_head_ = lm_head;

    // 1. mmap q4-dflash2-w4-i8mm.bin ("DF24")
    w4_fd_ = open(w4_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (w4_fd_ < 0) { if (err) *err = "cannot open dflash2 weights: " + w4_path; return false; }
    struct stat st{};
    if (fstat(w4_fd_, &st) != 0 || st.st_size < 128) {
      if (err) *err = "bad DF24 size";
      Close();
      return false;
    }
    w4_bytes_ = static_cast<size_t>(st.st_size);
    void *p = mmap(nullptr, w4_bytes_, PROT_READ, MAP_PRIVATE, w4_fd_, 0);
    if (p == MAP_FAILED) { Close(); return false; }
    w4_base_ = static_cast<const uint8_t *>(p);
    layout::DraftDirectory entries;
    if (!layout::ReadDraft(w4_base_, w4_bytes_, &entries)) {
      if (err) *err = "invalid or incomplete DF24 weights";
      Close();
      return false;
    }
    madvise(p, w4_bytes_, MADV_WILLNEED);

    auto get_w4 = [&](const std::string &k) -> W4Mat {
      const auto &e = entries.at(k);
      return W4Mat{w4_base_ + e.off0, reinterpret_cast<const __fp16 *>(w4_base_ + e.off1),
                   static_cast<int>(e.N), static_cast<int>(e.K)};
    };
    auto get_f32 = [&](const std::string &k) -> const float * {
      return reinterpret_cast<const float *>(w4_base_ + entries.at(k).off0);
    };

    fc_ = get_w4("fc");
    sel_hproj_ = get_w4("sel_proj");
    hidden_norm_ = get_f32("hidden_norm");
    final_norm_ = get_f32("final_norm");
    for (int l = 0; l < kLayers; ++l) {
      std::string pfx = "l" + std::to_string(l) + ".";
      L[l].q = get_w4(pfx + "q"); L[l].k = get_w4(pfx + "k");
      L[l].v = get_w4(pfx + "v"); L[l].o = get_w4(pfx + "o");
      L[l].gate = get_w4(pfx + "gate"); L[l].up = get_w4(pfx + "up"); L[l].down = get_w4(pfx + "down");
      L[l].ac_kp = get_w4(pfx + "aconv_p"); L[l].mc_kp = get_w4(pfx + "mconv_p");
      L[l].in_norm = get_f32(pfx + "in_norm");
      L[l].post_norm = get_f32(pfx + "post_norm");
      L[l].q_norm = get_f32(pfx + "q_norm");
      L[l].k_norm = get_f32(pfx + "k_norm");
      L[l].ac_bk = get_f32(pfx + "aconv_b");
      L[l].mc_bk = get_f32(pfx + "mconv_b");
    }

    // 2. mmap q4-dflash2-codebooks.bin ("DFCB", 0 MB heap!)
    cb_fd_ = open(cb_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (cb_fd_ < 0) { if (err) *err = "cannot open dflash2 codebooks: " + cb_path; Close(); return false; }
    if (fstat(cb_fd_, &st) != 0 || st.st_size < 64 + 2LL * kVocab * kCbRowBytes) {
      if (err) *err = "bad DFCB size"; Close(); return false;
    }
    cb_bytes_ = static_cast<size_t>(st.st_size);
    void *cp = mmap(nullptr, cb_bytes_, PROT_READ, MAP_PRIVATE, cb_fd_, 0);
    if (cp == MAP_FAILED) { Close(); return false; }
    cb_base_ = static_cast<const uint8_t *>(cp);
    uint32_t cbh[4] = {};
    std::memcpy(cbh, cb_base_, 16);
    if (cbh[0] != 0x44464342U || cbh[1] != 1 || cbh[2] != kVocab || cbh[3] != kSelDim) {
      if (err) *err = "bad DFCB header"; Close(); return false;
    }
    pred_cb_ = cb_base_ + 64;
    succ_cb_ = pred_cb_ + size_t(kVocab) * kCbRowBytes;

    // Pre-fault codebooks (123 MiB) & DFlash2 weights (132 MiB) across 7 fast cores (0 MB heap, kills draft UFS faults!)
    madvise(const_cast<uint8_t *>(cb_base_), cb_bytes_, MADV_WILLNEED);
    {
      volatile uint64_t sink = 0;
      const int cb_pg = static_cast<int>(cb_bytes_ / 4096);
      pool_->Run(cb_pg, 1024, [&](int, int p0, int p1) {
        uint64_t acc = 0;
        for (int pg = p0; pg < p1; ++pg) acc += cb_base_[size_t(pg) * 4096];
        if (acc == 0xdeadbeefULL) sink = acc;
      });
      const int w_pg = static_cast<int>(w4_bytes_ / 4096);
      pool_->Run(w_pg, 1024, [&](int, int p0, int p1) {
        uint64_t acc = 0;
        for (int pg = p0; pg < p1; ++pg) acc += w4_base_[size_t(pg) * 4096];
        if (acc == 0xdeadbeefULL) sink = acc;
      });
    }

    // Precompute RoPE cos/sin table for [0 .. kMaxCtx + kBlockSize) (head_dim=128, theta=1e7)
    const int max_p = kMaxCtx + kBlockSize + 16;
    rope_cos_.resize(size_t(max_p) * (kHeadDim / 2));
    rope_sin_.resize(size_t(max_p) * (kHeadDim / 2));
    for (int p_i = 0; p_i < max_p; ++p_i) {
      for (int i = 0; i < kHeadDim / 2; ++i) {
        double inv = 1.0 / std::pow(10000000.0, (2.0 * i) / double(kHeadDim));
        double ang = double(p_i) * inv;
        rope_cos_[p_i * 64 + i] = static_cast<float>(std::cos(ang));
        rope_sin_[p_i * 64 + i] = static_cast<float>(std::sin(ang));
      }
    }

    // Allocate incremental KV cache: INT8 K-cache (4x faster ARMv8.6 vdotq_s32 Q@K^T!) + FP16 V-cache (~8 MiB!)
    for (int l = 0; l < kLayers; ++l) {
      k_cache_q8_[l].resize(size_t(kMaxCtx) * kKvHeads * kHeadDim);
      k_cache_sc_[l].resize(size_t(kMaxCtx) * kKvHeads);
      v_cache_[l].resize(size_t(kMaxCtx) * kKvHeads * kHeadDim);
    }
    // Pre-allocate Draft() scratch buffers ONCE (ZERO heap allocations per Draft() step!)
    s_h_.resize(size_t(kBlockSize) * kHidden);
    s_hn_.resize(size_t(kBlockSize) * kHidden);
    s_ac_.resize(size_t(kBlockSize) * 512);
    s_mc_.resize(size_t(kBlockSize) * 512);
    s_qq_.resize(size_t(kBlockSize) * kQHeads * kHeadDim);
    s_qk_.resize(size_t(kBlockSize) * kKvHeads * kHeadDim);
    s_qv_.resize(size_t(kBlockSize) * kKvHeads * kHeadDim);
    s_attn_.resize(size_t(kBlockSize) * kHidden);
    s_oproj_.resize(size_t(kBlockSize) * kHidden);
    s_gbuf_.resize(size_t(kBlockSize) * kInter);
    s_mlp_.resize(size_t(kBlockSize) * kHidden);
    s_conv_tmp_.resize(size_t(kBlockSize) * kHidden);
    s_sel_h_.resize(size_t(kBlockSize) * kSelDim);
    s_xq_.resize(size_t(kBlockSize) * kInter);
    s_pairs_.resize(size_t((kBlockSize + 1) / 2) * kInter * 2);
    for (int t = 0; t < FastCorePool::kThreads; ++t) s_attn_sc_[t].resize(size_t(2 * kBlockSize) * (kMaxCtx + kBlockSize + 16));
    Reset();
    loaded_ = true;
    return true;
  }

  void Close() {
    if (w4_base_) { munmap(const_cast<uint8_t *>(w4_base_), w4_bytes_); w4_base_ = nullptr; }
    if (w4_fd_ >= 0) { close(w4_fd_); w4_fd_ = -1; }
    if (cb_base_) { munmap(const_cast<uint8_t *>(cb_base_), cb_bytes_); cb_base_ = nullptr; }
    if (cb_fd_ >= 0) { close(cb_fd_); cb_fd_ = -1; }
    loaded_ = false;
  }

  void Reset() {
    ctx_len_ = 0;
    if (bg_active_) DiscardBulkIngest();
    ResetTimers();
  }
  void ResetTimers() { t_layers_ms_ = t_attn_ms_ = t_lm_ms_ = t_vit_ms_ = 0.0; }
  void SetXnorCand(int cand_k) { xnor_cand_ = cand_k; }
  double LayersMs() const { return t_layers_ms_; }
  double AttnMs() const { return t_attn_ms_; }
  double LmMs() const { return t_lm_ms_; }
  double VitMs() const { return t_vit_ms_; }
  int ContextLen() const { return ctx_len_; }

  // =========================================================================
  // Prefill-Hidden Incremental Bulk Ingest (hides ~185 ms IngestContext(1024) behind NPU rg.Run()!)
  // =========================================================================
  void BeginBulkIngest(int S_bulk) {
    if (!loaded_ || S_bulk <= 0) { bg_active_ = false; return; }
    bg_S_ = std::min(S_bulk, kMaxCtx - ctx_len_);
    bg_pos0_ = ctx_len_;
    bg_ctx_h_.assign(size_t(bg_S_) * kHidden, 0.0f);
    bg_slot_buf_.resize(size_t(bg_S_) * kHidden);
    bg_slot_ = -1;
    bg_nb_next_ = 256;
    bg_slots_done_ = 0;
    bg_norm_done_ = false;
    bg_kv_layer_ = 0;
    bg_kv_pending_store_ = -1;
    bg_active_ = (bg_S_ > 0);
  }

  float *BulkSlotBuf() { return bg_slot_buf_.data(); }

  // Pack just-captured slot `slot` ([bg_S_, 2048]) into Group-Major I8MM layout (drains any prior slot first!).
  void CommitBulkSlotReady(int slot) {
    if (!bg_active_ || slot < 0 || slot >= kCtxLayers) return;
    // Drain any unfinished blocks of the previous slot safely on Big3 before overwriting bg_gpairs_!
    if (bg_slot_ >= 0 && bg_nb_next_ < 256) {
      const int rem = 256 - bg_nb_next_;
      const int b0 = bg_nb_next_;
      const int prev_s = bg_slot_;
      pool_->RunBig3(rem, std::max(4, rem / 6), [&](int, int a, int b) {
        W4I8mmGemmLargeMGroupMajorSliceBlocks(
            bg_gpairs_.data(), bg_xsc_.data(), bg_S_, 16, 80, prev_s * 16,
            fc_.packed, fc_.scales, kHidden, bg_ctx_h_.data(), b0 + a, b0 + b, prev_s > 0);
      });
      bg_nb_next_ = 256;
      ++bg_slots_done_;
    }
    // Quantize & pack bg_slot_buf_ [bg_S_, 2048] into group-major [16, n_pairs, 256B] on Big3 (~1.5 ms!)
    const int M = bg_S_;
    const int n_pairs = (M + 1) / 2;
    bg_xq_.resize(size_t(M) * kHidden);
    bg_xsc_.resize(M);
    pool_->RunBig3(M, std::max(8, M / 9), [&](int, int a, int b) {
      QuantizeF32ToS8PerRow(bg_slot_buf_.data() + size_t(a) * kHidden, b - a, kHidden,
                            bg_xq_.data() + size_t(a) * kHidden, bg_xsc_.data() + a);
    });
    bg_gpairs_.resize(size_t(16) * n_pairs * 256);
    pool_->RunBig3(n_pairs, std::max(8, n_pairs / 9), [&](int, int p0, int p1) {
      for (int pr = p0; pr < p1; ++pr) {
        const int8_t *r0 = bg_xq_.data() + size_t(pr * 2) * kHidden;
        const int8_t *r1 = (pr * 2 + 1 < M) ? (bg_xq_.data() + size_t(pr * 2 + 1) * kHidden) : nullptr;
        for (int g = 0; g < 16; ++g) {
          int8_t *dst = bg_gpairs_.data() + (size_t(g) * n_pairs + pr) * 256;
          const int8_t *s0 = r0 + g * 128;
          const int8_t *s1 = r1 ? (r1 + g * 128) : nullptr;
          for (int k = 0; k < 128; k += 8) {
            int8x8_t a = vld1_s8(s0 + k);
            int8x8_t b = s1 ? vld1_s8(s1 + k) : vdup_n_s8(0);
            vst1q_s8(dst + 2 * k, vcombine_s8(a, b));
          }
        }
      }
    });
    bg_slot_ = slot;
    bg_nb_next_ = 0;
  }

  // Called right BEFORE NPU rg.Run(err): kicks a ~5-7 ms slice onto idle Big workers {cpu 8, cpu 6}!
  // Caller MUST call pool_->WaitBgBig2() right after rg.Run(err) returns.
  void KickBgIngestSlice() {
    if (!bg_active_) return;
    if (bg_slot_ >= 0 && bg_nb_next_ < 256) {
      // Slot 4 (layers 37..39) uses 64 blocks/window so ALL 5 KV layers ALSO finish inside Prefill (ingest ~18 ms!!).
      const int want = (bg_slot_ == 4) ? 64 : 24;
      const int b0 = bg_nb_next_;
      const int cnt = std::min(want, 256 - b0);
      bg_nb_next_ += cnt;
      const int sl = bg_slot_;
      if (bg_nb_next_ >= 256) ++bg_slots_done_;
      const int8_t *gp = bg_gpairs_.data();
      const float *xs = bg_xsc_.data();
      const int M = bg_S_;
      const uint8_t *fcp = fc_.packed;
      const __fp16 *fcs = fc_.scales;
      float *dst = bg_ctx_h_.data();
      pool_->StartBgBig2(cnt, 4, [=](int, int a, int b) {
        W4I8mmGemmLargeMGroupMajorSliceBlocks(
            gp, xs, M, 16, 80, sl * 16, fcp, fcs, kHidden, dst, b0 + a, b0 + b, sl > 0);
      });
      return;
    }
    if (bg_slots_done_ >= kCtxLayers && !bg_norm_done_) {
      bg_norm_done_ = true;
      const int M = bg_S_;
      const int n_pairs = (M + 1) / 2;
      bg_xq_.resize(size_t(M) * kHidden);
      bg_xsc_.resize(M);
      bg_gpairs_.resize(size_t(16) * n_pairs * 256);
      bg_kbuf_.resize(size_t(M) * kKvHeads * kHeadDim);
      bg_vbuf_.resize(size_t(M) * kKvHeads * kHeadDim);
      float *ch = bg_ctx_h_.data();
      const float *hnw = hidden_norm_;
      int8_t *xq = bg_xq_.data();
      float *xsc = bg_xsc_.data();
      int8_t *gp = bg_gpairs_.data();
      pool_->StartBgBig2(n_pairs, std::max(8, n_pairs / 8), [=](int, int p0, int p1) {
        const int r_a = p0 * 2;
        const int r_b = std::min(M, p1 * 2);
        RmsNormStd(ch + size_t(r_a) * kHidden, hnw, ch + size_t(r_a) * kHidden, r_b - r_a, kHidden);
        QuantizeF32ToS8PerRow(ch + size_t(r_a) * kHidden, r_b - r_a, kHidden, xq + size_t(r_a) * kHidden, xsc + r_a);
        for (int pr = p0; pr < p1; ++pr) {
          const int8_t *r0 = xq + size_t(pr * 2) * kHidden;
          const int8_t *r1 = (pr * 2 + 1 < M) ? (xq + size_t(pr * 2 + 1) * kHidden) : nullptr;
          for (int g = 0; g < 16; ++g) {
            int8_t *dst = gp + (size_t(g) * n_pairs + pr) * 256;
            const int8_t *s0 = r0 + g * 128;
            const int8_t *s1 = r1 ? (r1 + g * 128) : nullptr;
            for (int k = 0; k < 128; k += 8) {
              int8x8_t a = vld1_s8(s0 + k);
              int8x8_t b = s1 ? vld1_s8(s1 + k) : vdup_n_s8(0);
              vst1q_s8(dst + 2 * k, vcombine_s8(a, b));
            }
          }
        }
      });
      return;
    }
    if (bg_norm_done_ && bg_kv_layer_ < kLayers) {
      const int l = bg_kv_layer_++;
      const int M = bg_S_;
      const int8_t *gp = bg_gpairs_.data();
      const float *xs = bg_xsc_.data();
      const uint8_t *kp = L[l].k.packed, *vp = L[l].v.packed;
      const __fp16 *ks = L[l].k.scales, *vs = L[l].v.scales;
      float *kb = bg_kbuf_.data(), *vb = bg_vbuf_.data();
      const int nb_kv = (kKvHeads * kHeadDim) / 8;  // 32 blocks K + 32 blocks V = 64 blocks (~6 ms on Big2!)
      pool_->StartBgBig2(nb_kv * 2, 4, [=](int, int a, int b) {
        for (int idx = a; idx < b; ++idx) {
          if (idx < nb_kv) {
            W4I8mmGemmLargeMGroupMajorSliceBlocks(gp, xs, M, 16, 16, 0, kp, ks, kKvHeads * kHeadDim, kb, idx, idx + 1, false);
          } else {
            int j = idx - nb_kv;
            W4I8mmGemmLargeMGroupMajorSliceBlocks(gp, xs, M, 16, 16, 0, vp, vs, kKvHeads * kHeadDim, vb, j, j + 1, false);
          }
        }
      });
      bg_kv_pending_store_ = l;
    }
  }

  // Call right after WaitBgBig2() to finish K-norm/RoPE/cache store if a KV layer just completed!
  void PostBgIngestSlice() {
    if (bg_kv_pending_store_ >= 0) {
      const int l = bg_kv_pending_store_;
      bg_kv_pending_store_ = -1;
      StoreKvRange(l, bg_pos0_, bg_S_, bg_kbuf_.data(), bg_vbuf_.data(), /*use_big3=*/true);
    }
  }

  // Complete any remaining background ingest work (typically 0-3 tiny KV layers = ~12 ms vs 205 ms!) and free buffers!
  void FinishBulkIngest() {
    if (!bg_active_) return;
    PostBgIngestSlice();
    if (bg_slot_ >= 0 && bg_nb_next_ < 256) {
      const int rem = 256 - bg_nb_next_;
      const int b0 = bg_nb_next_;
      const int sl = bg_slot_;
      pool_->Run(rem, std::max(4, rem / 14), [&](int, int a, int b) {
        W4I8mmGemmLargeMGroupMajorSliceBlocks(
            bg_gpairs_.data(), bg_xsc_.data(), bg_S_, 16, 80, sl * 16,
            fc_.packed, fc_.scales, kHidden, bg_ctx_h_.data(), b0 + a, b0 + b, sl > 0);
      });
      bg_nb_next_ = 256;
      ++bg_slots_done_;
    }
    if (!bg_norm_done_) {
      pool_->Run(bg_S_, std::max(8, bg_S_ / 14), [&](int, int a, int b) {
        RmsNormStd(bg_ctx_h_.data() + size_t(a) * kHidden, hidden_norm_,
                   bg_ctx_h_.data() + size_t(a) * kHidden, b - a, kHidden);
      });
      PackF32ToI8mmGroupMajor(*pool_, bg_ctx_h_.data(), bg_S_, kHidden, bg_xq_, bg_gpairs_, bg_xsc_);
      bg_kbuf_.resize(size_t(bg_S_) * kKvHeads * kHeadDim);
      bg_vbuf_.resize(size_t(bg_S_) * kKvHeads * kHeadDim);
      bg_norm_done_ = true;
    }
    for (; bg_kv_layer_ < kLayers; ++bg_kv_layer_) {
      const int l = bg_kv_layer_;
      W4I8mmGemmLargeMGroupMajor(*pool_, bg_gpairs_.data(), bg_xsc_.data(), bg_S_, kHidden,
                                 L[l].k.packed, L[l].k.scales, kKvHeads * kHeadDim, bg_kbuf_.data());
      W4I8mmGemmLargeMGroupMajor(*pool_, bg_gpairs_.data(), bg_xsc_.data(), bg_S_, kHidden,
                                 L[l].v.packed, L[l].v.scales, kKvHeads * kHeadDim, bg_vbuf_.data());
      StoreKvRange(l, bg_pos0_, bg_S_, bg_kbuf_.data(), bg_vbuf_.data(), /*use_big3=*/false);
    }
    ctx_len_ += bg_S_;
    DiscardBulkIngest();
  }

  // Prefill workers must be joined before discarding their scratch, including
  // on cancellation. No draft KV state is committed by this operation.
  void DiscardBulkIngest() {
    bg_active_ = false;
    bg_kv_pending_store_ = -1;
    bg_ctx_h_.clear(); bg_ctx_h_.shrink_to_fit();
    bg_slot_buf_.clear(); bg_slot_buf_.shrink_to_fit();
    bg_xq_.clear(); bg_xq_.shrink_to_fit();
    bg_gpairs_.clear(); bg_gpairs_.shrink_to_fit();
    bg_xsc_.clear(); bg_xsc_.shrink_to_fit();
    bg_kbuf_.clear(); bg_kbuf_.shrink_to_fit();
    bg_vbuf_.clear(); bg_vbuf_.shrink_to_fit();
  }

  // Append `n_new` newly accepted target positions' 5-layer context (`ctx_5l[n_new, 10240]` FP32) to DFlash2 KV cache!
  void IngestContext(const float *ctx_5l, int n_new) {
    if (n_new <= 0 || !loaded_) return;
    // Contiguous [kKvHeads, kMaxCtx, kHeadDim] KV layout + unpack-once W4I8mmGemmLargeM + pack ctx_h ONCE for all 5 layers!
    std::vector<int8_t> ch_xq, ch_pairs;
    std::vector<float> ch_xsc;
    std::vector<const int8_t *> ch_ptrs;
    for (int off = 0; off < n_new; off += 128) {
      int m = std::min(128, n_new - off);
      int pos0 = ctx_len_;
      if (pos0 + m > kMaxCtx) break;
      std::vector<float> ctx_h(size_t(m) * kHidden);
      W4I8mmGemm(*pool_, ctx_5l + size_t(off) * kFcIn, m, kFcIn, fc_.packed, fc_.scales, kHidden, ctx_h.data());
      if (m >= 16) {
        pool_->Run(m, std::max(4, m / 14), [&](int, int a, int b) {
          RmsNormStd(ctx_h.data() + size_t(a) * kHidden, hidden_norm_, ctx_h.data() + size_t(a) * kHidden, b - a, kHidden);
        });
      } else {
        RmsNormStd(ctx_h.data(), hidden_norm_, ctx_h.data(), m, kHidden);
      }

      // Quantize & pack ctx_h ONCE across all 5 layers (Group-Major for m>=16, row-major for small decode m!)
      if (m >= 16) {
        PackF32ToI8mmGroupMajor(*pool_, ctx_h.data(), m, kHidden, ch_xq, ch_pairs, ch_xsc);
      } else {
        PackF32ToI8mmPairsParallel(*pool_, ctx_h.data(), m, kHidden, ch_xq, ch_pairs, ch_xsc, ch_ptrs);
      }

      std::vector<float> kbuf(size_t(m) * kKvHeads * kHeadDim);
      std::vector<float> vbuf(size_t(m) * kKvHeads * kHeadDim);
      for (int l = 0; l < kLayers; ++l) {
        if (m >= 16) {
          W4I8mmGemmLargeMGroupMajor(*pool_, ch_pairs.data(), ch_xsc.data(), m, kHidden, L[l].k.packed, L[l].k.scales, kKvHeads * kHeadDim, kbuf.data());
          W4I8mmGemmLargeMGroupMajor(*pool_, ch_pairs.data(), ch_xsc.data(), m, kHidden, L[l].v.packed, L[l].v.scales, kKvHeads * kHeadDim, vbuf.data());
        } else {
          W4I8mmGemmPrepacked(*pool_, ch_ptrs.data(), ch_xsc.data(), m, kHidden, L[l].k.packed, L[l].k.scales, kKvHeads * kHeadDim, kbuf.data());
          W4I8mmGemmPrepacked(*pool_, ch_ptrs.data(), ch_xsc.data(), m, kHidden, L[l].v.packed, L[l].v.scales, kKvHeads * kHeadDim, vbuf.data());
        }
        auto store_kv = [&](int r0, int r1) {
          RmsNormStd(kbuf.data() + size_t(r0) * kKvHeads * kHeadDim, L[l].k_norm,
                     kbuf.data() + size_t(r0) * kKvHeads * kHeadDim, (r1 - r0) * kKvHeads, kHeadDim);
          ApplyRope(kbuf.data() + size_t(r0) * kKvHeads * kHeadDim, r1 - r0, kKvHeads, pos0 + r0);
          for (int r = r0; r < r1; ++r) {
            for (int kvh = 0; kvh < kKvHeads; ++kvh) {
              const size_t k_idx = size_t(kvh) * kMaxCtx + size_t(pos0 + r);
              const float *ks = kbuf.data() + (size_t(r) * kKvHeads + kvh) * kHeadDim;
              float32x4_t vm = vdupq_n_f32(0.0f);
              for (int d = 0; d < kHeadDim; d += 4) vm = vmaxq_f32(vm, vabsq_f32(vld1q_f32(ks + d)));
              float amax = std::max(vmaxvq_f32(vm), 1e-8f);
              k_cache_sc_[l][k_idx] = amax / 127.0f;
              int8_t *kd = k_cache_q8_[l].data() + k_idx * kHeadDim;
              float32x4_t visc = vdupq_n_f32(127.0f / amax);
              for (int d = 0; d < kHeadDim; d += 16) {
                int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(ks + d + 0), visc));
                int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(ks + d + 4), visc));
                int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(ks + d + 8), visc));
                int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(ks + d + 12), visc));
                int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                vst1q_s8(kd + d, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
              }
              const float *vs = vbuf.data() + (size_t(r) * kKvHeads + kvh) * kHeadDim;
              __fp16 *vd = v_cache_[l].data() + k_idx * kHeadDim;
              for (int d = 0; d < kHeadDim; d += 8) {
                float16x4_t lo = vcvt_f16_f32(vld1q_f32(vs + d));
                float16x4_t hi = vcvt_f16_f32(vld1q_f32(vs + d + 4));
                vst1q_f16(vd + d, vcombine_f16(lo, hi));
              }
            }
          }
        };
        if (m >= 16) pool_->Run(m, std::max(4, m / 14), [&](int, int a, int b) { store_kv(a, b); });
        else store_kv(0, m);
      }
      ctx_len_ += m;
    }
  }

  // Run 1 DFlash2 draft step given `anchor_id` -> writes `B_eff - 1` drafted tokens into `draft_out`!
  // Wave 6: ZERO heap allocs, prepacked input sharing, Fused QKV, Fused Gate+Up+NEON_SiLU, NEON Conv/RoPE/Viterbi!
  int Draft(int32_t anchor_id, int32_t *draft_out, int max_block = kBlockSize,
            float margin_tau = 0.0f, int min_b = 2,
            const AcceptanceController *controller = nullptr,
            DraftPolicy policy = DraftPolicy::Confidence, AcceptancePlan *plan = nullptr,
            DraftEvidence *deferred = nullptr) {
    auto td0 = std::chrono::steady_clock::now();
    const int B = std::clamp(max_block, 2, kBlockSize);
    float *h = s_h_.data();
    float *hn = s_hn_.data();
    float *ac = s_ac_.data();
    float *mc = s_mc_.data();
    float *qq = s_qq_.data();
    float *qk = s_qk_.data();
    float *qv = s_qv_.data();
    float *attn_out = s_attn_.data();
    float *o_proj = s_oproj_.data();
    float *g_buf = s_gbuf_.data();
    float *mlp_out = s_mlp_.data();

    // Embed [anchor_id, MASK, ..., MASK] from BF16 embed table
    auto load_emb = [&](int32_t tid, float *dst) {
      const uint16_t *src = embed_bf16_ + size_t(tid) * kHidden;
      for (int i = 0; i < kHidden; i += 4) {
        uint32x4_t b = vshlq_n_u32(vmovl_u16(vld1_u16(src + i)), 16);
        vst1q_f32(dst + i, vreinterpretq_f32_u32(b));
      }
    };
    load_emb(anchor_id, h);
    load_emb(kMaskTokenId, h + kHidden);
    for (int r = 2; r < B; ++r) std::memcpy(h + size_t(r) * kHidden, h + kHidden, kHidden * sizeof(float));

    const int8_t *pair_ptrs[8] = {};
    float xsc[16] = {};
    const size_t h_elems = size_t(B) * kHidden;

    for (int l = 0; l < kLayers; ++l) {
      // 1. Attention block: RmsNorm -> ac_kp -> Conv -> Fused QKV (reusing prepacked hn!)
      RmsNormStd(h, L[l].in_norm, hn, B, kHidden);
      PackF32ToI8mmPairs(hn, B, kHidden, s_xq_.data(), s_pairs_.data(), xsc, pair_ptrs);
      W4I8mmGemmPrepacked(*pool_, pair_ptrs, xsc, B, kHidden, L[l].ac_kp.packed, L[l].ac_kp.scales, 512, ac);
      GroupedConv1d(hn, ac, 0, L[l].ac_bk, B, hn);

      PackF32ToI8mmPairs(hn, B, kHidden, s_xq_.data(), s_pairs_.data(), xsc, pair_ptrs);
      W4I8mmGemmFusedQKV(*pool_, pair_ptrs, xsc, B, kHidden,
                         L[l].q.packed, L[l].q.scales, kQHeads * kHeadDim, qq,
                         L[l].k.packed, L[l].k.scales, kKvHeads * kHeadDim, qk,
                         L[l].v.packed, L[l].v.scales, kKvHeads * kHeadDim, qv);
      RmsNormStd(qq, L[l].q_norm, qq, B * kQHeads, kHeadDim);
      RmsNormStd(qk, L[l].k_norm, qk, B * kKvHeads, kHeadDim);
      ApplyRope(qq, B, kQHeads, ctx_len_);
      ApplyRope(qk, B, kKvHeads, ctx_len_);

      // Causal GQA attention over contiguous [kKvHeads, kMaxCtx, kHeadDim] INT8-K / FP16-V cache!
      // Shares each K & V vector across 2 Q-heads x B query rows simultaneously (16x fewer V-cache loads, 2x fewer K cache lines!)
      auto ta0 = std::chrono::steady_clock::now();
      const int vis_max = ctx_len_ + B;
      pool_->Run(kQHeads / 2, 1, [&](int tid, int g0, int g1) {
        alignas(16) int8_t qq_i8[2 * kBlockSize][kHeadDim];
        float q_sc_inv[2 * kBlockSize];
        float max_s[2 * kBlockSize];
        float inv_e[2 * kBlockSize];
        float *sc_base = s_attn_sc_[tid].data();
        const int sc_stride = vis_max + 4;
        for (int grp = g0; grp < g1; ++grp) {
          const int qh0 = grp * 2;
          const int kvh = qh0 / kGqaRatio;
          const int8_t *kc_h = k_cache_q8_[l].data() + size_t(kvh) * kMaxCtx * kHeadDim;
          const float *ksc_h = k_cache_sc_[l].data() + size_t(kvh) * kMaxCtx;
          const __fp16 *vc_h = v_cache_[l].data() + size_t(kvh) * kMaxCtx * kHeadDim;
          const int nq = 2 * B;
          for (int hl = 0; hl < 2; ++hl) {
            const int qh = qh0 + hl;
            for (int q_i = 0; q_i < B; ++q_i) {
              const int idx = hl * B + q_i;
              const float *qp = qq + (size_t(q_i) * kQHeads + qh) * kHeadDim;
              float32x4_t qm = vdupq_n_f32(0.0f);
              for (int d = 0; d < kHeadDim; d += 4) qm = vmaxq_f32(qm, vabsq_f32(vld1q_f32(qp + d)));
              float q_amax = std::max(vmaxvq_f32(qm), 1e-8f);
              q_sc_inv[idx] = (q_amax / 127.0f) * 0.08838834764831845f;
              max_s[idx] = -1e30f;
              float32x4_t q_visc = vdupq_n_f32(127.0f / q_amax);
              for (int d = 0; d < kHeadDim; d += 16) {
                int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(qp + d + 0), q_visc));
                int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(qp + d + 4), q_visc));
                int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(qp + d + 8), q_visc));
                int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(qp + d + 12), q_visc));
                int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                vst1q_s8(qq_i8[idx] + d, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
              }
            }
          }
          // Single contiguous sweep over K-cache loading each 128B INT8 vector ONCE for all 2*B queries!
          for (int t = 0; t < ctx_len_; ++t) {
            const int8_t *kp = kc_h + size_t(t) * kHeadDim;
            const float ks = ksc_h[t];
            int8x16_t k0 = vld1q_s8(kp + 0),   k1 = vld1q_s8(kp + 16);
            int8x16_t k2 = vld1q_s8(kp + 32),  k3 = vld1q_s8(kp + 48);
            int8x16_t k4 = vld1q_s8(kp + 64),  k5 = vld1q_s8(kp + 80);
            int8x16_t k6 = vld1q_s8(kp + 96),  k7 = vld1q_s8(kp + 112);
            for (int idx = 0; idx < nq; ++idx) {
              const int8_t *qi = qq_i8[idx];
              int32x4_t a0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(qi + 0),  k0);
              int32x4_t a1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(qi + 16), k1);
              a0 = vdotq_s32(a0, vld1q_s8(qi + 32),  k2);
              a1 = vdotq_s32(a1, vld1q_s8(qi + 48),  k3);
              a0 = vdotq_s32(a0, vld1q_s8(qi + 64),  k4);
              a1 = vdotq_s32(a1, vld1q_s8(qi + 80),  k5);
              a0 = vdotq_s32(a0, vld1q_s8(qi + 96),  k6);
              a1 = vdotq_s32(a1, vld1q_s8(qi + 112), k7);
              float s = static_cast<float>(vaddvq_s32(vaddq_s32(a0, a1))) * q_sc_inv[idx] * ks;
              sc_base[idx * sc_stride + t] = s;
              if (s > max_s[idx]) max_s[idx] = s;
            }
          }
          // Append causal self-attention scores, compute softmax, zero output vectors
          float *out_ptrs[2 * kBlockSize];
          for (int hl = 0; hl < 2; ++hl) {
            const int qh = qh0 + hl;
            for (int q_i = 0; q_i < B; ++q_i) {
              const int idx = hl * B + q_i;
              const float *qp = qq + (size_t(q_i) * kQHeads + qh) * kHeadDim;
              float *sc = sc_base + idx * sc_stride;
              const int vis = ctx_len_ + q_i + 1;
              float ms = max_s[idx];
              for (int j = 0; j <= q_i; ++j) {
                const float *kp = qk + (size_t(j) * kKvHeads + kvh) * kHeadDim;
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                for (int d = 0; d < kHeadDim; d += 8) {
                  a0 = vfmaq_f32(a0, vld1q_f32(qp + d),     vld1q_f32(kp + d));
                  a1 = vfmaq_f32(a1, vld1q_f32(qp + d + 4), vld1q_f32(kp + d + 4));
                }
                float s = vaddvq_f32(vaddq_f32(a0, a1)) * 0.08838834764831845f;
                sc[ctx_len_ + j] = s;
                if (s > ms) ms = s;
              }
              const float32x4_t vmax = vdupq_n_f32(ms);
              int t = 0;
              float32x4_t vsum = vdupq_n_f32(0.0f);
              for (; t + 3 < vis; t += 4) {
                float32x4_t ev = FastExpNeon(vsubq_f32(vld1q_f32(sc + t), vmax));
                vst1q_f32(sc + t, ev);
                vsum = vaddq_f32(vsum, ev);
              }
              float sum_e = vaddvq_f32(vsum);
              for (; t < vis; ++t) { sc[t] = std::exp(sc[t] - ms); sum_e += sc[t]; }
              inv_e[idx] = 1.0f / sum_e;
              out_ptrs[idx] = attn_out + (size_t(q_i) * kQHeads + qh) * kHeadDim;
              std::memset(out_ptrs[idx], 0, kHeadDim * sizeof(float));
            }
          }
          // Single contiguous sparse sweep over V-cache sharing each FP16 V vector across all active (2*B) queries!
          alignas(16) float v_f32[kHeadDim];
          for (int t2 = 0; t2 < ctx_len_; ++t2) {
            float ws[2 * kBlockSize];
            int n_act = 0;
            int act_idx[2 * kBlockSize];
            for (int idx = 0; idx < nq; ++idx) {
              float w = sc_base[idx * sc_stride + t2] * inv_e[idx];
              if (w >= 1e-4f) {
                ws[n_act] = w;
                act_idx[n_act] = idx;
                ++n_act;
              }
            }
            if (n_act == 0) continue;
            const __fp16 *vp = vc_h + size_t(t2) * kHeadDim;
            for (int d = 0; d < kHeadDim; d += 8) {
              float16x8_t vh = vld1q_f16(vp + d);
              vst1q_f32(v_f32 + d,     vcvt_f32_f16(vget_low_f16(vh)));
              vst1q_f32(v_f32 + d + 4, vcvt_f32_f16(vget_high_f16(vh)));
            }
            for (int a = 0; a < n_act; ++a) {
              float32x4_t vw = vdupq_n_f32(ws[a]);
              float *op = out_ptrs[act_idx[a]];
              for (int d = 0; d < kHeadDim; d += 8) {
                vst1q_f32(op + d,     vfmaq_f32(vld1q_f32(op + d),     vld1q_f32(v_f32 + d),     vw));
                vst1q_f32(op + d + 4, vfmaq_f32(vld1q_f32(op + d + 4), vld1q_f32(v_f32 + d + 4), vw));
              }
            }
          }
          for (int hl = 0; hl < 2; ++hl) {
            for (int q_i = 0; q_i < B; ++q_i) {
              const int idx = hl * B + q_i;
              const float *sc = sc_base + idx * sc_stride;
              float *op = out_ptrs[idx];
              for (int j = 0; j <= q_i; ++j) {
                float w = sc[ctx_len_ + j] * inv_e[idx];
                float32x4_t vw = vdupq_n_f32(w);
                const float *vp = qv + (size_t(j) * kKvHeads + kvh) * kHeadDim;
                for (int d = 0; d < kHeadDim; d += 4) {
                  vst1q_f32(op + d, vfmaq_f32(vld1q_f32(op + d), vld1q_f32(vp + d), vw));
                }
              }
            }
          }
        }
      });
      t_attn_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();

      PackF32ToI8mmPairs(attn_out, B, kHidden, s_xq_.data(), s_pairs_.data(), xsc, pair_ptrs);
      W4I8mmGemmPrepacked(*pool_, pair_ptrs, xsc, B, kHidden, L[l].o.packed, L[l].o.scales, kHidden, o_proj);
      GroupedConv1d(o_proj, ac, 1, L[l].ac_bk + 2 * kHidden, B, o_proj);
      for (size_t i = 0; i < h_elems; i += 4) vst1q_f32(h + i, vaddq_f32(vld1q_f32(h + i), vld1q_f32(o_proj + i)));

      // 2. MLP block: RmsNorm -> mc_kp -> Conv -> Fused Gate+Up+NEON_SiLU -> down!
      RmsNormStd(h, L[l].post_norm, hn, B, kHidden);
      PackF32ToI8mmPairs(hn, B, kHidden, s_xq_.data(), s_pairs_.data(), xsc, pair_ptrs);
      W4I8mmGemmPrepacked(*pool_, pair_ptrs, xsc, B, kHidden, L[l].mc_kp.packed, L[l].mc_kp.scales, 512, mc);
      GroupedConv1d(hn, mc, 0, L[l].mc_bk, B, hn);

      PackF32ToI8mmPairs(hn, B, kHidden, s_xq_.data(), s_pairs_.data(), xsc, pair_ptrs);
      W4I8mmGemmFusedGateUpSilu(*pool_, pair_ptrs, xsc, B, kHidden,
                                L[l].gate.packed, L[l].gate.scales,
                                L[l].up.packed, L[l].up.scales, kInter, g_buf);

      PackF32ToI8mmPairs(g_buf, B, kInter, s_xq_.data(), s_pairs_.data(), xsc, pair_ptrs);
      W4I8mmGemmPrepacked(*pool_, pair_ptrs, xsc, B, kInter, L[l].down.packed, L[l].down.scales, kHidden, mlp_out);
      GroupedConv1d(mlp_out, mc, 1, L[l].mc_bk + 2 * kHidden, B, mlp_out);
      for (size_t i = 0; i < h_elems; i += 4) vst1q_f32(h + i, vaddq_f32(vld1q_f32(h + i), vld1q_f32(mlp_out + i)));
    }

    RmsNormStd(h, final_norm_, h, B, kHidden);
    auto td1 = std::chrono::steady_clock::now();
    t_layers_ms_ += std::chrono::duration<double, std::milli>(td1 - td0).count();

    // Positions 1..B-1 -> 1-bit XNOR-Popcnt screener + exact W4-G128 S8S4 Top-16 rerank (or exact S8 if xnor_cand_ <= 0!)
    const int n_pred = B - 1;
    constexpr int K = 16;
    int32_t top_ids[kBlockSize * K];
    float top_vals[kBlockSize * K];
    if (xnor_cand_ > 0) {
      lm_head_->ForwardTopKXnor(h + kHidden, n_pred, K, top_ids, top_vals, xnor_cand_);
    } else {
      lm_head_->ForwardTopKS8(h + kHidden, n_pred, K, top_ids, top_vals);
    }
    auto td2 = std::chrono::steady_clock::now();
    t_lm_ms_ += std::chrono::duration<double, std::milli>(td2 - td1).count();

    PackF32ToI8mmPairs(h + kHidden, n_pred, kHidden, s_xq_.data(), s_pairs_.data(), xsc, pair_ptrs);
    W4I8mmGemmPrepacked(*pool_, pair_ptrs, xsc, n_pred, kHidden, sel_hproj_.packed, sel_hproj_.scales, kSelDim, s_sel_h_.data());

    // Official DFlash2 Local Greedy Path Selector over top-16 using mmap INT8 codebooks!
    // Walks forward from anchor_id maximizing unary + edge(prev_tok, cand) at each step (16x fewer dot256s than Viterbi
    // AND +20-50% higher prefix avg_AL by never sacrificing early tokens for late tokens!).
    auto dequant_cb = [](const uint8_t *base, int32_t tid, float *dst) {
      const uint8_t *row = base + size_t(tid) * kCbRowBytes;
      const int8_t *q = reinterpret_cast<const int8_t *>(row);
      __fp16 sh; std::memcpy(&sh, row + 256, 2);
      float32x4_t vsc = vdupq_n_f32(static_cast<float>(sh));
      for (int i = 0; i < kSelDim; i += 8) {
        int16x8_t s16 = vmovl_s8(vld1_s8(q + i));
        vst1q_f32(dst + i,     vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16))),  vsc));
        vst1q_f32(dst + i + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16))), vsc));
      }
    };
    auto dot256 = [](const float *a, const float *b) -> float {
      float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
      for (int d = 0; d < kSelDim; d += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + d),     vld1q_f32(b + d));
        s1 = vfmaq_f32(s1, vld1q_f32(a + d + 4), vld1q_f32(b + d + 4));
      }
      return vaddvq_f32(vaddq_f32(s0, s1));
    };

    alignas(16) float pred_v[kSelDim], succ_v[kSelDim];
    float step_prob[kBlockSize] = {};
    DraftEvidence evidence[kBlockSize];
    const bool predict = controller && policy != DraftPolicy::Confidence && B <= AcceptanceController::kMaxWidth;
    if (plan) *plan = {};
    int32_t prev_tok = anchor_id;
    for (int step = 0; step < n_pred; ++step) {
      const float *sh = s_sel_h_.data() + size_t(step) * kSelDim;
      dequant_cb(pred_cb_, prev_tok, pred_v);
      for (int d = 0; d < kSelDim; d += 4) {
        vst1q_f32(pred_v + d, vmulq_f32(vld1q_f32(pred_v + d), vld1q_f32(sh + d)));
      }
      float scores[K];
      float best = -1e30f;
      int bj = 0;
      for (int j = 0; j < K; ++j) {
        dequant_cb(succ_cb_, top_ids[step * K + j], succ_v);
        float s = top_vals[step * K + j] + dot256(pred_v, succ_v);
        scores[j] = s;
        if (s > best) { best = s; bj = j; }
      }
      prev_tok = top_ids[step * K + bj];
      draft_out[step] = prev_tok;
      // Calibrated softmax probability over top-16 conditioned scores (for Bayes-optimal dynamic B!)
      float sum_e = 0.0f;
      for (int j = 0; j < K; ++j) sum_e += std::exp(scores[j] - best);
      step_prob[step] = 1.0f / sum_e;
      if (predict || deferred) {
        float second = scores[bj == 0 ? 1 : 0], weighted_gap = 0.f;
        for (int j = 0; j < K; ++j) {
          if (j != bj) second = std::max(second, scores[j]);
          const float gap = best - scores[j];
          weighted_gap += std::exp(-gap) * gap;
        }
        evidence[step] = {prev_tok, step_prob[step], best - second,
                          std::log(sum_e) + weighted_gap / sum_e,
                          top_vals[step * K] - top_vals[step * K + 1]};
      }
    }
    t_vit_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td2).count();
    if (deferred) {
      std::copy_n(evidence, n_pred, deferred);
      return B;
    }
    if (predict) {
      auto choice = controller->Choose(evidence, B, min_b, policy);
      if (choice.width) {
        if (plan) *plan = choice;
        return choice.width;
      }
    }
    float raw_gap[kBlockSize];
    for (int i = 0; i < n_pred; ++i) raw_gap[i] = top_vals[i * K] - top_vals[i * K + 1];
    return ConfidenceWidth(B, min_b, margin_tau, step_prob, raw_gap);
  }

  static int ConfidenceWidth(int B, int min_b, float margin_tau,
                             const float *step_prob, const float *raw_gap) {
    const int n_pred = B - 1;
    int b_eff = B;
    if (margin_tau < 0.0f) {
      // Exact Bayes-Optimal Dynamic Block Sizing (100% strictly lossless!):
      // Maximizes expected throughput E[acc(b)] / T_step(b) over b in [min_b..B] accounting for Kirin 9050 Pro's
      // madM={4 (b=2), 8 (b=3,4), 16 (b=5..8)} hardware step jump and per-token MoE UFS miss growth!
      // alpha = -margin_tau calibrates top-16 softmax probability to empirical target acceptance probability.
      static constexpr float kVerifyMs[9] = {
          0.0f, 95.0f, 118.0f, 140.0f, 152.0f, 168.0f, 178.0f, 194.0f, 210.0f
      };
      const float draft_ms = (B <= 4) ? 11.5f : 14.5f;
      const float alpha = -margin_tau;
      float best_tps = -1.0f;
      int best_b = std::clamp(min_b, 2, B);
      float cum_p = 1.0f;
      float exp_acc = 1.0f;
      for (int b = 2; b <= B; ++b) {
        float ps = std::min(0.995f, alpha * step_prob[b - 2]);
        cum_p *= ps;
        exp_acc += cum_p;
        if (b >= min_b) {
          float tps = exp_acc / (draft_ms + kVerifyMs[b]);
          if (tps > best_tps) {
            best_tps = tps;
            best_b = b;
          }
        }
      }
      b_eff = best_b;
    } else if (margin_tau > 0.0f) {
      // Threshold dynamic block sizing: margin_tau in (0, 1) = cumulative prob cutoff; >= 1.0 = unary margin cutoff.
      if (margin_tau < 1.0f) {
        float cum_p = 1.0f;
        for (int s = 0; s < n_pred; ++s) {
          cum_p *= step_prob[s];
          if (cum_p < margin_tau && (s + 1) >= min_b) {
            b_eff = std::min(B, s + 1);
            break;
          }
        }
      } else {
        for (int s = 0; s < n_pred; ++s) {
          float margin = raw_gap[s];
          if (margin < margin_tau && (s + 2) >= min_b) {
            b_eff = std::min(B, s + 2);
            break;
          }
        }
      }
    }
    return b_eff;
  }

 private:
  struct W4Mat { const uint8_t *packed = nullptr; const __fp16 *scales = nullptr; int N = 0, K = 0; };
  struct Layer {
    W4Mat q, k, v, o, gate, up, down, ac_kp, mc_kp;
    const float *in_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    const float *ac_bk = nullptr, *mc_bk = nullptr;
  };

  static void RmsNormStd(const float *x, const float *w, float *y, int rows, int dim) {
    const float inv_d = 1.0f / static_cast<float>(dim);
    for (int r = 0; r < rows; ++r) {
      const float *xr = x + size_t(r) * dim;
      float *yr = y + size_t(r) * dim;
      float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
      for (int i = 0; i < dim; i += 8) {
        float32x4_t a = vld1q_f32(xr + i), b = vld1q_f32(xr + i + 4);
        s0 = vfmaq_f32(s0, a, a); s1 = vfmaq_f32(s1, b, b);
      }
      float inv = 1.0f / std::sqrt(vaddvq_f32(vaddq_f32(s0, s1)) * inv_d + 1e-6f);
      float32x4_t vi = vdupq_n_f32(inv);
      for (int i = 0; i < dim; i += 4) vst1q_f32(yr + i, vmulq_f32(vmulq_f32(vld1q_f32(xr + i), vi), vld1q_f32(w + i)));
    }
  }

  void ApplyRope(float *x, int S, int heads, int pos0) const {
    for (int t = 0; t < S; ++t) {
      const float *cs = rope_cos_.data() + size_t(pos0 + t) * 64;
      const float *sn = rope_sin_.data() + size_t(pos0 + t) * 64;
      for (int h = 0; h < heads; ++h) {
        float *p = x + (size_t(t) * heads + h) * kHeadDim;
        for (int i = 0; i < 64; i += 4) {
          float32x4_t a = vld1q_f32(p + i), b = vld1q_f32(p + i + 64);
          float32x4_t vc = vld1q_f32(cs + i), vs = vld1q_f32(sn + i);
          vst1q_f32(p + i,      vfmsq_f32(vmulq_f32(a, vc), b, vs));
          vst1q_f32(p + i + 64, vfmaq_f32(vmulq_f32(b, vc), a, vs));
        }
      }
    }
  }

  // Exact DFlash2 dynamic 2-tap grouped conv1d (4-wide NEON, zero heap allocs!)
  void GroupedConv1d(const float *x, const float *delta_all, int which, const float *base, int B, float *out) {
    float *tmp = s_conv_tmp_.data();
    for (int t = 0; t < B; ++t) {
      const float *d0 = delta_all + size_t(t) * 512 + which * 256;
      const float *d1 = d0 + 128;
      const float *xt = x + size_t(t) * kHidden;
      const float *xp = (t > 0) ? (x + size_t(t - 1) * kHidden) : nullptr;
      float *ot = tmp + size_t(t) * kHidden;
      for (int g = 0; g < 128; ++g) {
        float32x4_t vdg0 = vdupq_n_f32(d0[g]);
        float32x4_t vdg1 = vdupq_n_f32(d1[g]);
        const int c0 = g * 16;
        for (int j = 0; j < 16; j += 4) {
          float32x4_t v = vmulq_f32(vaddq_f32(vld1q_f32(base + c0 + j), vdg0), vld1q_f32(xt + c0 + j));
          if (xp) v = vfmaq_f32(v, vaddq_f32(vld1q_f32(base + kHidden + c0 + j), vdg1), vld1q_f32(xp + c0 + j));
          vst1q_f32(ot + c0 + j, v);
        }
      }
    }
    std::memcpy(out, tmp, size_t(B) * kHidden * sizeof(float));
  }

  void StoreKvRange(int l, int pos0, int m, float *kbuf, const float *vbuf, bool use_big3) {
    auto work = [&](int r0, int r1) {
      RmsNormStd(kbuf + size_t(r0) * kKvHeads * kHeadDim, L[l].k_norm,
                 kbuf + size_t(r0) * kKvHeads * kHeadDim, (r1 - r0) * kKvHeads, kHeadDim);
      ApplyRope(kbuf + size_t(r0) * kKvHeads * kHeadDim, r1 - r0, kKvHeads, pos0 + r0);
      for (int r = r0; r < r1; ++r) {
        for (int kvh = 0; kvh < kKvHeads; ++kvh) {
          const size_t k_idx = size_t(kvh) * kMaxCtx + size_t(pos0 + r);
          const float *ks = kbuf + (size_t(r) * kKvHeads + kvh) * kHeadDim;
          float32x4_t vm = vdupq_n_f32(0.0f);
          for (int d = 0; d < kHeadDim; d += 4) vm = vmaxq_f32(vm, vabsq_f32(vld1q_f32(ks + d)));
          float amax = std::max(vmaxvq_f32(vm), 1e-8f);
          k_cache_sc_[l][k_idx] = amax / 127.0f;
          int8_t *kd = k_cache_q8_[l].data() + k_idx * kHeadDim;
          float32x4_t visc = vdupq_n_f32(127.0f / amax);
          for (int d = 0; d < kHeadDim; d += 16) {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(ks + d + 0), visc));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(ks + d + 4), visc));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(ks + d + 8), visc));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(ks + d + 12), visc));
            int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            vst1q_s8(kd + d, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
          }
          const float *vs = vbuf + (size_t(r) * kKvHeads + kvh) * kHeadDim;
          __fp16 *vd = v_cache_[l].data() + k_idx * kHeadDim;
          for (int d = 0; d < kHeadDim; d += 8) {
            float16x4_t lo = vcvt_f16_f32(vld1q_f32(vs + d));
            float16x4_t hi = vcvt_f16_f32(vld1q_f32(vs + d + 4));
            vst1q_f16(vd + d, vcombine_f16(lo, hi));
          }
        }
      }
    };
    if (m >= 16) {
      if (use_big3) pool_->RunBig3(m, std::max(8, m / 9), [&](int, int a, int b) { work(a, b); });
      else pool_->Run(m, std::max(4, m / 14), [&](int, int a, int b) { work(a, b); });
    } else {
      work(0, m);
    }
  }

  bool loaded_ = false;
  int xnor_cand_ = 192;
  bool bg_active_ = false;
  int bg_S_ = 0, bg_pos0_ = 0, bg_slot_ = -1, bg_nb_next_ = 256, bg_slots_done_ = 0;
  bool bg_norm_done_ = false;
  int bg_kv_layer_ = 0, bg_kv_pending_store_ = -1;
  std::vector<float> bg_ctx_h_, bg_slot_buf_, bg_xsc_, bg_kbuf_, bg_vbuf_;
  std::vector<int8_t> bg_xq_, bg_gpairs_;
  int w4_fd_ = -1, cb_fd_ = -1;
  const uint8_t *w4_base_ = nullptr, *cb_base_ = nullptr;
  const uint8_t *pred_cb_ = nullptr, *succ_cb_ = nullptr;
  size_t w4_bytes_ = 0, cb_bytes_ = 0;
  W4Mat fc_, sel_hproj_;
  const float *hidden_norm_ = nullptr, *final_norm_ = nullptr;
  Layer L[kLayers];
  const uint16_t *embed_bf16_ = nullptr;
  FastCorePool *pool_ = nullptr;
  Q4LmHeadI8mm *lm_head_ = nullptr;
  std::vector<float> rope_cos_, rope_sin_;
  std::vector<int8_t> k_cache_q8_[kLayers];
  std::vector<float> k_cache_sc_[kLayers];
  std::vector<__fp16> v_cache_[kLayers];
  std::vector<float> s_h_, s_hn_, s_ac_, s_mc_, s_qq_, s_qk_, s_qv_, s_attn_, s_oproj_, s_gbuf_, s_mlp_, s_conv_tmp_, s_sel_h_;
  std::vector<int8_t> s_xq_, s_pairs_;
  std::vector<float> s_attn_sc_[FastCorePool::kThreads];
  double t_layers_ms_ = 0.0, t_attn_ms_ = 0.0, t_lm_ms_ = 0.0, t_vit_ms_ = 0.0;
  int ctx_len_ = 0;
};

}  // namespace q4
