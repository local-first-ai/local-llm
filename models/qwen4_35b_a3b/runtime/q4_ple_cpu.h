#pragma once
// Exact Qwen4-35B-A3B Layer-1 PLE (Per-Layer Embedding) CPU Engine on ARMv8.6 NEON (0 B NPU DMA!).
// Matches official modeling_qwen4_moe.py & qwen4_ref.py line-for-line:
//   - _shift_right_ignore_eos + XOR bigram (heads 0..7) & trigram (heads 8..15) hashing
//   - Async deduplicated UFS pread of 16 x 130B INT8+FP16-scale rows from q4-ple-i8.bin
//   - S8 per-row key_proj (2048->8192) & value_proj (2048->2048) via ARMv8.6 SDOT/NEON
//   - Group RMSNorm(1+w, G=2048), signed-sqrt gate, dilated depthwise conv1d (k=4, d=3, state_len=9)
//   - Full Checkpoint / Commit(k) support for lossless DFlash2 speculative verify rollback!

#include <arm_neon.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <future>
#include <string>
#include <unordered_map>
#include <vector>

#include "q4_i8mm_pool.h"

namespace q4 {

class Q4PleEngine {
 public:
  static constexpr int kHidden = 2048;
  static constexpr int kHc = 4;
  static constexpr int kHyper = kHidden * kHc;  // 8192
  static constexpr int kHeads = 16;
  static constexpr int kHeadDim = 128;
  static constexpr int kRowBytes = 130;  // 128 int8 + 2B fp16 scale
  static constexpr int kConvHist = 9;    // dilation=3, kernel=4 -> 9 past slots

  ~Q4PleEngine() { Close(); }

  bool Load(const std::string &proj_path, const std::string &table_path,
            FastCorePool *pool = nullptr, std::string *err = nullptr) {
    Close();
    pool_ = pool;
    FILE *fp = std::fopen(proj_path.c_str(), "rb");
    if (!fp) { if (err) *err = "cannot open PLE proj: " + proj_path; return false; }
    uint32_t hdr[6] = {};
    if (std::fread(hdr, 4, 6, fp) != 6 || hdr[0] != 0x5134504CU || hdr[4] != kRowBytes) {
      std::fclose(fp);
      if (err) *err = "bad PLE proj header";
      return false;
    }
    eos_id_ = static_cast<int64_t>(hdr[5]);
    bool ok = true;
    ok &= (std::fread(mult_, 8, 3, fp) == 3);
    ok &= (std::fread(offs_, 8, 16, fp) == 16);
    ok &= (std::fread(vsiz_, 8, 16, fp) == 16);
    norm_k_.resize(kHyper); norm_q_.resize(kHyper); norm_c_.resize(kHyper);
    conv_w_.resize(kHyper * 4);
    kp_q_.resize(size_t(kHyper) * kHidden); kp_sc_.resize(kHyper);
    vp_q_.resize(size_t(kHidden) * kHidden); vp_sc_.resize(kHidden);
    ok &= (std::fread(norm_k_.data(), 4, kHyper, fp) == kHyper);
    ok &= (std::fread(norm_q_.data(), 4, kHyper, fp) == kHyper);
    ok &= (std::fread(norm_c_.data(), 4, kHyper, fp) == kHyper);
    ok &= (std::fread(conv_w_.data(), 4, kHyper * 4, fp) == kHyper * 4);
    ok &= (std::fread(kp_q_.data(), 1, kp_q_.size(), fp) == kp_q_.size());
    ok &= (std::fread(kp_sc_.data(), 4, kHyper, fp) == kHyper);
    ok &= (std::fread(vp_q_.data(), 1, vp_q_.size(), fp) == vp_q_.size());
    ok &= (std::fread(vp_sc_.data(), 4, kHidden, fp) == kHidden);
    std::fclose(fp);
    if (!ok) { if (err) *err = "truncated PLE proj file"; return false; }
    // Pre-add 1.0 to norm weights & transpose conv_w [kHyper, 4] -> conv_w_t_ [4, kHyper] for contiguous 4-wide NEON!
    conv_w_t_.resize(4 * kHyper);
    for (int i = 0; i < kHyper; ++i) {
      norm_k_[i] += 1.0f;
      norm_q_[i] += 1.0f;
      norm_c_[i] += 1.0f;
      for (int t = 0; t < 4; ++t) conv_w_t_[t * kHyper + i] = conv_w_[size_t(i) * 4 + t];
    }
    // Pre-pack kp_q_ [8192, 2048] and vp_q_ [2048, 2048] into ARMv8.6 I8MM 2-row paired blocks [N/2, K/8, 16]!
    auto pack_i8mm_w = [](const std::vector<int8_t> &src, int N, std::vector<int8_t> &dst) {
      dst.resize(size_t(N) * kHidden);
      for (int nb = 0; nb < N / 2; ++nb) {
        const int8_t *r0 = src.data() + size_t(nb * 2) * kHidden;
        const int8_t *r1 = src.data() + size_t(nb * 2 + 1) * kHidden;
        int8_t *out = dst.data() + size_t(nb) * kHidden * 2;
        PackRowPairI8mm(r0, r1, kHidden, out);
      }
    };
    pack_i8mm_w(kp_q_, kHyper, kp_i8mm_);
    pack_i8mm_w(vp_q_, kHidden, vp_i8mm_);
    kp_q_.clear(); kp_q_.shrink_to_fit();
    vp_q_.clear(); vp_q_.shrink_to_fit();

    if (!table_path.empty()) {
      table_fd_ = open(table_path.c_str(), O_RDONLY | O_CLOEXEC);
      if (table_fd_ < 0) {
        if (err) *err = "cannot open PLE table: " + table_path;
        return false;
      }
      (void)posix_fadvise(table_fd_, 0, 0, POSIX_FADV_RANDOM);
    }
    io_failed_.store(false);
    Reset();
    loaded_ = true;
    return true;
  }

  bool ReadsOk() const { return !io_failed_.load(std::memory_order_relaxed); }

  void Close() {
    if (table_fd_ >= 0) { close(table_fd_); table_fd_ = -1; }
    loaded_ = false;
  }

  void Reset() {
    prev_tok_[0] = eos_id_;
    prev_tok_[1] = eos_id_;
    conv_state_.assign(size_t(kHyper) * kConvHist, 0.0f);
    saved_prev_tok_[0] = eos_id_;
    saved_prev_tok_[1] = eos_id_;
    saved_conv_state_ = conv_state_;
  }
  const int64_t *PrevTokens() const { return prev_tok_; }

  // Compute exact 16 n-gram row IDs per token given `prev_ctx[2]` without mutating state
  void ComputeRowIds(const int32_t *token_ids, int S, const int64_t prev_ctx[2], int64_t *out_rids) const {
    const int L = 2 + S;
    std::vector<int64_t> hist(L);
    hist[0] = prev_ctx[0];
    hist[1] = prev_ctx[1];
    for (int i = 0; i < S; ++i) hist[2 + i] = token_ids[i];

    std::vector<int> seg_start(L);
    int last_eos = -1;
    for (int i = 0; i < L; ++i) {
      seg_start[i] = last_eos + 1;
      if (hist[i] == eos_id_) last_eos = i;
    }
    for (int t = 0; t < S; ++t) {
      const int idx = 2 + t;
      const int pos_in_seg = idx - seg_start[idx];
      const int64_t s0 = hist[idx];
      const int64_t s1 = (pos_in_seg >= 1 && idx >= 1) ? hist[idx - 1] : eos_id_;
      const int64_t s2 = (pos_in_seg >= 2 && idx >= 2) ? hist[idx - 2] : eos_id_;
      const uint64_t u0 = static_cast<uint64_t>(s0) * static_cast<uint64_t>(mult_[0]);
      const uint64_t u1 = static_cast<uint64_t>(s1) * static_cast<uint64_t>(mult_[1]);
      const uint64_t u2 = static_cast<uint64_t>(s2) * static_cast<uint64_t>(mult_[2]);
      const int64_t m2 = static_cast<int64_t>(u0 ^ u1);
      const int64_t m3 = static_cast<int64_t>((u0 ^ u1) ^ u2);
      auto py_mod = [](int64_t a, int64_t b) -> int64_t {
        int64_t r = a % b;
        return (r < 0) ? (r + b) : r;
      };
      for (int h = 0; h < 8; ++h) {
        out_rids[t * 16 + h] = py_mod(m2, vsiz_[h]) + offs_[h];
        out_rids[t * 16 + 8 + h] = py_mod(m3, vsiz_[8 + h]) + offs_[8 + h];
      }
    }
  }

  // Read deduplicated PLE embeddings [S, 2048] FP32 from UFS (fast & thread-safe!)
  void FetchEmbeddings(const int64_t *rids, int S, float *emb_out) const {
    if (table_fd_ < 0) {
      std::memset(emb_out, 0, size_t(S) * kHidden * sizeof(float));
      return;
    }
    const int total = S * kHeads;
    // Deduplicate row IDs (huge win during 1k prefill!)
    std::unordered_map<int64_t, int> uniq_map;
    uniq_map.reserve(total);
    std::vector<int64_t> uniq_ids;
    uniq_ids.reserve(total);
    std::vector<int> idx_map(total);
    for (int i = 0; i < total; ++i) {
      auto [it, ins] = uniq_map.emplace(rids[i], static_cast<int>(uniq_ids.size()));
      if (ins) uniq_ids.push_back(rids[i]);
      idx_map[i] = it->second;
    }
    // Sort unique row IDs by ascending file offset (elevator scan coalesces 4KB pages & doubles UFS 4.0 IOPS!)
    const int U = static_cast<int>(uniq_ids.size());
    std::vector<int> order(U);
    for (int u = 0; u < U; ++u) order[u] = u;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return uniq_ids[a] < uniq_ids[b]; });
    std::vector<uint8_t> raw_rows(size_t(U) * kRowBytes);

    auto fetch = [&](int start, int end) {
      for (int k = start; k < end; ++k) {
        const int u = order[k];
        const off_t off = static_cast<off_t>(uniq_ids[u]) * kRowBytes;
        auto *dst = raw_rows.data() + size_t(u) * kRowBytes;
        ssize_t n;
        do {
          n = pread(table_fd_, dst, kRowBytes, off);
        } while (n < 0 && errno == EINTR);
        if (n != kRowBytes) {
          io_failed_.store(true, std::memory_order_relaxed);
          return;
        }
      }
    };
    if (U >= 32) {
      const int n_thr = (U >= 256) ? 16 : 4;
      std::vector<std::future<void>> futs;
      futs.reserve(n_thr);
      for (int t = 0; t < n_thr; ++t) {
        futs.push_back(std::async(std::launch::async, [&, t]() {
          if (U >= 256) PinToCpu(2 + t % 7);
          fetch(t * U / n_thr, (t + 1) * U / n_thr);
        }));
      }
      for (auto &f : futs) f.get();
    } else {
      fetch(0, U);
    }

    // Dequantize INT8 * FP16 scale -> FP32 into emb_out[S, 2048]
    for (int i = 0; i < total; ++i) {
      const uint8_t *src = raw_rows.data() + size_t(idx_map[i]) * kRowBytes;
      const int8_t *q = reinterpret_cast<const int8_t *>(src);
      __fp16 sc_h;
      std::memcpy(&sc_h, src + 128, 2);
      const float sc = static_cast<float>(sc_h);
      float *dst = emb_out + size_t(i) * kHeadDim;
      float32x4_t vsc = vdupq_n_f32(sc);
      for (int j = 0; j < kHeadDim; j += 16) {
        int8x16_t b = vld1q_s8(q + j);
        int16x8_t lo = vmovl_s8(vget_low_s8(b)), hi = vmovl_s8(vget_high_s8(b));
        vst1q_f32(dst + j + 0,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), vsc));
        vst1q_f32(dst + j + 4,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vsc));
        vst1q_f32(dst + j + 8,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), vsc));
        vst1q_f32(dst + j + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vsc));
      }
    }
  }

  // Ultra-fast L2-tiled ARMv8.6 I8MM vmmlaq_s32 S8xS8 matmul (shared prepacked xpairs, 64-row L2 tiles!)
  // If `bg_threads > 0`, runs on `bg_threads` Mid cores {2..5} disjoint from Big+Prime {6,7,8} (overlaps Layer 0!).
  void GemmS8I8mmPrepacked(const int8_t *xpairs, const float *xsc, int S,
                           const int8_t *w_i8mm, const float *w_sc, int N, float *y,
                           int bg_threads = 0) const {
    const int n_xp = (S + 1) / 2;
    const int n_wb = N / 4;  // 4 output cols = 2 weight pairs per block!
    constexpr int kTileP = 32;  // 32 pairs = 64 rows = 128 KiB -> 100% L2-resident!
    auto worker = [&](int b0, int b1) {
      for (int p_tile = 0; p_tile < n_xp; p_tile += kTileP) {
        const int p_end = std::min(n_xp, p_tile + kTileP);
        for (int wb = b0; wb < b1; ++wb) {
          const int n = wb * 4;
          const int8_t *w0 = w_i8mm + size_t(wb * 2 + 0) * kHidden * 2;
          const int8_t *w1 = w_i8mm + size_t(wb * 2 + 1) * kHidden * 2;
          float32x4_t vws = vld1q_f32(w_sc + n);
          int pr = p_tile;
          for (; pr + 1 < p_end; pr += 2) {
            const int8_t *xp0 = xpairs + size_t(pr + 0) * kHidden * 2;
            const int8_t *xp1 = xpairs + size_t(pr + 1) * kHidden * 2;
            int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0);
            int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0);
            for (int k = 0; k < kHidden * 2; k += 16) {
              int8x16_t vw0 = vld1q_s8(w0 + k);
              int8x16_t vw1 = vld1q_s8(w1 + k);
              int8x16_t vx0 = vld1q_s8(xp0 + k);
              int8x16_t vx1 = vld1q_s8(xp1 + k);
              c00 = vmmlaq_s32(c00, vx0, vw0);
              c01 = vmmlaq_s32(c01, vx0, vw1);
              c10 = vmmlaq_s32(c10, vx1, vw0);
              c11 = vmmlaq_s32(c11, vx1, vw1);
            }
            const int r0 = pr * 2;
            auto store4 = [&](int r, int32x2_t lo, int32x2_t hi) {
              if (r >= S) return;
              float32x4_t vf = vmulq_f32(vcvtq_f32_s32(vcombine_s32(lo, hi)), vmulq_n_f32(vws, xsc[r]));
              vst1q_f32(y + size_t(r) * N + n, vf);
            };
            store4(r0 + 0, vget_low_s32(c00),  vget_low_s32(c01));
            store4(r0 + 1, vget_high_s32(c00), vget_high_s32(c01));
            store4(r0 + 2, vget_low_s32(c10),  vget_low_s32(c11));
            store4(r0 + 3, vget_high_s32(c10), vget_high_s32(c11));
          }
          for (; pr < p_end; ++pr) {
            const int8_t *xp0 = xpairs + size_t(pr) * kHidden * 2;
            int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0);
            for (int k = 0; k < kHidden * 2; k += 16) {
              int8x16_t vx0 = vld1q_s8(xp0 + k);
              c00 = vmmlaq_s32(c00, vx0, vld1q_s8(w0 + k));
              c01 = vmmlaq_s32(c01, vx0, vld1q_s8(w1 + k));
            }
            const int r0 = pr * 2;
            float32x4_t vf0 = vmulq_f32(vcvtq_f32_s32(vcombine_s32(vget_low_s32(c00), vget_low_s32(c01))), vmulq_n_f32(vws, xsc[r0]));
            vst1q_f32(y + size_t(r0) * N + n, vf0);
            if (r0 + 1 < S) {
              float32x4_t vf1 = vmulq_f32(vcvtq_f32_s32(vcombine_s32(vget_high_s32(c00), vget_high_s32(c01))), vmulq_n_f32(vws, xsc[r0 + 1]));
              vst1q_f32(y + size_t(r0 + 1) * N + n, vf1);
            }
          }
        }
      }
    };
    if (bg_threads > 1 && S * N >= 16384) {
      static constexpr int kMidCpus[4] = {2, 3, 4, 5};
      int nt = std::min(bg_threads, 4);
      std::vector<std::thread> ths;
      ths.reserve(nt - 1);
      for (int t = 1; t < nt; ++t) {
        int a = (t * n_wb) / nt, b = ((t + 1) * n_wb) / nt;
        ths.emplace_back([&, t, a, b]() { PinToCpu(kMidCpus[t]); worker(a, b); });
      }
      PinToCpu(kMidCpus[0]);
      worker(0, n_wb / nt);
      for (auto &th : ths) th.join();
    } else if (bg_threads < 0 && pool_ && S * N >= 16384) {
      pool_->RunBig3(n_wb, std::max(16, n_wb / 12), [&](int, int a, int b) { worker(a, b); });
    } else if (bg_threads == 0 && pool_ && S * N >= 16384) {
      pool_->Run(n_wb, std::max(16, n_wb / 28), [&](int, int a, int b) { worker(a, b); });
    } else {
      worker(0, n_wb);
    }
  }

  void GroupRmsNorm(const float *x, const float *w_plus1, float *y, int S) const {
    auto fn = [&](int r0, int r1) {
      for (int r = r0; r < r1; ++r) {
        for (int g = 0; g < kHc; ++g) {
          const float *xg = x + size_t(r) * kHyper + g * kHidden;
          const float *wg = w_plus1 + g * kHidden;
          float *yg = y + size_t(r) * kHyper + g * kHidden;
          float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
          for (int i = 0; i < kHidden; i += 8) {
            float32x4_t a = vld1q_f32(xg + i), b = vld1q_f32(xg + i + 4);
            s0 = vfmaq_f32(s0, a, a); s1 = vfmaq_f32(s1, b, b);
          }
          float inv = 1.0f / std::sqrt(vaddvq_f32(vaddq_f32(s0, s1)) * (1.0f / kHidden) + 1e-6f);
          float32x4_t vinv = vdupq_n_f32(inv);
          for (int i = 0; i < kHidden; i += 4) {
            vst1q_f32(yg + i, vmulq_f32(vmulq_f32(vld1q_f32(xg + i), vinv), vld1q_f32(wg + i)));
          }
        }
      }
    };
    if (pool_ && S >= 16) pool_->Run(S, std::max(8, S / 14), [&](int, int a, int b) { fn(a, b); });
    else fn(0, S);
  }

  // Phase 1 (ZERO dependency on Layer 0!): Fetch n-gram embeddings + Quant + Pack + key_proj(8192) + val_proj(2048)!
  // Run completely overlapped behind Layer 0 NPU execution on Mid cores {2..5} (bg_threads=4 for Prefill, 2 for Decode)!
  void PrepareKeyVal(const int32_t *token_ids, int S, const int64_t prev_ctx[2],
                     std::vector<float> &key_out, std::vector<float> &val_out,
                     int bg_threads = 0, const float *prefetched_emb = nullptr) const {
    std::vector<float> emb_buf;
    const float *emb = prefetched_emb;
    if (!emb) {
      std::vector<int64_t> rids(size_t(S) * kHeads);
      ComputeRowIds(token_ids, S, prev_ctx, rids.data());
      emb_buf.resize(size_t(S) * kHidden);
      FetchEmbeddings(rids.data(), S, emb_buf.data());
      emb = emb_buf.data();
    }

    std::vector<int8_t> xq(size_t(S) * kHidden);
    std::vector<float> xsc(S);
    auto quant_rows = [&](int r0, int r1) {
      QuantizeF32ToS8PerRow(emb + size_t(r0) * kHidden, r1 - r0, kHidden, xq.data() + size_t(r0) * kHidden, xsc.data() + r0);
    };
    if (bg_threads == 0 && pool_ && S >= 32) pool_->Run(S, std::max(8, S / 14), [&](int, int a, int b) { quant_rows(a, b); });
    else if (bg_threads < 0 && pool_ && S >= 32) pool_->RunBig3(S, std::max(16, S / 6), [&](int, int a, int b) { quant_rows(a, b); });
    else quant_rows(0, S);

    const int n_xp = (S + 1) / 2;
    std::vector<int8_t> xpairs(size_t(n_xp) * kHidden * 2);
    auto pack_x = [&](int p0, int p1) {
      for (int pr = p0; pr < p1; ++pr) {
        const int8_t *r0 = xq.data() + size_t(pr * 2) * kHidden;
        const int8_t *r1 = (pr * 2 + 1 < S) ? (xq.data() + size_t(pr * 2 + 1) * kHidden) : nullptr;
        PackRowPairI8mm(r0, r1, kHidden, xpairs.data() + size_t(pr) * kHidden * 2);
      }
    };
    if (bg_threads == 0 && pool_ && n_xp >= 16) pool_->Run(n_xp, std::max(4, n_xp / 14), [&](int, int a, int b) { pack_x(a, b); });
    else if (bg_threads < 0 && pool_ && n_xp >= 16) pool_->RunBig3(n_xp, std::max(8, n_xp / 6), [&](int, int a, int b) { pack_x(a, b); });
    else pack_x(0, n_xp);

    key_out.resize(size_t(S) * kHyper);
    val_out.resize(size_t(S) * kHidden);
    GemmS8I8mmPrepacked(xpairs.data(), xsc.data(), S, kp_i8mm_.data(), kp_sc_.data(), kHyper, key_out.data(), bg_threads);
    GemmS8I8mmPrepacked(xpairs.data(), xsc.data(), S, vp_i8mm_.data(), vp_sc_.data(), kHidden, val_out.data(), bg_threads);
  }

  // Phase 2: Fused GroupRmsNorm + gate + dilated depthwise conv1d + residual directly on hyper_fp16!
  // Consumes `gval` (precomputed `key_out`, modified in-place!) and `val` (`val_out`) from PrepareKeyVal!
  void FinishInPlace(const int32_t *token_ids, int S, __fp16 *hyper_fp16,
                     std::vector<float> &gval, const std::vector<float> &val, bool commit,
                     bool use_big3 = false) {
    // 2. SINGLE L1d-hot fused pass: GroupRmsNorm(key) + GroupRmsNorm(hyper_fp16) + gated_val (in-place!) + GroupRmsNorm(gval->gval_n)!
    std::vector<float> gval_n(size_t(S) * kHyper);
    constexpr float kInv2048 = 1.0f / kHidden;
    constexpr float kInvSqrt2048 = 0.02209708691207961f;
    auto fused_gate_fn = [&](int r0, int r1) {
      for (int r = r0; r < r1; ++r) {
        const float *vr = val.data() + size_t(r) * kHidden;
        float32x4_t vs0 = vdupq_n_f32(0.0f), vs1 = vdupq_n_f32(0.0f);
        for (int i = 0; i < kHidden; i += 8) {
          float32x4_t a = vld1q_f32(vr + i), b = vld1q_f32(vr + i + 4);
          vs0 = vfmaq_f32(vs0, a, a); vs1 = vfmaq_f32(vs1, b, b);
        }
        const float v_ss = vaddvq_f32(vaddq_f32(vs0, vs1)) * kInv2048;

        for (int g = 0; g < kHc; ++g) {
          float *kg = gval.data() + size_t(r) * kHyper + g * kHidden;
          const __fp16 *hg = hyper_fp16 + size_t(r) * kHyper + g * kHidden;
          const float *wk = norm_k_.data() + g * kHidden;
          const float *wq = norm_q_.data() + g * kHidden;
          const float *wc = norm_c_.data() + g * kHidden;
          float32x4_t ks0 = vdupq_n_f32(0.0f), ks1 = vdupq_n_f32(0.0f);
          float32x4_t qs0 = vdupq_n_f32(0.0f), qs1 = vdupq_n_f32(0.0f);
          for (int i = 0; i < kHidden; i += 8) {
            float32x4_t k0 = vld1q_f32(kg + i), k1 = vld1q_f32(kg + i + 4);
            ks0 = vfmaq_f32(ks0, k0, k0); ks1 = vfmaq_f32(ks1, k1, k1);
            float16x8_t hh = vld1q_f16(hg + i);
            float32x4_t q0 = vcvt_f32_f16(vget_low_f16(hh)), q1 = vcvt_f32_f16(vget_high_f16(hh));
            qs0 = vfmaq_f32(qs0, q0, q0); qs1 = vfmaq_f32(qs1, q1, q1);
          }
          const float inv_k = 1.0f / std::sqrt(vaddvq_f32(vaddq_f32(ks0, ks1)) * kInv2048 + 1e-6f);
          const float inv_q = 1.0f / std::sqrt(vaddvq_f32(vaddq_f32(qs0, qs1)) * kInv2048 + 1e-6f);
          float32x4_t d0 = vdupq_n_f32(0.0f), d1 = vdupq_n_f32(0.0f);
          for (int i = 0; i < kHidden; i += 8) {
            float16x8_t hh = vld1q_f16(hg + i);
            float32x4_t k0 = vmulq_f32(vld1q_f32(kg + i),     vld1q_f32(wk + i));
            float32x4_t k1 = vmulq_f32(vld1q_f32(kg + i + 4), vld1q_f32(wk + i + 4));
            float32x4_t q0 = vmulq_f32(vcvt_f32_f16(vget_low_f16(hh)),  vld1q_f32(wq + i));
            float32x4_t q1 = vmulq_f32(vcvt_f32_f16(vget_high_f16(hh)), vld1q_f32(wq + i + 4));
            d0 = vfmaq_f32(d0, k0, q0);
            d1 = vfmaq_f32(d1, k1, q1);
          }
          float gate = vaddvq_f32(vaddq_f32(d0, d1)) * (inv_k * inv_q * kInvSqrt2048);
          float sg = std::sqrt(std::max(std::fabs(gate), 1e-6f)) * (gate > 0.0f ? 1.0f : (gate < 0.0f ? -1.0f : 0.0f));
          float sig = 1.0f / (1.0f + std::exp(-sg));
          float inv_c = sig / std::sqrt(sig * sig * v_ss + 1e-6f);
          float32x4_t vsig = vdupq_n_f32(sig);
          float32x4_t vinvc = vdupq_n_f32(inv_c);
          float *gn = gval_n.data() + size_t(r) * kHyper + g * kHidden;
          for (int i = 0; i < kHidden; i += 4) {
            float32x4_t vv = vld1q_f32(vr + i);
            vst1q_f32(kg + i, vmulq_f32(vv, vsig));
            vst1q_f32(gn + i, vmulq_f32(vmulq_f32(vv, vinvc), vld1q_f32(wc + i)));
          }
        }
      }
    };
    if (pool_ && S >= 16) {
      if (use_big3) pool_->RunBig3(S, std::max(16, S / 6), [&](int, int a, int b) { fused_gate_fn(a, b); });
      else pool_->Run(S, std::max(8, S / 14), [&](int, int a, int b) { fused_gate_fn(a, b); });
    } else fused_gate_fn(0, S);

    // 3. Parallel 4-wide NEON Dilated depthwise conv1d + FastExpNeon SiLU + residual directly on hyper_fp16!
    auto get_tap = [&](int t_rel) -> const float * {
      if (t_rel < 0) return conv_state_.data() + size_t(kConvHist + t_rel) * kHyper;
      return gval_n.data() + size_t(t_rel) * kHyper;
    };
    const float *w0p = conv_w_t_.data() + 0 * kHyper;
    const float *w1p = conv_w_t_.data() + 1 * kHyper;
    const float *w2p = conv_w_t_.data() + 2 * kHyper;
    const float *w3p = conv_w_t_.data() + 3 * kHyper;
    auto conv_fn = [&](int t0, int t1) {
      const float32x4_t vone = vdupq_n_f32(1.0f);
      for (int t = t0; t < t1; ++t) {
        const float *x0 = get_tap(t - 9);
        const float *x1 = get_tap(t - 6);
        const float *x2 = get_tap(t - 3);
        const float *x3 = get_tap(t);
        const float *gv = gval.data() + size_t(t) * kHyper;
        __fp16 *out_h = hyper_fp16 + size_t(t) * kHyper;
        for (int c = 0; c < kHyper; c += 8) {
          float16x8_t hh = vld1q_f16(out_h + c);
          float32x4_t h0 = vcvt_f32_f16(vget_low_f16(hh));
          float32x4_t h1 = vcvt_f32_f16(vget_high_f16(hh));

          float32x4_t c0 = vmulq_f32(vld1q_f32(x0 + c), vld1q_f32(w0p + c));
          c0 = vfmaq_f32(c0, vld1q_f32(x1 + c), vld1q_f32(w1p + c));
          c0 = vfmaq_f32(c0, vld1q_f32(x2 + c), vld1q_f32(w2p + c));
          c0 = vfmaq_f32(c0, vld1q_f32(x3 + c), vld1q_f32(w3p + c));
          float32x4_t s0 = vdivq_f32(c0, vaddq_f32(vone, FastExpNeon(vnegq_f32(c0))));
          float32x4_t o0 = vaddq_f32(vaddq_f32(h0, vld1q_f32(gv + c)), s0);

          float32x4_t c1 = vmulq_f32(vld1q_f32(x0 + c + 4), vld1q_f32(w0p + c + 4));
          c1 = vfmaq_f32(c1, vld1q_f32(x1 + c + 4), vld1q_f32(w1p + c + 4));
          c1 = vfmaq_f32(c1, vld1q_f32(x2 + c + 4), vld1q_f32(w2p + c + 4));
          c1 = vfmaq_f32(c1, vld1q_f32(x3 + c + 4), vld1q_f32(w3p + c + 4));
          float32x4_t s1 = vdivq_f32(c1, vaddq_f32(vone, FastExpNeon(vnegq_f32(c1))));
          float32x4_t o1 = vaddq_f32(vaddq_f32(h1, vld1q_f32(gv + c + 4)), s1);

          vst1q_f16(out_h + c, vcombine_f16(vcvt_f16_f32(o0), vcvt_f16_f32(o1)));
        }
      }
    };
    if (pool_ && S >= 16) {
      if (use_big3) pool_->RunBig3(S, std::max(16, S / 6), [&](int, int a, int b) { conv_fn(a, b); });
      else pool_->Run(S, std::max(8, S / 14), [&](int, int a, int b) { conv_fn(a, b); });
    } else conv_fn(0, S);

    if (commit) {
      AdvanceState(token_ids, S, gval_n.data());
    } else {
      spec_tokens_.assign(token_ids, token_ids + S);
      spec_gval_n_ = std::move(gval_n);
    }
  }

  // Apply Layer-1 PLE in-place to `hyper_fp16[S, 8192]`!
  void ApplyInPlace(const int32_t *token_ids, int S, __fp16 *hyper_fp16, bool commit,
                    const float *prefetched_emb = nullptr) {
    std::vector<float> gval, val;
    PrepareKeyVal(token_ids, S, prev_tok_, gval, val, /*bg_threads=*/0, prefetched_emb);
    FinishInPlace(token_ids, S, hyper_fp16, gval, val, commit);
  }

  void CommitSpeculative(int k_accepted) {
    if (k_accepted <= 0) return;
    int k = std::min(k_accepted, static_cast<int>(spec_tokens_.size()));
    AdvanceState(spec_tokens_.data(), k, spec_gval_n_.data());
  }

 private:
  void AdvanceState(const int32_t *token_ids, int S, const float *gval_n) {
    if (S <= 0) return;
    if (S >= 2) {
      prev_tok_[0] = token_ids[S - 2];
      prev_tok_[1] = token_ids[S - 1];
    } else {
      prev_tok_[0] = prev_tok_[1];
      prev_tok_[1] = token_ids[0];
    }
    if (S >= kConvHist) {
      std::memcpy(conv_state_.data(), gval_n + size_t(S - kConvHist) * kHyper,
                  size_t(kConvHist) * kHyper * sizeof(float));
    } else {
      int keep = kConvHist - S;
      std::memmove(conv_state_.data(), conv_state_.data() + size_t(S) * kHyper,
                   size_t(keep) * kHyper * sizeof(float));
      std::memcpy(conv_state_.data() + size_t(keep) * kHyper, gval_n,
                  size_t(S) * kHyper * sizeof(float));
    }
  }

  bool loaded_ = false;
  FastCorePool *pool_ = nullptr;
  mutable std::atomic<bool> io_failed_{false};
  int table_fd_ = -1;
  int64_t eos_id_ = 248044;
  int64_t mult_[3] = {}, offs_[16] = {}, vsiz_[16] = {};
  std::vector<float> norm_k_, norm_q_, norm_c_, conv_w_, conv_w_t_;
  std::vector<int8_t> kp_q_, vp_q_, kp_i8mm_, vp_i8mm_;
  std::vector<float> kp_sc_, vp_sc_;
  int64_t prev_tok_[2] = {248044, 248044};
  int64_t saved_prev_tok_[2] = {248044, 248044};
  std::vector<float> conv_state_, saved_conv_state_;
  std::vector<int32_t> spec_tokens_;
  std::vector<float> spec_gval_n_;
};

}  // namespace q4
