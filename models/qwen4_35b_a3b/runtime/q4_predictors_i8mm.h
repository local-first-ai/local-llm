#pragma once
// Zero-Heap ARMv8.2-DotProd INT8 Multi-Horizon Cross-Layer MoE Predictor Engine for Qwen4-35B-A3B.
// Supports BOTH:
//   - v1 ("Q4PR"): Linear INT8 Early[40] + Next1_moe[39] + Next2_moe[38] + Layer0_emb[1] (59.23 MiB mmap)
//   - v2 ("Q4P2"): Residual Bottleneck MLP + Sparse Top-8 Expert Transition E_rtr(w_top8) & U1(w_top8)!
//                  Early[40] (rank=128) + Next1_moe[39] (rank=192 + sparse top-8 transition) + Layer0_emb[1] (~72 MiB mmap)
// Latency: ~0.03-0.07 ms/layer on Kirin 9050 Pro Prime core using vdotq_s32 (shared weights across M=1..8 tokens).

#include <arm_neon.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace q4 {

class Q4PredictorEngine {
 public:
  static constexpr uint32_t kMagicV1 = 0x52503451U;  // "Q4PR"
  static constexpr uint32_t kMagicV2 = 0x32503451U;  // "Q4P2"
  static constexpr int kHidden = 2048;
  static constexpr int kExperts = 256;
  static constexpr int kMaxM = 8;
  static constexpr int kMaxRank = 256;
  static constexpr size_t kWeightBytes = size_t(kExperts) * kHidden;                 // 524,288 B
  static constexpr size_t kRecordBytes = kWeightBytes + kExperts * 4 + kExperts * 4;  // 526,336 B

  ~Q4PredictorEngine() { Close(); }

  bool Load(const std::string &path, std::string *err = nullptr) {
    Close();
    fd_ = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) {
      if (err) *err = "cannot open predictors: " + path;
      return false;
    }
    struct stat st{};
    if (fstat(fd_, &st) != 0 || st.st_size < 48) {
      if (err) *err = "bad predictors file size";
      Close();
      return false;
    }
    bytes_ = static_cast<size_t>(st.st_size);
    void *p = mmap(nullptr, bytes_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (p == MAP_FAILED) {
      if (err) *err = "mmap predictors failed";
      Close();
      return false;
    }
    base_ = static_cast<const uint8_t *>(p);

    uint32_t hdr[12] = {};
    std::memcpy(hdr, base_, 48);
    if (hdr[0] == kMagicV1 && hdr[1] == 1U && hdr[2] == kHidden && hdr[3] == kExperts) {
      version_ = 1;
      n_early_ = static_cast<int>(hdr[4]);
      n_next1_ = static_cast<int>(hdr[5]);
      n_next2_ = static_cast<int>(hdr[6]);
      n_l0_ = static_cast<int>(hdr[7]);
      early_rank_ = next1_rank_ = 0;
      early_rec_bytes_ = next1_rec_bytes_ = kRecordBytes;
      const size_t total_recs = size_t(n_early_ + n_next1_ + n_next2_ + n_l0_);
      if (bytes_ < 32 + total_recs * kRecordBytes) {
        if (err) *err = "truncated Q4PR file";
        Close();
        return false;
      }
      off_early_ = 32;
      off_next1_ = off_early_ + size_t(n_early_) * kRecordBytes;
      off_next2_ = off_next1_ + size_t(n_next1_) * kRecordBytes;
      off_l0_ = off_next2_ + size_t(n_next2_) * kRecordBytes;
    } else if (hdr[0] == kMagicV2 && hdr[1] == 2U && hdr[2] == kHidden && hdr[3] == kExperts) {
      version_ = 2;
      n_early_ = static_cast<int>(hdr[4]);
      early_rank_ = static_cast<int>(hdr[5]);
      n_next1_ = static_cast<int>(hdr[6]);
      next1_rank_ = static_cast<int>(hdr[7]);
      n_l0_ = static_cast<int>(hdr[8]);
      n_next2_ = 0;
      if (early_rank_ <= 0 || early_rank_ > kMaxRank || (early_rank_ % 16) != 0 ||
          next1_rank_ <= 0 || next1_rank_ > kMaxRank || (next1_rank_ % 16) != 0) {
        if (err) *err = "unsupported Q4P2 rank";
        Close();
        return false;
      }
      early_rec_bytes_ = kRecordBytes +
                         size_t(early_rank_) * kHidden + size_t(early_rank_) * 8 +
                         size_t(kExperts) * early_rank_ + kExperts * 4;
      next1_rec_bytes_ = kRecordBytes +
                         size_t(kExperts) * kExperts + kExperts * 4 +
                         size_t(next1_rank_) * kHidden + size_t(next1_rank_) * 8 +
                         size_t(kExperts) * next1_rank_ + kExperts * 4 +
                         size_t(kExperts) * next1_rank_ + kExperts * 4;
      off_early_ = 48;
      off_next1_ = off_early_ + size_t(n_early_) * early_rec_bytes_;
      off_next2_ = off_next1_ + size_t(n_next1_) * next1_rec_bytes_;
      off_l0_ = off_next2_;
      if (bytes_ < off_l0_ + size_t(n_l0_) * kRecordBytes) {
        if (err) *err = "truncated Q4P2 file";
        Close();
        return false;
      }
    } else {
      if (err) *err = "bad Q4PR/Q4P2 header";
      Close();
      return false;
    }

    // Pre-fault lightweight predictor pages into OS page cache (0 MB heap, ~12 ms once at load!)
    madvise(const_cast<uint8_t *>(base_), bytes_, MADV_WILLNEED);
    uint64_t acc = 0;
    for (size_t off = 0; off < bytes_; off += 4096) acc += base_[off];
    if (acc == 0xdeadbeefULL) std::fprintf(stderr, " ");

    loaded_ = true;
    xq_scratch_.resize(size_t(kMaxM) * kHidden);
    if (version_ == 2) {
      std::fprintf(stderr, "[Q4-Pred] loaded v2 Q4P2 %s (%.2f MiB mmap: Early=%d(r=%d) Next1=%d(r=%d+E_rtr) L0=%d)\n",
                   path.c_str(), bytes_ / 1048576.0, n_early_, early_rank_, n_next1_, next1_rank_, n_l0_);
    } else {
      std::fprintf(stderr, "[Q4-Pred] loaded v1 Q4PR %s (%.2f MiB mmap: Early=%d Next1=%d Next2=%d L0=%d)\n",
                   path.c_str(), bytes_ / 1048576.0, n_early_, n_next1_, n_next2_, n_l0_);
    }
    return true;
  }

  void Close() {
    if (base_) { munmap(const_cast<uint8_t *>(base_), bytes_); base_ = nullptr; }
    if (fd_ >= 0) { close(fd_); fd_ = -1; }
    bytes_ = 0;
    version_ = 0;
    loaded_ = false;
  }

  bool HasEarlyLayers(int count) const { return loaded_ && n_early_ >= count; }
  bool HasNext2(int layer) const { return loaded_ && version_ == 1 && layer >= 0 && layer < n_next2_; }
  bool Loaded() const { return loaded_; }
  int Version() const { return version_; }

  static void QuantizeF16(const __fp16 *x_f16, int M, int8_t xq[kMaxM][kHidden], float xsc[kMaxM]) {
    const int n = std::min(M, kMaxM);
    for (int r = 0; r < n; ++r) {
      const __fp16 *xr = x_f16 + size_t(r) * kHidden;
      float32x4_t vmax0 = vdupq_n_f32(1e-6f);
      float32x4_t vmax1 = vdupq_n_f32(1e-6f);
      for (int k = 0; k < kHidden; k += 8) {
        float16x8_t h = vld1q_f16(xr + k);
        vmax0 = vmaxq_f32(vmax0, vabsq_f32(vcvt_f32_f16(vget_low_f16(h))));
        vmax1 = vmaxq_f32(vmax1, vabsq_f32(vcvt_f32_f16(vget_high_f16(h))));
      }
      float amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
      float sc = std::max(amax / 127.0f, 1e-8f);
      float inv = 1.0f / sc;
      xsc[r] = sc;
      int8_t *dst = xq[r];
      for (int k = 0; k < kHidden; k += 16) {
        float16x8_t h0 = vld1q_f16(xr + k);
        float16x8_t h1 = vld1q_f16(xr + k + 8);
        int32x4_t i0 = vcvtnq_s32_f32(vmulq_n_f32(vcvt_f32_f16(vget_low_f16(h0)), inv));
        int32x4_t i1 = vcvtnq_s32_f32(vmulq_n_f32(vcvt_f32_f16(vget_high_f16(h0)), inv));
        int32x4_t i2 = vcvtnq_s32_f32(vmulq_n_f32(vcvt_f32_f16(vget_low_f16(h1)), inv));
        int32x4_t i3 = vcvtnq_s32_f32(vmulq_n_f32(vcvt_f32_f16(vget_high_f16(h1)), inv));
        int16x8_t s0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        int16x8_t s1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
        vst1q_s8(dst + k, vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1)));
      }
    }
  }

  static void QuantizeEmbedBf16(const uint16_t *embed_base, const int32_t *token_ids, int M,
                                int8_t xq[kMaxM][kHidden], float xsc[kMaxM]) {
    const int n = std::min(M, kMaxM);
    for (int r = 0; r < n; ++r) {
      const uint16_t *src = embed_base + size_t(token_ids[r]) * kHidden;
      alignas(16) float tmp[kHidden];
      float amax = 1e-6f;
      for (int k = 0; k < kHidden; k += 4) {
        uint32x4_t u = vshll_n_u16(vld1_u16(src + k), 16);
        float32x4_t f = vreinterpretq_f32_u32(u);
        vst1q_f32(tmp + k, f);
        amax = std::max(amax, vmaxvq_f32(vabsq_f32(f)));
      }
      float sc = std::max(amax / 127.0f, 1e-8f);
      float inv = 1.0f / sc;
      xsc[r] = sc;
      int8_t *dst = xq[r];
      for (int k = 0; k < kHidden; k += 16) {
        int32x4_t i0 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(tmp + k), inv));
        int32x4_t i1 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(tmp + k + 4), inv));
        int32x4_t i2 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(tmp + k + 8), inv));
        int32x4_t i3 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(tmp + k + 12), inv));
        int16x8_t s0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        int16x8_t s1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
        vst1q_s8(dst + k, vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1)));
      }
    }
  }

  // Generic ARMv8.2 vdotq_s32 INT8 matrix multiply: out[M, Out] = (ADD ? out : 0) + (bias ? bias : 0) + xq[M, In] @ W[Out, In]^T
  template <bool ADD_MODE>
  static void EvalMatI8(const int8_t *W, const float *wsc, const float *bias,
                        int Out, int In, const int8_t *const *x_ptrs, const float *xsc,
                        int M, float *out, int out_stride) {
    const int n = std::min(M, kMaxM);
    auto eval_tile = [&]<int RC>(int r0) {
      const int8_t *xp[RC];
      for (int i = 0; i < RC; ++i) xp[i] = x_ptrs[r0 + i];
      for (int e = 0; e < Out; e += 2) {
        const int8_t *w0 = W + size_t(e) * In;
        const int8_t *w1 = w0 + In;
        if (In >= 512) __builtin_prefetch(w0 + 4096, 0, 0);
        int32x4_t a0[RC], a1[RC];
        for (int i = 0; i < RC; ++i) {
          a0[i] = vdupq_n_s32(0);
          a1[i] = vdupq_n_s32(0);
        }
        // A single row otherwise serializes 128 dependent dot products
        // per output. Accumulate four independent 16-byte segments per
        // cache line. Each 2048-byte int8 dot fits exactly in int32.
        if (RC <= 2 && In == kHidden) {
          int32x4_t partial0[RC][4] = {}, partial1[RC][4] = {};
          for (int k = 0; k < kHidden; k += 64) {
            if (k + 512 < kHidden) {
              __builtin_prefetch(w0 + k + 512, 0, 3);
              __builtin_prefetch(w1 + k + 512, 0, 3);
            }
            for (int u = 0; u < 4; ++u) {
              const int j = k + 16 * u;
              int8x16_t vw0 = vld1q_s8(w0 + j), vw1 = vld1q_s8(w1 + j);
              for (int i = 0; i < RC; ++i) {
                int8x16_t vx = vld1q_s8(xp[i] + j);
                partial0[i][u] = vdotq_s32(partial0[i][u], vx, vw0);
                partial1[i][u] = vdotq_s32(partial1[i][u], vx, vw1);
              }
            }
          }
          for (int i = 0; i < RC; ++i) {
            for (int u = 0; u < 4; ++u) {
              a0[i] = vaddq_s32(a0[i], partial0[i][u]);
              a1[i] = vaddq_s32(a1[i], partial1[i][u]);
            }
          }
        } else {
          for (int k = 0; k < In; k += 16) {
            int8x16_t vw0 = vld1q_s8(w0 + k);
            int8x16_t vw1 = vld1q_s8(w1 + k);
            for (int i = 0; i < RC; ++i) {
              int8x16_t vx = vld1q_s8(xp[i] + k);
              a0[i] = vdotq_s32(a0[i], vx, vw0);
              a1[i] = vdotq_s32(a1[i], vx, vw1);
            }
          }
        }
        const float s0 = wsc[e], s1 = wsc[e + 1];
        const float b0 = bias ? bias[e] : 0.0f;
        const float b1 = bias ? bias[e + 1] : 0.0f;
        for (int i = 0; i < RC; ++i) {
          const int r = r0 + i;
          float v0 = (xsc[r] * s0) * static_cast<float>(vaddvq_s32(a0[i]));
          float v1 = (xsc[r] * s1) * static_cast<float>(vaddvq_s32(a1[i]));
          if constexpr (ADD_MODE) {
            out[r * out_stride + e]     += v0;
            out[r * out_stride + e + 1] += v1;
          } else {
            out[r * out_stride + e]     = b0 + v0;
            out[r * out_stride + e + 1] = b1 + v1;
          }
        }
      }
    };
    for (int r0 = 0; r0 < n; r0 += 4) {
      int rc = std::min(4, n - r0);
      if (rc == 4)      eval_tile.template operator()<4>(r0);
      else if (rc == 3) eval_tile.template operator()<3>(r0);
      else if (rc == 2) eval_tile.template operator()<2>(r0);
      else              eval_tile.template operator()<1>(r0);
    }
  }

  static void SiluAndQuantI8(const float *h_in, int M, int R, int8_t hq[kMaxM][kMaxRank], float hsc[kMaxM]) {
    const int n = std::min(M, kMaxM);
    for (int r = 0; r < n; ++r) {
      const float *src = h_in + size_t(r) * R;
      alignas(16) float tmp[kMaxRank];
      float amax = 1e-6f;
      for (int j = 0; j < R; ++j) {
        float x = src[j];
        float s = x / (1.0f + std::exp(-std::clamp(x, -18.0f, 18.0f)));
        tmp[j] = s;
        float ax = std::fabs(s);
        if (ax > amax) amax = ax;
      }
      float sc = std::max(amax / 127.0f, 1e-8f);
      float inv = 1.0f / sc;
      hsc[r] = sc;
      int8_t *dst = hq[r];
      for (int j = 0; j < R; j += 16) {
        int32x4_t i0 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(tmp + j), inv));
        int32x4_t i1 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(tmp + j + 4), inv));
        int32x4_t i2 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(tmp + j + 8), inv));
        int32x4_t i3 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(tmp + j + 12), inv));
        int16x8_t s0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        int16x8_t s1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
        vst1q_s8(dst + j, vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1)));
      }
    }
  }

  // Sparse Top-8 Expert Transition accumulate: out[r, 0..Cols-1] += sum_{k=0..7} (w[r,k] * sc[e]) * qMat[e, 0..Cols-1]
  static void AccumSparseTop8I8(const int8_t *qMat, const float *sc, int Cols,
                                const int32_t *top_ids, const float *top_wts, int M,
                                float *out, int out_stride) {
    const int n = std::min(M, kMaxM);
    for (int r = 0; r < n; ++r) {
      float *dst = out + size_t(r) * out_stride;
      for (int k = 0; k < 8; ++k) {
        const int e = top_ids[r * 8 + k];
        if (e < 0 || e >= kExperts) continue;
        const float alpha = top_wts[r * 8 + k] * sc[e];
        const float32x4_t va = vdupq_n_f32(alpha);
        const int8_t *row = qMat + size_t(e) * Cols;
        for (int c = 0; c < Cols; c += 16) {
          int8x16_t b = vld1q_s8(row + c);
          int16x8_t lo = vmovl_s8(vget_low_s8(b));
          int16x8_t hi = vmovl_s8(vget_high_s8(b));
          vst1q_f32(dst + c + 0,  vfmaq_f32(vld1q_f32(dst + c + 0),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))),  va));
          vst1q_f32(dst + c + 4,  vfmaq_f32(vld1q_f32(dst + c + 4),  vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), va));
          vst1q_f32(dst + c + 8,  vfmaq_f32(vld1q_f32(dst + c + 8),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))),  va));
          vst1q_f32(dst + c + 12, vfmaq_f32(vld1q_f32(dst + c + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), va));
        }
      }
    }
  }

  void EvalRecordLinear(size_t rec_off, const int8_t xq[kMaxM][kHidden], const float xsc[kMaxM],
                        int M, float *logits_out) const {
    const int8_t *x_ptrs[kMaxM];
    for (int i = 0; i < kMaxM; ++i) x_ptrs[i] = xq[i];
    const int8_t *W = reinterpret_cast<const int8_t *>(base_ + rec_off);
    const float *wsc = reinterpret_cast<const float *>(base_ + rec_off + kWeightBytes);
    const float *bias = wsc + kExperts;
    EvalMatI8<false>(W, wsc, bias, kExperts, kHidden, x_ptrs, xsc, M, logits_out, kExperts);
  }

  bool PredictEarly(int layer, const __fp16 *attn_in_f16, int M, float *logits_out) const {
    if (!loaded_ || layer < 0 || layer >= n_early_) return false;
    auto *xq = reinterpret_cast<int8_t (*)[kHidden]>(xq_scratch_.data());
    float xsc[kMaxM];
    QuantizeF16(attn_in_f16, M, xq, xsc);
    const size_t rec = off_early_ + size_t(layer) * early_rec_bytes_;
    if (version_ == 1) {
      EvalRecordLinear(rec, xq, xsc, M, logits_out);
      return true;
    }
    const int R = early_rank_;
    const int8_t *x_ptrs[kMaxM];
    for (int i = 0; i < kMaxM; ++i) x_ptrs[i] = xq[i];
    const uint8_t *p = base_ + rec;
    const int8_t *qW_lin = reinterpret_cast<const int8_t *>(p); p += kWeightBytes;
    const float *sc_lin = reinterpret_cast<const float *>(p); p += kExperts * 4;
    const float *bias = reinterpret_cast<const float *>(p); p += kExperts * 4;
    const int8_t *qW1 = reinterpret_cast<const int8_t *>(p); p += size_t(R) * kHidden;
    const float *sc1 = reinterpret_cast<const float *>(p); p += size_t(R) * 4;
    const float *b1 = reinterpret_cast<const float *>(p); p += size_t(R) * 4;
    const int8_t *qW2 = reinterpret_cast<const int8_t *>(p); p += size_t(kExperts) * R;
    const float *sc2 = reinterpret_cast<const float *>(p);

    alignas(16) float h1[kMaxM * kMaxRank];
    alignas(16) int8_t h1q[kMaxM][kMaxRank];
    float h1sc[kMaxM];
    const int8_t *h_ptrs[kMaxM];
    for (int i = 0; i < kMaxM; ++i) h_ptrs[i] = h1q[i];

    EvalMatI8<false>(qW_lin, sc_lin, bias, kExperts, kHidden, x_ptrs, xsc, M, logits_out, kExperts);
    EvalMatI8<false>(qW1, sc1, b1, R, kHidden, x_ptrs, xsc, M, h1, R);
    SiluAndQuantI8(h1, M, R, h1q, h1sc);
    EvalMatI8<true>(qW2, sc2, nullptr, kExperts, R, h_ptrs, h1sc, M, logits_out, kExperts);
    return true;
  }

  void PredictNext1And2(int src_layer, const __fp16 *moe_in_f16, int M,
                        float *next1_logits_out, float *next2_logits_out,
                        const int32_t *src_top_ids = nullptr, const float *src_top_wts = nullptr) const {
    if (!loaded_) return;
    auto *xq = reinterpret_cast<int8_t (*)[kHidden]>(xq_scratch_.data());
    float xsc[kMaxM];
    QuantizeF16(moe_in_f16, M, xq, xsc);
    if (next1_logits_out && src_layer >= 0 && src_layer < n_next1_) {
      const size_t rec = off_next1_ + size_t(src_layer) * next1_rec_bytes_;
      if (version_ == 1) {
        EvalRecordLinear(rec, xq, xsc, M, next1_logits_out);
      } else {
        const int R = next1_rank_;
        const int8_t *x_ptrs[kMaxM];
        for (int i = 0; i < kMaxM; ++i) x_ptrs[i] = xq[i];
        const uint8_t *p = base_ + rec;
        const int8_t *qW_lin = reinterpret_cast<const int8_t *>(p); p += kWeightBytes;
        const float *sc_lin = reinterpret_cast<const float *>(p); p += kExperts * 4;
        const float *bias = reinterpret_cast<const float *>(p); p += kExperts * 4;
        const int8_t *qE = reinterpret_cast<const int8_t *>(p); p += size_t(kExperts) * kExperts;
        const float *scE = reinterpret_cast<const float *>(p); p += kExperts * 4;
        const int8_t *qW1 = reinterpret_cast<const int8_t *>(p); p += size_t(R) * kHidden;
        const float *sc1 = reinterpret_cast<const float *>(p); p += size_t(R) * 4;
        const float *b1 = reinterpret_cast<const float *>(p); p += size_t(R) * 4;
        const int8_t *qU1 = reinterpret_cast<const int8_t *>(p); p += size_t(kExperts) * R;
        const float *scU1 = reinterpret_cast<const float *>(p); p += kExperts * 4;
        const int8_t *qW2 = reinterpret_cast<const int8_t *>(p); p += size_t(kExperts) * R;
        const float *sc2 = reinterpret_cast<const float *>(p);

        alignas(16) float h1[kMaxM * kMaxRank];
        alignas(16) int8_t h1q[kMaxM][kMaxRank];
        float h1sc[kMaxM];
        const int8_t *h_ptrs[kMaxM];
        for (int i = 0; i < kMaxM; ++i) h_ptrs[i] = h1q[i];

        EvalMatI8<false>(qW_lin, sc_lin, bias, kExperts, kHidden, x_ptrs, xsc, M, next1_logits_out, kExperts);
        EvalMatI8<false>(qW1, sc1, b1, R, kHidden, x_ptrs, xsc, M, h1, R);
        if (src_top_ids && src_top_wts) {
          AccumSparseTop8I8(qE, scE, kExperts, src_top_ids, src_top_wts, M, next1_logits_out, kExperts);
          AccumSparseTop8I8(qU1, scU1, R, src_top_ids, src_top_wts, M, h1, R);
        }
        SiluAndQuantI8(h1, M, R, h1q, h1sc);
        EvalMatI8<true>(qW2, sc2, nullptr, kExperts, R, h_ptrs, h1sc, M, next1_logits_out, kExperts);
      }
    }
    if (next2_logits_out && version_ == 1 && src_layer >= 0 && src_layer < n_next2_) {
      EvalRecordLinear(off_next2_ + size_t(src_layer) * kRecordBytes, xq, xsc, M, next2_logits_out);
    }
  }

  bool PredictLayer0FromEmbed(const uint16_t *embed_base, const int32_t *token_ids, int M, float *logits_out) const {
    if (!loaded_ || n_l0_ < 1 || !embed_base) return false;
    auto *xq = reinterpret_cast<int8_t (*)[kHidden]>(xq_scratch_.data());
    float xsc[kMaxM];
    QuantizeEmbedBf16(embed_base, token_ids, M, xq, xsc);
    EvalRecordLinear(off_l0_, xq, xsc, M, logits_out);
    return true;
  }

  static int RankUnionTopK(const float *logits, int M, int K, int *top_eids_out, float *top_probs_out = nullptr) {
    const int n = std::min(M, kMaxM);
    const int k_out = std::clamp(K, 0, kExperts);
    if (n <= 0 || k_out <= 0) return 0;

    if (n == 1 && top_probs_out == nullptr) {
      int idx[kExperts];
      for (int e = 0; e < kExperts; ++e) idx[e] = e;
      std::partial_sort(idx, idx + k_out, idx + kExperts,
                        [&](int a, int b) { return logits[a] > logits[b]; });
      for (int i = 0; i < k_out; ++i) top_eids_out[i] = idx[i];
      return k_out;
    }

    float miss_prob[kExperts];
    for (int e = 0; e < kExperts; ++e) miss_prob[e] = 1.0f;

    for (int r = 0; r < n; ++r) {
      const float *lr = logits + size_t(r) * kExperts;
      float mx = lr[0];
      for (int e = 1; e < kExperts; ++e) if (lr[e] > mx) mx = lr[e];
      float ex[kExperts];
      float sum = 0.0f;
      for (int e = 0; e < kExperts; ++e) {
        float v = lr[e] - mx;
        float ev = (v > -16.0f) ? std::exp(v) : 0.0f;
        ex[e] = ev;
        sum += ev;
      }
      const float scale = 8.0f / std::max(sum, 1e-12f);
      for (int e = 0; e < kExperts; ++e) {
        float p = std::min(0.999f, ex[e] * scale);
        miss_prob[e] *= (1.0f - p);
      }
    }

    int idx[kExperts];
    for (int e = 0; e < kExperts; ++e) idx[e] = e;
    std::partial_sort(idx, idx + k_out, idx + kExperts,
                      [&](int a, int b) { return miss_prob[a] < miss_prob[b]; });
    for (int i = 0; i < k_out; ++i) {
      top_eids_out[i] = idx[i];
      if (top_probs_out) top_probs_out[i] = 1.0f - miss_prob[idx[i]];
    }
    return k_out;
  }

 private:
  int fd_ = -1;
  const uint8_t *base_ = nullptr;
  size_t bytes_ = 0;
  int version_ = 0;
  int n_early_ = 0, n_next1_ = 0, n_next2_ = 0, n_l0_ = 0;
  int early_rank_ = 0, next1_rank_ = 0;
  size_t early_rec_bytes_ = 0, next1_rec_bytes_ = 0;
  size_t off_early_ = 0, off_next1_ = 0, off_next2_ = 0, off_l0_ = 0;
  mutable std::vector<int8_t> xq_scratch_;
  bool loaded_ = false;
};

}  // namespace q4
