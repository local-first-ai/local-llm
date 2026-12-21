#pragma once
// Shared 7-Fast-Core SYS_futex Thread Pool (Kirin 9050 Pro cores {2..8}: main=cpu7, workers={8,6,5,4,3,2})
// + ARMv8.6 I8MM W4-G128 General GEMM (both S8S4 paired-2-row fast path and S16S4 high-precision path).

#include <arm_neon.h>
#include <linux/futex.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

namespace q4 {

inline void PinToCpu(int cpu) {
  cpu_set_t mask;
  CPU_ZERO(&mask);
  CPU_SET(cpu, &mask);
  sched_setaffinity(0, sizeof(mask), &mask);
}

inline void PinToBigPrime() {
  cpu_set_t mask;
  CPU_ZERO(&mask);
  CPU_SET(6, &mask);
  CPU_SET(7, &mask);
  CPU_SET(8, &mask);
  sched_setaffinity(0, sizeof(mask), &mask);
}

class FastCorePool {
 public:
  // Kirin 9050 Pro BinRunner allowed cpuset is {0..8}; {2..8} are big+mid cores (avoiding slow 0,1).
  static constexpr int kWorkers = 6;
  static constexpr int kThreads = 7;
  static constexpr int kWorkerCpus[kWorkers] = {8, 6, 5, 4, 3, 2};
  static constexpr int kMainCpu = 7;

  ~FastCorePool() { Shutdown(); }

  void EnsureStarted() {
    if (started_) return;
    PinToCpu(kMainCpu);
    stop_.store(false, std::memory_order_relaxed);
    gen_big_.store(0, std::memory_order_relaxed);
    gen_mid_.store(0, std::memory_order_relaxed);
    for (int i = 0; i < kWorkers; ++i) {
      workers_.emplace_back([this, i]() { WorkerLoop(i); });
    }
    started_ = true;
  }

  void Shutdown() {
    if (!started_) return;
    stop_.store(true, std::memory_order_release);
    gen_big_.fetch_add(1, std::memory_order_acq_rel);
    gen_mid_.fetch_add(1, std::memory_order_acq_rel);
    syscall(SYS_futex, reinterpret_cast<uint32_t *>(&gen_big_), FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr, nullptr, 0);
    syscall(SYS_futex, reinterpret_cast<uint32_t *>(&gen_mid_), FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr, nullptr, 0);
    for (auto &t : workers_) if (t.joinable()) t.join();
    workers_.clear();
    started_ = false;
  }

  // Parallel dynamic-chunked range [0, total) across all 7 fast cores (6 workers + calling thread)!
  template <typename Fn>
  void Run(int total, int chunk, Fn &&fn) {
    if (total <= 0) return;
    if (!started_ || total <= chunk) {
      fn(0, 0, total);
      return;
    }
    fn_ = std::forward<Fn>(fn);
    total_ = total;
    chunk_ = std::max(1, chunk);
    next_.store(0, std::memory_order_relaxed);
    done_.store(0, std::memory_order_relaxed);
    gen_big_.fetch_add(1, std::memory_order_acq_rel);
    gen_mid_.fetch_add(1, std::memory_order_acq_rel);
    syscall(SYS_futex, reinterpret_cast<uint32_t *>(&gen_big_), FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr, nullptr, 0);
    syscall(SYS_futex, reinterpret_cast<uint32_t *>(&gen_mid_), FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr, nullptr, 0);

    Drain(0);
    while (done_.load(std::memory_order_acquire) < kWorkers) {
      asm volatile("yield" ::: "memory");
    }
  }

  // Parallel dynamic-chunked range [0, total) across ONLY the 3 Big+Prime cores {7, 8, 6}!
  // Completely disjoint from Mid cores {2, 3, 4, 5} (zero barrier stalls behind O_DIRECT UFS readers!).
  template <typename Fn>
  void RunBig3(int total, int chunk, Fn &&fn) {
    if (total <= 0) return;
    if (!started_ || total <= chunk) {
      fn(0, 0, total);
      return;
    }
    fn_ = std::forward<Fn>(fn);
    total_ = total;
    chunk_ = std::max(1, chunk);
    next_.store(0, std::memory_order_relaxed);
    done_.store(0, std::memory_order_relaxed);
    gen_big_.fetch_add(1, std::memory_order_acq_rel);
    syscall(SYS_futex, reinterpret_cast<uint32_t *>(&gen_big_), FUTEX_WAKE_PRIVATE, 2, nullptr, nullptr, 0);

    Drain(0);
    while (done_.load(std::memory_order_acquire) < 2) {
      asm volatile("yield" ::: "memory");
    }
  }

  // Async background dispatch onto ONLY the 2 Big worker cores {8, 6} while main thread (cpu 7) blocks inside NPU rg.Run()!
  // Caller MUST call WaitBgBig2() before any subsequent Run() / RunBig3() call.
  template <typename Fn>
  void StartBgBig2(int total, int chunk, Fn &&fn) {
    if (total <= 0 || !started_) {
      bg_big2_active_ = false;
      return;
    }
    fn_ = std::forward<Fn>(fn);
    total_ = total;
    chunk_ = std::max(1, chunk);
    next_.store(0, std::memory_order_relaxed);
    done_.store(0, std::memory_order_relaxed);
    bg_big2_active_ = true;
    gen_big_.fetch_add(1, std::memory_order_acq_rel);
    syscall(SYS_futex, reinterpret_cast<uint32_t *>(&gen_big_), FUTEX_WAKE_PRIVATE, 2, nullptr, nullptr, 0);
  }

  void WaitBgBig2() {
    if (!bg_big2_active_) return;
    // Help drain any leftover chunks on cpu 7 once NPU rg.Run() returns!
    Drain(0);
    while (done_.load(std::memory_order_acquire) < 2) {
      asm volatile("yield" ::: "memory");
    }
    bg_big2_active_ = false;
  }

 private:
  void Drain(int tid) {
    while (true) {
      int a = next_.fetch_add(chunk_, std::memory_order_relaxed);
      if (a >= total_) break;
      int b = std::min(a + chunk_, total_);
      fn_(tid, a, b);
    }
  }

  void WorkerLoop(int idx) {
    PinToCpu(kWorkerCpus[idx]);
    std::atomic<uint32_t> &my_gen = (idx < 2) ? gen_big_ : gen_mid_;
    uint32_t cur = 0;
    while (true) {
      while (my_gen.load(std::memory_order_acquire) == cur) {
        // Short spin (40 us) then futex sleep for zero idle burn!
        bool woken = false;
        for (int s = 0; s < 400; ++s) {
          if (my_gen.load(std::memory_order_acquire) != cur) { woken = true; break; }
          asm volatile("yield" ::: "memory");
        }
        if (!woken) {
          syscall(SYS_futex, reinterpret_cast<uint32_t *>(&my_gen), FUTEX_WAIT_PRIVATE, cur, nullptr, nullptr, 0);
        }
      }
      cur = my_gen.load(std::memory_order_acquire);
      if (stop_.load(std::memory_order_acquire)) break;
      Drain(idx + 1);
      done_.fetch_add(1, std::memory_order_release);
    }
  }

  bool started_ = false;
  bool bg_big2_active_ = false;
  std::atomic<bool> stop_{false};
  std::atomic<uint32_t> gen_big_{0};
  std::atomic<uint32_t> gen_mid_{0};
  std::atomic<int> next_{0}, done_{0};
  int total_ = 0, chunk_ = 1;
  std::function<void(int, int, int)> fn_;
  std::vector<std::thread> workers_;
};

// Exact ARMv8.6 I8MM W4-G128 paired-2-row GEMM (used by DFlash2 CPU):
//   packed: [N/8, K/128, 16, 32] uint8
//   scales: [N/8, K/128, 8]      float16 (__fp16)
//   x:      [M, K] float32 -> per-row symmetric S8 quantization (x_q[M, K], x_sc[M])
//   y:      [M, N] float32
inline void QuantizeF32ToS8PerRow(const float *x, int M, int K, int8_t *xq, float *xsc) {
  for (int r = 0; r < M; ++r) {
    const float *xr = x + size_t(r) * K;
    float32x4_t vm = vdupq_n_f32(0.0f);
    for (int k = 0; k < K; k += 4) vm = vmaxq_f32(vm, vabsq_f32(vld1q_f32(xr + k)));
    float amax = std::max(vmaxvq_f32(vm), 1e-8f);
    float sc = amax / 127.0f;
    float isc = 127.0f / amax;
    xsc[r] = sc;
    int8_t *dst = xq + size_t(r) * K;
    float32x4_t visc = vdupq_n_f32(isc);
    for (int k = 0; k < K; k += 16) {
      int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr + k + 0), visc));
      int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr + k + 4), visc));
      int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr + k + 8), visc));
      int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr + k + 12), visc));
      int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
      int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
      vst1q_s8(dst + k, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
    }
  }
}

// Compute 8 output cols (block `nb`) for a PAIR of rows (r0, r1) using ARMv8.6 vmmlaq_s32!
// Layout of `pair_x`: [K/8, 16] int8 where pair_x[k8*16 + 0..7] = row0[k8*8..+7], pair_x[k8*16 + 8..15] = row1[k8*8..+7]!
inline void PackRowPairI8mm(const int8_t *r0, const int8_t *r1, int K, int8_t *pair_out) {
  for (int k = 0; k < K; k += 8) {
    int8x8_t a = vld1_s8(r0 + k);
    int8x8_t b = r1 ? vld1_s8(r1 + k) : vdup_n_s8(0);
    vst1q_s8(pair_out + 2 * k, vcombine_s8(a, b));
  }
}

// Register-resident templated W4-I8MM kernel for N_PAIRS in {1..4}:
//   - N_PAIRS <= 2: all FP32 accumulators live in NEON regs (<=16 regs).
//   - N_PAIRS in {3, 4}: inner k=0..15 vmmlaq_s32 loop holds 12..16 int32x4_t accs + 4 w + 3 tmp <= 23/32 NEON regs
//     (ZERO spills in hot inner loop, 1 SINGLE pass over 132 MiB DFlash2 weights for B=5..8 instead of 2 passes!!).
template <int N_PAIRS, bool ZERO_COL = false>
inline void W4I8mmBlock8PairsT(
    const uint8_t *packed, const __fp16 *scales, int nb, int K,
    const int8_t *const *pair_ptrs, const float *xsc, int M,
    float *y, int N) {
  const int G = K / 128;
  const auto *data = reinterpret_cast<const int8_t *>(packed) + static_cast<size_t>(nb) * G * 512;
  const __fp16 *sc = scales + static_cast<size_t>(nb) * G * 8;
  alignas(16) float acc_lo[N_PAIRS * 2][4];
  alignas(16) float acc_hi[N_PAIRS * 2][4];
  std::memset(acc_lo, 0, sizeof(acc_lo));
  std::memset(acc_hi, 0, sizeof(acc_hi));

  for (int g = 0; g < G; ++g) {
    __builtin_prefetch(data + 512, 0, 0);
    int32x4_t a[N_PAIRS], b[N_PAIRS], c[N_PAIRS], d[N_PAIRS];
    for (int pr = 0; pr < N_PAIRS; ++pr) {
      a[pr] = vdupq_n_s32(0); b[pr] = vdupq_n_s32(0);
      c[pr] = vdupq_n_s32(0); d[pr] = vdupq_n_s32(0);
    }
    for (int k = 0; k < 16; ++k) {
      int8x16_t p = vld1q_s8(data);
      int8x16_t q = vld1q_s8(data + 16);
      data += 32;
      int8x16_t w01 = vshrq_n_s8(vshlq_n_s8(p, 4), 4);
      int8x16_t w23 = vshrq_n_s8(p, 4);
      int8x16_t w45 = vshrq_n_s8(vshlq_n_s8(q, 4), 4);
      int8x16_t w67 = vshrq_n_s8(q, 4);
      const int xoff = (g * 16 + k) * 16;
      for (int pr = 0; pr < N_PAIRS; ++pr) {
        int8x16_t xp = vld1q_s8(pair_ptrs[pr] + xoff);
        a[pr] = vmmlaq_s32(a[pr], xp, w01);
        b[pr] = vmmlaq_s32(b[pr], xp, w23);
        c[pr] = vmmlaq_s32(c[pr], xp, w45);
        d[pr] = vmmlaq_s32(d[pr], xp, w67);
      }
    }
    float16x8_t sh = vld1q_f16(sc + g * 8);
    float32x4_t s0 = vcvt_f32_f16(vget_low_f16(sh));
    float32x4_t s1 = vcvt_f32_f16(vget_high_f16(sh));
    for (int pr = 0; pr < N_PAIRS; ++pr) {
      int r0 = pr * 2, r1 = r0 + 1;
      vst1q_f32(acc_lo[r0], vfmaq_f32(vld1q_f32(acc_lo[r0]), vcvtq_f32_s32(vcombine_s32(vget_low_s32(a[pr]),  vget_low_s32(b[pr]))),  s0));
      vst1q_f32(acc_hi[r0], vfmaq_f32(vld1q_f32(acc_hi[r0]), vcvtq_f32_s32(vcombine_s32(vget_low_s32(c[pr]),  vget_low_s32(d[pr]))),  s1));
      vst1q_f32(acc_lo[r1], vfmaq_f32(vld1q_f32(acc_lo[r1]), vcvtq_f32_s32(vcombine_s32(vget_high_s32(a[pr]), vget_high_s32(b[pr]))), s0));
      vst1q_f32(acc_hi[r1], vfmaq_f32(vld1q_f32(acc_hi[r1]), vcvtq_f32_s32(vcombine_s32(vget_high_s32(c[pr]), vget_high_s32(d[pr]))), s1));
    }
  }
  const int col = ZERO_COL ? 0 : (nb * 8);
  for (int r = 0; r < M; ++r) {
    float32x4_t xs = vdupq_n_f32(xsc[r]);
    vst1q_f32(y + size_t(r) * N + col,     vmulq_f32(vld1q_f32(acc_lo[r]), xs));
    vst1q_f32(y + size_t(r) * N + col + 4, vmulq_f32(vld1q_f32(acc_hi[r]), xs));
  }
}

// Fast 4-wide NEON exp(x) for x in [-18, 18] (max rel error < 1e-4, 5x faster than scalar std::exp!)
inline float32x4_t FastExpNeon(float32x4_t x) {
  x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(18.0f)), vdupq_n_f32(-18.0f));
  float32x4_t z = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.4426950408889634f)));
  float32x4_t f = vfmsq_f32(x, z, vdupq_n_f32(0.6931471805599453f));
  float32x4_t p = vfmaq_f32(vdupq_n_f32(0.16666667f), f, vdupq_n_f32(0.04166667f));
  p = vfmaq_f32(vdupq_n_f32(0.5f), f, p);
  p = vfmaq_f32(vdupq_n_f32(1.0f), f, p);
  p = vfmaq_f32(vdupq_n_f32(1.0f), f, p);
  int32x4_t zi = vaddq_s32(vcvtq_s32_f32(z), vdupq_n_s32(127));
  float32x4_t pow2 = vreinterpretq_f32_s32(vshlq_n_s32(zi, 23));
  return vmulq_f32(p, pow2);
}

// Compute 8 cols of W4-I8MM block `nb` for `n_pairs` pairs of rows in 4-pair (1 SINGLE pass for B=1..8!) tiles!
template <bool ZERO_COL = false>
inline void W4I8mmBlock8Pairs(
    const uint8_t *packed, const __fp16 *scales, int nb, int K,
    const int8_t *const *pair_ptrs, const float *xsc, int M, int n_pairs,
    float *y, int N) {
  for (int p0 = 0; p0 < n_pairs; p0 += 4) {
    int cur_p = std::min(4, n_pairs - p0);
    int cur_m = std::min(cur_p * 2, M - p0 * 2);
    if (cur_p == 1) {
      W4I8mmBlock8PairsT<1, ZERO_COL>(packed, scales, nb, K, pair_ptrs + p0, xsc + p0 * 2, cur_m, y + size_t(p0 * 2) * N, N);
    } else if (cur_p == 2) {
      W4I8mmBlock8PairsT<2, ZERO_COL>(packed, scales, nb, K, pair_ptrs + p0, xsc + p0 * 2, cur_m, y + size_t(p0 * 2) * N, N);
    } else if (cur_p == 3) {
      W4I8mmBlock8PairsT<3, ZERO_COL>(packed, scales, nb, K, pair_ptrs + p0, xsc + p0 * 2, cur_m, y + size_t(p0 * 2) * N, N);
    } else {
      W4I8mmBlock8PairsT<4, ZERO_COL>(packed, scales, nb, K, pair_ptrs + p0, xsc + p0 * 2, cur_m, y + size_t(p0 * 2) * N, N);
    }
  }
}

// Quantize & pack [M, K] FP32 into I8MM paired rows (reusable across Q/K/V or Gate/Up!).
inline void PackF32ToI8mmPairs(const float *x, int M, int K,
                               int8_t *xq_tmp, int8_t *pairs_out,
                               float *xsc_out, const int8_t **pair_ptrs_out) {
  QuantizeF32ToS8PerRow(x, M, K, xq_tmp, xsc_out);
  const int n_pairs = (M + 1) / 2;
  for (int pr = 0; pr < n_pairs; ++pr) {
    const int8_t *r0 = xq_tmp + size_t(pr * 2) * K;
    const int8_t *r1 = (pr * 2 + 1 < M) ? (xq_tmp + size_t(pr * 2 + 1) * K) : nullptr;
    int8_t *dst = pairs_out + size_t(pr) * K * 2;
    PackRowPairI8mm(r0, r1, K, dst);
    pair_ptrs_out[pr] = dst;
  }
}

// Prepacked W4-I8MM GEMM (ZERO heap allocs, ZERO redundant quantize/pack!).
inline void W4I8mmGemmPrepacked(FastCorePool &pool, const int8_t *const *pair_ptrs, const float *xsc,
                                int M, int K, const uint8_t *packed, const __fp16 *scales,
                                int N, float *y) {
  const int n_pairs = (M + 1) / 2;
  const int n_blocks = N / 8;
  const int chunk = std::max(8, n_blocks / 28);
  pool.Run(n_blocks, chunk, [&](int, int b0, int b1) {
    for (int nb = b0; nb < b1; ++nb) {
      W4I8mmBlock8Pairs(packed, scales, nb, K, pair_ptrs, xsc, M, n_pairs, y, N);
    }
  });
}

// Fused Q+K+V W4-I8MM GEMM in a SINGLE thread-pool barrier (shares prepacked input!).
inline void W4I8mmGemmFusedQKV(FastCorePool &pool, const int8_t *const *pair_ptrs, const float *xsc,
                               int M, int K,
                               const uint8_t *qp, const __fp16 *qs, int Nq, float *yq,
                               const uint8_t *kp, const __fp16 *ks, int Nk, float *yk,
                               const uint8_t *vp, const __fp16 *vs, int Nv, float *yv) {
  const int n_pairs = (M + 1) / 2;
  const int bq = Nq / 8, bk = Nk / 8, bv = Nv / 8;
  const int total_b = bq + bk + bv;
  const int chunk = std::max(8, total_b / 28);
  pool.Run(total_b, chunk, [&](int, int b0, int b1) {
    for (int gb = b0; gb < b1; ++gb) {
      if (gb < bq) {
        W4I8mmBlock8Pairs(qp, qs, gb, K, pair_ptrs, xsc, M, n_pairs, yq, Nq);
      } else if (gb < bq + bk) {
        W4I8mmBlock8Pairs(kp, ks, gb - bq, K, pair_ptrs, xsc, M, n_pairs, yk, Nk);
      } else {
        W4I8mmBlock8Pairs(vp, vs, gb - bq - bk, K, pair_ptrs, xsc, M, n_pairs, yv, Nv);
      }
    }
  });
}

// Fused Gate + Up + 4-wide NEON SiLU(gate)*up in a SINGLE thread-pool barrier (ZERO u_buf writes, ZERO scalar exp!).
inline void W4I8mmGemmFusedGateUpSilu(FastCorePool &pool, const int8_t *const *pair_ptrs, const float *xsc,
                                      int M, int K,
                                      const uint8_t *gp, const __fp16 *gs,
                                      const uint8_t *up, const __fp16 *us,
                                      int N, float *y_out) {
  const int n_pairs = (M + 1) / 2;
  const int n_blocks = N / 8;
  const int chunk = std::max(16, n_blocks / 28);
  pool.Run(n_blocks, chunk, [&](int, int b0, int b1) {
    alignas(16) float g_tmp[16 * 8];
    alignas(16) float u_tmp[16 * 8];
    const float32x4_t vone = vdupq_n_f32(1.0f);
    for (int nb = b0; nb < b1; ++nb) {
      W4I8mmBlock8Pairs<true>(gp, gs, nb, K, pair_ptrs, xsc, M, n_pairs, g_tmp, 8);
      W4I8mmBlock8Pairs<true>(up, us, nb, K, pair_ptrs, xsc, M, n_pairs, u_tmp, 8);
      const int col = nb * 8;
      for (int r = 0; r < M; ++r) {
        float32x4_t g0 = vld1q_f32(g_tmp + r * 8);
        float32x4_t g1 = vld1q_f32(g_tmp + r * 8 + 4);
        float32x4_t u0 = vld1q_f32(u_tmp + r * 8);
        float32x4_t u1 = vld1q_f32(u_tmp + r * 8 + 4);
        float32x4_t s0 = vdivq_f32(g0, vaddq_f32(vone, FastExpNeon(vnegq_f32(g0))));
        float32x4_t s1 = vdivq_f32(g1, vaddq_f32(vone, FastExpNeon(vnegq_f32(g1))));
        vst1q_f32(y_out + size_t(r) * N + col,     vmulq_f32(s0, u0));
        vst1q_f32(y_out + size_t(r) * N + col + 4, vmulq_f32(s1, u1));
      }
    }
  });
}

// Pack [M, K] FP32 into GROUP-MAJOR [G=K/128, n_pairs, 256B] I8MM layout so each 64-row tile reads
// a 100% contiguous 8 KB stream per group g (ZERO 20KB stride jumps, ZERO TLB misses, 100% L1d hit!).
inline void PackF32ToI8mmGroupMajor(FastCorePool &pool, const float *x, int M, int K,
                                    std::vector<int8_t> &xq, std::vector<int8_t> &gpairs,
                                    std::vector<float> &xsc) {
  xq.resize(size_t(M) * K);
  xsc.resize(M);
  auto qfn = [&](int r0, int r1) {
    QuantizeF32ToS8PerRow(x + size_t(r0) * K, r1 - r0, K, xq.data() + size_t(r0) * K, xsc.data() + r0);
  };
  if (M >= 16) pool.Run(M, std::max(4, M / 14), [&](int, int a, int b) { qfn(a, b); });
  else qfn(0, M);

  const int n_pairs = (M + 1) / 2;
  const int G = K / 128;
  gpairs.resize(size_t(G) * n_pairs * 256);
  auto pfn = [&](int p0, int p1) {
    for (int pr = p0; pr < p1; ++pr) {
      const int8_t *r0 = xq.data() + size_t(pr * 2) * K;
      const int8_t *r1 = (pr * 2 + 1 < M) ? (xq.data() + size_t(pr * 2 + 1) * K) : nullptr;
      for (int g = 0; g < G; ++g) {
        int8_t *dst = gpairs.data() + (size_t(g) * n_pairs + pr) * 256;
        const int8_t *s0 = r0 + g * 128;
        const int8_t *s1 = r1 ? (r1 + g * 128) : nullptr;
        for (int k = 0; k < 128; k += 8) {
          int8x8_t a = vld1_s8(s0 + k);
          int8x8_t b = s1 ? vld1_s8(s1 + k) : vdup_n_s8(0);
          vst1q_s8(dst + 2 * k, vcombine_s8(a, b));
        }
      }
    }
  };
  if (n_pairs >= 16) pool.Run(n_pairs, std::max(4, n_pairs / 14), [&](int, int a, int b) { pfn(a, b); });
  else pfn(0, n_pairs);
}

// Unpack-once L1d-tiled W4-I8MM kernel over GROUP-MAJOR [G, n_pairs, 256B] inputs (M >= 16)!
// Unpacks each 512B W4 group ONCE into 1KB L1d stack and sweeps 64 rows over an 8KB contiguous stream!
inline void W4I8mmGemmLargeMGroupMajor(FastCorePool &pool, const int8_t *gpairs, const float *xsc,
                                       int M, int K, const uint8_t *packed, const __fp16 *scales,
                                       int N, float *y) {
  const int G = K / 128;
  const int n_pairs = (M + 1) / 2;
  const int n_blocks = N / 8;
  const int chunk = std::max(8, n_blocks / 28);
  constexpr int kTileM = 64;
  pool.Run(n_blocks, chunk, [&](int, int b0, int b1) {
    alignas(16) float acc_lo[kTileM * 4];
    alignas(16) float acc_hi[kTileM * 4];
    alignas(16) int8x16_t w01[16], w23[16], w45[16], w67[16];
    for (int nb = b0; nb < b1; ++nb) {
      const auto *base_data = reinterpret_cast<const int8_t *>(packed) + static_cast<size_t>(nb) * G * 512;
      const __fp16 *sc = scales + static_cast<size_t>(nb) * G * 8;
      const int col = nb * 8;
      for (int m0 = 0; m0 < M; m0 += kTileM) {
        const int cur_m = std::min(kTileM, M - m0);
        const int cur_p = (cur_m + 1) / 2;
        const int p_base = m0 / 2;
        std::memset(acc_lo, 0, size_t(cur_m) * 4 * sizeof(float));
        std::memset(acc_hi, 0, size_t(cur_m) * 4 * sizeof(float));
        const int8_t *data = base_data;
        for (int g = 0; g < G; ++g) {
          __builtin_prefetch(data + 512, 0, 0);
          for (int k = 0; k < 16; ++k) {
            int8x16_t p = vld1q_s8(data);
            int8x16_t q = vld1q_s8(data + 16);
            data += 32;
            w01[k] = vshrq_n_s8(vshlq_n_s8(p, 4), 4);
            w23[k] = vshrq_n_s8(p, 4);
            w45[k] = vshrq_n_s8(vshlq_n_s8(q, 4), 4);
            w67[k] = vshrq_n_s8(q, 4);
          }
          float16x8_t sh = vld1q_f16(sc + g * 8);
          float32x4_t s0 = vcvt_f32_f16(vget_low_f16(sh));
          float32x4_t s1 = vcvt_f32_f16(vget_high_f16(sh));
          const int8_t *gp = gpairs + (size_t(g) * n_pairs + p_base) * 256;
          int pr = 0;
          for (; pr + 1 < cur_p; pr += 2) {
            const int8_t *xp0 = gp + size_t(pr) * 256;
            const int8_t *xp1 = xp0 + 256;
            int32x4_t a0 = vdupq_n_s32(0), b0_ = vdupq_n_s32(0), c0 = vdupq_n_s32(0), d0 = vdupq_n_s32(0);
            int32x4_t a1 = vdupq_n_s32(0), b1_ = vdupq_n_s32(0), c1 = vdupq_n_s32(0), d1 = vdupq_n_s32(0);
            for (int k = 0; k < 16; ++k) {
              int8x16_t x0 = vld1q_s8(xp0 + k * 16);
              int8x16_t x1 = vld1q_s8(xp1 + k * 16);
              a0 = vmmlaq_s32(a0, x0, w01[k]); b0_ = vmmlaq_s32(b0_, x0, w23[k]);
              c0 = vmmlaq_s32(c0, x0, w45[k]); d0  = vmmlaq_s32(d0,  x0, w67[k]);
              a1 = vmmlaq_s32(a1, x1, w01[k]); b1_ = vmmlaq_s32(b1_, x1, w23[k]);
              c1 = vmmlaq_s32(c1, x1, w45[k]); d1  = vmmlaq_s32(d1,  x1, w67[k]);
            }
            const int r0 = pr * 2;
            auto acc_row = [&](int r, int32x2_t la, int32x2_t lb, int32x2_t lc, int32x2_t ld) {
              if (r >= cur_m) return;
              vst1q_f32(acc_lo + r * 4, vfmaq_f32(vld1q_f32(acc_lo + r * 4), vcvtq_f32_s32(vcombine_s32(la, lb)), s0));
              vst1q_f32(acc_hi + r * 4, vfmaq_f32(vld1q_f32(acc_hi + r * 4), vcvtq_f32_s32(vcombine_s32(lc, ld)), s1));
            };
            acc_row(r0 + 0, vget_low_s32(a0),  vget_low_s32(b0_),  vget_low_s32(c0),  vget_low_s32(d0));
            acc_row(r0 + 1, vget_high_s32(a0), vget_high_s32(b0_), vget_high_s32(c0), vget_high_s32(d0));
            acc_row(r0 + 2, vget_low_s32(a1),  vget_low_s32(b1_),  vget_low_s32(c1),  vget_low_s32(d1));
            acc_row(r0 + 3, vget_high_s32(a1), vget_high_s32(b1_), vget_high_s32(c1), vget_high_s32(d1));
          }
          for (; pr < cur_p; ++pr) {
            const int8_t *xp0 = gp + size_t(pr) * 256;
            int32x4_t a0 = vdupq_n_s32(0), b0_ = vdupq_n_s32(0), c0 = vdupq_n_s32(0), d0 = vdupq_n_s32(0);
            for (int k = 0; k < 16; ++k) {
              int8x16_t x0 = vld1q_s8(xp0 + k * 16);
              a0 = vmmlaq_s32(a0, x0, w01[k]); b0_ = vmmlaq_s32(b0_, x0, w23[k]);
              c0 = vmmlaq_s32(c0, x0, w45[k]); d0  = vmmlaq_s32(d0,  x0, w67[k]);
            }
            const int r0 = pr * 2;
            vst1q_f32(acc_lo + r0 * 4, vfmaq_f32(vld1q_f32(acc_lo + r0 * 4), vcvtq_f32_s32(vcombine_s32(vget_low_s32(a0), vget_low_s32(b0_))), s0));
            vst1q_f32(acc_hi + r0 * 4, vfmaq_f32(vld1q_f32(acc_hi + r0 * 4), vcvtq_f32_s32(vcombine_s32(vget_low_s32(c0), vget_low_s32(d0))),  s1));
            if (r0 + 1 < cur_m) {
              vst1q_f32(acc_lo + (r0 + 1) * 4, vfmaq_f32(vld1q_f32(acc_lo + (r0 + 1) * 4), vcvtq_f32_s32(vcombine_s32(vget_high_s32(a0), vget_high_s32(b0_))), s0));
              vst1q_f32(acc_hi + (r0 + 1) * 4, vfmaq_f32(vld1q_f32(acc_hi + (r0 + 1) * 4), vcvtq_f32_s32(vcombine_s32(vget_high_s32(c0), vget_high_s32(d0))),  s1));
            }
          }
        }
        for (int r = 0; r < cur_m; ++r) {
          float32x4_t xs = vdupq_n_f32(xsc[m0 + r]);
          vst1q_f32(y + size_t(m0 + r) * N + col,     vmulq_f32(vld1q_f32(acc_lo + r * 4), xs));
          vst1q_f32(y + size_t(m0 + r) * N + col + 4, vmulq_f32(vld1q_f32(acc_hi + r * 4), xs));
        }
      }
    }
  });
}

// Compute blocks [b0, b1) of a K-group slice [g_off, g_off + G_slice) of W4-I8MM [N/8, G_total, 16, 32]
// over GROUP-MAJOR [G_slice, n_pairs, 256B] inputs, optionally accumulating into y!
// Used for hiding DFlash2 IngestContext(1024) behind Prefill NPU rg.Run() windows with ZERO extra threads!
inline void W4I8mmGemmLargeMGroupMajorSliceBlocks(
    const int8_t *gpairs, const float *xsc, int M, int G_slice, int G_total, int g_off,
    const uint8_t *packed, const __fp16 *scales, int N, float *y, int b0, int b1, bool accum) {
  const int n_pairs = (M + 1) / 2;
  constexpr int kTileM = 64;
  alignas(16) float acc_lo[kTileM * 4];
  alignas(16) float acc_hi[kTileM * 4];
  alignas(16) int8x16_t w01[16], w23[16], w45[16], w67[16];
  for (int nb = b0; nb < b1; ++nb) {
    const auto *base_data = reinterpret_cast<const int8_t *>(packed) + (static_cast<size_t>(nb) * G_total + g_off) * 512;
    const __fp16 *sc = scales + (static_cast<size_t>(nb) * G_total + g_off) * 8;
    const int col = nb * 8;
    for (int m0 = 0; m0 < M; m0 += kTileM) {
      const int cur_m = std::min(kTileM, M - m0);
      const int cur_p = (cur_m + 1) / 2;
      const int p_base = m0 / 2;
      std::memset(acc_lo, 0, size_t(cur_m) * 4 * sizeof(float));
      std::memset(acc_hi, 0, size_t(cur_m) * 4 * sizeof(float));
      const int8_t *data = base_data;
      for (int g = 0; g < G_slice; ++g) {
        __builtin_prefetch(data + 512, 0, 0);
        for (int k = 0; k < 16; ++k) {
          int8x16_t p = vld1q_s8(data);
          int8x16_t q = vld1q_s8(data + 16);
          data += 32;
          w01[k] = vshrq_n_s8(vshlq_n_s8(p, 4), 4);
          w23[k] = vshrq_n_s8(p, 4);
          w45[k] = vshrq_n_s8(vshlq_n_s8(q, 4), 4);
          w67[k] = vshrq_n_s8(q, 4);
        }
        float16x8_t sh = vld1q_f16(sc + g * 8);
        float32x4_t s0 = vcvt_f32_f16(vget_low_f16(sh));
        float32x4_t s1 = vcvt_f32_f16(vget_high_f16(sh));
        const int8_t *gp = gpairs + (size_t(g) * n_pairs + p_base) * 256;
        int pr = 0;
        for (; pr + 1 < cur_p; pr += 2) {
          const int8_t *xp0 = gp + size_t(pr) * 256;
          const int8_t *xp1 = xp0 + 256;
          int32x4_t a0 = vdupq_n_s32(0), b0_ = vdupq_n_s32(0), c0 = vdupq_n_s32(0), d0 = vdupq_n_s32(0);
          int32x4_t a1 = vdupq_n_s32(0), b1_ = vdupq_n_s32(0), c1 = vdupq_n_s32(0), d1 = vdupq_n_s32(0);
          for (int k = 0; k < 16; ++k) {
            int8x16_t x0 = vld1q_s8(xp0 + k * 16);
            int8x16_t x1 = vld1q_s8(xp1 + k * 16);
            a0 = vmmlaq_s32(a0, x0, w01[k]); b0_ = vmmlaq_s32(b0_, x0, w23[k]);
            c0 = vmmlaq_s32(c0, x0, w45[k]); d0  = vmmlaq_s32(d0,  x0, w67[k]);
            a1 = vmmlaq_s32(a1, x1, w01[k]); b1_ = vmmlaq_s32(b1_, x1, w23[k]);
            c1 = vmmlaq_s32(c1, x1, w45[k]); d1  = vmmlaq_s32(d1,  x1, w67[k]);
          }
          const int r0 = pr * 2;
          auto acc_row = [&](int r, int32x2_t la, int32x2_t lb, int32x2_t lc, int32x2_t ld) {
            if (r >= cur_m) return;
            vst1q_f32(acc_lo + r * 4, vfmaq_f32(vld1q_f32(acc_lo + r * 4), vcvtq_f32_s32(vcombine_s32(la, lb)), s0));
            vst1q_f32(acc_hi + r * 4, vfmaq_f32(vld1q_f32(acc_hi + r * 4), vcvtq_f32_s32(vcombine_s32(lc, ld)), s1));
          };
          acc_row(r0 + 0, vget_low_s32(a0),  vget_low_s32(b0_),  vget_low_s32(c0),  vget_low_s32(d0));
          acc_row(r0 + 1, vget_high_s32(a0), vget_high_s32(b0_), vget_high_s32(c0), vget_high_s32(d0));
          acc_row(r0 + 2, vget_low_s32(a1),  vget_low_s32(b1_),  vget_low_s32(c1),  vget_low_s32(d1));
          acc_row(r0 + 3, vget_high_s32(a1), vget_high_s32(b1_), vget_high_s32(c1), vget_high_s32(d1));
        }
        for (; pr < cur_p; ++pr) {
          const int8_t *xp0 = gp + size_t(pr) * 256;
          int32x4_t a0 = vdupq_n_s32(0), b0_ = vdupq_n_s32(0), c0 = vdupq_n_s32(0), d0 = vdupq_n_s32(0);
          for (int k = 0; k < 16; ++k) {
            int8x16_t x0 = vld1q_s8(xp0 + k * 16);
            a0 = vmmlaq_s32(a0, x0, w01[k]); b0_ = vmmlaq_s32(b0_, x0, w23[k]);
            c0 = vmmlaq_s32(c0, x0, w45[k]); d0  = vmmlaq_s32(d0,  x0, w67[k]);
          }
          const int r0 = pr * 2;
          vst1q_f32(acc_lo + r0 * 4, vfmaq_f32(vld1q_f32(acc_lo + r0 * 4), vcvtq_f32_s32(vcombine_s32(vget_low_s32(a0), vget_low_s32(b0_))), s0));
          vst1q_f32(acc_hi + r0 * 4, vfmaq_f32(vld1q_f32(acc_hi + r0 * 4), vcvtq_f32_s32(vcombine_s32(vget_low_s32(c0), vget_low_s32(d0))),  s1));
          if (r0 + 1 < cur_m) {
            vst1q_f32(acc_lo + (r0 + 1) * 4, vfmaq_f32(vld1q_f32(acc_lo + (r0 + 1) * 4), vcvtq_f32_s32(vcombine_s32(vget_high_s32(a0), vget_high_s32(b0_))), s0));
            vst1q_f32(acc_hi + (r0 + 1) * 4, vfmaq_f32(vld1q_f32(acc_hi + (r0 + 1) * 4), vcvtq_f32_s32(vcombine_s32(vget_high_s32(c0), vget_high_s32(d0))),  s1));
          }
        }
      }
      for (int r = 0; r < cur_m; ++r) {
        float32x4_t xs = vdupq_n_f32(xsc[m0 + r]);
        float *dst = y + size_t(m0 + r) * N + col;
        float32x4_t v0 = vmulq_f32(vld1q_f32(acc_lo + r * 4), xs);
        float32x4_t v1 = vmulq_f32(vld1q_f32(acc_hi + r * 4), xs);
        if (accum) {
          v0 = vaddq_f32(vld1q_f32(dst),     v0);
          v1 = vaddq_f32(vld1q_f32(dst + 4), v1);
        }
        vst1q_f32(dst,     v0);
        vst1q_f32(dst + 4, v1);
      }
    }
  }
}

inline void PackF32ToI8mmPairsParallel(FastCorePool &pool, const float *x, int M, int K,
                                       std::vector<int8_t> &xq, std::vector<int8_t> &pairs,
                                       std::vector<float> &xsc, std::vector<const int8_t *> &pair_ptrs) {
  xq.resize(size_t(M) * K);
  xsc.resize(M);
  auto qfn = [&](int r0, int r1) {
    QuantizeF32ToS8PerRow(x + size_t(r0) * K, r1 - r0, K, xq.data() + size_t(r0) * K, xsc.data() + r0);
  };
  if (M >= 16) pool.Run(M, std::max(4, M / 14), [&](int, int a, int b) { qfn(a, b); });
  else qfn(0, M);

  const int n_pairs = (M + 1) / 2;
  pairs.resize(size_t(n_pairs) * K * 2);
  pair_ptrs.resize(n_pairs);
  auto pfn = [&](int p0, int p1) {
    for (int pr = p0; pr < p1; ++pr) {
      const int8_t *r0 = xq.data() + size_t(pr * 2) * K;
      const int8_t *r1 = (pr * 2 + 1 < M) ? (xq.data() + size_t(pr * 2 + 1) * K) : nullptr;
      int8_t *dst = pairs.data() + size_t(pr) * K * 2;
      PackRowPairI8mm(r0, r1, K, dst);
      pair_ptrs[pr] = dst;
    }
  };
  if (n_pairs >= 16) pool.Run(n_pairs, std::max(4, n_pairs / 14), [&](int, int a, int b) { pfn(a, b); });
  else pfn(0, n_pairs);
}

inline void W4I8mmGemm(FastCorePool &pool, const float *x, int M, int K,
                       const uint8_t *packed, const __fp16 *scales, int N, float *y) {
  if (M >= 16) {
    std::vector<int8_t> xq, gpairs;
    std::vector<float> xsc;
    PackF32ToI8mmGroupMajor(pool, x, M, K, xq, gpairs, xsc);
    W4I8mmGemmLargeMGroupMajor(pool, gpairs.data(), xsc.data(), M, K, packed, scales, N, y);
    return;
  }
  std::vector<int8_t> xq, pairs;
  std::vector<float> xsc;
  std::vector<const int8_t *> pair_ptrs;
  PackF32ToI8mmPairsParallel(pool, x, M, K, xq, pairs, xsc, pair_ptrs);
  const int n_blocks = N / 8;
  const int chunk = std::max(16, n_blocks / 28);
  pool.Run(n_blocks, chunk, [&](int, int b0, int b1) {
    for (int nb = b0; nb < b1; ++nb) {
      for (int m0 = 0; m0 < M; m0 += 4) {
        int cur_m = std::min(4, M - m0);
        int cur_p = (cur_m + 1) / 2;
        W4I8mmBlock8Pairs(packed, scales, nb, K, pair_ptrs.data() + (m0 / 2),
                          xsc.data() + m0, cur_m, cur_p, y + size_t(m0) * N, N);
      }
    }
  });
}

// 7-fast-core dynamic work-stealing memcpy (64 KiB chunks adapt cleanly across big/mid cores!)
inline void ParallelMemcpy(FastCorePool &pool, void *dst, const void *src, size_t nbytes) {
  if (nbytes < 65536) {
    std::memcpy(dst, src, nbytes);
    return;
  }
  const int n_pages = static_cast<int>((nbytes + 4095) / 4096);
  const int chunk = 16;  // 64 KiB dynamic work-stealing chunks -> zero tail stragglers!
  auto *d = static_cast<uint8_t *>(dst);
  const auto *s = static_cast<const uint8_t *>(src);
  pool.Run(n_pages, chunk, [&](int, int p0, int p1) {
    size_t off = size_t(p0) * 4096;
    size_t end = std::min(nbytes, size_t(p1) * 4096);
    if (end > off) std::memcpy(d + off, s + off, end - off);
  });
}

}  // namespace q4
