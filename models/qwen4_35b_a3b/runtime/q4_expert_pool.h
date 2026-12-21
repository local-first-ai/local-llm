#pragma once
// Elastic CPU-RAM Expert Pool + Dual-Mode Prefill (Layer-Outer S<=1024 Mega_S4_v1) &
// Decode Verify (Single-Launch mailbox_v1 + EarlyRouter LES) Streamer for Qwen4-35B-A3B!

#include <arm_neon.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "q4_i8mm_pool.h"
#include "q4_cache_plan.h"
#include "q4_nnrt.h"
#include "q4_kv_cache.h"
#include "q4_next2.h"
#include "q4_cross_token.h"
#include "q4_hot_slots.h"
#include "q4_io_profile.h"
#include "q4_transfer.h"
#include "q4_predictors_i8mm.h"

namespace q4 {

inline void PinToFastCores() {
  cpu_set_t mask;
  CPU_ZERO(&mask);
  for (int c = 2; c <= 8; ++c) CPU_SET(c, &mask);
  sched_setaffinity(0, sizeof(mask), &mask);
}

struct ExpertStats {
  // Last descriptor publisher per layer, counted after the release barrier.
  enum Source { Ready, RamDemand, RamEarly, StorageDemand, StorageEarly, StorageNext, Sources };
  std::array<unsigned, Sources> last{};
  uint64_t l1_hits = 0;
  uint64_t l2_hits = 0;
  uint64_t ufs_reads = 0;
  uint64_t temporal_ram = 0, temporal_storage = 0, temporal_needed = 0;
  uint64_t early_prefetches = 0;
  uint64_t early_hits = 0;
  uint64_t next1_prefetches = 0;
  uint64_t next1_hits = 0;
  uint64_t preview_queued = 0, preview_canceled = 0, preview_needed = 0;
  uint64_t next2_prefetches = 0;
  uint64_t next2_hits = 0;
  double ufs_io_ms = 0.0;
  double l2_copy_ms = 0.0;
  double npu_moe_ms = 0.0;
  double merge_ms = 0.0;
  // Lightweight decode mailbox breakdown (w1_39 sub-timers)
  double dec_wait_early_ms = 0.0;
  double dec_wait_exact_ms = 0.0;
  double dec_help_l2_ms = 0.0;
  double dec_wait_rem_ms = 0.0;
};

class Q4ExpertPool {
 public:
  static constexpr int kLayers = 40;
  static constexpr int kExperts = 256;
  static constexpr int kTotalExperts = kLayers * kExperts;  // 10240
  // Keep speculative flash reads bounded so exact misses can start promptly.
  static constexpr int kEarlyL2 = 14;
  static constexpr int kEarlyUfs = 3;
  static constexpr int kNextUfs = 6;
  static constexpr float kEarlyL2Prob = 0.12f;
  static constexpr float kEarlyUfsProb = 0.30f;
  static constexpr float kNextProb = 0.21f;
  static constexpr size_t kExpBytes = 1622016;              // 396 * 4096 (exact 4KB-aligned!)
  static constexpr int kTopK = 8;
  static constexpr int kRankWeightOffset = 4224;
  static constexpr int kControlWords = kRankWeightOffset + 16 * kTopK;
  static constexpr int kHidden = 2048;
  static constexpr int32_t kIndexedMagic = 0x49445831;      // "IDX1"

  ~Q4ExpertPool() { Shutdown(); }

  bool Init(const std::string &experts_path, uint8_t *l1_dma_base, int l1_slots,
            double ram_gb, std::string *err = nullptr) {
    Shutdown();
    l1_base_ = l1_dma_base;
    l1_slots_ = l1_slots;
    transfers_.Reset(l1_slots);
    io_failed_.store(false);
    route_counts_ = nullptr;
    route_ids_ = nullptr;
    next2_ = Q4Next2{};
    preview_ = Q4Preview{};
    preview_cap_ = 0;

    // Open with O_DIRECT for raw 5.2 GB/s UFS 4.0 throughput (zero OS page-cache pollution!)
    if (experts_path.empty()) {
      ufs_fd_ = -1;
      o_direct_ = false;
    } else {
      ufs_fd_ = open(experts_path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
      if (ufs_fd_ < 0) {
        ufs_fd_ = open(experts_path.c_str(), O_RDONLY | O_CLOEXEC);
        if (ufs_fd_ < 0) {
          if (err) *err = "cannot open experts file: " + experts_path;
          return false;
        }
        o_direct_ = false;
      } else {
        o_direct_ = true;
      }
    }

    // Initialize L1 slot directory & LFU frequency table
    hot_slots_.Reset(l1_slots_);
    l1_tag_.assign(l1_slots_, -1);
    l1_last_use_.assign(l1_slots_, 0);
    l1_pinned_.assign(l1_slots_, 0);
    l1_busy_.assign(l1_slots_, 0);
    exp_to_l1_.assign(kTotalExperts, -1);
    exp_freq_.assign(kTotalExperts, 0);

    // Allocate elastic L2 CPU RAM pool according to --ram-gb!
    // Leave ~180 MiB headroom for runtime structures inside the user's budget.
    size_t budget_bytes = (ram_gb > 0.25) ? static_cast<size_t>((ram_gb - 0.18) * 1024.0 * 1024.0 * 1024.0) : 0;
    int target_l2 = static_cast<int>(budget_bytes / kExpBytes);
    target_l2 = std::clamp(target_l2, 0, kTotalExperts);
    l2_slots_ = target_l2;
    exp_to_l2_.assign(kTotalExperts, -1);
    l2_tag_.assign(l2_slots_, -1);
    l2_last_use_.assign(l2_slots_, 0);
    l2_ref_.assign(l2_slots_, 0);
    l2_writing_.assign(l2_slots_, 0);
    next_state_.assign(kTotalExperts, 0);
    next_l2_slot_.assign(kTotalExperts, -1);
    next_src_tag_.assign(kTotalExperts, 0);
    next_waiters_.assign(kTotalExperts, NextWaiter{});
    pred_next1_cache_.assign(size_t(kLayers) * Q4PredictorEngine::kMaxM * kExperts, 0.0f);
    for (int e = 0; e < kExperts; ++e) {
      pf_grp_toks_[e].reserve(64);
      pf_grp_wts_[e].reserve(64);
    }

    if (l2_slots_ > 0) {
      // Allocate in 64-slot (~99 MiB) 4KB-aligned slabs so O_DIRECT reads directly into L2 RAM!
      const int slabs = (l2_slots_ + kSlabSlots - 1) / kSlabSlots;
      l2_slabs_.resize(slabs, nullptr);
      for (int s = 0; s < slabs; ++s) {
        int cnt = std::min(kSlabSlots, l2_slots_ - s * kSlabSlots);
        void *p = nullptr;
        if (posix_memalign(&p, 4096, size_t(cnt) * kExpBytes) != 0 || !p) {
          // Gracefully cap L2 slots to what actually allocated
          l2_slots_ = s * kSlabSlots;
          l2_slabs_.resize(s);
          l2_tag_.resize(l2_slots_);
          l2_last_use_.resize(l2_slots_);
          break;
        }
        l2_slabs_[s] = static_cast<uint8_t *>(p);
      }
      // Parallel 8-thread page pre-fault BEFORE O_DIRECT preload (eliminates ~1.5M kernel minor page faults:
      // increases preload throughput from 1.6 GB/s -> ~5.2 GB/s, saving ~2.7 seconds at model load!)
      if (!l2_slabs_.empty()) {
        std::atomic<size_t> next_slab{0};
        const int n_pf = std::min<int>(8, static_cast<int>(l2_slabs_.size()));
        std::vector<std::thread> pft;
        pft.reserve(n_pf);
        for (int t = 0; t < n_pf; ++t) {
          pft.emplace_back([&]() {
            while (true) {
              size_t si = next_slab.fetch_add(1, std::memory_order_relaxed);
              if (si >= l2_slabs_.size()) break;
              int cnt = std::min(kSlabSlots, l2_slots_ - static_cast<int>(si) * kSlabSlots);
              size_t bytes = size_t(cnt) * kExpBytes;
              uint8_t *base = l2_slabs_[si];
              for (size_t off = 0; off < bytes; off += 4096) base[off] = 0;
            }
          });
        }
        for (auto &th : pft) th.join();
      }
    }

    // Allocate 6 per-worker 4KB-aligned O_DIRECT bounce buffers (6 * 1.55 MiB = 9.3 MiB, pre-faulted!)
    for (int t = 0; t < kIoThreads; ++t) {
      void *p = nullptr;
      if (posix_memalign(&p, 4096, kExpBytes) != 0 || !p) {
        if (err) *err = "failed to alloc O_DIRECT bounce buffer";
        Shutdown();
        return false;
      }
      bounce_[t] = static_cast<uint8_t *>(p);
      for (size_t off = 0; off < kExpBytes; off += 4096) bounce_[t][off] = 0;
    }

    StartIoWorkers();
    StartDecodePool();

    std::fprintf(stderr, "[Q4-Pool] init: L1=%d slots (%.1f MiB DMA), L2=%d slots (%.2f GiB RAM, target=%.1f GB), O_DIRECT=%d\n",
                 l1_slots_, (l1_slots_ * double(kExpBytes)) / 1048576.0,
                 l2_slots_, (l2_slots_ * double(kExpBytes)) / 1073741824.0, ram_gb, o_direct_ ? 1 : 0);
    return true;
  }

  // Use the existing L1 and L2 banks. Read into an aligned bounce buffer
  // for DMA slots, since their mappings need not support direct reads.
  bool PreloadRanked() {
    if (ufs_fd_ < 0 || l2_slots_ < 512) return true;
    const auto plan = PlanCache(l1_slots_, l2_slots_);
    std::atomic<int> next{0};
    std::atomic<bool> ok{true};
    const int seed = static_cast<int>(plan.dma.size());
    const int count = seed + static_cast<int>(plan.ram.size());
    std::vector<std::thread> readers;
    for (int t = 0; t < kIoThreads; ++t) {
      readers.emplace_back([&, t] {
        PinToCpu(t + 2);
        while (ok.load(std::memory_order_relaxed)) {
          int i = next.fetch_add(1, std::memory_order_relaxed);
          if (i >= count) break;
          int gid = i < seed ? plan.dma[i] : plan.ram[i - seed];
          auto *dst = i < seed ? bounce_[t] : L2Ptr(i - seed);
          if (!PreadExact(dst, static_cast<off_t>(gid) * kExpBytes)) {
            ok.store(false);
            break;
          }
          if (i < seed) CopyToL1NonTemporal(l1_base_ + size_t(i) * kExpBytes, dst, kExpBytes);
        }
      });
    }
    for (auto &worker : readers) worker.join();
    if (!ok) return false;
    for (int i = 0; i < seed; ++i) {
      exp_to_l1_[plan.dma[i]] = i;
      l1_tag_[i] = plan.dma[i];
    }
    l2_free_list_.clear();
    for (int i = 0; i < l2_slots_; ++i) {
      if (i >= static_cast<int>(plan.ram.size())) {
        l2_free_list_.push_back(i);
        continue;
      }
      exp_to_l2_[plan.ram[i]] = i;
      l2_tag_[i] = plan.ram[i];
      l2_last_use_[i] = 1;
    }
    return true;
  }

  void Shutdown() {
    WaitPrefillBgMerge();
    EndPrefillStream();
    StopDecodePool();
    StopIoWorkers();
    for (auto *p : l2_slabs_) std::free(p);
    l2_slabs_.clear();
    for (int t = 0; t < kIoThreads; ++t) {
      std::free(bounce_[t]);
      bounce_[t] = nullptr;
    }
    if (ufs_fd_ >= 0) { close(ufs_fd_); ufs_fd_ = -1; }
    l2_slots_ = 0;
  }

  // Configure only with no active generation. A different worker count
  // reuses the already allocated aligned buffers from prefill.
  bool ConfigureDecodeIo(int readers, bool profile) {
    if (readers < 2 || readers > IoProfile::kReaders) return false;
    if (readers != decode_readers_) {
      bool restart = dec_started_;
      if (restart) StopDecodePool();
      decode_readers_ = readers;
      if (restart) StartDecodePool();
    }
    if (profile && !io_profile_) io_profile_ = std::make_unique<IoProfile>();
    if (!profile) io_profile_.reset();
    return true;
  }
  void ResetIoProfile() { if (io_profile_) io_profile_->Reset(); }
  bool WriteIoProfile(std::ostream &out) const { return io_profile_ && io_profile_->Write(out); }

  void SplitDemand(bool ram, bool storage) { transfers_.Configure(ram, storage); }
  int L1Slots() const { return l1_slots_; }
  int L2Slots() const { return l2_slots_; }
  const ExpertStats &Stats() const { return stats_; }
  bool ReadsOk() const { return !io_failed_.load(std::memory_order_relaxed); }
  bool SetPreview(const std::string &path, int cap, float threshold) {
    preview_cap_ = 0;
    if (cap == 0) return true;
    const bool valid = threshold == -1.f || (threshold >= 0.f && threshold <= 1.f);
    if (cap < 0 || cap > 4 || !valid || !preview_.Load(path)) return false;
    preview_cap_ = cap;
    preview_prob_ = threshold;
    return true;
  }
  bool LoadNext2(const std::string &path) { return next2_.Load(path); }
  void CaptureRoutes(uint8_t *ids) { route_ids_ = ids; }
  void CountRoutes(int32_t *counts) { route_counts_ = counts; }
  void ConfigureCrossToken(bool replace, bool prefetch) {
    temporal_.reset();
    temporal_active_ = false;
    protect_ram_ = false;
    temporal_replace_ = replace;
    temporal_prefetch_ = prefetch;
    if (replace || prefetch) temporal_ = std::make_unique<CrossToken>();
  }

  void BeginCrossToken(bool single_token) {
    temporal_active_ = bool(temporal_);
    protect_ram_ = temporal_active_ && temporal_replace_ && single_token;
    if (temporal_) temporal_->Reset();
    temporal_pick_.fill(-1);
  }

  void EndCrossToken() { temporal_active_ = protect_ram_ = false; }

  void CommitCrossToken(int accepted) {
    if (temporal_active_) temporal_->Commit(accepted);
  }

  // The preceding verifier drained its queues. Start the first two layers
  // before the next graph launch. Later layers use the same queues at L-2.
  void StartCrossPrefetch() {
    if (!temporal_active_ || !temporal_prefetch_ || !l2_slots_) return;
    StartTemporalLayers(0, 2);
  }

  void ResetStats() { stats_ = {}; }
  void ResetFreq() { std::fill(exp_freq_.begin(), exp_freq_.end(), 0); }
  void SetEarlyCaps(int l2_cap, int ufs_cap) {
    early_l2_cap_ = std::max(0, l2_cap);
    early_ufs_cap_ = std::max(0, ufs_cap);
  }
  void SetPredictorEngine(const Q4PredictorEngine *pred, bool enable = true) {
    pred_ = pred;
    use_predictors_ = (pred != nullptr && pred->Loaded() && enable);
  }
  void SetNextCaps(int next1_ufs, int next2_ufs, int max_spec_ufs = 2) {
    next1_ufs_cap_ = std::max(0, next1_ufs);
    next2_ufs_cap_ = std::max(0, next2_ufs);
    max_spec_ufs_ = std::clamp(max_spec_ufs, 0, 4);
  }
  void SetProbThresholds(float early_l2_p, float early_ufs_p, float next1_p, float next2_p) {
    early_l2_prob_ = early_l2_p;
    early_ufs_prob_ = early_ufs_p;
    next1_prob_ = next1_p;
    next2_prob_ = next2_p;
  }
  void DecayDecodeFreq() {
    std::lock_guard<std::mutex> lk(dec_mu_);
    for (auto &f : exp_freq_) f >>= 1;
  }

  // Exact Qwen4 top-8 routing from FP16 logits[S, 256] (100% mathematically identical to softmax->topk(8)->renorm,
  // because exp() is strictly monotonic and the 256-way softmax denominator cancels identically in top-8 renorm!).
  // Computes ONLY 8 exp() per token instead of 256 (32x fewer exp!) + 7-core or Big3 parallel when S >= 64!
  static void RouteTop8(const __fp16 *logits_f16, int S, int32_t *top_ids, float *top_wts,
                        FastCorePool *pool = nullptr, bool use_big3 = false) {
    auto fn = [&](int r0, int r1) {
      for (int r = r0; r < r1; ++r) {
        const __fp16 *lr = logits_f16 + size_t(r) * kExperts;
        float topv[kTopK];
        int32_t topi[kTopK];
        for (int k = 0; k < kTopK; ++k) { topv[k] = -1e30f; topi[k] = kExperts; }
        for (int e = 0; e < kExperts; ++e) {
          float v = static_cast<float>(lr[e]);
          if (v > topv[kTopK - 1]) {
            int pos = kTopK - 1;
            while (pos > 0 && v > topv[pos - 1]) {
              topv[pos] = topv[pos - 1];
              topi[pos] = topi[pos - 1];
              --pos;
            }
            topv[pos] = v;
            topi[pos] = e;
          }
        }
        const float mx = topv[0];
        float wsum = 0.0f;
        float ex[kTopK];
        for (int k = 0; k < kTopK; ++k) {
          ex[k] = std::exp(topv[k] - mx);
          wsum += ex[k];
        }
        const float winv = 1.0f / std::max(wsum, 1e-12f);
        for (int k = 0; k < kTopK; ++k) {
          top_ids[r * kTopK + k] = topi[k];
          top_wts[r * kTopK + k] = ex[k] * winv;
        }
      }
    };
    if (pool && S >= 64) {
      if (use_big3) {
        pool->RunBig3(S, std::max(16, S / 12), [&](int, int a, int b) { fn(a, b); });
      } else {
        pool->Run(S, std::max(16, S / 14), [&](int, int a, int b) { fn(a, b); });
      }
    } else {
      fn(0, S);
    }
  }

  // =========================================================================
  // Overlapped Prefill Chunk-0 Expert Prefetch + Zero-Wait Background UFS Ahead-Streaming!
  //   Called immediately after Chunk 0 of Layer `l` finishes q4_{linear,full}_s256!
  //   1. Loads Chunk 0's unique experts (~115 experts = ~65% of layer!) straight into l1_bank_
  //      while NPU runs Chunks 1, 2, 3 (g_lin256_/g_full256_ NEVER touch l1_bank_!).
  //   2. Use available RAM slots for likely experts from upcoming layers.
  // =========================================================================
  void ResetPrefillBgStream() {
    bg_stream_hits_ = 0;
  }

  void SetDmaPause(bool pause) {
    bool prev = dma_pause_.exchange(pause, std::memory_order_acq_rel);
    if (prev && !pause) {
      std::lock_guard<std::mutex> lk(dma_pause_mu_);
      dma_pause_cv_.notify_all();
    }
  }

  // Copy in 64 KB chunks sleeping at 0% CPU whenever 7-core res_cp holds the DMA bus!
  void CopyToL1Paced(uint8_t *dst, const uint8_t *src, size_t nbytes) const {
    constexpr size_t kChunk = 65536;
    for (size_t off = 0; off < nbytes; off += kChunk) {
      if (dma_pause_.load(std::memory_order_acquire)) {
        std::unique_lock<std::mutex> lk(dma_pause_mu_);
        dma_pause_cv_.wait(lk, [&]() { return !dma_pause_.load(std::memory_order_acquire); });
      }
      size_t len = std::min(kChunk, nbytes - off);
      std::memcpy(dst + off, src + off, len);
    }
  }

  // Launch continuous 6-thread pure O_DIRECT UFS 4.0 prefill streamer (pinned to {2..7}, NEVER touches DMA!)
  // Fetch likely experts in file order into recycled slots while
  // prioritizing any demand misses for the active layer!
  void BeginPrefillStream(int n_readers = 6) {
    EndPrefillStream();
    if (ufs_fd_ < 0 || l2_slots_ <= 0) return;
    pf_stream_active_ = true;
    pf_stop_.store(false, std::memory_order_release);
    pf_state_.assign(kTotalExperts, 0);
    pf_slot_.assign(kTotalExperts, -1);
    pf_free_l2_.clear();
    pf_demand_q_.clear();
    for (int s = 0; s < l2_slots_; ++s) {
      int g = l2_tag_[s];
      if (g >= 0 && g < kTotalExperts) {
        pf_state_[g] = 2;  // READY in L2
        pf_slot_[g] = s;
      } else {
        pf_free_l2_.push_back(s);
      }
    }
    // Layer zero has completed. Check the live directory for every other
    // layer, since a prior generation may have evicted startup entries.
    pf_stream_gid_ = kExperts;
    bg_stream_hits_ = 0;

    // Pure O_DIRECT UFS threads on Mid cores {2,3,4,5}: keeps Little {0,1} 100% idle for UFS IRQs & Big/Prime {6,7,8} 100% free!
    static constexpr int kUfsCpus[6] = {2, 3, 4, 5, 2, 3};
    const int n_rd = std::clamp(n_readers, 1, 6);
    pf_readers_.reserve(n_rd);
    for (int t = 0; t < n_rd; ++t) {
      pf_readers_.emplace_back([this, t]() {
        PinToCpu(kUfsCpus[t]);
        while (true) {
          PfDemandJob dj{};
          bool is_demand = false;
          int bg_gid = -1;
          int bg_slot = -1;
          {
            std::unique_lock<std::mutex> lk(pf_mu_);
            pf_cv_.wait(lk, [&]() {
              if (pf_stop_.load(std::memory_order_acquire)) return true;
              if (!pf_demand_q_.empty()) return true;
              if (!pf_free_l2_.empty() && pf_stream_gid_ < (kLayers - 1) * kExperts) return true;
              return false;
            });
            if (pf_stop_.load(std::memory_order_acquire)) break;
            if (!pf_demand_q_.empty()) {
              dj = pf_demand_q_.front();
              pf_demand_q_.pop_front();
              is_demand = true;
            } else {
              // Skip the coldest 56 predictions only in the background
              // scan. An exact route always takes the demand queue.
              while (pf_stream_gid_ < (kLayers - 1) * kExperts &&
                     (pf_state_[pf_stream_gid_] != 0 ||
                      kCacheRank[pf_stream_gid_ / kExperts][pf_stream_gid_ % kExperts] >= 200)) {
                ++pf_stream_gid_;
              }
              if (pf_stream_gid_ < (kLayers - 1) * kExperts && !pf_free_l2_.empty()) {
                bg_gid = pf_stream_gid_++;
                bg_slot = pf_free_l2_.back();
                pf_free_l2_.pop_back();
                pf_state_[bg_gid] = 1;  // READING
                pf_slot_[bg_gid] = bg_slot;
              } else {
                continue;
              }
            }
          }
          if (is_demand) {
            PreadExact(dj.dst, static_cast<off_t>(dj.gid) * kExpBytes);
            {
              std::lock_guard<std::mutex> lk(pf_mu_);
              if (dj.l2_slot >= 0) {
                l2_tag_[dj.l2_slot] = dj.gid;
                exp_to_l2_[dj.gid] = dj.l2_slot;
                l2_last_use_[dj.l2_slot] = tick_ + 1;
                pf_slot_[dj.gid] = dj.l2_slot;
                pf_state_[dj.gid] = 2;
              } else {
                pf_state_[dj.gid] = 0;
              }
              if (dj.done_cnt) dj.done_cnt->fetch_add(1, std::memory_order_release);
            }
            pf_done_cv_.notify_all();
          } else {
            PreadExact(L2Ptr(bg_slot), static_cast<off_t>(bg_gid) * kExpBytes);
            {
              std::lock_guard<std::mutex> lk(pf_mu_);
              l2_tag_[bg_slot] = bg_gid;
              exp_to_l2_[bg_gid] = bg_slot;
              l2_last_use_[bg_slot] = tick_ + 1000000ULL;
              pf_state_[bg_gid] = 2;
              bg_stream_hits_++;
            }
            pf_done_cv_.notify_all();
          }
        }
      });
    }
  }

  // Immediately recycle cold L2 slots of finished layer `l` into pf_free_l2_ (keeping top `keep` hottest for Decode!)
  void RecyclePrefillLayerL2(int layer) {
    if (!pf_stream_active_ || l2_slots_ <= 0 || layer < 0 || layer >= kLayers - 1) return;
    // Leave ~640 slots (2.5 full layers) of continuous streaming headroom so pf_free_l2_ NEVER starves pf_readers_!
    const int keep = std::max(0, std::max(0, l2_slots_ - 640) / kLayers);
    std::vector<std::pair<uint32_t, int>> owned;
    owned.reserve(kExperts);
    {
      std::lock_guard<std::mutex> lk(pf_mu_);
      const int base = layer * kExperts;
      if (pf_stream_gid_ < (layer + 1) * kExperts) pf_stream_gid_ = (layer + 1) * kExperts;
      for (int e = 0; e < kExperts; ++e) {
        int g = base + e;
        if (pf_state_[g] == 2 && pf_slot_[g] >= 0) {
          owned.push_back({exp_freq_[g], g});
        }
      }
      if (static_cast<int>(owned.size()) > keep) {
        std::nth_element(owned.begin(), owned.begin() + keep, owned.end(),
                         [](const auto &a, const auto &b) { return a.first > b.first; });
        for (size_t i = static_cast<size_t>(keep); i < owned.size(); ++i) {
          int g = owned[i].second;
          int s = pf_slot_[g];
          if (s >= 0 && l2_tag_[s] == g) {
            exp_to_l2_[g] = -1;
            l2_tag_[s] = -1;
            l2_last_use_[s] = 0;
            pf_slot_[g] = -1;
            pf_state_[g] = 0;
            pf_free_l2_.push_back(s);
          }
        }
      }
    }
    pf_cv_.notify_all();
  }

  void EndPrefillStream() {
    WaitPrefillPrefetch();
    if (!pf_stream_active_) return;
    {
      std::lock_guard<std::mutex> lk(pf_mu_);
      pf_stop_.store(true, std::memory_order_release);
    }
    pf_cv_.notify_all();
    for (auto &th : pf_readers_) if (th.joinable()) th.join();
    pf_readers_.clear();
    pf_stream_active_ = false;
  }

  // Reset prefill frequency counts at end of Prefill so Decode hot experts are NOT blocked by prefill counts (30..200)!
  void EndPrefill() {
    WaitPrefillBgMerge();
    EndPrefillStream();
    // The accumulator can still be in use until WaitPrefillBgMerge returns.
    std::vector<float>().swap(prefill_acc_);
    std::lock_guard<std::mutex> lk(dec_mu_);
    std::fill(exp_freq_.begin(), exp_freq_.end(), 0U);
    std::fill(l2_ref_.begin(), l2_ref_.end(), 0U);
    std::fill(l2_writing_.begin(), l2_writing_.end(), 0U);
    std::fill(next_state_.begin(), next_state_.end(), 0U);
    std::fill(next_l2_slot_.begin(), next_l2_slot_.end(), -1);
    std::fill(next_src_tag_.begin(), next_src_tag_.end(), 0U);
    l2_free_list_.clear();
    for (int s = 0; s < l2_slots_; ++s) {
      int g = l2_tag_[s];
      if (g >= 0 && g < kTotalExperts) {
        exp_freq_[g] = 1U;  // Gentle prior for prefill-seeded L2 experts
        l2_last_use_[s] = 1ULL;
      } else {
        l2_free_list_.push_back(s);
      }
    }
  }

  bool HasPrefillBgMerge() const { return bg_merge_thr_.joinable(); }

  void WaitPrefillBgMerge() {
    if (bg_merge_thr_.joinable()) {
      auto t0 = std::chrono::steady_clock::now();
      bg_merge_thr_.join();
      stats_.merge_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
  }

  // Overlapped Chunk-0 L1 DMA prefetch using 2 paced copiers on {6, 8} (ZERO UFS contention, ZERO cpu7 collision!)
  void KickPrefillChunk0Prefetch(int layer, const __fp16 *chunk0_logits_f16, int S_chunk, FastCorePool *pool = nullptr) {
    if (prefill_pref_active_) WaitPrefillPrefetch();
    std::vector<int32_t> top_ids(size_t(S_chunk) * kTopK);
    std::vector<float> top_wts(size_t(S_chunk) * kTopK);
    // Run RouteTop8 on Big+Prime {6,7,8} so it NEVER stalls behind Mid-core {2..5} UFS readers!
    if (pool && S_chunk >= 64) {
      pool->RunBig3(S_chunk, 32, [&](int, int a, int b) {
        RouteTop8(chunk0_logits_f16 + size_t(a) * kExperts, b - a,
                  top_ids.data() + size_t(a) * kTopK, top_wts.data() + size_t(a) * kTopK, nullptr);
      });
    } else {
      RouteTop8(chunk0_logits_f16, S_chunk, top_ids.data(), top_wts.data(), nullptr);
    }

    uint16_t cnt[kExperts] = {};
    std::vector<int> eids;
    eids.reserve(kExperts);
    for (int i = 0; i < S_chunk * kTopK; ++i) {
      int e = top_ids[i];
      if (cnt[e] == 0) eids.push_back(e);
      cnt[e]++;
    }
    std::sort(eids.begin(), eids.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
    const int cap = std::min(std::max(0, l1_slots_ - 16), 160);
    if (static_cast<int>(eids.size()) > cap) eids.resize(cap);

    std::fill(l1_pinned_.begin(), l1_pinned_.end(), 0);
    pref_jobs_.clear();
    pref_jobs_.reserve(eids.size());

    if (pf_stream_active_) {
      std::lock_guard<std::mutex> lk(pf_mu_);
      if (pf_stream_gid_ < layer * kExperts) pf_stream_gid_ = layer * kExperts;
      // Only enqueue Chunk-0 experts that are ALREADY in L2 or currently in-flight from UFS, plus elevator-sorted demand misses!
      std::vector<PfDemandJob> new_demands;
      new_demands.reserve(eids.size());
      for (int e : eids) {
        int gid = layer * kExperts + e;
        int s = exp_to_l1_[gid];
        if (s >= 0) {
          l1_pinned_[s] = 1;
          l1_last_use_[s] = ++tick_;
          continue;
        }
        int st = pf_state_[gid];
        if (st == 0 && pf_free_l2_.empty()) {
          // No free L2 slot right now -> let RunPrefillLayer handle via bounce buffer later
          continue;
        }
        int ns = AllocL1Slot();
        EvictL1Slot(ns);
        l1_tag_[ns] = gid;
        l1_pinned_[ns] = 1;
        l1_last_use_[ns] = ++tick_;
        exp_to_l1_[gid] = ns;
        if (st == 2) {
          int l2s = pf_slot_[gid];
          l2_last_use_[l2s] = tick_;
          stats_.l2_hits++;
          pref_jobs_.push_back(PrefillLoadJob{gid, ns, l2s, -1});
        } else if (st == 1) {
          int l2s = pf_slot_[gid];
          stats_.l2_hits++;
          pref_jobs_.push_back(PrefillLoadJob{gid, ns, l2s, 1});  // l2_admit==1 signals wait for pf_state_==2
        } else {
          // Demand-queue directly into a free L2 slot (sorted by ascending gid below for 5.06 GB/s UFS elevator scan!)
          int as = pf_free_l2_.back();
          pf_free_l2_.pop_back();
          pf_state_[gid] = 1;
          pf_slot_[gid] = as;
          stats_.ufs_reads++;
          new_demands.push_back(PfDemandJob{gid, L2Ptr(as), as, nullptr});
          pref_jobs_.push_back(PrefillLoadJob{gid, ns, as, 1});
        }
      }
      if (!new_demands.empty()) {
        std::sort(new_demands.begin(), new_demands.end(), [](const PfDemandJob &a, const PfDemandJob &b) {
          return a.gid < b.gid;
        });
        for (const auto &dj : new_demands) pf_demand_q_.push_back(dj);
      }
      pf_cv_.notify_all();
    } else {
      for (int e : eids) {
        int gid = layer * kExperts + e;
        int s = exp_to_l1_[gid];
        if (s >= 0) { l1_pinned_[s] = 1; l1_last_use_[s] = ++tick_; continue; }
        int ns = AllocL1Slot();
        EvictL1Slot(ns);
        l1_tag_[ns] = gid; l1_pinned_[ns] = 1; l1_last_use_[ns] = ++tick_; exp_to_l1_[gid] = ns;
        int l2s = exp_to_l2_[gid];
        if (l2s >= 0) { l2_last_use_[l2s] = tick_; stats_.l2_hits++; }
        else { stats_.ufs_reads++; }
        pref_jobs_.push_back(PrefillLoadJob{gid, ns, l2s, -1});
      }
    }
    if (pref_jobs_.empty()) return;

    pref_next_idx_.store(0, std::memory_order_relaxed);
    prefill_pref_active_ = true;
    // Launch 2 paced DMA copiers on {6, 8} (avoids cpu7 main thread & {2..5} UFS readers!)
    copier_threads_.clear();
    const int n_cp = pf_stream_active_ ? 2 : std::min(2, kIoThreads);
    static constexpr int kCopierCpus[2] = {6, 8};
    for (int t = 0; t < n_cp; ++t) {
      copier_threads_.emplace_back([this, t]() {
        PinToCpu(kCopierCpus[t]);
        while (true) {
          size_t ji = pref_next_idx_.fetch_add(1, std::memory_order_relaxed);
          if (ji >= pref_jobs_.size()) break;
          const auto &jb = pref_jobs_[ji];
          uint8_t *dst = l1_base_ + size_t(jb.l1_slot) * kExpBytes;
          if (pf_stream_active_) {
            if (jb.l2_admit == 1) {
              std::unique_lock<std::mutex> lk(pf_mu_);
              pf_done_cv_.wait(lk, [&]() { return pf_state_[jb.gid] == 2 || pf_stop_.load(std::memory_order_acquire); });
              if (pf_stop_.load(std::memory_order_acquire)) break;
            }
            CopyToL1Paced(dst, L2Ptr(jb.l2_slot), kExpBytes);
          } else if (jb.l2_slot >= 0) {
            CopyToL1Paced(dst, L2Ptr(jb.l2_slot), kExpBytes);
          } else {
            PreadExact(bounce_[t], static_cast<off_t>(jb.gid) * kExpBytes);
            CopyToL1Paced(dst, bounce_[t], kExpBytes);
          }
        }
      });
    }
  }

  void WaitPrefillPrefetch() {
    if (!prefill_pref_active_) return;
    SetDmaPause(false);
    auto t0 = std::chrono::steady_clock::now();
    for (auto &th : copier_threads_) if (th.joinable()) th.join();
    copier_threads_.clear();
    stats_.ufs_io_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    prefill_pref_active_ = false;
  }

  // =========================================================================
  // Mode 1: Layer-Outer S<=1024 Prefill MoE via Mega_S4_v1 + 7-Core Fused Merge & HC_Inject!
  //   - Executes ALL S tokens of layer `l` at once (reads every cold expert from UFS AT MOST ONCE!).
  //   - ZERO uncached DMA readback for L2 seeding: O_DIRECT reads straight into L2 RAM then copies to L1!
  //   - Fuses weighted FP32 merge + shared_out ResAdd + 4-stream HC_Inject directly into `hyper_next_f16`!
  //   - If `last_token_only == true` (Layer 39!), runs ONLY token `S-1` (saves ~175 cold expert reads!).
  // =========================================================================
  bool RunPrefillLayer(int layer, int S, const __fp16 *moe_in_f16, const __fp16 *router_logits_f16,
                       const __fp16 *shared_out_f16, const __fp16 *hyper_mid_f16,
                       const __fp16 *moe_hdown_inj_f16, FastCorePool *pool,
                       NnrtGraph *mega_graph, __fp16 *hyper_next_f16, bool last_token_only = false,
                       bool overlap_final_merge = false, std::string *err = nullptr) {
    WaitPrefillBgMerge();
    WaitPrefillPrefetch();
    const int tok_start = last_token_only ? (S - 1) : 0;
    const int active_S = S - tok_start;
    if (prefill_top_ids_.size() < size_t(active_S) * kTopK) {
      prefill_top_ids_.resize(size_t(active_S) * kTopK);
      prefill_top_wts_.resize(size_t(active_S) * kTopK);
    }
    // Dispatch strictly on Big+Prime {6,7,8} while continuous O_DIRECT UFS readers hold Mid cores {2..5}!
    auto run_pf = [&](int total, int chunk, auto &&fn) {
      if (!pool) { fn(0, 0, total); return; }
      if (pf_stream_active_) pool->RunBig3(total, chunk, fn);
      else pool->Run(total, chunk, fn);
    };
    RouteTop8(router_logits_f16 + size_t(tok_start) * kExperts, active_S,
              prefill_top_ids_.data(), prefill_top_wts_.data(), pool, pf_stream_active_);
    const int32_t *top_ids = prefill_top_ids_.data();
    const float *top_wts = prefill_top_wts_.data();

    // Group tokens by expert ID [0..255] using persistent zero-alloc vectors!
    for (int e = 0; e < kExperts; ++e) {
      pf_grp_toks_[e].clear();
      pf_grp_wts_[e].clear();
    }
    for (int i = 0; i < active_S; ++i) {
      int tok = tok_start + i;
      for (int k = 0; k < kTopK; ++k) {
        int e = top_ids[i * kTopK + k];
        pf_grp_toks_[e].push_back(tok);
        pf_grp_wts_[e].push_back(top_wts[i * kTopK + k]);
      }
    }

    std::vector<int> active_eids;
    active_eids.reserve(kExperts);
    for (int e = 0; e < kExperts; ++e) {
      if (!pf_grp_toks_[e].empty()) {
        active_eids.push_back(e);
        // Record exact prompt routing frequency so L2 LFU-LRU keeps hot experts resident for Decode!
        exp_freq_[layer * kExperts + e] += static_cast<uint32_t>(pf_grp_toks_[e].size());
      }
    }
    if (route_ids_ && layer < Q4Next2::kLayers + 2 && active_S == 1024) {
      std::copy_n(top_ids, 1024 * kTopK, route_ids_ + layer * 1024 * kTopK);
    }
    if (route_counts_) {
      for (int e = 0; e < kExperts; ++e)
        route_counts_[layer * kExperts + e] = static_cast<int32_t>(pf_grp_toks_[e].size());
    }
    // Sort by descending token count for optimal 4-AiCore snake-balancing in Mega_S4_v1!
    std::sort(active_eids.begin(), active_eids.end(), [&](int a, int b) {
      return pf_grp_toks_[a].size() > pf_grp_toks_[b].size();
    });

    // Copy moe_in[0..S-1, 2048] into Mega_S4 input hidden[1024, 2048] ONLY if not already placed directly in DMA!
    if (moe_in_f16 != nullptr) {
      auto x_buf = mega_graph->In("hidden");
      ParallelMemcpy(*pool, x_buf.data, moe_in_f16, size_t(S) * kHidden * sizeof(__fp16));
    }
    auto slots_buf = mega_graph->In("slot");
    auto y_buf = mega_graph->Out("output");

    // Reuse the FP32 accumulator across every layer of this prompt.
    const size_t acc_elems = size_t(active_S) * kHidden;
    if (prefill_acc_.size() < acc_elems) prefill_acc_.resize(acc_elems);
    if (pool && active_S >= 64) {
      run_pf(active_S, std::max(16, active_S / 12), [&](int, int r0, int r1) {
        std::memset(prefill_acc_.data() + size_t(r0) * kHidden, 0, size_t(r1 - r0) * kHidden * sizeof(float));
      });
    } else {
      std::memset(prefill_acc_.data(), 0, acc_elems * sizeof(float));
    }
    float *acc_ptr = prefill_acc_.data();
    if (prefill_tok_list_.size() < size_t(active_S)) {
      prefill_tok_list_.resize(size_t(active_S));
      prefill_tok_cnt_.resize(size_t(active_S));
    }

    const int max_wave_exp = std::min(l1_slots_, 160);
    const int seed_budget = (l2_slots_ > 0 && !last_token_only) ? std::max(0, l2_slots_ / kLayers) : 0;
    int seeded_this_layer = 0;

    // Pre-plan all waves up front so Wave (w+1) L1 preload overlaps behind Wave (w) Mega_S4_v1 + merge!
    std::vector<std::vector<int>> waves;
    for (size_t pos = 0; pos < active_eids.size(); ) {
      std::vector<int> wave;
      int wave_rows = 0;
      while (pos < active_eids.size() && static_cast<int>(wave.size()) < max_wave_exp) {
        int e = active_eids[pos];
        int rc = static_cast<int>(pf_grp_toks_[e].size());
        if (!wave.empty() && wave_rows + rc > 4096) break;
        wave.push_back(e);
        wave_rows += rc;
        ++pos;
      }
      waves.push_back(std::move(wave));
    }

    struct LoadJob { int gid; int l1_slot; int l2_slot; int l2_admit; };
    bool next_wave_io_active = false;
    std::vector<LoadJob> next_jobs;
    std::atomic<size_t> next_wave_idx{0};
    std::vector<std::thread> next_wave_copiers;

    auto wait_next_wave = [&]() {
      if (!next_wave_io_active) return;
      SetDmaPause(false);
      for (auto &th : next_wave_copiers) if (th.joinable()) th.join();
      next_wave_copiers.clear();
      next_wave_io_active = false;
    };

    for (size_t w_idx = 0; w_idx < waves.size(); ++w_idx) {
      const auto &wave = waves[w_idx];

      // 1. Wait for any overlapped Wave-(w) preload & load remaining missing experts!
      auto t_io0 = std::chrono::steady_clock::now();
      wait_next_wave();
      std::fill(l1_pinned_.begin(), l1_pinned_.end(), 0);
      std::vector<int> wave_slots(wave.size(), -1);
      std::vector<LoadJob> jobs;
      jobs.reserve(wave.size());

      // First pin existing L1 hits (including experts preloaded during Chunk-0 or Wave w-1!)
      for (size_t wi = 0; wi < wave.size(); ++wi) {
        int gid = layer * kExperts + wave[wi];
        int s = exp_to_l1_[gid];
        if (s >= 0) {
          l1_pinned_[s] = 1;
          l1_last_use_[s] = ++tick_;
          wave_slots[wi] = s;
          stats_.l1_hits++;
        }
      }
      // Allocate L1 slots and submit any cold misses as Priority-0 Demand UFS reads into continuous streamer!
      std::vector<int> wait_gids;
      std::vector<std::pair<int, int>> bounce_jobs;  // (gid, l1_slot) if no free L2 slots exist
      if (pf_stream_active_) {
        std::lock_guard<std::mutex> lk(pf_mu_);
        std::vector<PfDemandJob> new_demands;
        new_demands.reserve(wave.size());
        for (size_t wi = 0; wi < wave.size(); ++wi) {
          if (wave_slots[wi] >= 0) continue;
          int gid = layer * kExperts + wave[wi];
          int s = AllocL1Slot();
          EvictL1Slot(s);
          l1_tag_[s] = gid; l1_pinned_[s] = 1; l1_last_use_[s] = ++tick_; exp_to_l1_[gid] = s;
          wave_slots[wi] = s;
          int st = pf_state_[gid];
          if (st == 2) {
            int l2s = pf_slot_[gid];
            l2_last_use_[l2s] = tick_;
            stats_.l2_hits++;
            jobs.push_back(LoadJob{gid, s, l2s, -1});
          } else if (st == 1) {
            int l2s = pf_slot_[gid];
            stats_.l2_hits++;
            wait_gids.push_back(gid);
            jobs.push_back(LoadJob{gid, s, l2s, 1});
          } else if (!pf_free_l2_.empty()) {
            int as = pf_free_l2_.back();
            pf_free_l2_.pop_back();
            pf_state_[gid] = 1;
            pf_slot_[gid] = as;
            stats_.ufs_reads++;
            new_demands.push_back(PfDemandJob{gid, L2Ptr(as), as, nullptr});
            wait_gids.push_back(gid);
            jobs.push_back(LoadJob{gid, s, as, 1});
          } else {
            stats_.ufs_reads++;
            bounce_jobs.push_back({gid, s});
          }
        }
        if (!new_demands.empty()) {
          std::sort(new_demands.begin(), new_demands.end(), [](const PfDemandJob &a, const PfDemandJob &b) {
            return a.gid < b.gid;
          });
          for (const auto &dj : new_demands) pf_demand_q_.push_back(dj);
        }
        if (!wait_gids.empty()) pf_cv_.notify_all();
      } else {
        for (size_t wi = 0; wi < wave.size(); ++wi) {
          if (wave_slots[wi] >= 0) continue;
          int gid = layer * kExperts + wave[wi];
          int s = AllocL1Slot();
          EvictL1Slot(s);
          l1_tag_[s] = gid; l1_pinned_[s] = 1; l1_last_use_[s] = ++tick_; exp_to_l1_[gid] = s;
          wave_slots[wi] = s;
          int l2s = exp_to_l2_[gid];
          int l2_admit = -1;
          if (l2s >= 0) {
            l2_last_use_[l2s] = tick_;
            stats_.l2_hits++;
          } else {
            stats_.ufs_reads++;
            if (seeded_this_layer < seed_budget) {
              int ns = FindFreeOrColdL2Slot(layer);
              if (ns >= 0) {
                int old_g = l2_tag_[ns];
                if (old_g >= 0) exp_to_l2_[old_g] = -1;
                l2_tag_[ns] = gid; l2_last_use_[ns] = tick_; exp_to_l2_[gid] = ns;
                l2_admit = ns;
                seeded_this_layer++;
              }
            }
          }
          jobs.push_back(LoadJob{gid, s, l2s, l2_admit});
        }
      }

      if (pf_stream_active_) {
        // First copy already-ready L2 experts to L1 DMA on fast cores WHILE UFS finishes wait_gids!
        std::vector<LoadJob> ready_now, wait_jobs;
        ready_now.reserve(jobs.size());
        for (const auto &jb : jobs) {
          if (jb.l2_admit == 1) wait_jobs.push_back(jb);
          else ready_now.push_back(jb);
        }
        if (!ready_now.empty()) {
          run_pf(static_cast<int>(ready_now.size()), 1, [&](int, int a, int b) {
            for (int ji = a; ji < b; ++ji) {
              const auto &jb = ready_now[ji];
              CopyToL1NonTemporal(l1_base_ + size_t(jb.l1_slot) * kExpBytes, L2Ptr(jb.l2_slot), kExpBytes);
            }
          });
        }
        if (!wait_jobs.empty()) {
          // Wait for each demand/in-flight expert to land in L2 then copy straight to L1 DMA!
          run_pf(static_cast<int>(wait_jobs.size()), 1, [&](int, int a, int b) {
            for (int ji = a; ji < b; ++ji) {
              const auto &jb = wait_jobs[ji];
              {
                std::unique_lock<std::mutex> lk(pf_mu_);
                pf_done_cv_.wait(lk, [&]() { return pf_state_[jb.gid] == 2 || pf_stop_.load(std::memory_order_acquire); });
              }
              CopyToL1NonTemporal(l1_base_ + size_t(jb.l1_slot) * kExpBytes, L2Ptr(jb.l2_slot), kExpBytes);
            }
          });
        }
        if (!bounce_jobs.empty()) {
          std::sort(bounce_jobs.begin(), bounce_jobs.end(),
                    [](const auto &a, const auto &b) { return a.first < b.first; });
          std::atomic<size_t> bj_idx{0};
          RunIoParallel([&](int t) {
            while (true) {
              size_t bi = bj_idx.fetch_add(1, std::memory_order_relaxed);
              if (bi >= bounce_jobs.size()) break;
              PreadExact(bounce_[t], static_cast<off_t>(bounce_jobs[bi].first) * kExpBytes);
              CopyToL1NonTemporal(l1_base_ + size_t(bounce_jobs[bi].second) * kExpBytes, bounce_[t], kExpBytes);
            }
          });
        }
      } else if (!jobs.empty()) {
        std::atomic<size_t> next_j{0};
        RunIoParallel([&](int t) {
          while (true) {
            size_t ji = next_j.fetch_add(1, std::memory_order_relaxed);
            if (ji >= jobs.size()) break;
            const auto &jb = jobs[ji];
            uint8_t *dst = l1_base_ + size_t(jb.l1_slot) * kExpBytes;
            if (jb.l2_slot >= 0) {
              CopyToL1NonTemporal(dst, L2Ptr(jb.l2_slot), kExpBytes);
            } else if (jb.l2_admit >= 0) {
              uint8_t *l2p = L2Ptr(jb.l2_admit);
              PreadExact(l2p, static_cast<off_t>(jb.gid) * kExpBytes);
              CopyToL1NonTemporal(dst, l2p, kExpBytes);
            } else {
              PreadExact(bounce_[t], static_cast<off_t>(jb.gid) * kExpBytes);
              CopyToL1NonTemporal(dst, bounce_[t], kExpBytes);
            }
          }
        });
      }
      stats_.ufs_io_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_io0).count();

      // 2. Pack Mega_S4_v1 slot metadata & token index table (`tokBase = 512`)
      auto *meta = reinterpret_cast<int32_t *>(slots_buf.data);
      meta[0] = static_cast<int32_t>(wave.size());
      meta[1] = kIndexedMagic;
      meta[2] = 512;
      meta[3] = 0;
      int row_off = 0;
      std::memset(prefill_tok_cnt_.data(), 0, size_t(active_S));
      auto &tok_list = prefill_tok_list_;
      auto &tok_cnt = prefill_tok_cnt_;
      for (size_t wi = 0; wi < wave.size(); ++wi) {
        const auto &gtoks = pf_grp_toks_[wave[wi]];
        const auto &gwts  = pf_grp_wts_[wave[wi]];
        int rc = static_cast<int>(gtoks.size());
        meta[4 + 3 * wi + 0] = wave_slots[wi];
        meta[4 + 3 * wi + 1] = row_off;
        meta[4 + 3 * wi + 2] = rc;
        std::memcpy(meta + 512 + row_off, gtoks.data(), size_t(rc) * sizeof(int32_t));
        for (int j = 0; j < rc; ++j) {
          int lr = gtoks[j] - tok_start;
          uint8_t c = tok_cnt[lr];
          if (c < kTopK) {
            tok_list[lr][c] = TokContrib{row_off + j, gwts[j]};
            tok_cnt[lr] = c + 1;
          }
        }
        row_off += rc;
      }

      // 2b. Overlap Wave (w+1) L1 preload into strictly UNPINNED L1 slots via 2 paced copiers behind Mega_S4_v1!
      if (w_idx + 1 < waves.size()) {
        next_jobs.clear();
        if (pf_stream_active_) {
          std::lock_guard<std::mutex> lk(pf_mu_);
          for (int e : waves[w_idx + 1]) {
            int gid = layer * kExperts + e;
            int s = exp_to_l1_[gid];
            if (s >= 0) { l1_pinned_[s] = 1; continue; }
            int st = pf_state_[gid];
            if (st == 0 && pf_free_l2_.empty()) continue;
            int ns = TryAllocUnpinnedL1Slot();
            if (ns < 0) break;
            EvictL1Slot(ns);
            l1_tag_[ns] = gid; l1_pinned_[ns] = 1; l1_last_use_[ns] = ++tick_; exp_to_l1_[gid] = ns;
            if (st == 2) {
              int l2s = pf_slot_[gid];
              l2_last_use_[l2s] = tick_;
              stats_.l2_hits++;
              next_jobs.push_back(LoadJob{gid, ns, l2s, -1});
            } else if (st == 1) {
              stats_.l2_hits++;
              next_jobs.push_back(LoadJob{gid, ns, pf_slot_[gid], 1});
            } else {
              int as = pf_free_l2_.back();
              pf_free_l2_.pop_back();
              pf_state_[gid] = 1;
              pf_slot_[gid] = as;
              stats_.ufs_reads++;
              pf_demand_q_.push_back(PfDemandJob{gid, L2Ptr(as), as, nullptr});
              next_jobs.push_back(LoadJob{gid, ns, as, 1});
            }
          }
          pf_cv_.notify_all();
        } else {
          for (int e : waves[w_idx + 1]) {
            int gid = layer * kExperts + e;
            int s = exp_to_l1_[gid];
            if (s >= 0) { l1_pinned_[s] = 1; continue; }
            int ns = TryAllocUnpinnedL1Slot();
            if (ns < 0) break;
            EvictL1Slot(ns);
            l1_tag_[ns] = gid; l1_pinned_[ns] = 1; l1_last_use_[ns] = ++tick_; exp_to_l1_[gid] = ns;
            int l2s = exp_to_l2_[gid];
            if (l2s >= 0) { l2_last_use_[l2s] = tick_; stats_.l2_hits++; }
            else { stats_.ufs_reads++; }
            next_jobs.push_back(LoadJob{gid, ns, l2s, -1});
          }
        }
        if (!next_jobs.empty()) {
          next_wave_idx.store(0, std::memory_order_relaxed);
          next_wave_io_active = true;
          next_wave_copiers.clear();
          static constexpr int kCopierCpus[2] = {6, 8};
          for (int t = 0; t < 2; ++t) {
            next_wave_copiers.emplace_back([this, t, &next_jobs, &next_wave_idx]() {
              PinToCpu(kCopierCpus[t]);
              while (true) {
                size_t ji = next_wave_idx.fetch_add(1, std::memory_order_relaxed);
                if (ji >= next_jobs.size()) break;
                const auto &jb = next_jobs[ji];
                uint8_t *dst = l1_base_ + size_t(jb.l1_slot) * kExpBytes;
                if (pf_stream_active_) {
                  if (jb.l2_admit == 1) {
                    std::unique_lock<std::mutex> lk(pf_mu_);
                    pf_done_cv_.wait(lk, [&]() { return pf_state_[jb.gid] == 2 || pf_stop_.load(std::memory_order_acquire); });
                    if (pf_stop_.load(std::memory_order_acquire)) break;
                  }
                  CopyToL1Paced(dst, L2Ptr(jb.l2_slot), kExpBytes);
                } else if (jb.l2_slot >= 0) {
                  CopyToL1Paced(dst, L2Ptr(jb.l2_slot), kExpBytes);
                } else {
                  PreadExact(bounce_[t], static_cast<off_t>(jb.gid) * kExpBytes);
                  CopyToL1Paced(dst, bounce_[t], kExpBytes);
                }
              }
            });
          }
        }
      }

      // 3. Execute Mega_S4_v1 on Kirin 9050 NPU!
      auto t_npu0 = std::chrono::steady_clock::now();
      if (!mega_graph->Run(err)) {
        wait_next_wave();
        return false;
      }
      stats_.npu_moe_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_npu0).count();

      const auto *y_f16 = reinterpret_cast<const __fp16 *>(y_buf.data);
      const bool is_final_wave = (w_idx + 1 == waves.size());
      const bool do_bg_overlap = is_final_wave && overlap_final_merge && !last_token_only && active_S > 256;

      auto merge_and_finish_range = [acc_ptr, y_f16, tok_start, shared_out_f16, hyper_mid_f16,
                                     moe_hdown_inj_f16, hyper_next_f16, &tok_list, &tok_cnt](int r0, int r1, bool do_finish) {
        for (int lr = r0; lr < r1; ++lr) {
          const int cnt = tok_cnt[lr];
          float *dst = acc_ptr + size_t(lr) * kHidden;
          for (int c = 0; c < cnt; ++c) {
            float32x4_t vw = vdupq_n_f32(tok_list[lr][c].wt);
            const __fp16 *src = y_f16 + size_t(tok_list[lr][c].y_row) * kHidden;
            for (int d = 0; d < kHidden; d += 8) {
              float16x8_t vh = vld1q_f16(src + d);
              vst1q_f32(dst + d,     vfmaq_f32(vld1q_f32(dst + d),     vcvt_f32_f16(vget_low_f16(vh)), vw));
              vst1q_f32(dst + d + 4, vfmaq_f32(vld1q_f32(dst + d + 4), vcvt_f32_f16(vget_high_f16(vh)), vw));
            }
          }
          if (do_finish) {
            const int tok = tok_start + lr;
            const __fp16 *sh_ptr = shared_out_f16 + size_t(tok) * kHidden;
            const __fp16 *hm_ptr = hyper_mid_f16 + size_t(tok) * (4 * kHidden);
            const __fp16 *inj_ptr = moe_hdown_inj_f16 + size_t(tok) * 272 + 256;
            __fp16 *hn_ptr = hyper_next_f16 + size_t(tok) * (4 * kHidden);
            float32x4_t vinj[4];
            for (int s = 0; s < 4; ++s) vinj[s] = vdupq_n_f32(static_cast<float>(inj_ptr[s]));
            for (int d = 0; d < kHidden; d += 8) {
              float16x8_t shh = vld1q_f16(sh_ptr + d);
              float16x8_t rh = vcombine_f16(vcvt_f16_f32(vld1q_f32(dst + d)), vcvt_f16_f32(vld1q_f32(dst + d + 4)));
              float32x4_t y0 = vaddq_f32(vcvt_f32_f16(vget_low_f16(rh)),  vcvt_f32_f16(vget_low_f16(shh)));
              float32x4_t y1 = vaddq_f32(vcvt_f32_f16(vget_high_f16(rh)), vcvt_f32_f16(vget_high_f16(shh)));
              for (int s = 0; s < 4; ++s) {
                const size_t off = size_t(s) * kHidden + d;
                float16x8_t hm = vld1q_f16(hm_ptr + off);
                float32x4_t o0 = vfmaq_f32(vcvt_f32_f16(vget_low_f16(hm)),  y0, vinj[s]);
                float32x4_t o1 = vfmaq_f32(vcvt_f32_f16(vget_high_f16(hm)), y1, vinj[s]);
                vst1q_f16(hn_ptr + off, vcombine_f16(vcvt_f16_f32(o0), vcvt_f16_f32(o1)));
              }
            }
          }
        }
      };

      if (do_bg_overlap) {
        // 4a. Synchronously finish ONLY Bucket 0 (rows 0..255 -> ready immediately for Layer l+1 Chunk 0 NPU!)
        auto t_m0 = std::chrono::steady_clock::now();
        run_pf(256, 16, [&](int, int r0, int r1) { merge_and_finish_range(r0, r1, true); });
        stats_.merge_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_m0).count();
        // 4b. Recycle Layer `l`'s cold L2 slots immediately for continuous UFS streamer!
        RecyclePrefillLayerL2(layer);
        // 4c. Launch Buckets 1..3 (rows 256..active_S-1) in background on Big+Prime {6,7,8} behind Layer l+1 Chunk 0!
        const bool use_b3 = pf_stream_active_;
        bg_merge_thr_ = std::thread([this, pool, use_b3, active_S, y_f16, tok_start, shared_out_f16,
                                     hyper_mid_f16, moe_hdown_inj_f16, hyper_next_f16]() {
          // Pin strictly to Big+Prime {6,7,8} so bg_merge NEVER contends with {2..5} UFS readers!
          PinToBigPrime();
          const auto *tlist = prefill_tok_list_.data();
          const auto *tcnt = prefill_tok_cnt_.data();
          float *ap = prefill_acc_.data();
          auto merge_body = [&](int, int a, int b) {
            for (int lr = 256 + a; lr < 256 + b; ++lr) {
              const int cnt = tcnt[lr];
              float *dst = ap + size_t(lr) * kHidden;
              for (int c = 0; c < cnt; ++c) {
                float32x4_t vw = vdupq_n_f32(tlist[lr][c].wt);
                const __fp16 *src = y_f16 + size_t(tlist[lr][c].y_row) * kHidden;
                for (int d = 0; d < kHidden; d += 8) {
                  float16x8_t vh = vld1q_f16(src + d);
                  vst1q_f32(dst + d,     vfmaq_f32(vld1q_f32(dst + d),     vcvt_f32_f16(vget_low_f16(vh)), vw));
                  vst1q_f32(dst + d + 4, vfmaq_f32(vld1q_f32(dst + d + 4), vcvt_f32_f16(vget_high_f16(vh)), vw));
                }
              }
              const int tok = tok_start + lr;
              const __fp16 *sh_ptr = shared_out_f16 + size_t(tok) * kHidden;
              const __fp16 *hm_ptr = hyper_mid_f16 + size_t(tok) * (4 * kHidden);
              const __fp16 *inj_ptr = moe_hdown_inj_f16 + size_t(tok) * 272 + 256;
              __fp16 *hn_ptr = hyper_next_f16 + size_t(tok) * (4 * kHidden);
              float32x4_t vinj[4];
              for (int s = 0; s < 4; ++s) vinj[s] = vdupq_n_f32(static_cast<float>(inj_ptr[s]));
              for (int d = 0; d < kHidden; d += 8) {
                float16x8_t shh = vld1q_f16(sh_ptr + d);
                float16x8_t rh = vcombine_f16(vcvt_f16_f32(vld1q_f32(dst + d)), vcvt_f16_f32(vld1q_f32(dst + d + 4)));
                float32x4_t y0 = vaddq_f32(vcvt_f32_f16(vget_low_f16(rh)),  vcvt_f32_f16(vget_low_f16(shh)));
                float32x4_t y1 = vaddq_f32(vcvt_f32_f16(vget_high_f16(rh)), vcvt_f32_f16(vget_high_f16(shh)));
                for (int s = 0; s < 4; ++s) {
                  const size_t off = size_t(s) * kHidden + d;
                  float16x8_t hm = vld1q_f16(hm_ptr + off);
                  float32x4_t o0 = vfmaq_f32(vcvt_f32_f16(vget_low_f16(hm)),  y0, vinj[s]);
                  float32x4_t o1 = vfmaq_f32(vcvt_f32_f16(vget_high_f16(hm)), y1, vinj[s]);
                  vst1q_f16(hn_ptr + off, vcombine_f16(vcvt_f16_f32(o0), vcvt_f16_f32(o1)));
                }
              }
            }
          };
          if (use_b3) pool->RunBig3(active_S - 256, 32, merge_body);
          else pool->Run(active_S - 256, std::max(8, (active_S - 256) / 32), merge_body);
        });
        return true;
      } else {
        // Non-final wave OR synchronous final wave (L0, L39, S<=256): fused merge (+ ResAdd/HC_Inject on final wave!)
        auto t_m0 = std::chrono::steady_clock::now();
        run_pf(active_S, std::max(16, active_S / 24), [&](int, int r0, int r1) {
          merge_and_finish_range(r0, r1, is_final_wave);
        });
        stats_.merge_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_m0).count();
      }
    }
    RecyclePrefillLayerL2(layer);
    return true;
  }

  // =========================================================================
  // Mode 2: Lock-Free Dual-Lane Decode Verify Driver + Multi-Horizon Predictors!
  //   - Lane UFS (4 threads on {2,3,4,5}): P0 Demand > P1 Early > P2 Next1_moe (l+1) > P3 Next2_moe (l+2)!
  //   - Lane L2  (2 threads on {6,7}):     P0 Demand L2->L1 > P1 Fused Early L2->L1 (ZERO UFS blocking!)
  //   - Mailbox driver on Prime cpu 8: immediate NPU wakeup, 0.03 ms INT8 predictors, helps drain P0 L2!
  //   - 32-sample Exclusive L1/L2 eviction (reclaims up to 240 duplicate L2 slots = +371 MiB RAM!).
  // =========================================================================
  void PrefetchLayer0FromEmbed(const uint16_t *embed_base, const int32_t *tokens, int actualB) {
    if (!use_predictors_ || !pred_ || !pred_->Loaded() || !embed_base || actualB <= 0) return;
    if (l2_slots_ <= 0) return;
    alignas(64) float l0_logits[Q4PredictorEngine::kMaxM * kExperts];
    const int predB = std::min(actualB, Q4PredictorEngine::kMaxM);
    if (!pred_->PredictLayer0FromEmbed(embed_base, tokens, predB, l0_logits)) return;
    int top_e[16];
    const int k_want = std::min(12, std::max(early_l2_cap_, 8));
    const int n_top = Q4PredictorEngine::RankUnionTopK(l0_logits, predB, k_want, top_e);
    int queued = 0;
    {
      std::lock_guard<std::mutex> lk(dec_mu_);
      for (int i = 0; i < n_top && queued < next1_ufs_cap_; ++i) {
        int gid = top_e[i];  // Layer 0
        if (exp_to_l1_[gid] >= 0 || exp_to_l2_[gid] >= 0 || next_state_[gid] != 0) continue;
        int l2s = AllocL2Victim32Locked(tick_, std::max<uint32_t>(1U, exp_freq_[gid]));
        if (l2s < 0) break;
        next_state_[gid] = 1;
        next_l2_slot_[gid] = l2s;
        dec_ufs_next1_.push_back(NextPrefJob{gid, l2s, 1});
        stats_.next1_prefetches++;
        queued++;
      }
    }
    if (queued > 0) dec_ufs_cv_.notify_all();
  }

  void ServeMailboxLayers(NnrtGraph *g, int layer_start, int layer_end, uint32_t gen, int actualB,
                          bool keep_next_after = false, KvCache *kv = nullptr, int position = 0) {
    PinToCpu(8);  // Dedicated Prime core for sub-us NPU polling + 0.03 ms INT8 predictors!
    struct LayerCtl {
      volatile uint32_t *ctl = nullptr;
      volatile uint32_t *early_rep = nullptr;
      volatile uint32_t *exact_rep = nullptr;
    };
    std::array<LayerCtl, kLayers> lc;
    for (int l = layer_start; l < layer_end; ++l) {
      std::string lp = "l" + std::to_string(l) + "_";
      auto &e = lc[l - layer_start];
      e.ctl = reinterpret_cast<volatile uint32_t *>(g->In(lp + "control").data);
      e.early_rep = reinterpret_cast<volatile uint32_t *>(g->Out(lp + "early_report").data);
      e.exact_rep = reinterpret_cast<volatile uint32_t *>(g->Out(lp + "report").data);
    }

    const int predB = std::min(actualB, Q4PredictorEngine::kMaxM);
    const bool use_pred = (use_predictors_ && pred_ != nullptr && pred_->Loaded());
    if (layer_start == 0) has_next1_pred_.fill(0);
    const int preview_limit = use_pred && l2_slots_ > 0 && max_spec_ufs_ > 0
        ? std::min(preview_cap_, next1_ufs_cap_) : 0;
    alignas(64) float preview_logits[Q4PredictorEngine::kMaxM * kExperts];
    std::vector<float> early_logits_buf(size_t(Q4PredictorEngine::kMaxM) * kExperts);
    std::vector<float> n2_logits_buf(size_t(Q4PredictorEngine::kMaxM) * kExperts);
    struct ActiveExp {
      int eid;
      MailboxDesc desc{};
    };
    std::vector<ActiveExp> active(128);
    // Reuse the lists for the entire graph launch. Each row introduces
    // at most eight distinct experts. The S16 graph has at most 16 rows.
    std::vector<int> miss_l2_idx, miss_ufs_idx;
    miss_l2_idx.reserve(actualB * kTopK);
    miss_ufs_idx.reserve(actualB * kTopK);
    alignas(64) __fp16 router[16 * kExperts];
    alignas(64) __fp16 predictor_input[Q4PredictorEngine::kMaxM * Q4PredictorEngine::kHidden];
    auto stage_input = [&](const volatile uint32_t *report) {
      // The predictor scans each row twice (scale, quantize). Fetch the
      // published DMA rows once, in bulk, before the two CPU passes.
      std::memcpy(predictor_input, const_cast<const uint32_t *>(report + 2176),
                  size_t(predB) * Q4PredictorEngine::kHidden * sizeof(__fp16));
      return predictor_input;
    };
    const int eff_early_l2_cap = std::min(early_l2_cap_, actualB * 3 + 3);
    const int eff_early_ufs_cap = std::min(early_ufs_cap_, (actualB <= 2) ? 1 : actualB);

    auto wait_early_idle = [&]() {
      while (dec_early_active_.load(std::memory_order_acquire) != 0) {
        asm volatile("yield" ::: "memory");
      }
    };
    auto wait_n1_l2_idle = [&]() {
      while (dec_n1_l2_active_.load(std::memory_order_acquire) != 0) {
        asm volatile("yield" ::: "memory");
      }
    };
    auto cancel_n1_l2_pending = [&]() {
      int cnt = 0;
      {
        std::lock_guard<std::mutex> lk(dec_mu_);
        cnt = dec_n1_l2_cnt_;
        dec_n1_l2_cur_ = cnt;
      }
      for (int p = 0; p < cnt; ++p) {
        auto &it = next1_l2_items_[p];
        uint8_t exp = 0;
        if (it.state.compare_exchange_strong(exp, 4, std::memory_order_acq_rel)) {
          std::lock_guard<std::mutex> lk(dec_mu_);
          if (l1_tag_[it.l1_slot] == it.gid) {
            exp_to_l1_[it.gid] = -1;
            l1_tag_[it.l1_slot] = -1;
          }
          l1_busy_[it.l1_slot] = 0;
          if (it.l2_slot >= 0) l2_ref_[it.l2_slot]--;
        }
      }
    };

    // Separate the waits on router reports and background prefetches from
    // the final spin on outstanding exact jobs. Include layer 0 in each.
    IoProfile::Stamp driver_start{};
    auto end_phase = [&](IoProfile::Phase phase) {
      if (!io_profile_) return;
      io_profile_->Finish(IoProfile::kDriver, phase, driver_start);
      driver_start = IoProfile::Start();
    };
    dec_spin_active_.store(true, std::memory_order_release);
    for (int l = layer_start; l < layer_end; ++l) {
      auto &e = lc[l - layer_start];
      const uint64_t layer_start_tick = tick_ + 1;

      if (io_profile_) driver_start = IoProfile::Start();
      // 1. Wait for EarlyRouter report (pre-attention, ~0.65 ms head-start!)
      auto ts0 = std::chrono::steady_clock::now();
      while (e.early_rep[0] != gen) {
        if (abort_flag_.load(std::memory_order_relaxed)) {
          dec_spin_active_.store(false, std::memory_order_release);
          DrainDecodePoolForStop();
          return;
        }
        asm volatile("yield" ::: "memory");
      }
      auto ts1 = std::chrono::steady_clock::now();
      if (layer_start > 0) stats_.dec_wait_early_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();

      end_phase(IoProfile::EarlyRouter);
      // Cancel unstarted Next1 L2->L1 prefetches so higher-accuracy fused Early takes over; completed ones are instant L1 hits!
      cancel_n1_l2_pending();
      // Ensure previous layer's cancelled in-flight Early items finished (~0.00 ms since l-1 MoE ran ~1.1 ms!)
      wait_early_idle();
      std::fill(l1_pinned_.begin(), l1_pinned_.end(), 0);
      int early_n_l2 = 0, early_n_tot = 0;
      bool have_preview = false;
      int preview_count = 0;
      int8_t early_idx_of[kExperts];
      std::memset(early_idx_of, -1, sizeof(early_idx_of));

      if (eff_early_l2_cap > 0 || eff_early_ufs_cap > 0) {
        int ranked_eids[64];
        float ranked_probs[64];
        int n_ranked = 0;
        bool has_probs = false;
        if (use_pred) {
          float *early_logits = early_logits_buf.data();
          const auto *attn_in = stage_input(e.early_rep);
          if (pred_->PredictEarly(l, attn_in, predB, early_logits)) {
            if (preview_limit && l < Q4Preview::kLayers) {
              std::copy_n(early_logits, predB * kExperts, preview_logits);
              have_preview = true;
            }
            if (temporal_active_ && temporal_prefetch_) temporal_->Boost(l, early_logits);
            if (has_next1_pred_[l]) {
              // Free ensemble: fuse 1-layer-ahead Next1_moe[l-1] (0.55) + same-layer Early[l] (0.45)!
              const float *n1 = pred_next1_cache_.data() + size_t(l) * Q4PredictorEngine::kMaxM * kExperts;
              const int tot = predB * kExperts;
              for (int i = 0; i < tot; ++i) early_logits[i] = 0.55f * n1[i] + 0.45f * early_logits[i];
            }
            n_ranked = Q4PredictorEngine::RankUnionTopK(early_logits, predB, 32, ranked_eids, ranked_probs);
            has_probs = true;
          }
        }
        if (n_ranked == 0) {
          int32_t early_ids[16 * kTopK];
          float early_wts[16 * kTopK];
          RouteTop8(reinterpret_cast<const __fp16 *>(const_cast<const uint32_t *>(e.early_rep + 32)),
                    actualB, early_ids, early_wts);
          uint8_t early_votes[kExperts] = {};
          for (int i = 0; i < actualB * kTopK; ++i) {
            int eid = early_ids[i];
            if (early_votes[eid] == 0 && n_ranked < 64) ranked_eids[n_ranked++] = eid;
            early_votes[eid]++;
          }
          std::sort(ranked_eids, ranked_eids + n_ranked, [&](int a, int b) {
            return early_votes[a] > early_votes[b];
          });
        }

        // Partition high-confidence predicted misses into L2->L1 (Lane L2) and cold UFS->L1 (Lane UFS)
        int l2_cands[32], ufs_cands[32];
        int n_l2_c = 0, n_ufs_c = 0;
        {
          std::lock_guard<std::mutex> lk(dec_mu_);
          for (int i = 0; i < n_ranked; ++i) {
            int eid = ranked_eids[i];
            float pr = has_probs ? ranked_probs[i] : 1.0f;
            int gid = l * kExperts + eid;
            int s = exp_to_l1_[gid];
            if (s >= 0) {
              l1_pinned_[s] = 1;
              l1_last_use_[s] = ++tick_;
              continue;
            }
            int l2s = exp_to_l2_[gid];
            if (l2s >= 0) {
              if (n_l2_c < eff_early_l2_cap && n_l2_c < 20 && pr >= early_l2_prob_) l2_cands[n_l2_c++] = eid;
            } else if (next_state_[gid] != 2) {
              // Skip if ALREADY in-flight in UFS from Next1_moe[l-1] (zero duplicate reads!)
              if (n_ufs_c < eff_early_ufs_cap && n_ufs_c < 12 && pr >= early_ufs_prob_) ufs_cands[n_ufs_c++] = eid;
            }
          }
          if (n_ufs_c > 1) std::sort(ufs_cands, ufs_cands + n_ufs_c);  // Sequential UFS order

          int p = 0;
          for (int i = 0; i < n_l2_c && p < kMaxEarlyItems; ++i) {
            int eid = l2_cands[i];
            int gid = l * kExperts + eid;
            int l2s = exp_to_l2_[gid];
            if (l2s < 0) continue;
            int ns = TryAllocRingL1Slot();
            if (ns < 0) break;
            EvictL1Slot(ns);
            l1_tag_[ns] = gid; l1_pinned_[ns] = 1; l1_busy_[ns] = 1; l1_last_use_[ns] = ++tick_;
            exp_to_l1_[gid] = ns;
            l2_ref_[l2s]++;
            l2_last_use_[l2s] = tick_;
            auto &it = early_items_[p];
            it.gid = gid; it.l1_slot = ns; it.l2_slot = l2s; it.l2_admit = -1; it.is_ufs = false;
            it.ctl = nullptr;
            it.state.store(0, std::memory_order_relaxed);
            early_idx_of[eid] = static_cast<int8_t>(p);
            stats_.early_prefetches++;
            ++p;
          }
          early_n_l2 = p;
          for (int i = 0; i < n_ufs_c && p < kMaxEarlyItems; ++i) {
            int eid = ufs_cands[i];
            int gid = l * kExperts + eid;
            int ns = TryAllocRingL1Slot();
            if (ns < 0) break;
            EvictL1Slot(ns);
            l1_tag_[ns] = gid; l1_pinned_[ns] = 1; l1_busy_[ns] = 1; l1_last_use_[ns] = ++tick_;
            exp_to_l1_[gid] = ns;
            int admit = -1;
            if (next_state_[gid] == 1) {
              // Promote already-queued Next1/Next2 entry to P1 Early UFS reusing its reserved L2 slot!
              admit = next_l2_slot_[gid];
              next_state_[gid] = 0;
              next_l2_slot_[gid] = -1;
            } else if (l2_slots_ > 0) {
              admit = AllocL2Victim32Locked(layer_start_tick, std::max<uint32_t>(1U, exp_freq_[gid]));
            }
            auto &it = early_items_[p];
            it.gid = gid; it.l1_slot = ns; it.l2_slot = -1; it.l2_admit = admit; it.is_ufs = true;
            it.ctl = nullptr;
            it.state.store(0, std::memory_order_relaxed);
            early_idx_of[eid] = static_cast<int8_t>(p);
            stats_.early_prefetches++;
            ++p;
          }
          early_n_tot = p;
          dec_early_l2_cur_ = 0;
          dec_early_l2_cnt_ = early_n_l2;
          dec_early_ufs_cur_ = early_n_l2;
          dec_early_ufs_end_ = early_n_tot;
        }
        if (early_n_l2 > 0) { dec_l2_sig_.fetch_add(1, std::memory_order_release); dec_l2_cv_.notify_all(); }
        if (early_n_tot > early_n_l2) dec_ufs_cv_.notify_all();
      }

      // The current layer's early transfers have priority. Spend only the
      // remaining attention window on the first estimate for layer l+1.
      if (have_preview && e.exact_rep[0] != gen) {
        int32_t ids[Q4PredictorEngine::kMaxM * kTopK];
        int candidates[32];
        float probs[32];
        Q4Preview::EarlyIds(preview_logits, predB, ids);
        const int n = preview_.Rank(l, predB, ids, candidates, probs);
        const float cutoff = preview_prob_ < 0 ? Q4Preview::PreviewThreshold(predB) : preview_prob_;
        if (n && probs[0] >= cutoff && e.exact_rep[0] != gen) {
          std::lock_guard<std::mutex> lk(dec_mu_);
          for (int i = 0; i < n && preview_count < preview_limit; ++i) {
            if (probs[i] < cutoff || e.exact_rep[0] == gen) break;
            const int gid = (l + 1) * kExperts + candidates[i];
            if (exp_to_l1_[gid] >= 0 || exp_to_l2_[gid] >= 0 || next_state_[gid] != 0) continue;
            const int slot = AllocL2Victim32Locked(layer_start_tick, std::max(1U, exp_freq_[gid]));
            if (slot < 0) break;
            next_state_[gid] = 1;
            next_l2_slot_[gid] = slot;
            dec_ufs_next1_.push_back(NextPrefJob{gid, slot, 3});
            ++preview_count;
            ++stats_.preview_queued;
          }
        }
        if (preview_count) dec_ufs_cv_.notify_all();
      }

      end_phase(IoProfile::Predict);
      // 2. Wait for EXACT router report (ZERO blocking WaitIoAsync! NPU wakes IMMEDIATELY!)
      auto ts2 = std::chrono::steady_clock::now();
      while (e.exact_rep[0] != gen) {
        if (abort_flag_.load(std::memory_order_relaxed)) {
          dec_spin_active_.store(false, std::memory_order_release);
          DrainDecodePoolForStop();
          return;
        }
        asm volatile("yield" ::: "memory");
      }
      // The exact route is downstream of attention. The device is
      // blocked here until we publish this layer's expert descriptors.
      // Save speculative rows but only reload the committed prefix.
      if (kv && l % 4 == 3) {
        const int bank = l / 4;
        kv->StoreRows(bank, position, actualB);
        if (bank + 1 < KvCache::kLayers) kv->LoadPrefix(bank + 1, position);
      }
      auto ts3 = std::chrono::steady_clock::now();
      if (layer_start > 0) stats_.dec_wait_exact_ms += std::chrono::duration<double, std::milli>(ts3 - ts2).count();
      end_phase(IoProfile::ExactRouter);
      // Ensure any <=2 in-flight Next1 L2->L1 copies from layer l-1 finished during wx (~0.00 ms!)
      wait_n1_l2_idle();

      int32_t top_ids[16 * kTopK];
      float top_wts[16 * kTopK];
      // Avoid scalar half-word reads from the DMA mapping. Keep the
      // router comparison order, tie breaking and FP32 weights identical.
      std::memcpy(router, const_cast<const uint32_t *>(e.exact_rep + 32),
                  size_t(actualB) * kExperts * sizeof(__fp16));
      RouteTop8(router, actualB, top_ids, top_wts);

      // Deduplicate exact active experts
      int n_active = 0;
      int map_idx[kExperts];
      uint8_t needed_mask[kExperts] = {};
      std::fill(std::begin(map_idx), std::end(map_idx), -1);
      for (int r = 0; r < actualB; ++r) {
        for (int k = 0; k < kTopK; ++k) {
          int eid = top_ids[r * kTopK + k];
          float wt = top_wts[r * kTopK + k];
          // Mailbox words 64..4159 hold at most 128 descriptors. Publish
          // the exact router weights in token/rank order in the spare tail.
          uint32_t bits;
          std::memcpy(&bits, &wt, sizeof(bits));
          e.ctl[kRankWeightOffset + r * kTopK + k] = bits;
          needed_mask[eid] = 1;
          int ai = map_idx[eid];
          if (ai < 0) {
            ai = n_active++;
            map_idx[eid] = ai;
            active[ai].eid = eid;
            active[ai].desc = MailboxDesc{};
          }
          auto &d = active[ai].desc;
          if (d.n_rows < 16) {
            d.toks[d.n_rows] = static_cast<uint32_t>(r);
            d.ranks[d.n_rows] = static_cast<uint8_t>(k);
            d.wts[d.n_rows] = wt;
            d.n_rows++;
          }
        }
      }

      if (temporal_active_) {
        if (temporal_pick_[l] >= 0) {
          stats_.temporal_needed += needed_mask[temporal_pick_[l]];
        }
        temporal_->Observe(l, top_ids, actualB);
      }

      // 2a. IMMEDIATELY cancel unstarted Early prefetches & unstarted Next1/Next2 prefetches NOT needed by exact!
      if (early_n_tot > 0) {
        for (int p = 0; p < early_n_tot; ++p) {
          auto &it = early_items_[p];
          int eid = it.gid - l * kExperts;
          if (!needed_mask[eid]) {
            uint8_t exp = 0;
            if (it.state.compare_exchange_strong(exp, 4, std::memory_order_acq_rel)) {
              // We won cancel -> clean up L1 & L2 reservations immediately!
              std::lock_guard<std::mutex> lk(dec_mu_);
              if (l1_tag_[it.l1_slot] == it.gid) {
                exp_to_l1_[it.gid] = -1;
                l1_tag_[it.l1_slot] = -1;
              }
              l1_pinned_[it.l1_slot] = 0;
              l1_busy_[it.l1_slot] = 0;
              if (!it.is_ufs && it.l2_slot >= 0) l2_ref_[it.l2_slot]--;
              if (it.is_ufs && it.l2_admit >= 0) {
                l2_writing_[it.l2_admit] = 0;
                l2_free_list_.push_back(it.l2_admit);
              }
            } else {
              // Already running or done -> just unpin L1 (l1_busy_ protects in-flight write!)
              l1_pinned_[it.l1_slot] = 0;
            }
          }
        }
      }
      {
        std::lock_guard<std::mutex> lk(dec_mu_);
        const int base = l * kExperts;
        for (int eid = 0; eid < kExperts; ++eid) {
          int gid = base + eid;
          if (next_state_[gid] == 1 && !needed_mask[eid]) {
            int l2s = next_l2_slot_[gid];
            next_state_[gid] = 0;
            next_l2_slot_[gid] = -1;
            if (l2s >= 0) {
              l2_writing_[l2s] = 0;
              l2_free_list_.push_back(l2s);
            }
          }
        }
      }

      // 2b. Reset per-layer publisher & sentinel layer_rem_ = 1 BEFORE waking NPU / promoting workers!
      pub_desc_ = 0;
      last_source_ = ExpertStats::Ready;
      pub_lock_.clear(std::memory_order_relaxed);
      layer_rem_.store(1, std::memory_order_relaxed);
      uint32_t total_descs = 0;
      for (int i = 0; i < n_active; ++i) total_descs += (active[i].desc.n_rows > 8) ? 2U : 1U;

      // Hold pub_lock_ while building initial header so promoted workers publish strictly AFTER header!
      while (pub_lock_.test_and_set(std::memory_order_acquire)) asm volatile("yield" ::: "memory");

      std::fill(l1_pinned_.begin(), l1_pinned_.end(), 0);
      miss_l2_idx.clear();
      miss_ufs_idx.clear();

      for (int i = 0; i < n_active; ++i) {
        auto &ae = active[i];
        int gid = l * kExperts + ae.eid;
        exp_freq_[gid] += static_cast<uint32_t>(ae.desc.n_rows) * 16U;

        // Check if Early prefetch owns this expert!
        int8_t epi = early_idx_of[ae.eid];
        if (epi >= 0) {
          auto &it = early_items_[epi];
          l1_pinned_[it.l1_slot] = 1;
          l1_last_use_[it.l1_slot] = ++tick_;
          ae.desc.l1_slot = it.l1_slot;
          it.desc = ae.desc;
          it.ctl = e.ctl;
          uint8_t st = it.state.load(std::memory_order_acquire);
          bool handled = false;
          if (st == 2) {
            pub_desc_ = WriteMailboxDescRaw(e.ctl, pub_desc_, ae.desc);
            stats_.l1_hits++;
            stats_.early_hits++;
            handled = true;
          } else if (st == 1) {
            layer_rem_.fetch_add(1, std::memory_order_relaxed);
            uint8_t exp = 1;
            if (it.state.compare_exchange_strong(exp, 3, std::memory_order_acq_rel)) {
              stats_.l1_hits++;
              stats_.early_hits++;
              handled = true;
            } else {
              layer_rem_.fetch_sub(1, std::memory_order_relaxed);
              // Worker finished right before CAS (st == 2) -> publish immediately!
              pub_desc_ = WriteMailboxDescRaw(e.ctl, pub_desc_, ae.desc);
              stats_.l1_hits++;
              stats_.early_hits++;
              handled = true;
            }
          } else if (st == 0) {
            uint8_t exp = 0;
            if (it.state.compare_exchange_strong(exp, 4, std::memory_order_acq_rel)) {
              // Yanked from P1 -> promote straight into P0 reusing already-allocated L1 & L2 slots!
              layer_rem_.fetch_add(1, std::memory_order_relaxed);
              std::lock_guard<std::mutex> lk(dec_mu_);
              l1_busy_[it.l1_slot] = 0;
              if (!it.is_ufs) {
                stats_.l2_hits++;
                transfers_.Enqueue<kExpBytes>(dec_l2_p0_, DemandJob{gid, it.l1_slot, it.l2_slot, -1, ae.desc, e.ctl, io_profile_ ? IoProfile::Now() : 0});
              } else {
                stats_.ufs_reads++;
                transfers_.Enqueue<kExpBytes>(dec_ufs_p0_, DemandJob{gid, it.l1_slot, -1, it.l2_admit, ae.desc, e.ctl, io_profile_ ? IoProfile::Now() : 0});
              }
              handled = true;
            } else if (exp == 2) {
              pub_desc_ = WriteMailboxDescRaw(e.ctl, pub_desc_, ae.desc);
              stats_.l1_hits++;
              stats_.early_hits++;
              handled = true;
            } else if (exp == 1) {
              layer_rem_.fetch_add(1, std::memory_order_relaxed);
              uint8_t exp1 = 1;
              if (it.state.compare_exchange_strong(exp1, 3, std::memory_order_acq_rel)) {
                stats_.l1_hits++;
                stats_.early_hits++;
                handled = true;
              } else {
                layer_rem_.fetch_sub(1, std::memory_order_relaxed);
                pub_desc_ = WriteMailboxDescRaw(e.ctl, pub_desc_, ae.desc);
                stats_.l1_hits++;
                stats_.early_hits++;
                handled = true;
              }
            }
          }
          if (handled) continue;
        }

        // Check regular L1 hit!
        int s = exp_to_l1_[gid];
        if (s >= 0) {
          ae.desc.l1_slot = s;
          l1_pinned_[s] = 1;
          l1_last_use_[s] = ++tick_;
          stats_.l1_hits++;
          pub_desc_ = WriteMailboxDescRaw(e.ctl, pub_desc_, ae.desc);
          continue;
        }

        // Classify misses under the queue lock below. Prefetch workers
        // can still be publishing L2 entries while we scan L1.
        miss_ufs_idx.push_back(i);
      }

      // WAKE ALL 4 AICORES IMMEDIATELY with L1 hits + finished Early prefetches!
      e.ctl[3] = total_descs;
      e.ctl[2] = pub_desc_;
      __sync_synchronize();
      e.ctl[0] = gen;
      pub_lock_.clear(std::memory_order_release);

      // 2c. Submit exact L2 misses (Lane L2 P0) & exact UFS misses (Lane UFS P0, or attach to READING_NEXT!)
      bool wake_l2, wake_ufs;
      {
        std::lock_guard<std::mutex> lk(dec_mu_);
        wake_l2 = !dec_l2_p0_.empty();
        wake_ufs = !dec_ufs_p0_.empty();
        size_t cold = 0;
        for (int ai : miss_ufs_idx) {
          const int gid = l * kExperts + active[ai].eid;
          if (exp_to_l2_[gid] >= 0) miss_l2_idx.push_back(ai);
          else miss_ufs_idx[cold++] = ai;
        }
        miss_ufs_idx.resize(cold);
        // A temporal candidate can also arrive on demand. Wait for all
        // physical slots before swapping roles so the best five win.
        const bool predict_roles = temporal_active_ && temporal_replace_;
        auto promote = [&] {
          if (l1_slots_ < kStickySlots + 32) return;
          const auto scores = RetentionScores();
          for (int i = 0; i < n_active; ++i) {
            const int gid = l * kExperts + active[i].eid;
            const int slot = exp_to_l1_[gid];
            if (slot >= 0 && hot_slots_.Role(slot) >= kStickySlots)
              hot_slots_.Promote(l, slot, scores[gid], l1_tag_, scores);
          }
        };
        if (!predict_roles) promote();
        // Sort UFS misses ascending by eid for sequential UFS seek order!
        if (miss_ufs_idx.size() > 1) {
          std::sort(miss_ufs_idx.begin(), miss_ufs_idx.end(), [&](int a, int b) {
            return active[a].eid < active[b].eid;
          });
        }
        auto enqueue_miss = [&](int ai) {
          auto &ae = active[ai];
          int gid = l * kExperts + ae.eid;
          int s = AllocDecodeL1Slot(l, gid);
          EvictL1Slot(s);
          l1_tag_[s] = gid; l1_pinned_[s] = 1; l1_last_use_[s] = ++tick_;
          exp_to_l1_[gid] = s;
          ae.desc.l1_slot = s;

          int l2s = exp_to_l2_[gid];
          if (l2s >= 0) {
            // L2 hit (including completed Next1_moe / Next2_moe prefetches!)
            if (next_src_tag_[gid] == 1) { stats_.next1_hits++; next_src_tag_[gid] = 0; }
            else if (next_src_tag_[gid] == 3) { stats_.preview_needed++; next_src_tag_[gid] = 0; }
            else if (next_src_tag_[gid] == 2) { stats_.next2_hits++; next_src_tag_[gid] = 0; }
            l2_ref_[l2s]++;
            l2_last_use_[l2s] = tick_;
            stats_.l2_hits++;
            layer_rem_.fetch_add(1, std::memory_order_relaxed);
            transfers_.Enqueue<kExpBytes>(dec_l2_p0_, DemandJob{gid, s, l2s, -1, ae.desc, e.ctl, io_profile_ ? IoProfile::Now() : 0});
            wake_l2 = true;
          } else if (next_state_[gid] == 2) {
            // Attach a waiter without issuing a duplicate read.
            if (!temporal_active_ || temporal_pick_[l] != ae.eid) stats_.next1_hits++;
            stats_.l2_hits++;
            layer_rem_.fetch_add(1, std::memory_order_relaxed);
            next_waiters_[gid] = NextWaiter{true, s, ae.desc, e.ctl};
          } else {
            stats_.ufs_reads++;
            int admit = -1;
            if (next_state_[gid] == 1) {
              // Promote queued Next1/Next2 entry to P0 reusing its reserved L2 slot!
              admit = next_l2_slot_[gid];
              next_state_[gid] = 0;
              next_l2_slot_[gid] = -1;
            } else if (l2_slots_ > 0) {
              admit = AllocL2Victim32Locked(layer_start_tick, exp_freq_[gid]);
            }
            layer_rem_.fetch_add(1, std::memory_order_relaxed);
            transfers_.Enqueue<kExpBytes>(dec_ufs_p0_, DemandJob{gid, s, -1, admit, ae.desc, e.ctl, io_profile_ ? IoProfile::Now() : 0});
            wake_ufs = true;
          }
        };
        for (int ai : miss_l2_idx) enqueue_miss(ai);
        for (int ai : miss_ufs_idx) enqueue_miss(ai);
        if (predict_roles) promote();
      }
      if (wake_l2) {
        dec_l2_sig_.fetch_add(1, std::memory_order_release);
        dec_l2_cv_.notify_all();
      }
      if (wake_ufs) dec_ufs_cv_.notify_all();

      // 2d. Fire 1-layer-ahead Next1_moe[l] (for l+1, BOTH UFS->L2 AND L2->L1 during wrem_tail + we!) & Next2_moe[l]!
      if (use_pred && l2_slots_ > 0 && (next1_ufs_cap_ > 0 || next2_ufs_cap_ > 0 || eff_early_l2_cap > 0) && l + 1 < kLayers) {
        const auto *moe_in = stage_input(e.exact_rep);
        const bool do_n1 = (l + 1 < kLayers);
        const bool want_n2 = next2_ufs_cap_ > 0 && l + 2 < kLayers;
        const bool use_table = want_n2 && next2_.Loaded();
        // Q4P2 has no native Next2 head. Never rank uninitialized logits.
        const bool do_n2 = want_n2 && !use_table && pred_->HasNext2(l);
        float *n1_dst = pred_next1_cache_.data() + size_t(l + 1) * Q4PredictorEngine::kMaxM * kExperts;
        float *n2_logits = n2_logits_buf.data();
        pred_->PredictNext1And2(l, moe_in, predB,
                                do_n1 ? n1_dst : nullptr,
                                do_n2 ? n2_logits : nullptr,
                                top_ids, top_wts);
        if (temporal_active_ && temporal_prefetch_) temporal_->Boost(l + 1, n1_dst);
        if (do_n1) has_next1_pred_[l + 1] = 1;

        int n1_eids[32], n2_eids[32];
        float n1_probs[32], n2_probs[32];
        int n1_cnt = do_n1
            ? Q4PredictorEngine::RankUnionTopK(n1_dst, predB, 24, n1_eids, n1_probs) : 0;
        int n2_cnt = use_table ? next2_.Rank(l, predB, top_ids, n2_eids, n2_probs)
            : do_n2
            ? Q4PredictorEngine::RankUnionTopK(n2_logits, predB, 16, n2_eids, n2_probs) : 0;

        bool queued_next_ufs = false;
        bool queued_next_l2 = false;
        const int n1_l2_cap = std::min<int>(kMaxNext1L2Items, std::min(eff_early_l2_cap, actualB * 3));
        {
          std::lock_guard<std::mutex> lk(dec_mu_);
          // 2d-i. Queue Layer l+1 L2-resident high-confidence Next1 experts into L1 Ring (runs behind wrem_tail + we!)
          int p_n1 = 0;
          for (int i = 0; i < n1_cnt && p_n1 < n1_l2_cap; ++i) {
            if (n1_probs[i] < early_l2_prob_) break;
            int gid = (l + 1) * kExperts + n1_eids[i];
            if (exp_to_l1_[gid] >= 0) continue;
            if (exp_to_l2_[gid] >= 0 && !QueueRamLocked(gid, p_n1)) break;
          }
          if (temporal_active_ && temporal_prefetch_ && l + 2 < kLayers)
            QueueCrossLocked(l + 2, p_n1, queued_next_ufs);
          dec_n1_l2_cur_ = 0;
          dec_n1_l2_cnt_ = p_n1;
          if (p_n1 > 0) queued_next_l2 = true;

          // Retract previews that have not started. The updated ranking below
          // gets the freed budget. Completed and in-flight reads still count.
          if (preview_count) {
            for (auto it = dec_ufs_next1_.begin(); it != dec_ufs_next1_.end();) {
              if (it->src_tag != 3 || it->gid / kExperts != l + 1) { ++it; continue; }
              const int gid = it->gid;
              const int slot = it->l2_slot;
              if (next_state_[gid] == 1 && next_l2_slot_[gid] == slot) {
                next_state_[gid] = 0;
                next_l2_slot_[gid] = -1;
                l2_writing_[slot] = 0;
                l2_free_list_.push_back(slot);
                --preview_count;
                ++stats_.preview_canceled;
              }
              it = dec_ufs_next1_.erase(it);
            }
          }
          // 2d-ii. Queue Layer l+1 cold UFS Next1 experts into L2!
          int q1 = 0;
          int sel1[16];
          for (int i = 0; i < n1_cnt && q1 + preview_count < std::min(next1_ufs_cap_, 16); ++i) {
            if (n1_probs[i] < next1_prob_) break;
            int gid = (l + 1) * kExperts + n1_eids[i];
            if (exp_to_l1_[gid] >= 0 || exp_to_l2_[gid] >= 0 || next_state_[gid] != 0) continue;
            sel1[q1++] = n1_eids[i];
          }
          if (q1 > 1) std::sort(sel1, sel1 + q1);  // Ascending UFS offset order!
          for (int i = 0; i < q1; ++i) {
            int gid = (l + 1) * kExperts + sel1[i];
            int l2s = AllocL2Victim32Locked(layer_start_tick, std::max<uint32_t>(1U, exp_freq_[gid]));
            if (l2s < 0) break;
            next_state_[gid] = 1;
            next_l2_slot_[gid] = l2s;
            dec_ufs_next1_.push_back(NextPrefJob{gid, l2s, 1});
            stats_.next1_prefetches++;
            queued_next_ufs = true;
          }
          int q2 = 0;
          int sel2[16];
          for (int i = 0; i < n2_cnt && q2 < next2_ufs_cap_ && q2 < 16; ++i) {
            if (n2_probs[i] < next2_prob_) break;
            int gid = (l + 2) * kExperts + n2_eids[i];
            if (exp_to_l1_[gid] >= 0 || exp_to_l2_[gid] >= 0 || next_state_[gid] != 0) continue;
            sel2[q2++] = n2_eids[i];
          }
          if (q2 > 1) std::sort(sel2, sel2 + q2);
          for (int i = 0; i < q2; ++i) {
            int gid = (l + 2) * kExperts + sel2[i];
            int l2s = AllocL2Victim32Locked(layer_start_tick, std::max<uint32_t>(1U, exp_freq_[gid]));
            if (l2s < 0) break;
            next_state_[gid] = 1;
            next_l2_slot_[gid] = l2s;
            dec_ufs_next2_.push_back(NextPrefJob{gid, l2s, 2});
            stats_.next2_prefetches++;
            queued_next_ufs = true;
          }
        }
        if (queued_next_l2) { dec_l2_sig_.fetch_add(1, std::memory_order_release); dec_l2_cv_.notify_all(); }
        if (queued_next_ufs) dec_ufs_cv_.notify_all();
      } else if (temporal_active_ && temporal_prefetch_ && l2_slots_ > 0 && l + 2 < kLayers) {
        StartTemporalLayers(l + 2, l + 3);
      }

      // 2e. Help Lane L2 drain any remaining P0 L2->L1 copies directly on Prime cpu 8!
      auto ts4 = std::chrono::steady_clock::now();
      HelpDrainDecodeL2P0();
      auto ts5 = std::chrono::steady_clock::now();
      if (layer_start > 0) stats_.dec_help_l2_ms += std::chrono::duration<double, std::milli>(ts5 - ts4).count();

      // 2f. Release sentinel and wait ONLY for Layer l's exact + promoted jobs (Lane UFS keeps streaming l+1/l+2!)
      layer_rem_.fetch_sub(1, std::memory_order_acq_rel);
      end_phase(IoProfile::Dispatch);
      while (layer_rem_.load(std::memory_order_acquire) != 0) {
        if (abort_flag_.load(std::memory_order_relaxed)) {
          dec_spin_active_.store(false, std::memory_order_release);
          DrainDecodePoolForStop();
          return;
        }
        asm volatile("yield" ::: "memory");
      }
      if (temporal_active_) temporal_pick_[l] = -1;
      if (io_profile_) io_profile_->Finish(IoProfile::kDriver, IoProfile::Remaining, driver_start);
      ++stats_.last[last_source_];
      auto ts6 = std::chrono::steady_clock::now();
      if (layer_start > 0) stats_.dec_wait_rem_ms += std::chrono::duration<double, std::milli>(ts6 - ts5).count();
    }

    dec_spin_active_.store(false, std::memory_order_release);
    if (io_profile_) driver_start = IoProfile::Start();
    // End of whole-graph launch: keep Layer 1 Next1 prefetches alive across PLE when layer_end==1!
    if (!keep_next_after) {
      DrainDecodePoolForStop();
    } else {
      wait_early_idle();
    }
    if (io_profile_) io_profile_->Finish(IoProfile::kDriver, IoProfile::Drain, driver_start);
  }

  void SetAbort(bool v) { abort_flag_.store(v, std::memory_order_release); }
  uint64_t BgStreamHits() const { return bg_stream_hits_; }

 private:
  // 6 O_DIRECT threads on fast big+mid cores {3,4,5,6,7,8}: higher UFS 4.0 QD=6 + 2.5x faster L2->L1 memcpy!
  static constexpr int kIoThreads = 6;
  static_assert(kIoThreads >= IoProfile::kReaders);
  int decode_readers_ = 4;
  std::unique_ptr<IoProfile> io_profile_;
  static constexpr int kIoCpus[kIoThreads] = {3, 4, 5, 6, 7, 8};
  static constexpr int kSlabSlots = 64;

  // Fast write-combining libc memcpy (NEON stp q bursts saturate Normal-NC DMA writes 3x faster than scalar stnp!)
  static void CopyToL1NonTemporal(uint8_t *dst, const uint8_t *src, size_t nbytes) {
    std::memcpy(dst, src, nbytes);
  }

  uint8_t *L2Ptr(int slot) const {
    return l2_slabs_[slot / kSlabSlots] + size_t(slot % kSlabSlots) * kExpBytes;
  }

  bool PreadExact(uint8_t *dst, off_t off, size_t bytes = kExpBytes) const {
    if (ufs_fd_ < 0) {
      std::memset(dst, 0, bytes);
      return true;
    }
    size_t done = 0;
    while (done < bytes) {
      ssize_t n = pread(ufs_fd_, dst + done, bytes - done, off + static_cast<off_t>(done));
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) {
        io_failed_.store(true, std::memory_order_relaxed);
        return false;
      }
      done += static_cast<size_t>(n);
    }
    return true;
  }

  void StartIoWorkers() {
    if (io_started_) return;
    io_stop_.store(false, std::memory_order_relaxed);
    io_epoch_.store(0, std::memory_order_relaxed);
    io_done_cnt_.store(0, std::memory_order_relaxed);
    io_workers_.reserve(kIoThreads);
    for (int t = 0; t < kIoThreads; ++t) {
      io_workers_.emplace_back([this, t]() {
        PinToCpu(kIoCpus[t]);
        uint32_t seen = 0;
        while (true) {
          uint32_t cur = io_epoch_.load(std::memory_order_acquire);
          while (cur == seen) {
            if (io_stop_.load(std::memory_order_acquire)) return;
            bool woke = false;
            for (int sp = 0; sp < 400; ++sp) {
              cur = io_epoch_.load(std::memory_order_acquire);
              if (cur != seen) { woke = true; break; }
              asm volatile("yield" ::: "memory");
            }
            if (!woke) {
              syscall(SYS_futex, reinterpret_cast<uint32_t *>(&io_epoch_), FUTEX_WAIT_PRIVATE, seen, nullptr, nullptr, 0);
              cur = io_epoch_.load(std::memory_order_acquire);
            }
          }
          seen = cur;
          if (io_stop_.load(std::memory_order_acquire)) return;
          if (io_fn_) io_fn_(t);
          if (io_done_cnt_.fetch_add(1, std::memory_order_acq_rel) + 1 == kIoThreads) {
            io_all_done_.store(1, std::memory_order_release);
            syscall(SYS_futex, reinterpret_cast<uint32_t *>(&io_all_done_), FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
          }
        }
      });
    }
    io_started_ = true;
  }

  void StopIoWorkers() {
    if (!io_started_) return;
    io_stop_.store(true, std::memory_order_release);
    io_epoch_.fetch_add(1, std::memory_order_acq_rel);
    syscall(SYS_futex, reinterpret_cast<uint32_t *>(&io_epoch_), FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr, nullptr, 0);
    for (auto &th : io_workers_) if (th.joinable()) th.join();
    io_workers_.clear();
    io_started_ = false;
  }

  void StartIoAsync(std::function<void(int)> fn) {
    io_fn_ = std::move(fn);
    io_done_cnt_.store(0, std::memory_order_relaxed);
    io_all_done_.store(0, std::memory_order_relaxed);
    io_epoch_.fetch_add(1, std::memory_order_acq_rel);
    syscall(SYS_futex, reinterpret_cast<uint32_t *>(&io_epoch_), FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr, nullptr, 0);
  }

  void WaitIoAsync() {
    while (io_all_done_.load(std::memory_order_acquire) == 0) {
      bool done = false;
      for (int sp = 0; sp < 400; ++sp) {
        if (io_all_done_.load(std::memory_order_acquire) != 0) { done = true; break; }
        asm volatile("yield" ::: "memory");
      }
      if (!done) {
        syscall(SYS_futex, reinterpret_cast<uint32_t *>(&io_all_done_), FUTEX_WAIT_PRIVATE, 0, nullptr, nullptr, 0);
      }
    }
    io_fn_ = nullptr;
  }

  void RunIoParallel(std::function<void(int)> fn) {
    StartIoAsync(std::move(fn));
    WaitIoAsync();
  }

  static constexpr int kMaxEarlyItems = 32;
  static constexpr int kMaxNext1L2Items = 16;
  struct MailboxDesc {
    int l1_slot = -1;
    int n_rows = 0;
    uint32_t toks[16] = {};
    uint8_t ranks[16] = {};
    float wts[16] = {};
  };
  struct EarlyItem {
    int gid = -1;
    int l1_slot = -1;
    int l2_slot = -1;
    int l2_admit = -1;
    bool is_ufs = false;
    std::atomic<uint8_t> state{0};  // 0=PENDING, 1=RUNNING, 2=DONE, 3=PROMOTED, 4=CANCELLED
    MailboxDesc desc{};
    volatile uint32_t *ctl = nullptr;
  };
  struct DemandJob {
    int gid = -1;
    int l1_slot = -1;
    int l2_slot = -1;
    int l2_admit = -1;
    MailboxDesc desc{};
    volatile uint32_t *ctl = nullptr;
    int64_t queued_ns = 0;
    TransferSlice slice{};
  };
  struct NextPrefJob {
    int gid = -1;
    int l2_slot = -1;
    uint8_t src_tag = 1;  // 1=Next1, 2=Next2, 3=pre-attention Next1, 4=cross-token
  };
  struct NextWaiter {
    bool active = false;
    int l1_slot = -1;
    MailboxDesc desc{};
    volatile uint32_t *ctl = nullptr;
  };

  static uint32_t WriteMailboxDescRaw(volatile uint32_t *ctl, uint32_t base_idx, const MailboxDesc &md) {
    int rem = md.n_rows;
    int off = 0;
    while (rem > 0) {
      int cur = std::min(rem, 8);
      volatile uint32_t *d = ctl + 64U + base_idx * 32U;
      d[0] = static_cast<uint32_t>(md.l1_slot);
      d[1] = static_cast<uint32_t>(cur);
      for (int r = 0; r < cur; ++r) {
        d[2 + r] = md.toks[off + r];
        uint32_t wb = 0;
        std::memcpy(&wb, &md.wts[off + r], 4);
        d[10 + r] = wb;
        d[18 + r] = md.ranks[off + r];
      }
      ++base_idx;
      off += cur;
      rem -= cur;
    }
    return base_idx;
  }

  void PublishMailboxDesc(volatile uint32_t *ctl, const MailboxDesc &md, ExpertStats::Source source) {
    while (pub_lock_.test_and_set(std::memory_order_acquire)) {
      asm volatile("yield" ::: "memory");
    }
    pub_desc_ = WriteMailboxDescRaw(ctl, pub_desc_, md);
    last_source_ = source;
    __sync_synchronize();
    ctl[2] = pub_desc_;
    pub_lock_.clear(std::memory_order_release);
  }

  // O(32) Exclusive L1/L2 victim allocator (MUST hold dec_mu_!).
  // Reclaims L1-duplicated L2 slots FIRST (effective freq=0 -> +240 slots = +371 MiB effective RAM!).
  int AllocL2Victim32Locked(uint64_t protect_since_tick, uint32_t cand_freq) {
    if (l2_slots_ <= 0) return -1;
    while (!l2_free_list_.empty()) {
      int s = l2_free_list_.back();
      l2_free_list_.pop_back();
      if (l2_tag_[s] < 0 && l2_ref_[s] == 0 && !l2_writing_[s]) {
        l2_writing_[s] = 1;
        return s;
      }
    }
    uint32_t rng = l2_rng_;
    l2_rng_ += 2654435761U;
    int best = -1;
    uint32_t best_f = UINT32_MAX;
    uint64_t best_t = UINT64_MAX;
    for (int k = 0; k < 32; ++k) {
      rng = rng * 1664525U + 1013904223U;
      int s = static_cast<int>(rng % static_cast<uint32_t>(l2_slots_));
      if (l2_ref_[s] != 0 || l2_writing_[s] != 0) continue;
      if (l2_last_use_[s] >= protect_since_tick) continue;
      int g = l2_tag_[s];
      if (g < 0) {
        l2_writing_[s] = 1;
        return s;
      }
      // AR temporal roles can rotate on every token. Evicting their RAM
      // copies first would turn a later role swap into a storage read.
      int l1s = exp_to_l1_[g];
      const bool duplicate = l1s >= 0 && hot_slots_.Role(l1s) < kStickySlots;
      uint32_t f = duplicate && !protect_ram_ ? 0U : exp_freq_[g];
      if (f < best_f || (f == best_f && l2_last_use_[s] < best_t)) {
        best_f = f;
        best_t = l2_last_use_[s];
        best = s;
      }
    }
    if (best >= 0 && best_f <= cand_freq) {
      int old_g = l2_tag_[best];
      if (old_g >= 0) {
        exp_to_l2_[old_g] = -1;
        next_src_tag_[old_g] = 0;
        l2_tag_[best] = -1;
      }
      l2_writing_[best] = 1;
      return best;
    }
    return -1;
  }

  void DecodeRead(int lane, uint8_t *dst, off_t off, size_t bytes = kExpBytes) {
    auto t = io_profile_ ? IoProfile::Start() : IoProfile::Stamp{};
    PreadExact(dst, off, bytes);
    if (io_profile_) io_profile_->Finish(lane, IoProfile::Read, t);
  }

  void DecodeCopy(int lane, uint8_t *dst, const uint8_t *src, size_t bytes) {
    auto t = io_profile_ ? IoProfile::Start() : IoProfile::Stamp{};
    CopyToL1NonTemporal(dst, src, bytes);
    if (io_profile_) io_profile_->Finish(lane, IoProfile::Copy, t);
  }

  void RecordQueue(int lane, IoProfile::Phase phase, const DemandJob &job) {
    if (io_profile_)
      io_profile_->Add(lane, phase, job.queued_ns, IoProfile::Now() - job.queued_ns, -1);
  }

  void CopyDemand(const DemandJob &job, int lane) {
    RecordQueue(lane, IoProfile::RamQueue, job);
    auto *dst = l1_base_ + size_t(job.l1_slot) * kExpBytes + job.slice.offset;
    DecodeCopy(lane, dst, L2Ptr(job.l2_slot) + job.slice.offset, job.slice.bytes);
    if (!job.slice.Complete()) return;
    PublishMailboxDesc(job.ctl, job.desc, ExpertStats::RamDemand);
    {
      std::lock_guard<std::mutex> lk(dec_mu_);
      l2_ref_[job.l2_slot]--;
    }
    layer_rem_.fetch_sub(1, std::memory_order_acq_rel);
  }

  void HelpDrainDecodeL2P0() {
    while (true) {
      DemandJob jb{};
      {
        std::lock_guard<std::mutex> lk(dec_mu_);
        if (dec_l2_p0_.empty()) break;
        jb = dec_l2_p0_.front();
        dec_l2_p0_.pop_front();
      }
      CopyDemand(jb, IoProfile::kDriver);
    }
  }

  void DrainDecodePoolForStop() {
    int n1_cnt = 0;
    {
      std::lock_guard<std::mutex> lk(dec_mu_);
      // Cancel all queued (unstarted) Next1/Next2 jobs and release their reserved L2 slots!
      while (!dec_ufs_next1_.empty()) {
        auto nj = dec_ufs_next1_.front();
        dec_ufs_next1_.pop_front();
        if (next_state_[nj.gid] == 1) {
          next_state_[nj.gid] = 0;
          next_l2_slot_[nj.gid] = -1;
          l2_writing_[nj.l2_slot] = 0;
          l2_free_list_.push_back(nj.l2_slot);
        }
      }
      while (!dec_ufs_next2_.empty()) {
        auto nj = dec_ufs_next2_.front();
        dec_ufs_next2_.pop_front();
        if (next_state_[nj.gid] == 1) {
          next_state_[nj.gid] = 0;
          next_l2_slot_[nj.gid] = -1;
          l2_writing_[nj.l2_slot] = 0;
          l2_free_list_.push_back(nj.l2_slot);
        }
      }
      dec_early_l2_cur_ = dec_early_l2_cnt_;
      dec_early_ufs_cur_ = dec_early_ufs_end_;
      n1_cnt = dec_n1_l2_cnt_;
      dec_n1_l2_cur_ = n1_cnt;
    }
    for (int p = 0; p < n1_cnt; ++p) {
      auto &it = next1_l2_items_[p];
      uint8_t exp = 0;
      if (it.state.compare_exchange_strong(exp, 4, std::memory_order_acq_rel)) {
        std::lock_guard<std::mutex> lk(dec_mu_);
        if (l1_tag_[it.l1_slot] == it.gid) {
          exp_to_l1_[it.gid] = -1;
          l1_tag_[it.l1_slot] = -1;
        }
        l1_busy_[it.l1_slot] = 0;
        if (it.l2_slot >= 0) l2_ref_[it.l2_slot]--;
      }
    }
    while (dec_ufs_active_.load(std::memory_order_acquire) != 0 ||
           dec_l2_active_.load(std::memory_order_acquire) != 0 ||
           dec_early_active_.load(std::memory_order_acquire) != 0 ||
           dec_n1_l2_active_.load(std::memory_order_acquire) != 0) {
      asm volatile("yield" ::: "memory");
    }
  }

  void StartDecodePool() {
    if (dec_started_) return;
    dec_stop_ = false;
    dec_early_l2_cur_ = dec_early_l2_cnt_ = 0;
    dec_early_ufs_cur_ = dec_early_ufs_end_ = 0;
    dec_n1_l2_cur_ = dec_n1_l2_cnt_ = 0;
    dec_ufs_active_.store(0, std::memory_order_relaxed);
    dec_spec_ufs_active_ = 0;
    dec_l2_active_.store(0, std::memory_order_relaxed);
    dec_early_active_.store(0, std::memory_order_relaxed);
    dec_n1_l2_active_.store(0, std::memory_order_relaxed);
    dec_spin_active_.store(false, std::memory_order_relaxed);

    // Lane L2: 2 dedicated RAM->DMA copier threads pinned to Big cores {6, 7} (P0 > Early > Next1 L2, spin-wait during decode!)
    static constexpr int kL2Cpus[2] = {6, 7};
    dec_l2_workers_.reserve(2);
    for (int t = 0; t < 2; ++t) {
      dec_l2_workers_.emplace_back([this, t]() {
        PinToCpu(kL2Cpus[t]);
        while (true) {
          int kind = 0;  // 1=P0, 2=Early, 3=Next1_L2
          DemandJob p0{};
          int early_i = -1;
          int n1_i = -1;
          {
            std::unique_lock<std::mutex> lk(dec_mu_);
            auto has_work = [&]() {
              return dec_stop_ || !dec_l2_p0_.empty() || (dec_early_l2_cur_ < dec_early_l2_cnt_) ||
                     (dec_n1_l2_cur_ < dec_n1_l2_cnt_);
            };
            while (!has_work()) {
              if (dec_spin_active_.load(std::memory_order_acquire)) {
                uint32_t seen = dec_l2_sig_.load(std::memory_order_acquire);
                lk.unlock();
                bool woke = false;
                for (int sp = 0; sp < 400; ++sp) {
                  if (!dec_spin_active_.load(std::memory_order_acquire) ||
                      dec_l2_sig_.load(std::memory_order_acquire) != seen) {
                    woke = true;
                    break;
                  }
                  asm volatile("yield" ::: "memory");
                }
                lk.lock();
                if (!woke && !has_work()) dec_l2_cv_.wait(lk, has_work);
              } else {
                dec_l2_cv_.wait(lk, has_work);
              }
            }
            if (dec_stop_) break;
            if (!dec_l2_p0_.empty()) {
              p0 = dec_l2_p0_.front();
              dec_l2_p0_.pop_front();
              kind = 1;
              dec_l2_active_.fetch_add(1, std::memory_order_relaxed);
            } else if (dec_early_l2_cur_ < dec_early_l2_cnt_) {
              early_i = dec_early_l2_cur_++;
              kind = 2;
              dec_early_active_.fetch_add(1, std::memory_order_relaxed);
              dec_l2_active_.fetch_add(1, std::memory_order_relaxed);
            } else if (dec_n1_l2_cur_ < dec_n1_l2_cnt_) {
              n1_i = dec_n1_l2_cur_++;
              kind = 3;
              dec_n1_l2_active_.fetch_add(1, std::memory_order_relaxed);
              dec_l2_active_.fetch_add(1, std::memory_order_relaxed);
            } else {
              continue;
            }
          }
          if (kind == 1) {
            CopyDemand(p0, IoProfile::kRam + t);
            dec_l2_active_.fetch_sub(1, std::memory_order_release);
          } else if (kind == 2) {
            auto &it = early_items_[early_i];
            uint8_t exp = 0;
            if (it.state.compare_exchange_strong(exp, 1, std::memory_order_acq_rel)) {
              DecodeCopy(IoProfile::kRam + t, l1_base_ + size_t(it.l1_slot) * kExpBytes, L2Ptr(it.l2_slot), kExpBytes);
              uint8_t prev = it.state.exchange(2, std::memory_order_acq_rel);
              {
                std::lock_guard<std::mutex> lk(dec_mu_);
                l2_ref_[it.l2_slot]--;
                l1_busy_[it.l1_slot] = 0;
              }
              if (prev == 3) {
                PublishMailboxDesc(it.ctl, it.desc, ExpertStats::RamEarly);
                layer_rem_.fetch_sub(1, std::memory_order_acq_rel);
              }
            }
            dec_early_active_.fetch_sub(1, std::memory_order_release);
            dec_l2_active_.fetch_sub(1, std::memory_order_release);
          } else {
            auto &it = next1_l2_items_[n1_i];
            uint8_t exp = 0;
            if (it.state.compare_exchange_strong(exp, 1, std::memory_order_acq_rel)) {
              DecodeCopy(IoProfile::kRam + t, l1_base_ + size_t(it.l1_slot) * kExpBytes, L2Ptr(it.l2_slot), kExpBytes);
              it.state.store(2, std::memory_order_release);
              std::lock_guard<std::mutex> lk(dec_mu_);
              l2_ref_[it.l2_slot]--;
              l1_busy_[it.l1_slot] = 0;
            }
            dec_n1_l2_active_.fetch_sub(1, std::memory_order_release);
            dec_l2_active_.fetch_sub(1, std::memory_order_release);
          }
        }
      });
    }

    // Match the prefill reader placements. On the measured phone the
    // extra readers copied to DMA much more slowly on CPUs 1 and 0.
    static constexpr int kUfsCpus[IoProfile::kReaders] = {2, 3, 4, 5, 2, 3};
    dec_ufs_workers_.reserve(decode_readers_);
    for (int t = 0; t < decode_readers_; ++t) {
      dec_ufs_workers_.emplace_back([this, t]() {
        PinToCpu(kUfsCpus[t]);
        while (true) {
          int kind = 0;  // 1=P0_UFS, 2=Early_UFS, 3=Next_UFS
          DemandJob p0{};
          int early_i = -1;
          NextPrefJob nj{};
          {
            std::unique_lock<std::mutex> lk(dec_mu_);
            dec_ufs_cv_.wait(lk, [&]() {
              if (dec_stop_ || !dec_ufs_p0_.empty()) return true;
              if (dec_spec_ufs_active_ < max_spec_ufs_) {
                return (dec_early_ufs_cur_ < dec_early_ufs_end_) ||
                       !dec_ufs_next1_.empty() || !dec_ufs_next2_.empty();
              }
              return false;
            });
            if (dec_stop_) break;
            if (!dec_ufs_p0_.empty()) {
              p0 = dec_ufs_p0_.front();
              dec_ufs_p0_.pop_front();
              kind = 1;
              dec_ufs_active_.fetch_add(1, std::memory_order_relaxed);
            } else if (dec_spec_ufs_active_ < max_spec_ufs_ && dec_early_ufs_cur_ < dec_early_ufs_end_) {
              early_i = dec_early_ufs_cur_++;
              kind = 2;
              dec_spec_ufs_active_++;
              dec_early_active_.fetch_add(1, std::memory_order_relaxed);
              dec_ufs_active_.fetch_add(1, std::memory_order_relaxed);
            } else if (dec_spec_ufs_active_ < max_spec_ufs_ && !dec_ufs_next1_.empty()) {
              nj = dec_ufs_next1_.front();
              dec_ufs_next1_.pop_front();
              if (next_state_[nj.gid] != 1) continue;  // Already cancelled or promoted!
              next_state_[nj.gid] = 2;  // READING_NEXT
              kind = 3;
              dec_spec_ufs_active_++;
              dec_ufs_active_.fetch_add(1, std::memory_order_relaxed);
            } else if (dec_spec_ufs_active_ < max_spec_ufs_ && !dec_ufs_next2_.empty()) {
              nj = dec_ufs_next2_.front();
              dec_ufs_next2_.pop_front();
              if (next_state_[nj.gid] != 1) continue;
              next_state_[nj.gid] = 2;
              kind = 3;
              dec_spec_ufs_active_++;
              dec_ufs_active_.fetch_add(1, std::memory_order_relaxed);
            } else {
              continue;
            }
          }

          if (kind == 1) {
            RecordQueue(t, IoProfile::StorageQueue, p0);
            const auto part = p0.slice;
            auto *dst = l1_base_ + size_t(p0.l1_slot) * kExpBytes + part.offset;
            auto *tmp = p0.l2_admit >= 0 ? L2Ptr(p0.l2_admit) + part.offset : bounce_[t];
            DecodeRead(t, tmp, static_cast<off_t>(p0.gid) * kExpBytes + part.offset, part.bytes);
            DecodeCopy(t, dst, tmp, part.bytes);
            if (!part.Complete()) {
              dec_ufs_active_.fetch_sub(1, std::memory_order_release);
              continue;
            }
            if (p0.l2_admit >= 0) {
              std::lock_guard<std::mutex> lk(dec_mu_);
              if (exp_to_l2_[p0.gid] < 0) {
                l2_tag_[p0.l2_admit] = p0.gid;
                exp_to_l2_[p0.gid] = p0.l2_admit;
                l2_last_use_[p0.l2_admit] = tick_;
              } else {
                l2_free_list_.push_back(p0.l2_admit);
              }
              l2_writing_[p0.l2_admit] = 0;
            }
            PublishMailboxDesc(p0.ctl, p0.desc, ExpertStats::StorageDemand);
            layer_rem_.fetch_sub(1, std::memory_order_acq_rel);
            dec_ufs_active_.fetch_sub(1, std::memory_order_release);
          } else if (kind == 2) {
            auto &it = early_items_[early_i];
            uint8_t exp = 0;
            if (it.state.compare_exchange_strong(exp, 1, std::memory_order_acq_rel)) {
              uint8_t *dst = l1_base_ + size_t(it.l1_slot) * kExpBytes;
              if (it.l2_admit >= 0) {
                uint8_t *l2p = L2Ptr(it.l2_admit);
                DecodeRead(t, l2p, static_cast<off_t>(it.gid) * kExpBytes);
                DecodeCopy(t, dst, l2p, kExpBytes);
              } else {
                DecodeRead(t, bounce_[t], static_cast<off_t>(it.gid) * kExpBytes);
                DecodeCopy(t, dst, bounce_[t], kExpBytes);
              }
              uint8_t prev = it.state.exchange(2, std::memory_order_acq_rel);
              {
                std::lock_guard<std::mutex> lk(dec_mu_);
                if (it.l2_admit >= 0) {
                  if (exp_to_l2_[it.gid] < 0) {
                    l2_tag_[it.l2_admit] = it.gid;
                    exp_to_l2_[it.gid] = it.l2_admit;
                    l2_last_use_[it.l2_admit] = tick_;
                  } else {
                    l2_free_list_.push_back(it.l2_admit);
                  }
                  l2_writing_[it.l2_admit] = 0;
                }
                l1_busy_[it.l1_slot] = 0;
              }
              if (prev == 3) {
                PublishMailboxDesc(it.ctl, it.desc, ExpertStats::StorageEarly);
                layer_rem_.fetch_sub(1, std::memory_order_acq_rel);
              }
            }
            bool wake_spec = false;
            {
              std::lock_guard<std::mutex> lk(dec_mu_);
              dec_spec_ufs_active_--;
              wake_spec = (dec_early_ufs_cur_ < dec_early_ufs_end_) || !dec_ufs_next1_.empty() || !dec_ufs_next2_.empty();
            }
            if (wake_spec) dec_ufs_cv_.notify_one();
            dec_early_active_.fetch_sub(1, std::memory_order_release);
            dec_ufs_active_.fetch_sub(1, std::memory_order_release);
          } else {
            // Next1 / Next2 UFS read directly into L2 RAM!
            uint8_t *l2p = L2Ptr(nj.l2_slot);
            DecodeRead(t, l2p, static_cast<off_t>(nj.gid) * kExpBytes);
            NextWaiter w{};
            bool wake_spec = false;
            {
              std::lock_guard<std::mutex> lk(dec_mu_);
              l2_tag_[nj.l2_slot] = nj.gid;
              exp_to_l2_[nj.gid] = nj.l2_slot;
              // Give the predicted layer a chance to use the entry. A
              // wrong prediction used to survive for 100,000 cache touches,
              // crowding out demand reads across multiple requests. Active
              // readers still hold a reference independent of this hint.
              l2_last_use_[nj.l2_slot] = tick_ + 128ULL;
              l2_writing_[nj.l2_slot] = 0;
              next_src_tag_[nj.gid] = nj.src_tag;
              next_state_[nj.gid] = 0;
              next_l2_slot_[nj.gid] = -1;
              if (next_waiters_[nj.gid].active) {
                w = next_waiters_[nj.gid];
                next_waiters_[nj.gid].active = false;
                l2_ref_[nj.l2_slot]++;
              }
              dec_spec_ufs_active_--;
              wake_spec = (dec_early_ufs_cur_ < dec_early_ufs_end_) || !dec_ufs_next1_.empty() || !dec_ufs_next2_.empty();
            }
            if (wake_spec) dec_ufs_cv_.notify_one();
            if (w.active) {
              DecodeCopy(t, l1_base_ + size_t(w.l1_slot) * kExpBytes, l2p, kExpBytes);
              PublishMailboxDesc(w.ctl, w.desc, ExpertStats::StorageNext);
              {
                std::lock_guard<std::mutex> lk(dec_mu_);
                l2_ref_[nj.l2_slot]--;
              }
              layer_rem_.fetch_sub(1, std::memory_order_acq_rel);
            }
            dec_ufs_active_.fetch_sub(1, std::memory_order_release);
          }
        }
      });
    }
    dec_started_ = true;
  }

  void StopDecodePool() {
    if (!dec_started_) return;
    dec_spin_active_.store(false, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(dec_mu_);
      dec_stop_ = true;
    }
    dec_l2_cv_.notify_all();
    dec_ufs_cv_.notify_all();
    for (auto &th : dec_l2_workers_) if (th.joinable()) th.join();
    for (auto &th : dec_ufs_workers_) if (th.joinable()) th.join();
    dec_l2_workers_.clear();
    dec_ufs_workers_.clear();
    dec_started_ = false;
  }

  // Per-Layer 5-Sticky-LFU L1 Partition ([0..199] = 5 sticky hot slots/layer, [200..l1_slots_) = 40-slot LRU ring!):
  // Eliminates pure-LRU inter-step thrashing -> ~160-200 zero-copy L1 hits/step & +40 Exclusive L2 slots!
  std::unique_ptr<CrossToken> temporal_;
  bool protect_ram_ = false;
  bool temporal_active_ = false, temporal_replace_ = false, temporal_prefetch_ = false;
  std::array<int, kLayers> temporal_pick_{};

  CrossToken::Retention RetentionScores() const {
    return {temporal_active_ && temporal_replace_ ? temporal_.get() : nullptr, exp_freq_};
  }

  bool QueueRamLocked(int gid, int &count) {
    int l2s = exp_to_l2_[gid];
    if (l2s < 0 || count >= kMaxNext1L2Items) return false;
    int ns = TryAllocRingL1Slot();
    if (ns < 0) return false;
    EvictL1Slot(ns);
    l1_tag_[ns] = gid; l1_busy_[ns] = 1; l1_last_use_[ns] = ++tick_;
    exp_to_l1_[gid] = ns;
    l2_ref_[l2s]++;
    l2_last_use_[l2s] = tick_;
    auto &it = next1_l2_items_[count++];
    it.gid = gid; it.l1_slot = ns; it.l2_slot = l2s; it.l2_admit = -1; it.is_ufs = false;
    it.ctl = nullptr;
    it.state.store(0, std::memory_order_relaxed);
    return true;
  }

  void StartTemporalLayers(int first, int end) {
    bool wake = false;
    int count = 0;
    {
      std::lock_guard<std::mutex> lk(dec_mu_);
      for (int l = first; l < end; ++l) QueueCrossLocked(l, count, wake);
      dec_n1_l2_cur_ = 0;
      dec_n1_l2_cnt_ = count;
    }
    if (count) { dec_l2_sig_.fetch_add(1, std::memory_order_release); dec_l2_cv_.notify_all(); }
    if (wake) dec_ufs_cv_.notify_all();
  }

  void QueueCrossLocked(int layer, int &count, bool &wake) {
    int gid = temporal_->Candidate(layer, exp_to_l1_, exp_to_l2_, next_state_);
    if (gid < 0) return;
    if (exp_to_l2_[gid] >= 0) {
      if (!early_l2_cap_ || !QueueRamLocked(gid, count)) return;
      ++stats_.temporal_ram;
    } else {
      if (!max_spec_ufs_ || !next1_ufs_cap_) return;
      int slot = AllocL2Victim32Locked(tick_, std::max(1U, exp_freq_[gid]));
      if (slot < 0) return;
      next_state_[gid] = 1;
      next_l2_slot_[gid] = slot;
      dec_ufs_next2_.push_back(NextPrefJob{gid, slot, 4});
      wake = true;
      ++stats_.temporal_storage;
    }
    temporal_pick_[layer] = gid % kExperts;
  }

  Q4HotSlots hot_slots_;
  static_assert(Q4HotSlots::kExperts == kExperts);
  static constexpr int kStickyPerLayer = Q4HotSlots::kPerLayer;
  static constexpr int kStickySlots = kLayers * kStickyPerLayer;  // 200

  int TryAllocRingL1Slot() const {
    const int start = (l1_slots_ >= kStickySlots + 32) ? kStickySlots : 0;
    int best = -1;
    uint64_t best_t = UINT64_MAX;
    for (int role = start; role < l1_slots_; ++role) {
      int s = hot_slots_.Slot(role);
      if (l1_pinned_[s] || l1_busy_[s]) continue;
      if (l1_tag_[s] < 0) return s;
      if (l1_last_use_[s] < best_t) { best_t = l1_last_use_[s]; best = s; }
    }
    return best;
  }

  int AllocDecodeL1Slot(int layer, int gid) const {
    if (l1_slots_ >= kStickySlots + 32) {
      const int sb = layer * kStickyPerLayer;
      int best_st = -1;
      uint32_t best_f = UINT32_MAX;
      uint64_t best_t = UINT64_MAX;
      const uint32_t my_f = RetentionScores()[gid];
      for (int j = 0; j < kStickyPerLayer; ++j) {
        int s = hot_slots_.Slot(sb + j);
        if (l1_pinned_[s] || l1_busy_[s]) continue;
        int og = l1_tag_[s];
        if (og < 0) return s;  // Empty sticky slot!
        uint32_t of = (og / kExperts == layer) ? RetentionScores()[og] : 0U;
        if (of < best_f || (of == best_f && l1_last_use_[s] < best_t)) {
          best_f = of;
          best_t = l1_last_use_[s];
          best_st = s;
        }
      }
      if (best_st >= 0 && my_f > best_f) return best_st;
      int rs = TryAllocRingL1Slot();
      if (rs >= 0) return rs;
    }
    return AllocL1Slot();
  }

  int TryAllocUnpinnedL1Slot() const {
    int best = -1;
    uint64_t best_t = UINT64_MAX;
    for (int s = 0; s < l1_slots_; ++s) {
      if (l1_pinned_[s] || l1_busy_[s]) continue;
      if (l1_tag_[s] < 0) return s;
      if (l1_last_use_[s] < best_t) { best_t = l1_last_use_[s]; best = s; }
    }
    return best;
  }

  int AllocL1Slot() const {
    int s = TryAllocUnpinnedL1Slot();
    return (s >= 0) ? s : 0;
  }

  void EvictL1Slot(int s) {
    int old_g = l1_tag_[s];
    if (old_g >= 0) {
      exp_to_l1_[old_g] = -1;
      l1_tag_[s] = -1;
    }
  }

  int FindFreeOrColdL2Slot(int cur_layer) const {
    // Prefer unused L2 slots first; otherwise recycle LOWEST-FREQUENCY cold slots from earlier layers (< cur_layer)
    for (int s = 0; s < l2_slots_; ++s) if (l2_tag_[s] < 0) return s;
    int best = -1;
    uint32_t best_f = UINT32_MAX;
    uint64_t best_t = UINT64_MAX;
    for (int s = 0; s < l2_slots_; ++s) {
      int g = l2_tag_[s];
      int gl = g / kExperts;
      if (gl >= cur_layer) continue;  // Never evict an upcoming preloaded layer!
      uint32_t f = exp_freq_[g];
      if (f < best_f || (f == best_f && l2_last_use_[s] < best_t)) {
        best_f = f;
        best_t = l2_last_use_[s];
        best = s;
      }
    }
    return best;
  }

  // For background UFS ahead-streaming: recycle LOWEST-FREQUENCY cold experts from already-finished layers (< cur_layer)
  int FindRecyclableL2SlotForBg(int cur_layer) const {
    for (int s = 0; s < l2_slots_; ++s) if (l2_tag_[s] < 0) return s;
    int best = -1;
    uint32_t best_f = UINT32_MAX;
    uint64_t best_t = UINT64_MAX;
    for (int s = 0; s < l2_slots_; ++s) {
      int g = l2_tag_[s];
      int gl = g / kExperts;
      if (gl >= cur_layer) continue;
      if (l2_last_use_[s] <= 1ULL) return s;  // Cold unused expert from finished layer!
      uint32_t f = exp_freq_[g];
      if (f < best_f || (f == best_f && l2_last_use_[s] < best_t)) {
        best_f = f;
        best_t = l2_last_use_[s];
        best = s;
      }
    }
    return best;
  }

  uint8_t *l1_base_ = nullptr;
  int l1_slots_ = 0;
  int l2_slots_ = 0;
  int ufs_fd_ = -1;
  mutable std::atomic<bool> io_failed_{false};
  Q4Preview preview_;
  int preview_cap_ = 0;
  float preview_prob_ = -1.f;
  Q4Next2 next2_;
  uint8_t *route_ids_ = nullptr;
  int32_t *route_counts_ = nullptr;
  bool o_direct_ = false;
  std::atomic<uint64_t> tick_{0};
  std::vector<int> l1_tag_, exp_to_l1_;
  std::vector<uint64_t> l1_last_use_;
  std::vector<uint8_t> l1_pinned_;
  std::vector<uint8_t> l1_busy_;
  std::vector<uint8_t *> l2_slabs_;
  std::vector<int> l2_tag_, exp_to_l2_;
  std::vector<uint64_t> l2_last_use_;
  std::vector<uint16_t> l2_ref_;
  std::vector<uint8_t> l2_writing_;
  std::vector<int> l2_free_list_;
  std::vector<uint32_t> exp_freq_;
  uint32_t l2_rng_ = 0x9E3779B9U;
  int early_l2_cap_ = kEarlyL2;
  int early_ufs_cap_ = kEarlyUfs;
  int next1_ufs_cap_ = kNextUfs;
  int next2_ufs_cap_ = 0;
  int max_spec_ufs_ = 3;
  float early_l2_prob_ = kEarlyL2Prob;
  float early_ufs_prob_ = kEarlyUfsProb;
  float next1_prob_ = kNextProb;
  float next2_prob_ = 0.50f;
  std::array<uint8_t, kLayers> has_next1_pred_{};
  const Q4PredictorEngine *pred_ = nullptr;
  bool use_predictors_ = false;
  std::vector<float> pred_next1_cache_;
  // Dual-Lane Lock-Free Decode Pool state
  bool dec_started_ = false;
  bool dec_stop_ = false;
  std::mutex dec_mu_;
  std::condition_variable dec_l2_cv_;
  std::condition_variable dec_ufs_cv_;
  std::deque<DemandJob> dec_l2_p0_;
  std::deque<DemandJob> dec_ufs_p0_;
  std::deque<NextPrefJob> dec_ufs_next1_;
  std::deque<NextPrefJob> dec_ufs_next2_;
  std::array<EarlyItem, kMaxEarlyItems> early_items_{};
  std::array<EarlyItem, kMaxNext1L2Items> next1_l2_items_{};
  int dec_early_l2_cur_ = 0, dec_early_l2_cnt_ = 0;
  int dec_early_ufs_cur_ = 0, dec_early_ufs_end_ = 0;
  int dec_n1_l2_cur_ = 0, dec_n1_l2_cnt_ = 0;
  std::vector<uint8_t> next_state_;     // 0=NONE, 1=QUEUED, 2=READING
  std::vector<int> next_l2_slot_;
  std::vector<uint8_t> next_src_tag_;   // 1=Next1, 2=Next2, 3=pre-attention Next1, 4=cross-token
  std::vector<NextWaiter> next_waiters_;
  std::atomic<int> layer_rem_{0};
  std::atomic<int> dec_l2_active_{0};
  std::atomic<int> dec_ufs_active_{0};
  int dec_spec_ufs_active_ = 0;
  std::atomic<int> dec_early_active_{0};
  std::atomic<int> dec_n1_l2_active_{0};
  std::atomic<bool> dec_spin_active_{false};
  std::atomic<uint32_t> dec_l2_sig_{0};
  std::atomic_flag pub_lock_ = ATOMIC_FLAG_INIT;
  DemandTransfers transfers_;
  ExpertStats::Source last_source_ = ExpertStats::Ready;
  uint32_t pub_desc_ = 0;
  std::vector<std::thread> dec_l2_workers_;
  std::vector<std::thread> dec_ufs_workers_;
  // Persistent Prefill grouping buffers (zero per-layer heap allocs!)
  std::array<std::vector<int32_t>, kExperts> pf_grp_toks_;
  std::array<std::vector<float>, kExperts> pf_grp_wts_;
  struct PrefillLoadJob { int gid; int l1_slot; int l2_slot; int l2_admit; };
  struct PfDemandJob { int gid; uint8_t *dst; int l2_slot; std::atomic<int> *done_cnt; };
  struct TokContrib { int32_t y_row; float wt; };
  std::vector<PrefillLoadJob> pref_jobs_;
  std::vector<int32_t> prefill_top_ids_;
  std::vector<float> prefill_top_wts_;
  std::vector<float> prefill_acc_;
  std::vector<std::array<TokContrib, kTopK>> prefill_tok_list_;
  std::vector<uint8_t> prefill_tok_cnt_;
  std::atomic<size_t> pref_next_idx_{0};
  std::atomic<bool> dma_pause_{false};
  mutable std::mutex dma_pause_mu_;
  mutable std::condition_variable dma_pause_cv_;
  // Continuous decoupled 6-thread pure-UFS prefill streamer + 2-thread paced copiers + bg merge!
  bool pf_stream_active_ = false;
  std::atomic<bool> pf_stop_{false};
  std::mutex pf_mu_;
  std::condition_variable pf_cv_;
  std::condition_variable pf_done_cv_;
  std::vector<uint8_t> pf_state_;
  std::vector<int> pf_slot_;
  std::vector<int> pf_free_l2_;
  std::deque<PfDemandJob> pf_demand_q_;
  int pf_stream_gid_ = 0;
  std::vector<std::thread> pf_readers_;
  std::vector<std::thread> copier_threads_;
  std::thread bg_merge_thr_;
  uint64_t bg_stream_hits_ = 0;
  bool prefill_pref_active_ = false;
  uint8_t *bounce_[kIoThreads] = {};
  std::atomic<bool> abort_flag_{false};
  ExpertStats stats_{};
  bool io_started_ = false;
  std::atomic<bool> io_stop_{false};
  std::atomic<uint32_t> io_epoch_{0};
  std::atomic<int> io_done_cnt_{0};
  std::atomic<uint32_t> io_all_done_{1};
  std::function<void(int)> io_fn_;
  std::vector<std::thread> io_workers_;
};

}  // namespace q4
