// HarmonyOS N-API Native Bridge (`libqwen4_napi.so`) for Qwen4-35B-A3B 4-Bit Lossless Engine.
// Runs Qwen4Runtime + Q4Tokenizer directly on-device on Kirin 9050 Pro NPU + ARMv8.6 I8MM CPU
// and streams decoded UTF-8 chunks + live speculative metrics back to ArkTS via ThreadSafeFunction.

#include "hilog/log.h"
#include "napi/native_api.h"

#include <sys/stat.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "q4_runtime.h"
#include "chat_context.h"

#undef LOG_DOMAIN
#undef LOG_TAG
#define LOG_DOMAIN 0x3200
#define LOG_TAG "Qwen4NAPI"

namespace {

struct ModelStatus {
  std::string assets_dir;
  double ram_gb = 6.3;
  double load_ms = 0.0;
  double dma_mib = 0.0;
  bool loaded = false;
  bool tokenizer_loaded = false;
};

struct EngineState {
  std::mutex worker_mu;
  std::thread worker;
  std::atomic<bool> busy{false};
  std::atomic<bool> abort_req{false};

  std::unique_ptr<q4::Qwen4Runtime> runtime;
  q4::Q4Tokenizer tokenizer;
  // Loading owns the engine via busy. Pollers only read this snapshot,
  // and never touch the tokenizer or runtime during a load.
  std::mutex status_mu;
  ModelStatus status;

  void Publish(ModelStatus next) {
    std::lock_guard<std::mutex> lock(status_mu);
    status = std::move(next);
  }
};

EngineState &State() {
  static EngineState *s = new EngineState();
  return *s;
}

bool FileExists(const std::string &path) {
  struct stat st {};
  return stat(path.c_str(), &st) == 0 && st.st_size > 0;
}

std::string EscapeJson(const std::string &in) {
  std::string out;
  out.reserve(in.size() + 16);
  for (unsigned char c : in) {
    switch (c) {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

void AppendUtf8(std::string &out, uint32_t cp) {
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

bool ParseJsonString(const std::string &s, size_t &pos, std::string &out) {
  out.clear();
  if (pos >= s.size() || s[pos] != '"') return false;
  ++pos;
  while (pos < s.size()) {
    char c = s[pos++];
    if (c == '"') return true;
    if (c == '\\' && pos < s.size()) {
      char e = s[pos++];
      switch (e) {
        case '"':  out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/':  out.push_back('/'); break;
        case 'b':  out.push_back('\b'); break;
        case 'f':  out.push_back('\f'); break;
        case 'n':  out.push_back('\n'); break;
        case 'r':  out.push_back('\r'); break;
        case 't':  out.push_back('\t'); break;
        case 'u':
          if (pos + 4 <= s.size()) {
            unsigned int hex = 0;
            for (int k = 0; k < 4; ++k) {
              char h = s[pos + k];
              hex <<= 4;
              if (h >= '0' && h <= '9') hex |= static_cast<unsigned int>(h - '0');
              else if (h >= 'a' && h <= 'f') hex |= static_cast<unsigned int>(h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') hex |= static_cast<unsigned int>(h - 'A' + 10);
            }
            pos += 4;
            AppendUtf8(out, hex);
          }
          break;
        default: out.push_back(e); break;
      }
    } else {
      out.push_back(c);
    }
  }
  return false;
}

std::vector<std::pair<std::string, std::string>> ParseMessagesJson(const std::string &json) {
  std::vector<std::pair<std::string, std::string>> msgs;
  size_t pos = 0;
  const size_t n = json.size();
  auto skip_ws = [&]() {
    while (pos < n && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r')) ++pos;
  };
  skip_ws();
  if (pos >= n || json[pos] != '[') return msgs;
  ++pos;
  while (pos < n) {
    skip_ws();
    if (pos < n && json[pos] == ']') break;
    if (pos < n && json[pos] == ',') { ++pos; continue; }
    if (pos >= n || json[pos] != '{') break;
    ++pos;
    std::string role, content;
    while (pos < n) {
      skip_ws();
      if (pos < n && json[pos] == '}') { ++pos; break; }
      if (pos < n && json[pos] == ',') { ++pos; continue; }
      std::string key, val;
      if (!ParseJsonString(json, pos, key)) break;
      skip_ws();
      if (pos < n && json[pos] == ':') ++pos;
      skip_ws();
      if (!ParseJsonString(json, pos, val)) break;
      if (key == "role") role = std::move(val);
      else if (key == "content") content = std::move(val);
    }
    if (!role.empty()) msgs.emplace_back(std::move(role), std::move(content));
  }
  return msgs;
}

std::string GetStringArg(napi_env env, napi_value val) {
  size_t len = 0;
  if (napi_get_value_string_utf8(env, val, nullptr, 0, &len) != napi_ok) return "";
  std::string out(len, '\0');
  size_t copied = 0;
  napi_get_value_string_utf8(env, val, &out[0], len + 1, &copied);
  out.resize(copied);
  return out;
}

void CallJsEvent(napi_env env, napi_value js_cb, void * /*context*/, void *data) {
  std::unique_ptr<std::string> payload(static_cast<std::string *>(data));
  if (!env || !js_cb || !payload) return;
  napi_value undefined = nullptr;
  napi_get_undefined(env, &undefined);
  napi_value arg = nullptr;
  if (napi_create_string_utf8(env, payload->c_str(), payload->size(), &arg) == napi_ok) {
    napi_value ret = nullptr;
    napi_call_function(env, undefined, js_cb, 1, &arg, &ret);
  }
}

void EmitJson(napi_threadsafe_function tsfn, const std::string &json) {
  if (!tsfn) return;
  auto *copy = new std::string(json);
  napi_status st = napi_call_threadsafe_function(tsfn, copy, napi_tsfn_blocking);
  if (st != napi_ok) {
    delete copy;
  }
}

void JoinPreviousWorker() {
  auto &st = State();
  std::lock_guard<std::mutex> lk(st.worker_mu);
  if (st.worker.joinable()) st.worker.join();
}

// Helper: execute one warm generation pass and emit JSON events tagged with optional `side`
struct RunPassResult {
  bool ok = false;
  bool aborted = false;
  double tok_s = 0.0;
  double avg_al = 1.0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double l1_pct = 0.0;
  uint64_t ufs = 0;
  int gen_tokens = 0;
  std::vector<int32_t> tokens;
};

RunPassResult ExecuteWarmPass(napi_threadsafe_function tsfn,
                              const std::vector<int32_t> &prompt_ids,
                              const std::string &mode,
                              int max_tokens,
                              int block_size,
                              bool stop_eos,
                              const std::string &side_tag,
                              local_llm_chat::ChatStyle style) {
  auto &st = State();
  RunPassResult res{};
  const bool use_dflash = (mode != "ar");
  const bool use_pld = (mode == "dflash2_pld");
  const std::string side_field = side_tag.empty() ? "" : (",\"side\":\"" + EscapeJson(side_tag) + "\"");

  auto cancelled = [&]() {
    res.aborted = true;
    EmitJson(tsfn, "{\"event\":\"done\"" + side_field + ",\"mode\":\"" + EscapeJson(mode) +
                       "\",\"gen_tokens\":0,\"tok_s\":0.0,\"avg_al\":1.0,\"aborted\":true}");
    return res;
  };
  if (st.abort_req.load(std::memory_order_relaxed)) return cancelled();
  if (!st.runtime->RestoreIdleWeights(st.status.assets_dir)) {
    EmitJson(tsfn, R"({"event":"error","message":"Unable to restore the chat model"})");
    return res;
  }
  st.runtime->ResetState();
  std::string err;
  auto progress = [tsfn](int done, int total) {
    EmitJson(tsfn, "{\"event\":\"prefill_progress\",\"processed\":" + std::to_string(done) +
                   ",\"prompt_tokens\":" + std::to_string(total) + "}");
  };
  int32_t tok0 = st.runtime->Prefill(prompt_ids, use_dflash, nullptr, &err, &st.abort_req, progress);
  if (tok0 == -2) return cancelled();
  if (tok0 < 0) {
    EmitJson(tsfn, "{\"event\":\"error\"" + side_field + ",\"message\":\"Prefill failed: " + EscapeJson(err) + "\"}");
    return res;
  }

  q4::Q4Tokenizer::StreamDecoder dec;
  q4::GenerateHooks hooks{};
  dec.in_think = !prompt_ids.empty() && prompt_ids.back() == q4::Q4Tokenizer::kThinkStartId;
  if (dec.in_think) hooks.thinking_slots = local_llm_chat::ThinkingSlots(max_tokens, style);
  hooks.abort_flag = &st.abort_req;

  hooks.on_prefill = [&](int prompt_n, double pf_ms, int32_t first_tok, bool eos) -> bool {
    std::string d_think, d_text;
    if (!eos) dec.Push(st.tokenizer, &first_tok, 1, &d_think, &d_text);
    std::ostringstream oss;
    oss << "{\"event\":\"prefill\"" << side_field
        << ",\"mode\":\"" << EscapeJson(mode) << "\""
        << ",\"prompt_tokens\":" << prompt_n
        << ",\"thinking_limit\":" << hooks.thinking_slots
        << ",\"prefill_ms\":" << std::fixed << std::setprecision(1) << pf_ms
        << ",\"text\":\"" << EscapeJson(d_text) << "\""
        << ",\"think\":\"" << EscapeJson(d_think) << "\""
        << ",\"eos\":" << (eos ? "true" : "false") << "}";
    EmitJson(tsfn, oss.str());
    return true;
  };

  hooks.on_step = [&](const q4::StepStats &ss) -> bool {
    std::string d_think, d_text;
    if (!ss.tokens.empty()) {
      dec.Push(st.tokenizer, ss.tokens.data(), ss.tokens.size(), &d_think, &d_text);
    }
    std::ostringstream oss;
    oss << "{\"event\":\"step\"" << side_field
        << ",\"mode\":\"" << EscapeJson(mode) << "\""
        << ",\"step\":" << ss.step
        << ",\"B\":" << ss.B
        << ",\"accepted\":" << ss.accepted
        << ",\"pld\":" << (ss.is_pld ? 1 : 0)
        << ",\"step_ms\":" << std::fixed << std::setprecision(1) << ss.step_ms
        << ",\"draft_ms\":" << ss.draft_ms
        << ",\"verify_ms\":" << ss.verify_ms
        << ",\"inst_tok_s\":" << std::setprecision(2) << ss.inst_tok_s
        << ",\"cum_tok_s\":" << ss.cum_tok_s
        << ",\"avg_al\":" << ss.avg_al
        << ",\"l1_pct\":" << std::setprecision(1) << ss.l1_pct
        << ",\"ufs\":" << ss.ufs
        << ",\"eos\":" << (ss.stopped_eos ? "true" : "false")
        << ",\"text\":\"" << EscapeJson(d_text) << "\""
        << ",\"think\":\"" << EscapeJson(d_think) << "\"}";
    EmitJson(tsfn, oss.str());
    return true;
  };

  hooks.on_done = [&](const q4::DoneStats &ds) {
    res.ok = true;
    res.aborted = ds.aborted;
    res.tok_s = ds.tok_s;
    res.avg_al = ds.avg_al;
    res.prefill_ms = ds.prefill_ms;
    res.decode_ms = ds.decode_ms;
    res.l1_pct = ds.l1_pct;
    res.ufs = ds.ufs;
    res.gen_tokens = ds.gen_tokens;
    std::ostringstream oss;
    oss << "{\"event\":\"done\"" << side_field
        << ",\"mode\":\"" << EscapeJson(mode) << "\""
        << ",\"gen_tokens\":" << ds.gen_tokens
        << ",\"prefill_ms\":" << std::fixed << std::setprecision(1) << ds.prefill_ms
        << ",\"decode_ms\":" << ds.decode_ms
        << ",\"tok_s\":" << std::setprecision(2) << ds.tok_s
        << ",\"avg_al\":" << ds.avg_al
        << ",\"steps\":" << ds.steps
        << ",\"draft_ms\":" << std::setprecision(1) << ds.draft_ms
        << ",\"ingest_ms\":" << ds.ingest_ms
        << ",\"verify_ms\":" << ds.verify_ms
        << ",\"pld_triggers\":" << ds.pld_triggers
        << ",\"pld_acc\":" << ds.pld_acc
        << ",\"l1_pct\":" << ds.l1_pct
        << ",\"ufs\":" << ds.ufs
        << ",\"stopped_eos\":" << (ds.stopped_eos ? "true" : "false")
        << ",\"aborted\":" << (ds.aborted ? "true" : "false") << "}";
    EmitJson(tsfn, oss.str());
  };

  res.tokens = st.runtime->Generate(tok0, max_tokens, use_dflash, std::clamp(block_size, 2, 8),
                                    q4::Qwen4Runtime::kDefaultDraftTau, /*dflash_min_b=*/2, prompt_ids,
                                    use_pld, /*pld_min_match=*/8, /*pld_max_b=*/8,
                                    nullptr, &err, stop_eos, nullptr, &hooks);
  if (!err.empty()) {
    res.ok = false;
    EmitJson(tsfn, "{\"event\":\"error\"" + side_field + ",\"message\":\"Generate failed: " + EscapeJson(err) + "\"}");
  }
  return res;
}

// =========================================================================
// N-API Exports
// =========================================================================

napi_value CheckAssets(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value args[1];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
  std::string dir = (argc >= 1) ? GetStringArg(env, args[0]) : "";

  static const char *kRequired[] = {
    "q4-embed-bf16.bin",
    "q4-resident-l510.bin",
    "q4-resident-l510.json",
    "q4-prefill-resident-s256.msl",
    "q4-ple-proj.bin",
    "q4-ple-i8.bin",
    "q4-lmhead-w4-i8mm.bin",
    "q4-experts-s4-l510.bin",
    "q4-dflash2-codebooks.bin",
    "tiktoken.model",
  };

  std::vector<std::string> missing;
  int found = 0;
  const int total = static_cast<int>(sizeof(kRequired) / sizeof(kRequired[0])) + 3;
  for (const char *f : kRequired) {
    if (FileExists(dir + "/" + f)) ++found;
    else missing.emplace_back(f);
  }
  const bool extended = FileExists(dir + "/" + q4::Context::Package(q4::Context::k32K));
  if (extended || FileExists(dir + "/q4-mega-s4-240.msl")) ++found;
  else missing.emplace_back("q4-mega-s4-240.msl");
#if defined(Q4_DECODE_GRAPH)
  if (extended || FileExists(dir + "/q4-decode-v1.msl")) ++found;
  else missing.emplace_back("q4-decode-v1.msl");
#else
  if (extended || FileExists(dir + "/q4-ranked-v1.msl") || FileExists(dir + "/q4-dflash-whole-240-les.msl")) {
    ++found;
  } else {
    missing.emplace_back("q4-ranked-v1.msl");
  }
#endif
  // Also require at least one DFlash2 weight file
  if (FileExists(dir + "/q4-dflash2-qat-v2-w4-i8mm.bin") ||
      FileExists(dir + "/q4-dflash2-qat-w4-i8mm.bin") ||
      FileExists(dir + "/q4-dflash2-w4-i8mm.bin")) {
    ++found;
  } else {
    missing.emplace_back("q4-dflash2-qat-v2-w4-i8mm.bin");
  }

  std::ostringstream oss;
  oss << "{\"ready\":" << (missing.empty() ? "true" : "false")
      << ",\"context\":" << (extended ? q4::Context::k32K : q4::Context::kLegacy)
      << ",\"dir\":\"" << EscapeJson(dir) << "\""
      << ",\"found\":" << found
      << ",\"total\":" << total
      << ",\"missing\":[";
  for (size_t i = 0; i < missing.size(); ++i) {
    if (i) oss << ",";
    oss << "\"" << EscapeJson(missing[i]) << "\"";
  }
  oss << "]}";
  std::string out = oss.str();
  napi_value ret = nullptr;
  napi_create_string_utf8(env, out.c_str(), out.size(), &ret);
  return ret;
}

napi_value GetStatus(napi_env env, napi_callback_info /*info*/) {
  auto &st = State();
  ModelStatus snapshot;
  bool busy;
  {
    std::lock_guard<std::mutex> lock(st.status_mu);
    snapshot = st.status;
    busy = st.busy.load();
  }
  std::ostringstream oss;
  oss << "{\"loaded\":" << (snapshot.loaded ? "true" : "false")
      << ",\"busy\":" << (busy ? "true" : "false")
      << ",\"tokenizerLoaded\":" << (snapshot.tokenizer_loaded ? "true" : "false")
      << ",\"loadMs\":" << std::fixed << std::setprecision(1) << snapshot.load_ms
      << ",\"dmaMiB\":" << std::setprecision(2) << snapshot.dma_mib
      << ",\"ramGb\":" << std::setprecision(2) << snapshot.ram_gb
      << ",\"assetsDir\":\"" << EscapeJson(snapshot.assets_dir) << "\"}";
  std::string out = oss.str();
  napi_value ret = nullptr;
  napi_create_string_utf8(env, out.c_str(), out.size(), &ret);
  return ret;
}

// Called only on a worker. Reserve the engine across a synchronous callback
// so cancellation or another chat cannot run it with missing input tensors.
napi_value WithNpuMemory(napi_env env, napi_callback_info info) {
  napi_value args[2]{}, receiver = nullptr, result = nullptr;
  size_t argc = 2;
  uint32_t mib = 0;
  napi_valuetype type;
  if (napi_get_cb_info(env, info, &argc, args, &receiver, nullptr) != napi_ok || argc != 2 ||
      napi_get_value_uint32(env, args[0], &mib) != napi_ok || mib > 768 ||
      napi_typeof(env, args[1], &type) != napi_ok || type != napi_function) {
    napi_throw_type_error(env, nullptr, "Expected memory budget and synchronous callback");
    return nullptr;
  }
  auto &s = State();
  if (s.busy.exchange(true)) {
    napi_throw_error(env, nullptr, "Chat model busy");
    return nullptr;
  }
  struct Guard {
    EngineState &state;
    ~Guard() { state.busy.store(false); }
  } guard{s};
  if (s.runtime) s.runtime->ReleaseIdleWeights(size_t(mib) << 20);
  auto status = napi_call_function(env, receiver, args[1], 0, nullptr, &result);
  // Retry a failed restore on the next generation, before touching any graph.
  if (s.runtime) s.runtime->RestoreIdleWeights(s.status.assets_dir);
  if (status != napi_ok) {
    if (status != napi_pending_exception) napi_throw_error(env, nullptr, "NPU callback failed");
    return nullptr;
  }
  return result;
}

napi_value AbortGenerate(napi_env env, napi_callback_info /*info*/) {
  State().abort_req.store(true, std::memory_order_relaxed);
  napi_value undef = nullptr;
  napi_get_undefined(env, &undef);
  return undef;
}

napi_value LoadModel(napi_env env, napi_callback_info info) {
  size_t argc = 3;
  napi_value args[3];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  napi_value res_false = nullptr, res_true = nullptr;
  napi_get_boolean(env, false, &res_false);
  napi_get_boolean(env, true, &res_true);
  if (argc < 3) return res_false;

  auto &st = State();
  bool expected = false;
  if (!st.busy.compare_exchange_strong(expected, true)) return res_false;
  st.abort_req.store(false);

  std::string assets_dir = GetStringArg(env, args[0]);
  double ram_gb = 6.3;
  napi_get_value_double(env, args[1], &ram_gb);
  ram_gb = std::clamp(ram_gb, 0.0, 10.0);
  const bool extended = FileExists(assets_dir + "/" + q4::Context::Package(q4::Context::k32K));

  napi_value res_name = nullptr;
  napi_create_string_utf8(env, "Qwen4LoadCb", NAPI_AUTO_LENGTH, &res_name);
  napi_threadsafe_function tsfn = nullptr;
  if (napi_create_threadsafe_function(env, args[2], nullptr, res_name, 0, 1,
                                      nullptr, nullptr, nullptr, CallJsEvent, &tsfn) != napi_ok) {
    st.busy.store(false);
    return res_false;
  }

  JoinPreviousWorker();
  std::lock_guard<std::mutex> lk(st.worker_mu);
  st.worker = std::thread([assets_dir, ram_gb, extended, tsfn]() {
    auto &s = State();
    struct Guard {
      napi_threadsafe_function fn;
      ~Guard() {
        if (fn) napi_release_threadsafe_function(fn, napi_tsfn_release);
        State().busy.store(false);
      }
    } guard{tsfn};

    s.Publish({});
    s.runtime.reset();
    OH_LOG_INFO(LOG_APP, "Loading Qwen4-35B-A3B assets (ram_gb=%.2f)", ram_gb);
    EmitJson(tsfn, "{\"event\":\"loading\",\"stage\":\"Loading Qwen4 BPE tokenizer (248K vocab)...\",\"progress\":15}");

    std::string err;
    if (!s.tokenizer.Load(assets_dir + "/tiktoken.model", &err)) {
      OH_LOG_ERROR(LOG_APP, "Tokenizer load failed");
      EmitJson(tsfn, "{\"event\":\"error\",\"message\":\"Tokenizer load failed: " + EscapeJson(err) + "\"}");
      return;
    }

    EmitJson(tsfn, "{\"event\":\"loading\",\"stage\":\"Mapping Kirin NPU DMA graphs & preloading experts...\",\"progress\":45}");
    ModelStatus status;
    status.tokenizer_loaded = true;
    status.ram_gb = ram_gb;
    s.Publish(status);
    auto rt = std::make_unique<q4::Qwen4Runtime>();
    if (extended) rt->SetContext(q4::Context::k32K);
#if defined(Q4_DECODE_GRAPH)
    rt->EnableDecodeGraph();
#endif
    if (!rt->Load(assets_dir, ram_gb, /*load_dflash=*/true, /*allow_zero_ple=*/false,
                  /*dummy_experts=*/false, &err)) {
      OH_LOG_ERROR(LOG_APP, "Runtime load failed");
      EmitJson(tsfn, "{\"event\":\"error\",\"message\":\"Engine load failed: " + EscapeJson(err) + "\"}");
      return;
    }

    // Optimal Kirin 9050 Pro production hyperparameters (1.88x holistic mean, <= 1.60 GiB DMA)
    rt->SetXnorCand(208);
    rt->SetPrefillUfsThreads(6);
#if defined(Q4_LEARNED_WIDTH)
    rt->SetDraftPolicy(q4::DraftPolicy::Learned);
#elif defined(Q4_PREFIX_CUTOFF)
    rt->SetDraftPolicy(q4::DraftPolicy::Cutoff);
#endif
#if defined(Q4_TEMPORAL_CACHE) && defined(Q4_TEMPORAL_PREFETCH)
    rt->ConfigureCrossToken(Q4_TEMPORAL_CACHE, Q4_TEMPORAL_PREFETCH);
#endif
    // Load enables the expert predictor when present. Keep the shared
    // runtime's prefetch limits so the app and CLI use the same policy.

    s.runtime = std::move(rt);
    status.assets_dir = assets_dir;
    status.load_ms = s.runtime->LoadMs();
    status.dma_mib = s.runtime->TotalDmaMiB();
    status.loaded = true;
    s.Publish(status);

    std::ostringstream oss;
    oss << "{\"event\":\"loaded\",\"load_ms\":" << std::fixed << std::setprecision(1) << status.load_ms
        << ",\"dma_mib\":" << std::setprecision(2) << status.dma_mib
        << ",\"context\":" << s.runtime->Capacity()
        << ",\"ram_gb\":" << std::setprecision(2) << status.ram_gb << "}";
    OH_LOG_INFO(LOG_APP, "Loaded Qwen4-35B-A3B in %.1f ms (DMA=%.2f MiB)", status.load_ms, status.dma_mib);
    EmitJson(tsfn, oss.str());
  });
  return res_true;
}

napi_value StartGenerate(napi_env env, napi_callback_info info) {
  size_t argc = 8;
  napi_value args[8];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  napi_value res_false = nullptr, res_true = nullptr;
  napi_get_boolean(env, false, &res_false);
  napi_get_boolean(env, true, &res_true);
  if (argc < 6) return res_false;

  auto &st = State();
  bool expected = false;
  if (!st.busy.compare_exchange_strong(expected, true)) return res_false;
  if (!st.status.loaded || !st.runtime || !st.tokenizer.Loaded()) {
    st.busy.store(false);
    return res_false;
  }
  st.abort_req.store(false);

  const auto style = local_llm_chat::ReasoningStyle(argc >= 8 ? GetStringArg(env, args[7]) : "");
  std::string msgs_json = GetStringArg(env, args[0]);
  std::string source = argc >= 7 ? GetStringArg(env, args[6]) : "";
  std::string mode = GetStringArg(env, args[1]);
  int32_t max_tokens = 256;
  int32_t block_size = q4::Qwen4Runtime::kDefaultBlockSize;
  bool stop_eos = true;
  napi_get_value_int32(env, args[2], &max_tokens);
  napi_get_value_int32(env, args[3], &block_size);
  napi_get_value_bool(env, args[4], &stop_eos);
  max_tokens = std::clamp(max_tokens, 8, q4::Context::kMaxDraftOutput);
  block_size = std::clamp(block_size, 2, 8);

  napi_value res_name = nullptr;
  napi_create_string_utf8(env, "Qwen4GenCb", NAPI_AUTO_LENGTH, &res_name);
  napi_threadsafe_function tsfn = nullptr;
  if (napi_create_threadsafe_function(env, args[5], nullptr, res_name, 0, 1,
                                      nullptr, nullptr, nullptr, CallJsEvent, &tsfn) != napi_ok) {
    st.busy.store(false);
    return res_false;
  }

  JoinPreviousWorker();
  std::lock_guard<std::mutex> lk(st.worker_mu);
  st.worker = std::thread([msgs_json = std::move(msgs_json), source = std::move(source), mode,
                           max_tokens, block_size, stop_eos, style, tsfn]() {
    auto &s = State();
    struct Guard {
      napi_threadsafe_function fn;
      ~Guard() {
        if (fn) napi_release_threadsafe_function(fn, napi_tsfn_release);
        State().busy.store(false);
      }
    } guard{tsfn};

    auto msgs = ParseMessagesJson(msgs_json);
    if (msgs.empty()) {
      EmitJson(tsfn, "{\"event\":\"error\",\"message\":\"Empty or invalid chat messages JSON\"}");
      return;
    }
    const int capacity = s.runtime->Capacity();
    auto prompt_ids = local_llm_chat::Prompt(s.tokenizer, msgs, source, capacity,
                                             local_llm_chat::ReserveOutput(max_tokens), style);
    if (prompt_ids.empty()) {
      EmitJson(tsfn, "{\"event\":\"error\",\"message\":\"Shorten the question to leave room for a reply in the current context.\"}");
      return;
    }
    const int output = local_llm_chat::AvailableOutput(max_tokens, capacity, static_cast<int>(prompt_ids.size()));
    ExecuteWarmPass(tsfn, prompt_ids, mode, output, block_size, stop_eos, "", style);
  });
  return res_true;
}

napi_value StartCompare(napi_env env, napi_callback_info info) {
  size_t argc = 7;
  napi_value args[7];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

  napi_value res_false = nullptr, res_true = nullptr;
  napi_get_boolean(env, false, &res_false);
  napi_get_boolean(env, true, &res_true);
  if (argc < 6) return res_false;

  auto &st = State();
  bool expected = false;
  if (!st.busy.compare_exchange_strong(expected, true)) return res_false;
  if (!st.status.loaded || !st.runtime || !st.tokenizer.Loaded()) {
    st.busy.store(false);
    return res_false;
  }
  st.abort_req.store(false);

  const auto style = local_llm_chat::ReasoningStyle(argc >= 7 ? GetStringArg(env, args[6]) : "");
  std::string prompt = GetStringArg(env, args[0]);
  std::string fast_mode = GetStringArg(env, args[1]);
  if (fast_mode != "dflash2_pld") fast_mode = "dflash2";
  int32_t max_tokens = 128;
  int32_t block_size = 6;
  bool stop_eos = true;
  napi_get_value_int32(env, args[2], &max_tokens);
  napi_get_value_int32(env, args[3], &block_size);
  napi_get_value_bool(env, args[4], &stop_eos);
  max_tokens = std::clamp(max_tokens, 8, 512);
  block_size = std::clamp(block_size, 2, 8);

  napi_value res_name = nullptr;
  napi_create_string_utf8(env, "Qwen4CmpCb", NAPI_AUTO_LENGTH, &res_name);
  napi_threadsafe_function tsfn = nullptr;
  if (napi_create_threadsafe_function(env, args[5], nullptr, res_name, 0, 1,
                                      nullptr, nullptr, nullptr, CallJsEvent, &tsfn) != napi_ok) {
    st.busy.store(false);
    return res_false;
  }

  JoinPreviousWorker();
  std::lock_guard<std::mutex> lk(st.worker_mu);
  st.worker = std::thread([prompt, fast_mode, max_tokens, block_size, stop_eos, style, tsfn]() {
    auto &s = State();
    struct Guard {
      napi_threadsafe_function fn;
      ~Guard() {
        if (fn) napi_release_threadsafe_function(fn, napi_tsfn_release);
        State().busy.store(false);
      }
    } guard{tsfn};

    auto prompt_ids = local_llm_chat::Prompt(s.tokenizer, {{"user", prompt}}, "", s.runtime->Capacity(), max_tokens, style);
    if (prompt_ids.empty()) {
      EmitJson(tsfn, "{\"event\":\"error\",\"message\":\"Empty or oversized prompt\"}");
      return;
    }

    // Pass 1: Fast Speculative Engine (DFlash2 B=block_size or DFlash2+PLD)
    RunPassResult fast = ExecuteWarmPass(tsfn, prompt_ids, fast_mode, max_tokens, block_size, stop_eos, "fast", style);
    // A Stop between passes still needs an aborted event from the next pass.
    if (!fast.ok || fast.aborted) return;

    // Pass 2: Exact Lossless AR-B1 Baseline (0 ms reload!)
    RunPassResult ar = ExecuteWarmPass(tsfn, prompt_ids, "ar", max_tokens, 1, stop_eos, "ar", style);
    if (!ar.ok || ar.aborted) return;

    const bool exact_match = (fast.tokens == ar.tokens);
    const double speedup = (ar.tok_s > 0.01) ? (fast.tok_s / ar.tok_s) : 1.0;

    std::ostringstream oss;
    oss << "{\"event\":\"compare_done\""
        << ",\"fast_mode\":\"" << EscapeJson(fast_mode) << "\""
        << ",\"fast_tok_s\":" << std::fixed << std::setprecision(2) << fast.tok_s
        << ",\"ar_tok_s\":" << ar.tok_s
        << ",\"speedup\":" << speedup
        << ",\"fast_al\":" << fast.avg_al
        << ",\"fast_l1_pct\":" << std::setprecision(1) << fast.l1_pct
        << ",\"ar_l1_pct\":" << ar.l1_pct
        << ",\"fast_ufs\":" << fast.ufs
        << ",\"ar_ufs\":" << ar.ufs
        << ",\"exact_match\":" << (exact_match ? "true" : "false") << "}";
    EmitJson(tsfn, oss.str());
  });
  return res_true;
}

}  // namespace

EXTERN_C_START
static napi_value Init(napi_env env, napi_value exports) {
  napi_property_descriptor desc[] = {
    {"loadModel", nullptr, LoadModel, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"startGenerate", nullptr, StartGenerate, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"startCompare", nullptr, StartCompare, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"withNpuMemory", nullptr, WithNpuMemory, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"abortGenerate", nullptr, AbortGenerate, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"checkAssets", nullptr, CheckAssets, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"getStatus", nullptr, GetStatus, nullptr, nullptr, nullptr, napi_default, nullptr},
  };
  napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
  return exports;
}
EXTERN_C_END

static napi_module qwen4Module = {
  1,
  0,
  nullptr,
  Init,
  "qwen4_napi",
  nullptr,
  {0},
};

extern "C" __attribute__((constructor)) void RegisterQwen4NapiModule(void) {
  napi_module_register(&qwen4Module);
}
