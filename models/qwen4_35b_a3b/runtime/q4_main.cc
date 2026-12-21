// Qwen4-35B-A3B 4-Bit Lossless CLI & Persistent Warm TCP Server (`q4-chat`).
// Core inference engine lives in `q4_runtime.h` (shared with the HarmonyOS N-API phone app).

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "q4_runtime.h"

int main(int argc, char **argv) {
  std::string assets_dir = "/data/storage/el2/base/haps/entry/files/q4-assets";
  std::string prompt_ids_path;
  std::string prompt_csv;
  std::string dump_logits_path;
  std::string dump_routes_path, dump_route_ids_path, next2_table, preview_table, dump_preview;
  int preview_cap = 1;
  float preview_prob = -1.f;  // Choose per block unless explicitly overridden.
  std::string pred_file;
  std::string dflash_file;
  double ram_gb = 6.3;
  int max_tokens = 32;
  int capacity = q4::Context::kLegacy;
  int block_size = q4::Qwen4Runtime::kDefaultBlockSize;
  float dflash_tau = q4::Qwen4Runtime::kDefaultDraftTau;
  int dflash_min_b = 2;
  int xnor_cand = 208;
  int early_l2_cap = q4::Q4ExpertPool::kEarlyL2;
  int early_ufs_cap = q4::Q4ExpertPool::kEarlyUfs;
  int next1_ufs_cap = q4::Q4ExpertPool::kNextUfs;
  int next2_ufs_cap = 0;
  int max_spec_ufs = 3;
  float early_l2_prob = q4::Q4ExpertPool::kEarlyL2Prob;
  float early_ufs_prob = q4::Q4ExpertPool::kEarlyUfsProb;
  float next1_prob = q4::Q4ExpertPool::kNextProb;
  float next2_prob = 0.50f;
  std::string cross_token = "off";
  bool use_predictors = true;
  bool use_dflash = true;
  bool use_pld = false;
  int pld_min_match = 8;
  int pld_max_b = 8;
  bool allow_zero_ple = false;
  bool dummy_experts = false;
  std::string split_demand = "off";
  std::string core_path, io_path;
  int readers = 4;
  q4::DraftPolicy draft_policy = q4::DraftPolicy::Confidence;
  bool decode_graph = false;
  bool debug = false;
  bool pause_dma_npu = false;
  int pf_ufs_threads = 6;
  int sleep_after = 0;
  bool stream_json = false;
  bool stop_on_eos = false;
  int serve_tcp_port = 0;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "--help" || a == "-h") {
      std::puts(R"(q4-chat --assets DIR [options]
  --prompt-ids FILE       Little-endian int32 token IDs (bounded by context minus output)
  --prompt-csv IDS        Comma-separated token IDs (default: built-in prompt)
  --context N             2048 (legacy) or 32768 (requires context graph package)
  --max-tokens N          Output limit including first token (default: 32)
  --ram-gb N              RAM expert cache budget in GiB (default: 6.3)
  --dflash 0|1            Autoregressive or speculative decoding (default: 1)
  --block-size N          Maximum verification width (default: 6)
  --draft-policy POLICY   confidence (default), learned, or cutoff
  --decode-graph          Use q4-decode-v1.msl for decoding
  --stop-eos 0|1          Stop on end of sequence (default: 0)
  --stream                Print newline-delimited JSON events
  --serve-tcp PORT        Start a local inference server
See the model README for assets, profiling and experimental options.)");
      return 0;
    }
    if (a == "--assets" || a == "--assets-dir") assets_dir = next();
    else if (a == "--pred-file") pred_file = next();
    else if (a == "--dflash-file") dflash_file = next();
    else if (a == "--ram-gb") ram_gb = std::atof(next().c_str());
    else if (a == "--dflash") use_dflash = (std::atoi(next().c_str()) != 0);
    else if (a == "--pld") use_pld = (std::atoi(next().c_str()) != 0);
    else if (a == "--pld-min-match") pld_min_match = std::atoi(next().c_str());
    else if (a == "--pld-max-b") pld_max_b = std::atoi(next().c_str());
    else if (a == "--block-size") block_size = std::atoi(next().c_str());
    else if (a == "--dflash-tau") dflash_tau = static_cast<float>(std::atof(next().c_str()));
    else if (a == "--dflash-min-b") dflash_min_b = std::atoi(next().c_str());
    else if (a == "--xnor-cand") xnor_cand = std::atoi(next().c_str());
    else if (a == "--early-l2-cap") early_l2_cap = std::atoi(next().c_str());
    else if (a == "--early-ufs-cap") early_ufs_cap = std::atoi(next().c_str());
    else if (a == "--next1-ufs-cap") next1_ufs_cap = std::atoi(next().c_str());
    else if (a == "--next2-ufs-cap") next2_ufs_cap = std::atoi(next().c_str());
    else if (a == "--max-spec-ufs") max_spec_ufs = std::atoi(next().c_str());
    else if (a == "--early-l2-prob") early_l2_prob = static_cast<float>(std::atof(next().c_str()));
    else if (a == "--early-ufs-prob") early_ufs_prob = static_cast<float>(std::atof(next().c_str()));
    else if (a == "--next1-prob") next1_prob = static_cast<float>(std::atof(next().c_str()));
    else if (a == "--next2-prob") next2_prob = static_cast<float>(std::atof(next().c_str()));
    else if (a == "--use-predictors") use_predictors = (std::atoi(next().c_str()) != 0);
    else if (a == "--context") {
      const auto value = next();
      if (value != "2048" && value != "32768") {
        std::fprintf(stderr, "Expected --context 2048 or 32768\n");
        return 1;
      }
      capacity = std::stoi(value);
    }
    else if (a == "--max-tokens") max_tokens = std::atoi(next().c_str());
    else if (a == "--prompt-ids") prompt_ids_path = next();
    else if (a == "--prompt-csv") prompt_csv = next();
    else if (a == "--cross-token") {
      cross_token = next();
      if (cross_token != "off" && cross_token != "cache" && cross_token != "prefetch" && cross_token != "both") {
        std::fprintf(stderr, "Expected --cross-token off|cache|prefetch|both\n");
        return 1;
      }
    }
    else if (a == "--split-demand") {
      split_demand = next();
      if (split_demand != "off" && split_demand != "ram" && split_demand != "storage" && split_demand != "both") {
        std::fprintf(stderr, "Expected --split-demand off|ram|storage|both\n");
        return 1;
      }
    }
    else if (a == "--decode-graph") decode_graph = true;
    else if (a == "--draft-policy") {
      auto value = next();
      if (value == "learned") draft_policy = q4::DraftPolicy::Learned;
      else if (value == "cutoff") draft_policy = q4::DraftPolicy::Cutoff;
      else if (value == "confidence") draft_policy = q4::DraftPolicy::Confidence;
      else {
        std::fprintf(stderr, "Expected --draft-policy confidence|learned|cutoff\n");
        return 1;
      }
    }
    else if (a == "--decode-readers") {
      auto arg = next();
      if (arg.size() != 1 || arg[0] < '2' || arg[0] > '6') {
        std::fprintf(stderr, "Expected --decode-readers 2..6\n");
        return 1;
      }
      readers = arg[0] - '0';
    }
    else if (a == "--dump-io-stats") {
      io_path = next();
      if (io_path.empty()) return 1;
    }
    else if (a == "--dump-core-stats") {
      core_path = next();
      if (core_path.empty()) return 1;
    }
    else if (a == "--dump-logits") dump_logits_path = next();
    else if (a == "--preview-table") preview_table = next();
    else if (a == "--preview-cap") preview_cap = std::atoi(next().c_str());
    else if (a == "--preview-prob") {
      const auto value = next();
      char *end = nullptr;
      preview_prob = std::strtof(value.c_str(), &end);
      if (value.empty() || *end || !(preview_prob >= 0.f && preview_prob <= 1.f)) {
        std::fprintf(stderr, "FATAL: --preview-prob must be in [0,1]\n");
        return 1;
      }
    }
    else if (a == "--dump-preview") dump_preview = next();
    else if (a == "--next2-table") next2_table = next();
    else if (a == "--dump-route-ids") dump_route_ids_path = next();
    else if (a == "--dump-routes") dump_routes_path = next();
    else if (a == "--no-ple-table") allow_zero_ple = true;
    else if (a == "--dummy-experts") dummy_experts = true;
    else if (a == "--debug") debug = true;
    else if (a == "--pause-dma-npu") pause_dma_npu = (std::atoi(next().c_str()) != 0);
    else if (a == "--pf-ufs-threads") pf_ufs_threads = std::atoi(next().c_str());
    else if (a == "--sleep-after") sleep_after = std::atoi(next().c_str());
    else if (a == "--stream") stream_json = true;
    else if (a == "--stop-eos") stop_on_eos = (std::atoi(next().c_str()) != 0);
    else if (a == "--serve-tcp") serve_tcp_port = std::atoi(next().c_str());
  }

  // Always load DFlash2 in --serve-tcp mode so one warm instance can serve BOTH DFlash2 and AR-B1!
  const bool load_dflash_model = (serve_tcp_port > 0) ? true : use_dflash;

  std::vector<int32_t> prompt_ids;
  if (!prompt_ids_path.empty()) {
    std::ifstream ifs(prompt_ids_path, std::ios::binary);
    if (!ifs) {
      std::fprintf(stderr, "FATAL: cannot open prompt-ids file: %s\n", prompt_ids_path.c_str());
      return 1;
    }
    ifs.seekg(0, std::ios::end);
    auto pos = ifs.tellg();
    if (pos <= 0) {
      std::fprintf(stderr, "FATAL: empty prompt-ids file: %s\n", prompt_ids_path.c_str());
      return 1;
    }
    size_t sz = static_cast<size_t>(pos);
    if (sz % sizeof(int32_t) || sz > q4::Context::k32K * sizeof(int32_t)) {
      std::fprintf(stderr, "FATAL: expected a nonempty int32 token file up to 32768 tokens\n");
      return 1;
    }
    ifs.seekg(0, std::ios::beg);
    prompt_ids.resize(sz / 4);
    if (!ifs.read(reinterpret_cast<char *>(prompt_ids.data()), sz)) return 1;
  } else if (!prompt_csv.empty()) {
    std::stringstream ss(prompt_csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) prompt_ids.push_back(std::atoi(tok.c_str()));
  } else {
    // Default Qwen4 chat prompt: "What is 2+2?"
    prompt_ids = {248045, 846, 198, 3710, 369, 220, 17, 10, 17, 30, 248046, 198, 248045, 74455, 198};
  }

  auto rt = std::make_unique<q4::Qwen4Runtime>();
  if (!io_path.empty() && (serve_tcp_port > 0 || max_tokens < 2 ||
      io_path == core_path || io_path == dump_logits_path || io_path == prompt_ids_path)) {
    std::fprintf(stderr, "I/O profiling needs a separate file and one CLI request with decode.\n");
    return 1;
  }
  if (!rt->SetContext(capacity)) return 1;
  if (serve_tcp_port <= 0 && (prompt_ids.empty() ||
      prompt_ids.size() > static_cast<size_t>(q4::Context::PromptLimit(capacity, max_tokens)) ||
      (use_dflash && max_tokens > q4::Context::kMaxDraftOutput))) {
    std::fprintf(stderr, "Prompt or generation exceeds selected context or draft limit\n");
    return 1;
  }
  if (decode_graph) rt->EnableDecodeGraph();
  rt->SetDraftPolicy(draft_policy);
  if (!rt->ConfigureDecodeIo(readers, !io_path.empty())) return 1;
  if (!core_path.empty()) {
    if (serve_tcp_port > 0 || max_tokens < 2) {
      std::fprintf(stderr, "Core profiling needs one CLI request and at least two tokens.\n");
      return 1;
    }
    rt->EnableCoreProfile();
  }
  std::string err;
  if (!rt->Load(assets_dir, ram_gb, load_dflash_model, allow_zero_ple, dummy_experts, &err, pred_file, dflash_file)) {
    std::fprintf(stderr, "FATAL Load: %s\n", err.c_str());
    return 1;
  }

  if (!preview_table.empty() && (!use_predictors || preview_cap < 1 || next1_ufs_cap < 1 ||
                                 max_spec_ufs < 1 || (early_l2_cap <= 0 && early_ufs_cap <= 0) ||
                                 !rt->SetPreview(preview_table, preview_cap, preview_prob))) {
    std::fprintf(stderr, "FATAL: preview requires QN1E, Early and Next1 predictors, cap 1..4 and threshold 0..1\n");
    return 1;
  }
  if (!dump_preview.empty()) {
    if (!dump_route_ids_path.empty() || !use_predictors) {
      std::fprintf(stderr, "FATAL: use --dump-preview with predictors and without --dump-route-ids\n");
      return 1;
    }
    dump_route_ids_path = dump_preview;
  }
  if (!next2_table.empty() && (!use_predictors || next2_ufs_cap <= 0 || !rt->LoadNext2(next2_table))) {
    std::fprintf(stderr, "FATAL: --next2-table requires predictors, a positive --next2-ufs-cap and valid QN2R data\n");
    return 1;
  }
  if (!dump_route_ids_path.empty() && (serve_tcp_port > 0 || prompt_ids.size() != 1024 ||
                                       dump_routes_path == dump_route_ids_path)) {
    std::fprintf(stderr, "FATAL: route capture requires a separate file and a single 1024-token prompt\n");
    return 1;
  }
  rt->SplitDemand(split_demand == "ram" || split_demand == "both",
                  split_demand == "storage" || split_demand == "both");
  rt->SetDebug(debug);
  rt->SetXnorCand(xnor_cand);
  rt->SetPauseDmaNpu(pause_dma_npu);
  rt->SetPrefillUfsThreads(pf_ufs_threads);
  rt->ConfigureCrossToken(cross_token == "cache" || cross_token == "both",
                          cross_token == "prefetch" || cross_token == "both");
  rt->SetEarlyCaps(early_l2_cap, early_ufs_cap);
  rt->SetPredictorConfig(use_predictors, next1_ufs_cap, next2_ufs_cap, max_spec_ufs);
  rt->SetProbThresholds(early_l2_prob, early_ufs_prob, next1_prob, next2_prob);

  // =========================================================================
  // Persistent Warm TCP Server Mode (--serve-tcp <port>): ZERO reload between turns!
  // Protocol (newline-delimited on 127.0.0.1:<port>):
  //   PING
  //   QUIT
  //   GEN max_tokens=256 dflash=1 block_size=6 tau=-0.78 pld=0 stop_eos=1 ids=248045,846,...
  // =========================================================================
  if (serve_tcp_port > 0) {
    signal(SIGPIPE, SIG_IGN);
    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { std::perror("socket"); return 1; }
    int one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(static_cast<uint16_t>(serve_tcp_port));
    if (::bind(srv, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 || ::listen(srv, 4) != 0) {
      std::perror("bind/listen");
      close(srv);
      return 1;
    }
    std::printf("{\"event\":\"ready\",\"port\":%d,\"load_ms\":%.1f,\"dma_mib\":%.2f,\"ram_gb\":%.2f}\n",
                serve_tcp_port, rt->LoadMs(), rt->TotalDmaMiB(), ram_gb);
    std::fflush(stdout);

    auto send_line = [](int fd, const std::string &line) -> bool {
      std::string msg = line + "\n";
      const char *p = msg.data();
      size_t left = msg.size();
      while (left > 0) {
        ssize_t n = ::send(fd, p, left, 0);
        if (n <= 0) return false;
        p += n;
        left -= static_cast<size_t>(n);
      }
      return true;
    };

    bool running = true;
    while (running) {
      int cfd = ::accept(srv, nullptr, nullptr);
      if (cfd < 0) continue;
      int nodelay = 1;
      setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
      std::string req;
      char ch = 0;
      while (::recv(cfd, &ch, 1, 0) == 1) {
        if (ch == '\n') break;
        if (ch != '\r') req.push_back(ch);
        if (req.size() > 262144) { req.clear(); break; }
      }
      if (req == "PING") {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "{\"event\":\"pong\",\"load_ms\":%.1f,\"dma_mib\":%.2f,\"ram_gb\":%.2f}",
                      rt->LoadMs(), rt->TotalDmaMiB(), ram_gb);
        send_line(cfd, buf);
      } else if (req == "QUIT") {
        send_line(cfd, "{\"event\":\"bye\"}");
        running = false;
      } else if (req.rfind("GEN ", 0) == 0) {
        int r_max = 256, r_df = 1, r_bs = block_size, r_pld = 0, r_eos = 1;
        float r_tau = dflash_tau;
        std::vector<int32_t> r_ids;
        std::istringstream iss(req.substr(4));
        std::string kv;
        while (iss >> kv) {
          size_t eq = kv.find('=');
          if (eq == std::string::npos) continue;
          std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
          if (k == "max_tokens") r_max = std::clamp(std::atoi(v.c_str()), 1, 1024);
          else if (k == "dflash") r_df = (std::atoi(v.c_str()) != 0);
          else if (k == "block_size") r_bs = std::clamp(std::atoi(v.c_str()), 2, 8);
          else if (k == "tau") r_tau = static_cast<float>(std::atof(v.c_str()));
          else if (k == "pld") r_pld = (std::atoi(v.c_str()) != 0);
          else if (k == "stop_eos") r_eos = (std::atoi(v.c_str()) != 0);
          else if (k == "ids") {
            std::stringstream cs(v);
            std::string tok;
            while (std::getline(cs, tok, ',')) if (!tok.empty()) r_ids.push_back(std::atoi(tok.c_str()));
          }
        }
        if (r_ids.empty() || r_ids.size() > static_cast<size_t>(q4::Context::PromptLimit(capacity, r_max))) {
          send_line(cfd, "{\"event\":\"error\",\"message\":\"empty prompt or context limit exceeded\"}");
        } else {
          rt->ResetState();
          std::string gerr;
          int32_t tok0 = rt->Prefill(r_ids, r_df != 0, nullptr, &gerr);
          if (tok0 < 0) {
            send_line(cfd, std::string("{\"event\":\"error\",\"message\":\"prefill failed: ") + gerr + "\"}");
          } else {
            auto sink = [&](const std::string &line) -> bool { return send_line(cfd, line); };
            rt->Generate(tok0, r_max, r_df != 0, r_bs, r_tau, dflash_min_b, r_ids,
                         r_pld != 0, pld_min_match, pld_max_b, nullptr, &gerr, r_eos != 0, sink);
            if (!gerr.empty()) {
              send_line(cfd, std::string("{\"event\":\"error\",\"message\":\"") + gerr + "\"}");
            }
          }
        }
      }
      ::close(cfd);
    }
    ::close(srv);
    return 0;
  }

  rt->ResetState();
  std::vector<float> audit_logits;
  float *step0_ptr = nullptr;
  if (!dump_logits_path.empty()) {
    audit_logits.resize(q4::Qwen4Runtime::kVocab);
    step0_ptr = audit_logits.data();
  }

  if (stream_json) {
    std::printf("{\"event\":\"loaded\",\"load_ms\":%.1f,\"dma_mib\":%.2f,\"ram_gb\":%.2f}\n",
                rt->LoadMs(), rt->TotalDmaMiB(), ram_gb);
    std::fflush(stdout);
  }

  std::vector<uint8_t> route_ids;
  if (!dump_route_ids_path.empty()) {
    constexpr int stride = 1024 * q4::Q4Preview::kTop;
    constexpr int exact_layers = q4::Q4Next2::kLayers + 2;
    route_ids.resize((exact_layers + (dump_preview.empty() ? 0 : q4::Q4Preview::kLayers)) * stride);
    if (!dump_preview.empty() && !rt->CaptureEarly(route_ids.data() + exact_layers * stride)) {
      std::fprintf(stderr, "FATAL: no predictors for --dump-preview\n");
      return 1;
    }
    rt->CaptureRoutes(route_ids.data());
  }
  std::vector<int32_t> routes;
  if (!dump_routes_path.empty()) {
    if (prompt_ids.size() != 1024) {
      std::fprintf(stderr, "FATAL: --dump-routes requires 1024 tokens\n");
      return 1;
    }
    routes.resize(40 * 256);
    rt->CountRoutes(routes.data());
  }
  int32_t tok0 = rt->Prefill(prompt_ids, use_dflash, step0_ptr, &err);
  rt->CaptureEarly(nullptr);
  rt->CaptureRoutes(nullptr);
  rt->CountRoutes(nullptr);
  if (tok0 < 0) {
    std::fprintf(stderr, "FATAL Prefill: %s\n", err.c_str());
    return 1;
  }

  if (!route_ids.empty()) {
    std::ofstream file(dump_route_ids_path, std::ios::binary);
    file.write(reinterpret_cast<const char *>(route_ids.data()), route_ids.size());
    file.close();
    if (!file) {
      std::fprintf(stderr, "FATAL: failed to write route IDs\n");
      return 1;
    }
  }
  if (!routes.empty()) {
    std::ofstream file(dump_routes_path, std::ios::binary);
    file.write(reinterpret_cast<const char *>(routes.data()), routes.size() * sizeof(int32_t));
    file.close();
    if (!file) {
      std::fprintf(stderr, "FATAL: failed to write route counts\n");
      return 1;
    }
  }
  q4::Qwen4Runtime::StreamEmitFn stdout_sink = nullptr;
  if (stream_json) {
    stdout_sink = [](const std::string &line) -> bool {
      std::printf("%s\n", line.c_str());
      std::fflush(stdout);
      return true;
    };
  }

  std::ofstream core_log;
  q4::GenerateHooks profile;
  bool profile_ok = true, recorded = false;
  if (!core_path.empty()) {
    core_log.open(core_path);
    if (!core_log) {
      std::fprintf(stderr, "Cannot open core profile output.\n");
      return 1;
    }
    profile.on_step = [&](const q4::StepStats &step) {
      recorded = true;
      profile_ok = rt->WriteCoreProfile(core_log, step.step);
      return profile_ok;
    };
  }
  auto gen = rt->Generate(tok0, max_tokens, use_dflash, block_size, dflash_tau, dflash_min_b,
                          prompt_ids, use_pld, pld_min_match, pld_max_b,
                          dump_logits_path.empty() ? nullptr : &audit_logits, &err,
                          stop_on_eos, stdout_sink, core_path.empty() ? nullptr : &profile);
  if (!core_path.empty()) {
    core_log.close();
    if (!recorded || !profile_ok || !core_log) {
      std::fprintf(stderr, "Missing or incomplete AI core counters.\n");
      return 1;
    }
  }
  if (!err.empty()) {
    std::fprintf(stderr, "FATAL Generate: %s\n", err.c_str());
    return 1;
  }

  if (!io_path.empty()) {
    std::ofstream io_log(io_path);
    if (gen.size() < 2 || !rt->WriteIoProfile(io_log) || !io_log.flush()) {
      std::fprintf(stderr, "Missing or incomplete I/O profile.\n");
      return 1;
    }
  }

  if (!stream_json) {
    std::printf("GENERATED_IDS:");
    for (int32_t id : gen) std::printf(" %d", id);
    std::printf("\n");
    std::fflush(stdout);
  }

  if (!dump_logits_path.empty()) {
    std::ofstream ofs(dump_logits_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char *>(audit_logits.data()), audit_logits.size() * sizeof(float));
    std::fprintf(stderr, "[Audit] dumped %zu logits (%zu steps) -> %s\n",
                 audit_logits.size(), audit_logits.size() / q4::Qwen4Runtime::kVocab, dump_logits_path.c_str());
  }

  if (sleep_after > 0) {
    std::fprintf(stderr, "[MemCheck] PID=%d sleeping %ds for hidumper --mem...\n", getpid(), sleep_after);
    std::fflush(stderr);
    sleep(sleep_after);
  }
  return 0;
}
