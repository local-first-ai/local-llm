#pragma once
// Self-contained zero-dependency C++17 Tiktoken BPE Tokenizer for Qwen4-35B-A3B.
// Loads official `tiktoken.model` (248,044 base BPE ranks + Qwen4 special tokens up to 248,320).
// Supports:
//   - Exact GPT-4 / Qwen4 UTF-8 pre-tokenization (ASCII, contractions, digits, CJK/Unicode letters)
//   - Byte-level BPE merge encoding
//   - Qwen4 ChatML conversation rendering (<|im_start|>, <|im_end|>, <think>, </think>)
//   - Incremental UTF-8 safe streaming decode (never emits truncated multi-byte sequences mid-stream)

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace q4 {

class Q4Tokenizer {
 public:
  static constexpr int32_t kEosId = 248044;        // <|endoftext|>
  static constexpr int32_t kImStartId = 248045;    // <|im_start|>
  static constexpr int32_t kImEndId = 248046;      // <|im_end|>
  static constexpr int32_t kThinkStartId = 248068; // <think>
  static constexpr int32_t kThinkEndId = 248069;   // </think>
  static constexpr int32_t kVocabSize = 248320;

  bool Loaded() const { return loaded_; }

  bool Load(const std::string &tiktoken_path, std::string *err = nullptr) {
    loaded_ = false;
    encoder_.clear();
    decoder_.clear();
    special_to_id_.clear();

    std::ifstream ifs(tiktoken_path);
    if (!ifs) {
      if (err) *err = "cannot open tiktoken.model: " + tiktoken_path;
      return false;
    }

    decoder_.resize(kVocabSize);
    encoder_.reserve(262144);

    std::string line;
    int32_t max_rank = -1;
    while (std::getline(ifs, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.empty()) continue;
      size_t sp = line.find(' ');
      if (sp == std::string::npos) continue;
      std::string bytes = Base64Decode(line.substr(0, sp));
      int32_t rank = std::atoi(line.c_str() + sp + 1);
      if (rank >= 0 && rank < kVocabSize) {
        encoder_.emplace(bytes, rank);
        decoder_[rank] = std::move(bytes);
        if (rank > max_rank) max_rank = rank;
      }
    }
    if (max_rank < 100000) {
      if (err) *err = "invalid or truncated tiktoken.model (loaded ranks=" + std::to_string(max_rank + 1) + ")";
      return false;
    }

    RegisterSpecial("<|endoftext|>", kEosId);
    RegisterSpecial("<|im_start|>", kImStartId);
    RegisterSpecial("<|im_end|>", kImEndId);
    RegisterSpecial("<think>", kThinkStartId);
    RegisterSpecial("</think>", kThinkEndId);

    loaded_ = true;
    return true;
  }

  std::vector<int32_t> EncodeText(const std::string &text) const {
    std::vector<int32_t> out;
    if (!loaded_ || text.empty()) return out;
    auto chunks = PreTokenize(text);
    for (const auto &piece : chunks) {
      auto it = encoder_.find(piece);
      if (it != encoder_.end()) {
        out.push_back(it->second);
      } else {
        BpeEncodePiece(piece, out);
      }
    }
    return out;
  }

  enum class ChatStyle { Bare, Thinking, Brief, Off };

  // Keep the latest request and assistant cue intact. Encode earlier turns
  // once, newest first, stopping as soon as the next pair no longer fits.
  std::vector<int32_t> EncodeChat(const std::vector<std::pair<std::string, std::string>> &messages,
                                  int max_prompt_tokens = 1024,
                                  const std::vector<int32_t> &last_user_prefix = {},
                                  ChatStyle style = ChatStyle::Bare) const {
    if (!loaded_ || messages.empty() || max_prompt_tokens <= 0) return {};
    using Tokens = std::vector<int32_t>;
    const size_t limit = static_cast<size_t>(max_prompt_tokens);
    const auto nl = EncodeText("\n");
    auto append = [](Tokens &out, const Tokens &part) { out.insert(out.end(), part.begin(), part.end()); };
    auto header = [&](Tokens &out, const std::string &role, bool generating = false) {
      out.push_back(kImStartId);
      append(out, EncodeText(role));
      append(out, nl);
      // Past turns and direct replies use an empty, closed thinking span.
      if (style != ChatStyle::Bare && role == "assistant") {
        out.push_back(kThinkStartId);
        if (!generating || style == ChatStyle::Off) out.push_back(kThinkEndId);
      }
    };
    auto message = [&](Tokens &out, size_t i) {
      header(out, messages[i].first);
      if (i + 1 == messages.size() && messages[i].first == "user") append(out, last_user_prefix);
      append(out, EncodeText(messages[i].second));
      out.push_back(kImEndId);
      append(out, nl);
    };

    size_t i = messages.size() - 1;
    Tokens tail;
    message(tail, i);
    header(tail, "assistant", true);
    if (tail.size() > limit) return {};

    Tokens out;
    if (style != ChatStyle::Bare) {
      header(out, "system");
      const std::string effort = style == ChatStyle::Off ? "off" : style == ChatStyle::Brief ? "low" : "high";
      append(out, EncodeText("Reasoning effort is set to " + effort + "."));
      out.push_back(kImEndId);
      append(out, nl);
      if (out.size() + tail.size() > limit) return {};
    }
    size_t first = 0;
    if (i && messages.front().first == "system") {
      message(out, first++);
      if (out.size() + tail.size() > limit) return {};
    }
    while (i > first) {
      size_t start = i - 1;
      if (messages[start].first == "assistant" && start > first && messages[start - 1].first == "user") --start;
      Tokens turn;
      for (size_t j = start; j < i; ++j) message(turn, j);
      if (out.size() + turn.size() + tail.size() > limit) break;
      tail.insert(tail.begin(), turn.begin(), turn.end());
      i = start;
    }
    append(out, tail);
    return out;
  }

  // Decode raw byte string for a single token ID (empty for special tokens)
  std::string TokenBytes(int32_t id) const {
    if (!loaded_ || id < 0 || id >= kVocabSize) return "";
    if (id >= kEosId) return "";
    return decoder_[id];
  }

  // Stateful UTF-8 incremental decoder: buffers trailing incomplete UTF-8 sequences cleanly across bursts
  struct StreamDecoder {
    std::string pending;
    bool in_think = false;

    void Reset() {
      pending.clear();
      in_think = false;
    }

    void Push(const Q4Tokenizer &tok, const int32_t *ids, size_t n,
              std::string *think_out, std::string *text_out) {
      think_out->clear();
      text_out->clear();
      auto flush_valid = [&](std::string *dst) {
        size_t valid = ValidUtf8PrefixLen(pending);
        if (valid > 0) {
          dst->append(pending.data(), valid);
          pending.erase(0, valid);
        }
      };
      for (size_t i = 0; i < n; ++i) {
        int32_t id = ids[i];
        if (id == kThinkStartId) {
          flush_valid(in_think ? think_out : text_out);
          in_think = true;
          continue;
        }
        if (id == kThinkEndId) {
          flush_valid(in_think ? think_out : text_out);
          // A forced boundary can interrupt a multi-token UTF-8 character.
          // Never combine a partial reasoning byte sequence with the answer.
          pending.clear();
          in_think = false;
          continue;
        }
        if (id == kImEndId || id == kEosId || id == kImStartId) continue;
        pending.append(tok.TokenBytes(id));
        flush_valid(in_think ? think_out : text_out);
      }
    }

    static size_t ValidUtf8PrefixLen(const std::string &s) {
      size_t i = 0, n = s.size();
      while (i < n) {
        uint8_t c = static_cast<uint8_t>(s[i]);
        size_t need = 0;
        if (c < 0x80) need = 1;
        else if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        else { ++i; continue; }  // skip stray continuation byte
        if (i + need > n) break;
        i += need;
      }
      return i;
    }
  };

 private:
  void RegisterSpecial(const std::string &tok, int32_t id) {
    special_to_id_[tok] = id;
    if (id >= 0 && id < kVocabSize) decoder_[id] = tok;
  }

  static std::string Base64Decode(const std::string &in) {
    static const int8_t kDec[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    std::string out;
    out.reserve((in.size() * 3) / 4);
    int val = 0, valb = -8;
    for (unsigned char c : in) {
      int d = kDec[c];
      if (d == -1) break;
      val = (val << 6) + d;
      valb += 6;
      if (valb >= 0) {
        out.push_back(static_cast<char>((val >> valb) & 0xFF));
        valb -= 8;
      }
    }
    return out;
  }

  static uint32_t NextCp(const std::string &s, size_t pos, size_t *step) {
    uint8_t c0 = static_cast<uint8_t>(s[pos]);
    if (c0 < 0x80) { *step = 1; return c0; }
    if ((c0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
      *step = 2;
      return ((c0 & 0x1F) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3F);
    }
    if ((c0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
      *step = 3;
      return ((c0 & 0x0F) << 12) | ((static_cast<uint8_t>(s[pos + 1]) & 0x3F) << 6) |
             (static_cast<uint8_t>(s[pos + 2]) & 0x3F);
    }
    if ((c0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
      *step = 4;
      return ((c0 & 0x07) << 18) | ((static_cast<uint8_t>(s[pos + 1]) & 0x3F) << 12) |
             ((static_cast<uint8_t>(s[pos + 2]) & 0x3F) << 6) |
             (static_cast<uint8_t>(s[pos + 3]) & 0x3F);
    }
    *step = 1;
    return c0;
  }

  static bool IsSpaceCp(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n' || cp == '\v' || cp == '\f' || cp == 0xA0 || cp == 0x3000;
  }
  static bool IsDigitCp(uint32_t cp) { return cp >= '0' && cp <= '9'; }
  static bool IsLetterOrMarkCp(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp >= 0xC0 && cp <= 0x2AF && cp != 0xD7 && cp != 0xF7) return true;  // Latin ext
    if (cp >= 0x0370 && cp <= 0x1FFF) return true;  // Greek/Cyrillic/etc.
    if ((cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x3400 && cp <= 0x9FFF) ||
        (cp >= 0xAC00 && cp <= 0xD7AF) || (cp >= 0xF900 && cp <= 0xFAFF) ||
        (cp >= 0x20000 && cp <= 0x2FA1F)) return true;  // CJK / Hangul / Kana
    return false;
  }

  // Matches Qwen4 pat_str:
  //   (?i:'s|'t|'re|'ve|'m|'ll|'d)
  // | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
  // | \p{N}
  // |  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
  // | \s*[\r\n]+
  // | \s+(?!\S)
  // | \s+
  static std::vector<std::string> PreTokenize(const std::string &s) {
    std::vector<std::string> out;
    size_t i = 0, n = s.size();
    auto lower_ascii = [](char c) { return (c >= 'A' && c <= 'Z') ? char(c + 32) : c; };

    while (i < n) {
      // 1. English contractions: 's, 't, 're, 've, 'm, 'll, 'd
      if (s[i] == '\'' && i + 1 < n) {
        char c1 = lower_ascii(s[i + 1]);
        char c2 = (i + 2 < n) ? lower_ascii(s[i + 2]) : 0;
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
          out.push_back(s.substr(i, 2));
          i += 2;
          continue;
        }
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
          out.push_back(s.substr(i, 3));
          i += 3;
          continue;
        }
      }

      size_t st0 = 0;
      uint32_t cp0 = NextCp(s, i, &st0);

      // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
      if (IsLetterOrMarkCp(cp0)) {
        size_t j = i + st0;
        while (j < n) {
          size_t st = 0;
          if (!IsLetterOrMarkCp(NextCp(s, j, &st))) break;
          j += st;
        }
        out.push_back(s.substr(i, j - i));
        i = j;
        continue;
      }
      if (cp0 != '\r' && cp0 != '\n' && !IsDigitCp(cp0) && i + st0 < n) {
        size_t st1 = 0;
        if (IsLetterOrMarkCp(NextCp(s, i + st0, &st1))) {
          size_t j = i + st0 + st1;
          while (j < n) {
            size_t st = 0;
            if (!IsLetterOrMarkCp(NextCp(s, j, &st))) break;
            j += st;
          }
          out.push_back(s.substr(i, j - i));
          i = j;
          continue;
        }
      }

      // 3. Single digit \p{N}
      if (IsDigitCp(cp0)) {
        out.push_back(s.substr(i, st0));
        i += st0;
        continue;
      }

      // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
      size_t p_start = i;
      size_t p_cur = i;
      if (cp0 == ' ' && i + 1 < n) {
        size_t st1 = 0;
        uint32_t cp1 = NextCp(s, i + 1, &st1);
        if (!IsSpaceCp(cp1) && !IsLetterOrMarkCp(cp1) && !IsDigitCp(cp1)) {
          p_cur = i + 1;
        }
      }
      if (p_cur > i || (!IsSpaceCp(cp0) && !IsLetterOrMarkCp(cp0) && !IsDigitCp(cp0))) {
        size_t j = p_cur;
        while (j < n) {
          size_t st = 0;
          uint32_t cp = NextCp(s, j, &st);
          if (IsSpaceCp(cp) || IsLetterOrMarkCp(cp) || IsDigitCp(cp)) break;
          j += st;
        }
        while (j < n && (s[j] == '\r' || s[j] == '\n')) ++j;
        out.push_back(s.substr(p_start, j - p_start));
        i = j;
        continue;
      }

      // 5. Whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
      size_t j = i;
      size_t last_nl = std::string::npos;
      while (j < n) {
        size_t st = 0;
        uint32_t cp = NextCp(s, j, &st);
        if (!IsSpaceCp(cp)) break;
        if (cp == '\r' || cp == '\n') last_nl = j + st;
        j += st;
      }
      if (last_nl != std::string::npos) {
        out.push_back(s.substr(i, last_nl - i));
        i = last_nl;
      } else if (j < n && j - i > 1) {
        // \s+(?!\S): leave the final whitespace char to attach to the next token!
        out.push_back(s.substr(i, (j - i) - 1));
        i = j - 1;
      } else {
        out.push_back(s.substr(i, j - i));
        i = j;
      }
    }
    return out;
  }

  // A long CJK run or repeated whitespace can form one piece. Keep the
  // same minimum-rank, leftmost-first merges without rescanning the entire
  // remaining piece after every merge. Offsets are stable byte positions.
  void EncodeLongPiece(const std::string &piece, std::vector<int32_t> &out) const {
    struct Pair {
      int32_t rank;
      size_t start, mid, end;
      bool operator<(const Pair &b) const {
        return rank != b.rank ? rank > b.rank : start > b.start;
      }
    };
    const size_t n = piece.size();
    std::vector<size_t> prev(n + 1), next(n + 1);
    std::priority_queue<Pair> queue;
    auto offer = [&](size_t i) {
      size_t mid = next[i];
      if (mid >= n) return;
      size_t end = next[mid];
      auto found = encoder_.find(piece.substr(i, end - i));
      if (found != encoder_.end()) queue.push({found->second, i, mid, end});
    };
    for (size_t i = 0; i < n; ++i) {
      next[i] = i + 1;
      prev[i + 1] = i;
    }
    for (size_t i = 0; i < n; ++i) offer(i);
    while (!queue.empty()) {
      Pair pair = queue.top();
      queue.pop();
      if (next[pair.start] != pair.mid || next[pair.mid] != pair.end) continue;
      next[pair.mid] = n + 1;  // Invalidate queued neighbours of the removed boundary.
      next[pair.start] = pair.end;
      prev[pair.end] = pair.start;
      if (pair.start) offer(prev[pair.start]);
      offer(pair.start);
    }
    for (size_t i = 0; i < n; i = next[i]) {
      auto it = encoder_.find(piece.substr(i, next[i] - i));
      if (it != encoder_.end()) out.push_back(it->second);
    }
  }

  void BpeEncodePiece(const std::string &piece, std::vector<int32_t> &out) const {
    if (piece.empty()) return;
    if (piece.size() > 256) return EncodeLongPiece(piece, out);
    // Standard Tiktoken byte-pair merge over byte spans [part[k], part[k+1])
    std::vector<size_t> parts;
    parts.reserve(piece.size() + 1);
    for (size_t i = 0; i <= piece.size(); ++i) parts.push_back(i);

    auto pair_rank = [&](size_t idx) -> int32_t {
      if (idx + 2 >= parts.size()) return std::numeric_limits<int32_t>::max();
      auto it = encoder_.find(piece.substr(parts[idx], parts[idx + 2] - parts[idx]));
      return (it != encoder_.end()) ? it->second : std::numeric_limits<int32_t>::max();
    };

    while (parts.size() > 2) {
      int32_t best_r = std::numeric_limits<int32_t>::max();
      size_t best_i = 0;
      for (size_t i = 0; i + 2 < parts.size(); ++i) {
        int32_t r = pair_rank(i);
        if (r < best_r) { best_r = r; best_i = i; }
      }
      if (best_r == std::numeric_limits<int32_t>::max()) break;
      parts.erase(parts.begin() + static_cast<ptrdiff_t>(best_i + 1));
    }

    for (size_t i = 0; i + 1 < parts.size(); ++i) {
      auto it = encoder_.find(piece.substr(parts[i], parts[i + 1] - parts[i]));
      if (it != encoder_.end()) out.push_back(it->second);
    }
  }

  bool loaded_ = false;
  std::unordered_map<std::string, int32_t> encoder_;
  std::vector<std::string> decoder_;
  std::unordered_map<std::string, int32_t> special_to_id_;
};

}  // namespace q4
