#include "pksentence.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "scorer.h"

namespace {

// Composer.cpp: kSentenceBeforeLength and kSentenceBeforeStep.
constexpr size_t kBeforeLength = 62;
constexpr size_t kBeforeStep = 16;
constexpr uint32_t kBreak = 0;  // a sentence ends here and the next one starts

// Decodes UTF-8; malformed bytes become U+FFFD, which no vocabulary has.
std::vector<uint32_t> CodePoints(std::string_view text) {
  std::vector<uint32_t> points;
  points.reserve(text.size() / 3 + 1);
  for (size_t i = 0; i < text.size();) {
    const auto b = static_cast<unsigned char>(text[i]);
    int extra = b < 0x80 ? 0 : (b >> 5) == 6 ? 1 : (b >> 4) == 14 ? 2 : (b >> 3) == 30 ? 3 : -1;
    if (extra < 0 || static_cast<size_t>(extra) >= text.size() - i) {  // a lead byte without its continuation
      points.push_back(0xFFFD);
      i++;
      continue;
    }
    uint32_t c = extra == 0 ? b : b & (0x3F >> extra);
    bool ok = true;
    for (int k = 1; k <= extra; k++) {
      const auto t = static_cast<unsigned char>(text[i + static_cast<size_t>(k)]);
      if ((t & 0xC0) != 0x80) {
        ok = false;
        break;
      }
      c = (c << 6) | (t & 0x3F);
    }
    if (!ok) {
      points.push_back(0xFFFD);
      i++;
      continue;
    }
    points.push_back(c);
    i += static_cast<size_t>(extra) + 1;
  }
  return points;
}

bool IsHan(uint32_t c) {
  return (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0xF900 && c <= 0xFAFF) ||
         (c >= 0x20000 && c <= 0x3134F);
}

bool IsSoft(uint32_t c) {
  static constexpr std::u32string_view kSoft = U"，、：「」『』（）〈〉《》“”‘’—…·－ 　";
  return kSoft.find(static_cast<char32_t>(c)) != std::u32string_view::npos;
}

}  // namespace

struct pk_model {
  std::unique_ptr<pk::Scorer> scorer;
  std::string description;
  std::mutex lock;

  // The text before as tokens, sentence breaks as [SEP][CLS] (Composer::walk).
  std::vector<uint32_t> Before(const char* text) const {
    if (!text || !*text) return {};
    std::vector<uint32_t> points = CodePoints(text);
    std::vector<uint32_t> kept;  // backwards
    size_t han = 0;
    for (size_t i = points.size(); i > 0 && han < kBeforeLength; i--) {
      const uint32_t c = points[i - 1];
      if (IsHan(c)) {
        kept.push_back(c);
        han++;
      } else if (!IsSoft(c) && (kept.empty() || kept.back() != kBreak)) {
        kept.push_back(kBreak);
      }
    }
    if (han == 0) return {};
    std::vector<uint32_t> tokens;  // still backwards
    for (uint32_t c : kept) {
      if (c == kBreak) {
        tokens.push_back(pk::kStartToken);
        tokens.push_back(pk::kEndToken);
        continue;
      }
      std::optional<uint32_t> token = scorer->token(c);
      if (!token) break;
      tokens.push_back(*token);
    }
    std::reverse(tokens.begin(), tokens.end());
    // A break with nothing before it says nothing.
    while (tokens.size() >= 2 && tokens[0] == pk::kEndToken) tokens.erase(tokens.begin(), tokens.begin() + 2);
    return tokens;
  }

  std::optional<std::vector<uint32_t>> Encode(const char* text) const {
    std::vector<uint32_t> tokens;
    for (uint32_t c : CodePoints(text)) {
      std::optional<uint32_t> token = scorer->token(c);
      if (!token) return std::nullopt;
      tokens.push_back(*token);
    }
    return tokens;
  }
};

namespace {

bool IsGguf(const char* path) {
  char magic[4] = {0};
  std::ifstream in(path, std::ios::binary);
  return in.read(magic, 4) && std::memcmp(magic, "GGUF", 4) == 0;
}

void SetError(char* error, size_t size, const std::string& message) {
  if (error && size) std::snprintf(error, size, "%s", message.c_str());
}

}  // namespace

extern "C" {

pk_model* pk_open(const char* backend, const char* path, const char* device, char* error, size_t error_size) {
  if (!path) {
    SetError(error, error_size, "no model path");
    return nullptr;
  }
  std::string which = backend ? backend : "";
  if (which.empty()) which = IsGguf(path) ? "llama" : "projectkey";
  std::string why;
  std::unique_ptr<pk::Scorer> scorer;
  if (which == "projectkey") {
    scorer = pk::MakeProjectKeyScorer(path, &why);
  } else if (which == "llama") {
#ifdef PK_WITH_LLAMA
    scorer = pk::MakeLlamaScorer(path, device ? device : "auto", &why);
#else
    why = "built without llama.cpp";
#endif
  } else {
    why = "unknown backend " + which + " (projectkey or llama)";
  }
  if (!scorer) {
    SetError(error, error_size, why);
    return nullptr;
  }
  auto* m = new (std::nothrow) pk_model;
  if (!m) return nullptr;
  m->description = scorer->describe();
  m->scorer = std::move(scorer);
  return m;
}

pk_model* pk_load(const char* path) { return pk_open(nullptr, path, nullptr, nullptr, 0); }

void pk_free(pk_model* model) { delete model; }

int pk_context(const pk_model* model) { return model ? model->scorer->context() : 0; }

const char* pk_describe(const pk_model* model) { return model ? model->description.c_str() : ""; }

int pk_score(pk_model* model, const char* before, const char* const* sentences, size_t n, double* out) {
  if (!model || (n > 0 && (!sentences || !out))) return -1;
  constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
  std::lock_guard<std::mutex> guard(model->lock);

  std::vector<std::vector<uint32_t>> encoded;
  std::vector<size_t> index;
  size_t longest = 0;
  for (size_t i = 0; i < n; i++) {
    out[i] = kNaN;
    if (!sentences[i] || !*sentences[i]) continue;
    std::optional<std::vector<uint32_t>> tokens = model->Encode(sentences[i]);
    if (!tokens || tokens->empty()) continue;
    longest = std::max(longest, tokens->size());
    encoded.push_back(std::move(*tokens));
    index.push_back(i);
  }
  if (encoded.empty()) return 0;

  // As much of the text before as fits beside the longest sentence, cut at a multiple of kBeforeStep so the
  // cached prefix stays the same while the composition grows.
  std::vector<uint32_t> prefix = model->Before(before);
  if (!prefix.empty()) {
    const size_t room = static_cast<size_t>(std::max(0, model->scorer->context() - 1 - static_cast<int>(longest)));
    size_t start = prefix.size() > room ? prefix.size() - room : 0;
    start = std::min(prefix.size(), (start + kBeforeStep - 1) / kBeforeStep * kBeforeStep);
    if (start < prefix.size()) {
      for (std::vector<uint32_t>& tokens : encoded) {
        tokens.insert(tokens.begin(), prefix.begin() + static_cast<ptrdiff_t>(start), prefix.end());
      }
    }
  }

  std::vector<double> lm = model->scorer->score(encoded);
  for (size_t j = 0; j < index.size(); j++) out[index[j]] = lm[j];
  return static_cast<int>(index.size());
}

void pk_trim(pk_model* model) {
  if (!model) return;
  std::lock_guard<std::mutex> guard(model->lock);
  model->scorer->trim();
}

int pk_devices(char* buffer, size_t size) {
#ifdef PK_WITH_LLAMA
  const std::string text = pk::LlamaDevices();
  if (buffer && size) std::snprintf(buffer, size, "%s", text.c_str());
  return static_cast<int>(text.size());
#else
  (void)buffer, (void)size;
  return -1;
#endif
}

int pk_load_backend(const char* path) {
#ifdef PK_WITH_LLAMA
  return path && pk::LoadGgmlBackend(path) ? 0 : -1;
#else
  (void)path;
  return -1;
#endif
}

}  // extern "C"
