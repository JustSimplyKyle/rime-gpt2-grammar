#include "pksentence.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "SentenceModel.h"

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
  ProjectKey::SentenceModel model;
  ProjectKey::SentenceModel::Cache cache;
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
        tokens.push_back(ProjectKey::SentenceModel::kStartToken);
        tokens.push_back(ProjectKey::SentenceModel::kEndToken);
        continue;
      }
      std::optional<std::vector<uint32_t>> token = model.encode({c});
      if (!token) break;
      tokens.push_back((*token)[0]);
    }
    std::reverse(tokens.begin(), tokens.end());
    // A break with nothing before it says nothing.
    while (tokens.size() >= 2 && tokens[0] == ProjectKey::SentenceModel::kEndToken) tokens.erase(tokens.begin(), tokens.begin() + 2);
    return tokens;
  }
};

extern "C" {

pk_model* pk_load(const char* path) {
  if (!path) return nullptr;
  auto* m = new (std::nothrow) pk_model;
  if (!m) return nullptr;
  if (!m->model.load(path)) {
    delete m;
    return nullptr;
  }
  return m;
}

void pk_free(pk_model* model) { delete model; }

int pk_context(const pk_model* model) { return model ? model->model.context() : 0; }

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
    std::optional<std::vector<uint32_t>> tokens = model->model.encode(CodePoints(sentences[i]));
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
    const size_t room = static_cast<size_t>(std::max(0, model->model.context() - 1 - static_cast<int>(longest)));
    size_t start = prefix.size() > room ? prefix.size() - room : 0;
    start = std::min(prefix.size(), (start + kBeforeStep - 1) / kBeforeStep * kBeforeStep);
    if (start < prefix.size()) {
      for (std::vector<uint32_t>& tokens : encoded) {
        tokens.insert(tokens.begin(), prefix.begin() + static_cast<ptrdiff_t>(start), prefix.end());
      }
    }
  }

  std::vector<double> lm = model->model.log10Probabilities(encoded, model->cache);
  for (size_t j = 0; j < index.size(); j++) out[index[j]] = lm[j];
  return static_cast<int>(index.size());
}

void pk_trim(pk_model* model) {
  if (!model) return;
  std::lock_guard<std::mutex> guard(model->lock);
  model->cache.trim();
}

}  // extern "C"
