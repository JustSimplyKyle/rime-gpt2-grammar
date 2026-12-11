// pkscore [--backend projectkey|llama] [--device NAME] [--repeat N] MODEL [BEFORE] < sentences.txt
//   Prints "log10P<TAB>sentence" for each input line, scored in one call, and how long calls take.
// pkscore --check PKSM GGUF [--device NAME] [BEFORE] < sentences.txt
//   Scores the lines with both backends and prints each difference and the largest.
// pkscore --devices
//   Lists the ggml devices llama.cpp can use.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "pksentence.h"

namespace {

struct Timing {
  double first = 0, best = 1e300, total = 0;
  int runs = 0;
};

std::vector<double> Score(pk_model* model, const char* before, const std::vector<std::string>& lines, int repeat,
                          Timing* timing) {
  std::vector<const char*> ptrs;
  for (const auto& l : lines) ptrs.push_back(l.c_str());
  std::vector<double> out(lines.size());
  for (int r = 0; r < repeat; r++) {
    auto t0 = std::chrono::steady_clock::now();
    pk_score(model, before, ptrs.data(), ptrs.size(), out.data());
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (r == 0) timing->first = ms;
    timing->best = std::min(timing->best, ms);
    timing->total += ms;
    timing->runs++;
    pk_trim(model);  // as between compositions: the Project Key backend keeps only what this call read
  }
  return out;
}

pk_model* Open(const char* backend, const char* path, const char* device) {
  char error[512] = {0};
  pk_model* model = pk_open(backend, path, device, error, sizeof error);
  if (!model) std::fprintf(stderr, "%s\n", error);
  return model;
}

void PrintTiming(const pk_model* model, size_t n, const Timing& t) {
  std::fprintf(stderr, "%s: %zu sentences, first call %.2f ms, best %.2f ms, mean %.2f ms over %d\n",
               pk_describe(model), n, t.first, t.best, t.total / t.runs, t.runs);
}

}  // namespace

int main(int argc, char** argv) {
  const char *backend = nullptr, *device = nullptr;
  bool check = false;
  int repeat = 1;
  std::vector<const char*> args;
  for (int i = 1; i < argc; i++) {
    if (!std::strcmp(argv[i], "--backend") && i + 1 < argc) backend = argv[++i];
    else if (!std::strcmp(argv[i], "--device") && i + 1 < argc) device = argv[++i];
    else if (!std::strcmp(argv[i], "--repeat") && i + 1 < argc) repeat = std::max(1, std::atoi(argv[++i]));
    else if (!std::strcmp(argv[i], "--check")) check = true;
    else if (!std::strcmp(argv[i], "--devices")) {
      int needed = pk_devices(nullptr, 0);
      if (needed < 0) {
        std::fprintf(stderr, "built without llama.cpp\n");
        return 1;
      }
      std::string text(static_cast<size_t>(needed) + 1, '\0');
      pk_devices(text.data(), text.size());
      std::fputs(text.c_str(), stdout);
      return 0;
    } else args.push_back(argv[i]);
  }
  if (args.empty() || (check && args.size() < 2)) {
    std::fprintf(stderr,
                 "usage: %s [--backend projectkey|llama] [--device NAME] [--repeat N] MODEL [BEFORE] < sentences\n"
                 "       %s --check PKSM GGUF [--device NAME] [--repeat N] [BEFORE] < sentences\n"
                 "       %s --devices\n",
                 argv[0], argv[0], argv[0]);
    return 2;
  }
  std::vector<std::string> lines;
  for (std::string line; std::getline(std::cin, line);) {
    if (!line.empty()) lines.push_back(line);
  }

  if (!check) {
    pk_model* model = Open(backend, args[0], device);
    if (!model) return 1;
    const char* before = args.size() > 1 ? args[1] : "";
    Timing t;
    std::vector<double> out = Score(model, before, lines, repeat, &t);
    for (size_t i = 0; i < lines.size(); i++) {
      if (std::isnan(out[i])) std::printf("-\t%s\n", lines[i].c_str());
      else std::printf("%.3f\t%s\n", out[i], lines[i].c_str());
    }
    PrintTiming(model, lines.size(), t);
    pk_free(model);
    return 0;
  }

  pk_model* reference = Open("projectkey", args[0], nullptr);
  pk_model* other = Open("llama", args[1], device);
  if (!reference || !other) return 1;
  const char* before = args.size() > 2 ? args[2] : "";
  Timing tr, to;
  std::vector<double> a = Score(reference, before, lines, repeat, &tr);
  std::vector<double> b = Score(other, before, lines, repeat, &to);
  // The llama backend leaves out what every sentence of a call shares (PK_EXACT=1 keeps it), so scores are
  // compared as differences from the first readable sentence's: what reranking uses.
  size_t base = 0;
  while (base < lines.size() && (std::isnan(a[base]) || std::isnan(b[base]))) base++;
  double worst = 0;
  size_t agreeing_order = 0, pairs = 0;
  for (size_t i = 0; i < lines.size(); i++) {
    double d = std::isnan(a[i]) || std::isnan(b[i]) || base == lines.size() ? NAN : (b[i] - b[base]) - (a[i] - a[base]);
    if (!std::isnan(d)) worst = std::max(worst, std::fabs(d));
    std::printf("%9.4f %9.4f %+8.4f\t%s\n", a[i], b[i], d, lines[i].c_str());
    for (size_t j = 0; j < i; j++) {  // does the llama backend order every pair as Project Key does?
      if (std::isnan(a[i]) || std::isnan(a[j]) || std::isnan(b[i]) || std::isnan(b[j]) || a[i] == a[j]) continue;
      pairs++;
      agreeing_order += (a[i] > a[j]) == (b[i] > b[j]);
    }
  }
  std::fprintf(stderr, "largest difference (relative to the first sentence) %.4f log10; pairs ordered alike %zu/%zu\n", worst, agreeing_order, pairs);
  PrintTiming(reference, lines.size(), tr);
  PrintTiming(other, lines.size(), to);
  pk_free(reference);
  pk_free(other);
  return 0;
}
