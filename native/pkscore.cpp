// pkscore MODEL [BEFORE] < sentences.txt
// Prints "log10P<TAB>sentence" for each input line, scored in one call, and the time the call took.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#include "pksentence.h"

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s MODEL [BEFORE] < sentences\n", argv[0]);
    return 2;
  }
  pk_model* model = pk_load(argv[1]);
  if (!model) {
    std::fprintf(stderr, "cannot load %s\n", argv[1]);
    return 1;
  }
  const char* before = argc > 2 ? argv[2] : "";
  std::vector<std::string> lines;
  for (std::string line; std::getline(std::cin, line);) {
    if (!line.empty()) lines.push_back(line);
  }
  std::vector<const char*> ptrs;
  for (const auto& l : lines) ptrs.push_back(l.c_str());
  std::vector<double> out(lines.size());
  auto t0 = std::chrono::steady_clock::now();
  pk_score(model, before, ptrs.data(), ptrs.size(), out.data());
  auto t1 = std::chrono::steady_clock::now();
  for (size_t i = 0; i < lines.size(); i++) {
    if (std::isnan(out[i]))
      std::printf("-\t%s\n", lines[i].c_str());
    else
      std::printf("%.3f\t%s\n", out[i], lines[i].c_str());
  }
  std::fprintf(stderr, "context %d, %zu sentences in %.2f ms\n", pk_context(model), lines.size(),
               std::chrono::duration<double, std::milli>(t1 - t0).count());
  pk_free(model);
  return 0;
}
