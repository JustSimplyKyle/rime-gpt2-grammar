// What pksentence needs from a backend: the vocabulary, and log10 P of whole token sequences.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace pk {

// tools/lm-trainer/prepare.py wraps every sentence in [CLS] … [SEP].
constexpr uint32_t kStartToken = 2, kEndToken = 3;

class Scorer {
 public:
  virtual ~Scorer() = default;

  // Tokens the model reads at most, [CLS] included.
  virtual int context() const = 0;
  // The token of a code point; nullopt outside the vocabulary.
  virtual std::optional<uint32_t> token(uint32_t codepoint) const = 0;
  // log10 P(sequence, then [SEP]) after [CLS], for each token sequence, as SentenceModel::log10Probabilities:
  // a sequence longer than context() - 1 is cut there and still ends in [SEP].
  virtual std::vector<double> score(const std::vector<std::vector<uint32_t>>& sequences) = 0;
  // Between compositions: drop what the next one will not read again.
  virtual void trim() {}
  // e.g. "Project Key CPU" or "llama.cpp on Vulkan0 (AMD Radeon RX 7900 XT)".
  virtual std::string describe() const = 0;
};

// Project Key's own CPU code (SentenceModel), on its PKSM file.
std::unique_ptr<Scorer> MakeProjectKeyScorer(const std::string& path, std::string* error);

#ifdef PK_WITH_LLAMA
// llama.cpp on a GGUF made by tools/pksm2gguf.py. `device` is a ggml device name (Vulkan0, SYCL0, CUDA0,
// OpenVINO…, CPU) or "auto": the first GPU, else the first integrated GPU, else failure (the CPU is faster with
// MakeProjectKeyScorer).
std::unique_ptr<Scorer> MakeLlamaScorer(const std::string& path, const std::string& device, std::string* error);
// One line per ggml device: name, type, description, memory.
std::string LlamaDevices();
// Loads a ggml backend library (libggml-*.so) besides those llama.cpp was built with. False on failure.
bool LoadGgmlBackend(const std::string& path);
#endif

}  // namespace pk
