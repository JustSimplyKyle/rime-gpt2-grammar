// The llama.cpp backend: the GGUF tools/pksm2gguf.py makes, on any ggml device (Vulkan, SYCL, CUDA, ROCm,
// OpenVINO, Metal, CPU…).
//
// A call scores every sentence in one llama_decode: the sentences (with the text before, [CLS] first) form a
// prefix trie, and each trie node is one token of the batch, at its depth as position, in every sequence
// whose sentence passes through it. llama.cpp's unified KV cache lets a cell belong to several sequences, and
// its mask lets a token see the cells of its first sequence at earlier positions: exactly the node's
// ancestors. So shared prefixes are computed once and the whole call is one graph on the device. The memory
// is cleared before each call; nothing is cached between calls.
#include <ggml-backend.h>
#include <gguf.h>
#include <llama.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <thread>
#include <unordered_map>

#include "scorer.h"

namespace pk {
namespace {

void Log(enum ggml_log_level level, const char* text, void*) {
  static const bool verbose = std::getenv("PK_LLAMA_VERBOSE") != nullptr;
  if (verbose || level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
}

std::once_flag initialized;

void Initialize() {
  std::call_once(initialized, [] {
    llama_log_set(Log, nullptr);
    llama_backend_init();
    ggml_backend_load_all();  // the backends llama.cpp was built with (GGML_BACKEND_DL)
  });
}

const char* TypeName(enum ggml_backend_dev_type type) {
  switch (type) {
    case GGML_BACKEND_DEVICE_TYPE_CPU: return "cpu";
    case GGML_BACKEND_DEVICE_TYPE_GPU: return "gpu";
    case GGML_BACKEND_DEVICE_TYPE_IGPU: return "igpu";
    case GGML_BACKEND_DEVICE_TYPE_ACCEL: return "accel";
    default: return "other";
  }
}

ggml_backend_dev_t PickDevice(const std::string& want, std::string* error) {
  if (want.empty() || want == "auto") {
    // Accelerators only: on the CPU, Project Key's own code is twice as fast as llama.cpp's for this model
    // (it caches every prefix between calls), so "auto" without a GPU fails and the caller falls back to it.
    for (auto type : {GGML_BACKEND_DEVICE_TYPE_GPU, GGML_BACKEND_DEVICE_TYPE_IGPU}) {
      for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == type) return dev;
      }
    }
    if (error) *error = "no GPU among the ggml devices (device: CPU runs llama.cpp on the CPU)";
    return nullptr;
  }
  ggml_backend_dev_t dev = ggml_backend_dev_by_name(want.c_str());
  if (!dev && error) *error = "no ggml device named " + want + " (see pkscore --devices)";
  return dev;
}

// exp(x) for x <= 0, to about 1e-7 relative, in plain arithmetic the compiler vectorizes (no libm call):
// 2^(x log2 e) = 2^i · 2^f, with 2^f a degree-5 polynomial on [0, 1).
inline float ExpNonPositive(float x) {
  x = x < -87.0f ? -87.0f : x;
  const float t = x * 1.44269504f;
  float fi = static_cast<float>(static_cast<int32_t>(t));  // toward zero: one too high for a negative t
  fi = fi > t ? fi - 1.0f : fi;
  const float f = t - fi;
  const float p =
      1.0f + f * (0.69314718f + f * (0.24022650f + f * (0.05550411f + f * (0.00961813f + f * 0.00133336f))));
  return p * std::bit_cast<float>((static_cast<int32_t>(fi) + 127) << 23);
}

// log Σ exp(x): the normalizer of a node's next-token distribution. One copy per instruction set.
__attribute__((target_clones("arch=x86-64-v4", "arch=x86-64-v3", "default")))
float LogSumExp(const float* x, int n) {
  float most = x[0];
  for (int i = 1; i < n; i++) most = x[i] > most ? x[i] : most;
  float sum = 0.0f;
  for (int i = 0; i < n; i++) sum += ExpNonPositive(x[i] - most);
  return most + std::log(sum);
}

class LlamaScorer final : public Scorer {
 public:
  ~LlamaScorer() override {
    if (batch_.token) llama_batch_free(batch_);
    if (ctx_) llama_free(ctx_);
    if (model_) llama_model_free(model_);
  }

  bool Load(const std::string& path, const std::string& spec, std::string* error) {
    // "NAME:TARGET": a backend's own target, for OpenVINO (one ggml device, OPENVINO0, whose hardware
    // GGML_OPENVINO_DEVICE picks: CPU, GPU, GPU.1, NPU). It is read when the backend starts, so it is set
    // before the backends load: in one process, the first OpenVINO model decides it.
    std::string device = spec;
    if (size_t colon = spec.find(':'); colon != std::string::npos) {
      device = spec.substr(0, colon);
      const std::string target = spec.substr(colon + 1);
      if (device.rfind("OPENVINO", 0) == 0) {
        setenv("GGML_OPENVINO_DEVICE", target.c_str(), 1);
      } else {
        if (error) *error = "only OPENVINO devices take a target (" + spec + ")";
        return false;
      }
    }
    Initialize();
    if (!LoadVocabulary(path, error)) return false;

    ggml_backend_dev_t dev = PickDevice(device, error);
    if (!dev) return false;
    const bool cpu = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
    description_ = std::string("llama.cpp on ") + ggml_backend_dev_name(dev) + " (" +
                   ggml_backend_dev_description(dev) + ")";

    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devices[2] = {dev, nullptr};
    if (!cpu) mp.devices = devices;
    mp.n_gpu_layers = cpu ? 0 : -1;  // every layer, and the output, on the device
    model_ = llama_model_load_from_file(path.c_str(), mp);
    if (!model_) {
      if (error) *error = "llama.cpp cannot load " + path;
      return false;
    }
    context_ = llama_model_n_ctx_train(model_);
    vocab_ = llama_vocab_n_tokens(llama_model_get_vocab(model_));

    if (std::string(ggml_backend_dev_name(dev)).rfind("OPENVINO", 0) == 0) {
      nodes_ = 256;  // GGML_OPENVINO_PREFILL_CHUNK_SIZE's default: an NPU's static graph takes this many tokens
    }
    if (const char* target = std::getenv("GGML_OPENVINO_DEVICE"); target && nodes_ == 256) {
      description_ += std::string(" → ") + target;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(nodes_);
    cp.n_batch = static_cast<uint32_t>(nodes_);
    cp.n_ubatch = static_cast<uint32_t>(nodes_);  // one call, one graph
    cp.n_seq_max = kSequences;
    cp.kv_unified = true;  // cells shared by the sequences of a prefix
    cp.no_perf = true;
    cp.op_offload = !cpu;  // on the CPU, keep the work there
    const int threads = static_cast<int>(std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u));
    cp.n_threads = cp.n_threads_batch = threads;
    ctx_ = llama_init_from_model(model_, cp);
    if (!ctx_) {
      if (error) *error = "llama.cpp cannot make a context for " + path;
      return false;
    }
    batch_ = llama_batch_init(static_cast<int32_t>(nodes_), 0, kSequences);
    return true;
  }

  int context() const override { return context_; }

  std::optional<uint32_t> token(uint32_t codepoint) const override {
    auto it = ids_.find(codepoint);
    if (it == ids_.end()) return std::nullopt;
    return it->second;
  }

  std::vector<double> score(const std::vector<std::vector<uint32_t>>& sequences) override {
    std::vector<double> result(sequences.size(), std::numeric_limits<double>::quiet_NaN());
    // As many sequences per decode as fit kSequences and nodes_.
    for (size_t from = 0; from < sequences.size();) {
      Trie trie;
      size_t to = from;
      for (; to < sequences.size() && to - from < kSequences; to++) {
        if (trie.Added(Cut(sequences[to])) + trie.nodes.size() > nodes_) break;
        trie.Insert(Cut(sequences[to]), static_cast<int>(to - from));
      }
      if (to == from) {  // cannot happen: one sequence is at most context() nodes
        from++;
        continue;
      }
      Run(trie, sequences, from, to, result);
      from = to;
    }
    return result;
  }

  std::string describe() const override { return description_; }

 private:
  size_t nodes_ = 2048;                     // tokens of one decode: the trie of a call
  static constexpr size_t kSequences = 64;  // sentences of one decode

  struct Trie {
    struct Node {
      uint32_t token;
      int position;
      std::vector<llama_seq_id> sequences;
      std::map<uint32_t, int> children;
    };
    std::vector<Node> nodes{Node{kStartToken, 0, {}, {}}};
    std::vector<std::vector<int>> paths;  // per sequence: its nodes, root first

    size_t Added(const std::vector<uint32_t>& tokens) const {
      int at = 0;
      size_t i = 0;
      for (; i < tokens.size(); i++) {
        auto it = nodes[at].children.find(tokens[i]);
        if (it == nodes[at].children.end()) break;
        at = it->second;
      }
      return tokens.size() - i;
    }

    void Insert(const std::vector<uint32_t>& tokens, llama_seq_id sequence) {
      std::vector<int> path{0};
      nodes[0].sequences.push_back(sequence);
      int at = 0;
      for (uint32_t t : tokens) {
        auto it = nodes[at].children.find(t);
        int next;
        if (it == nodes[at].children.end()) {
          next = static_cast<int>(nodes.size());
          nodes[at].children.emplace(t, next);
          nodes.push_back(Node{t, nodes[at].position + 1, {}, {}});
        } else {
          next = it->second;
        }
        nodes[next].sequences.push_back(sequence);
        path.push_back(next);
        at = next;
      }
      paths.push_back(std::move(path));
    }
  };

  // SentenceModel reads at most context - 1 tokens after [CLS].
  std::vector<uint32_t> Cut(const std::vector<uint32_t>& tokens) const {
    size_t usable = std::min(tokens.size(), static_cast<size_t>(context_ - 1));
    return {tokens.begin(), tokens.begin() + static_cast<ptrdiff_t>(usable)};
  }

  void Run(const Trie& trie, const std::vector<std::vector<uint32_t>>& sequences, size_t from, size_t to,
           std::vector<double>& result) {
    // Batch order: by position, so every sequence's positions rise (llama_batch_allocr's rule).
    std::vector<int> order(trie.nodes.size());
    for (size_t i = 0; i < order.size(); i++) order[i] = static_cast<int>(i);
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return trie.nodes[a].position < trie.nodes[b].position; });
    // A node every sentence passes, and leaves by the same token, adds the same to every score: with one
    // decode for the whole call, it is left out (no logits, no normalizer). Only differences within a call
    // matter (pk_score), so this changes no ranking; it leaves out the text before, mostly.
    const bool whole_call = from == 0 && to == sequences.size();
    const size_t count = to - from;
    std::vector<char> shared(trie.nodes.size(), 0);
    if (whole_call && exact_ == false) {
      for (size_t i = 0; i < trie.nodes.size(); i++) {
        const Trie::Node& node = trie.nodes[i];
        if (node.sequences.size() != count || node.children.size() != 1) continue;
        // …and no sentence ends here (its next token would be [SEP], not the child).
        bool ends = false;
        for (size_t k = 0; k < count && !ends; k++) ends = trie.paths[k].back() == static_cast<int>(i);
        shared[i] = !ends;
      }
    }
    // The shared nodes are a chain from the root: [CLS], the text before, the sentences' common start. With
    // one decode for the call, they stay in the KV cache for the next call, in every sequence (so each
    // sequence's memory holds the same prefix, as llama_batch_allocr requires); the next call keeps what it
    // shares with them and decodes from the first difference on.
    const bool cache = whole_call && !exact_;
    std::vector<uint32_t> chain;  // the tokens of the shared nodes, [CLS] first; empty when the root branches
    for (int at = 0; cache && shared[at]; at = trie.nodes[at].children.begin()->second) {
      chain.push_back(trie.nodes[at].token);
    }
    llama_memory_t memory = llama_get_memory(ctx_);
    int first = 0;  // the first position decoded: positions before it are reused from the KV cache
    if (cache && cached_valid_) {
      while (static_cast<size_t>(first) < cached_.size() && static_cast<size_t>(first) < chain.size() &&
             cached_[first] == chain[first]) {
        first++;
      }
    }
    if (first > 0) {
      llama_memory_seq_rm(memory, -1, first, -1);
    } else {
      llama_memory_clear(memory, true);
    }
    cached_valid_ = false;

    std::vector<int> slot(trie.nodes.size(), -1);
    int32_t n = 0;
    for (size_t i = 0; i < order.size(); i++) {
      const Trie::Node& node = trie.nodes[order[i]];
      if (node.position < first) continue;  // in the KV cache already
      slot[order[i]] = n;
      batch_.token[n] = static_cast<llama_token>(node.token);
      batch_.pos[n] = node.position;
      if (cache && shared[order[i]]) {  // the chain: in every sequence, for the calls to come
        batch_.n_seq_id[n] = static_cast<int32_t>(kSequences);
        for (size_t s2 = 0; s2 < kSequences; s2++) batch_.seq_id[n][s2] = static_cast<llama_seq_id>(s2);
      } else {
        batch_.n_seq_id[n] = static_cast<int32_t>(node.sequences.size());
        for (size_t s2 = 0; s2 < node.sequences.size(); s2++) batch_.seq_id[n][s2] = node.sequences[s2];
      }
      batch_.logits[n] = shared[order[i]] ? 0 : 1;
      n++;
    }
    batch_.n_tokens = n;
    static const bool profile = std::getenv("PK_PROFILE") != nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    if (int status = llama_decode(ctx_, batch_); status != 0) {
      std::fprintf(stderr, "pksentence: llama_decode failed (%d)\n", status);
      llama_memory_clear(memory, true);
      return;
    }
    if (cache) {
      cached_ = chain;
      cached_valid_ = true;
    }
    llama_synchronize(ctx_);  // decode only queues the work on a GPU
    const auto t1 = std::chrono::steady_clock::now();
    if (profile) {
      float sink = 0;
      for (int32_t i = 0; i < batch_.n_tokens; i++) {
        if (batch_.logits[i]) sink += llama_get_logits_ith(ctx_, i)[0];
      }
      const auto tl = std::chrono::steady_clock::now();
      std::fprintf(stderr, "pk profile: logits fetch %.2f ms (%g)\n", std::chrono::duration<double, std::milli>(tl - t1).count(), sink);
    }
    std::vector<float> normalizer(trie.nodes.size());
    std::vector<char> normalized(trie.nodes.size(), 0);
    for (size_t k = from; k < to; k++) {
      const std::vector<int>& path = trie.paths[k - from];
      const std::vector<uint32_t> tokens = Cut(sequences[k]);
      double total = 0.0;
      for (size_t depth = 0; depth < path.size(); depth++) {
        const int node = path[depth];
        if (shared[node]) continue;
        if (slot[node] < 0) {  // never: a node that needs logits is always decoded
          std::fprintf(stderr, "pksentence: node %d was not decoded\n", node);
          total = std::numeric_limits<double>::quiet_NaN();
          break;
        }
        const float* logits = llama_get_logits_ith(ctx_, slot[node]);
        if (!normalized[node]) {
          normalizer[node] = LogSumExp(logits, vocab_);
          normalized[node] = 1;
        }
        const uint32_t next = depth < tokens.size() ? tokens[depth] : kEndToken;
        total += static_cast<double>(logits[next]) - normalizer[node];
      }
      result[k] = total / std::log(10.0);
    }
    if (profile) {
      const auto t2 = std::chrono::steady_clock::now();
      std::fprintf(stderr, "pk profile: %zu nodes (%d decoded, %zu with logits), %zu sequences: decode+sync %.2f ms, logits+normalize+gather %.2f ms\n",
                   trie.nodes.size(), batch_.n_tokens, static_cast<size_t>(std::count(shared.begin(), shared.end(), 0)), to - from, std::chrono::duration<double, std::milli>(t1 - t0).count(),
                   std::chrono::duration<double, std::milli>(t2 - t1).count());
    }
  }

  bool LoadVocabulary(const std::string& path, std::string* error) {
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx = nullptr;
    gguf_context* gguf = gguf_init_from_file(path.c_str(), params);
    if (!gguf) {
      if (error) *error = "cannot read GGUF " + path;
      return false;
    }
    const int64_t key = gguf_find_key(gguf, "pk.codepoints");
    const bool ok = key >= 0 && (gguf_get_arr_type(gguf, key) == GGUF_TYPE_INT32 ||
                                 gguf_get_arr_type(gguf, key) == GGUF_TYPE_UINT32);
    if (ok) {
      const size_t n = gguf_get_arr_n(gguf, key);
      const auto* points = static_cast<const uint32_t*>(gguf_get_arr_data(gguf, key));
      for (size_t i = 0; i < n; i++) {
        if (points[i]) ids_.emplace(points[i], static_cast<uint32_t>(i));
      }
    }
    gguf_free(gguf);
    if (!ok && error) *error = path + " has no pk.codepoints: make it with tools/pksm2gguf.py";
    return ok;
  }

  // PK_EXACT=1: score every node, so the totals equal the Project Key backend's (pkscore --check).
  const bool exact_ = std::getenv("PK_EXACT") != nullptr;
  std::vector<uint32_t> cached_;  // the chain in the KV cache, in every sequence, [CLS] first
  bool cached_valid_ = false;
  llama_model* model_ = nullptr;
  llama_context* ctx_ = nullptr;
  llama_batch batch_{};
  std::unordered_map<uint32_t, uint32_t> ids_;
  int context_ = 0, vocab_ = 0;
  std::string description_;
};

}  // namespace

std::unique_ptr<Scorer> MakeLlamaScorer(const std::string& path, const std::string& device, std::string* error) {
  auto scorer = std::make_unique<LlamaScorer>();
  if (!scorer->Load(path, device, error)) return nullptr;
  return scorer;
}

std::string LlamaDevices() {
  Initialize();
  std::string out;
  for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
    ggml_backend_dev_t dev = ggml_backend_dev_get(i);
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(dev, &free, &total);
    char line[512];
    std::snprintf(line, sizeof line, "%s\t%s\t%s\t%zu MiB free of %zu\n", ggml_backend_dev_name(dev),
                  TypeName(ggml_backend_dev_type(dev)), ggml_backend_dev_description(dev), free >> 20, total >> 20);
    out += line;
  }
  return out;
}

bool LoadGgmlBackend(const std::string& path) {
  Initialize();
  return ggml_backend_load(path.c_str()) != nullptr;
}

}  // namespace pk
