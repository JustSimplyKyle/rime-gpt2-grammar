// The Project Key backend: SentenceModel's own CPU code and prefix cache, on the PKSM file.
#include "SentenceModel.h"
#include "scorer.h"

namespace pk {
namespace {

class ProjectKeyScorer final : public Scorer {
 public:
  bool Load(const std::string& path) { return model_.load(path); }

  int context() const override { return model_.context(); }

  std::optional<uint32_t> token(uint32_t codepoint) const override {
    std::optional<std::vector<uint32_t>> tokens = model_.encode({codepoint});
    if (!tokens) return std::nullopt;
    return (*tokens)[0];
  }

  std::vector<double> score(const std::vector<std::vector<uint32_t>>& sequences) override {
    return model_.log10Probabilities(sequences, cache_);
  }

  void trim() override { cache_.trim(); }

  std::string describe() const override { return "Project Key CPU"; }

 private:
  ProjectKey::SentenceModel model_;
  ProjectKey::SentenceModel::Cache cache_;
};

}  // namespace

std::unique_ptr<Scorer> MakeProjectKeyScorer(const std::string& path, std::string* error) {
  auto scorer = std::make_unique<ProjectKeyScorer>();
  if (!scorer->Load(path)) {
    if (error) *error = "cannot load PKSM model " + path;
    return nullptr;
  }
  return scorer;
}

}  // namespace pk
