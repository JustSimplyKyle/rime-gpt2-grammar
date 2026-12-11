# Handoff: Project Key's sentence model (character-level GPT-2) in Rime

## Goal
Use the small character-level GPT-2 "sentence model" from Project Key to improve Rime's
full-sentence conversion (Bopomofo/Pinyin → Chinese). There are two approaches:

- **Plan A (do first):** rerank Rime's finished sentence candidates. No librime changes: schema config, a Lua filter and a native module.
- **Plan B (only if A hits its ceiling):** use the model as Rime's `Grammar` inside the beam search. Needs a librime patch.

## Sources used
No web searches. Everything below comes from reading three GitHub repositories, cloned with `--depth 1` on 2026-12-11:

| Repo | Commit | Commit date |
|---|---|---|
| https://github.com/KoukeNeko/Project-Key | `8095717c2e14a3866ff8d5d77996ec1af84631b5` | 2026-12-11 |
| https://github.com/rime/librime | `7dc0efbcd7b920affda3f922822dd46cdbdc6b03` (CHANGELOG top: 1.18.0, 2026-11-25) | 2026-12-10 |
| https://github.com/lotem/librime-octagram | `57d18b9f58e5284bd891d559f6bdd16cf60341e9` | 2026-08-31 |

Re-check line numbers if HEAD has moved.

---

## Facts about Project Key (checked in source)

**The model**
- `core/engine/SentenceModel.{h,cpp}` (~1,560 lines). It's a GPT-2 *architecture* trained from scratch, **not OpenAI's English GPT-2**.
- Character-level vocabulary. Special tokens: `[UNK]`=1, `[CLS]`=2 (start), `[SEP]`=3 (end).
- 8 layers, width 512, about 29.7M parameters, per-row symmetric INT8.
- File format `PKSM0002` (INT8) or `PKSM0001` (FP16), read-only and memory-mapped. Written by `tools/lm-trainer/export.py`.
- Trained on about 137M characters of Taiwan Traditional Chinese, then fine-tuned on scores from Gemma 4 E4B (`THIRD_PARTY_NOTICES.md` §2, `tools/bigram-trainer/MODELS-NOTICE.txt`).
- Trainer: `tools/lm-trainer/` (`prepare.py`, `train.py`, `export.py`), built on HF `GPT2LMHeadModel` + `BertTokenizerFast`.
- Licenses: code MIT. Model data under attribution licenses (ODC-BY, CC BY, Taiwan OGDL; see MODELS-NOTICE).
- **Vocabulary is Traditional Chinese only.** `encode()` returns `nullopt` when a character is out of vocabulary.

**Inference: CPU only**
- macOS/iOS: Apple Accelerate (`cblas_sgemm`, around `SentenceModel.cpp:1160`).
- Elsewhere: hand-written AVX2/FMA INT8 kernels on a thread pool (`hardware_concurrency()-1`, clamped to 0..7).
- No GPU/NPU path. llama.cpp (`LLAMA_RELEASE` = b12283) is linked only for speech recognition, CPU backend only.

**API to reuse**
- `log10Probabilities(sentences, Cache&)` returns log10 P(sentence + end) for each sentence.
- `log10Next(sentence, length, token, Cache&)` returns log10 P(next token | prefix) from the cached node: **one dot product, no forward pass**.
- `Cache` is keyed by token prefix (`std::u32string` → `Node` with per-layer K/V, final hidden state, log-normalizer). `kCacheSize = 256`, about 26 KB per node.
- `trim()` between compositions keeps only the nodes the last call read.

**How Project Key uses the model** (`core/engine/Composer.h` ~L185–215, `Composer.cpp`)
- The word n-gram search (McBopomofo-derived) builds paths. The model **reranks the top `kSentencePaths = 10`**, adding `kSentenceWeight = 3.0` × log10 P to each path's score.
- Gate `kSentenceSkipGap = 3.0` and swap margin `kSentenceSwapMargin = 0.05`.
- It also **proposes homophones** the n-grams ranked too low (`kSentenceProposals = 12`, `kSentenceProposalGain = -1.5`, `kSentenceProposalMargin = 0.2`, `kSentenceProposalRounds = 2`). 的/得/地 and 在/再 are always checked.
- Characters it doubts are underlined in the preview.
- It runs right after each key press, deferred so the key itself stays fast (v0.16.0 notes).

**Accuracy (author's own figures)**
- v0.6.0: 224 → 229 of 240 corpus sentences; 1,353 → 1,448 of 2,000 held-out Wikipedia sentences.
- Composer.h comment: with the 2026-12-07 model, weight 3 gives 684/798 benchmark sentences.
- README: 92.4% whole-sentence accuracy on the 1,629-sentence blind set (`tests/fair`, `tools/fair-eval`).

**Speed (only published figures)**
- v0.6.0 release notes: on an i7-12700K, P95 time per key went from about 1 ms to about 20 ms with the model (older, smaller model).
- `tools/wasm/wasm_bridge.cpp:139`: "tens of ms per key in WASM".
- There's no per-token benchmark for the current model, but `tools/corpus-evaluator/adapters/projectkey.cpp` prints per-key and refine P50/P95/max. **Run it to get real numbers.**
- Rough estimate, not measured: about 25M multiply-adds per new token, so roughly 0.1–1 ms per token on a modern CPU.

---

## Facts about librime and octagram (checked in source)

**`Grammar` interface** (`src/rime/gear/grammar.h`)
- `virtual double Query(const string& context, const string& word, bool is_rear) = 0;`
- `Grammar::Evaluate` returns `entry_weight + Query(...)`, or a penalty of log(1e-6) when there is no grammar.

**Beam search** (`src/rime/gear/poet.cc`)
- The grammar is loaded via `Grammar::Require("grammar")` (L75). **Only one component can be registered as "grammar"**, so a new grammar plugin replaces octagram unless it wraps or combines it.
- `Line::context()` (~L53) passes **only the last two words** (`predecessor->last_word() + last_word()`). Preceding committed text is used only for the first word.
- `kMaxLineCandidates = 7` (L137) per state. `MakeSentences` beam width is `max_sentences * 3` (L262).
- `Query` is called for every (surviving line × dictionary entry on each edge), synchronously, one call at a time.
- A "word" is one dictionary entry (one word-graph edge): one character or a multi-character phrase.

**Multiple sentence candidates (librime ≥ 1.17.0)**
- CHANGELOG: "allow multiple sentence candidates" (9422ca7), "make multiple sentences" (d32cd32).
- Schema keys read in `translator_commons.cc` L128–131:
  - `translator/max_sentences`, clamped to 1–100, default 1
  - `translator/sentence_cutoff_threshold`, default 0.1
- `script_translator.cc` ~L507 calls `MakeSentences` when `max_sentences > 1`. This is what makes Plan A possible without patching.

**Octagram** (`librime-octagram/src/octagram.cc`)
- Not neural. `.gram` is a sorted string→score database built from a corpus by `tools/build_grammar.cc` (reads `key value` pairs from stdin).
- `Query` takes the last ≤(`collocation_max_length` − 1) characters of the context and the first few characters of the word, then finds the longest matching run across the boundary.
- Defaults: `collocation_max_length 4`, `min_length 3`, `collocation_penalty -12`, `non_collocation_penalty -12`, `weak_collocation_penalty -24`, `rear_penalty -18`. Encoding limit: 8 characters (`kMaxEncodedUnicode`).
- So it only looks at about 4 characters around each word boundary, which is why a two-word context is enough for it.

**Related, not octagram:** dictionary compiling in `src/rime/dict/entry_collector.cc` L80. A character reading is dropped only below 5% of that character's total weight (`kMinSignificantWeightRatio = 0.05`). That's why preset-vocabulary words like `騎着` get every reading combination above 5%. A neural model scoring candidates would tend to penalize those nonsense combinations.

---

## Plan A: rerank (no librime patch)

1. **Native module.** Wrap `SentenceModel` + `Cache` in a small C library (C ABI):
   - `pk_load(path)`
   - `pk_score(preceding_text, sentences[], n, out_log10p[])`
   - `pk_trim()`
   - Add a thin Lua C-module binding (`require "pksentence"`).
   - Keep the PKSM file as-is; download it from Project Key releases (`models-2026-12-10`).
2. **Schema.**

   ```yaml
   translator:
     max_sentences: 10
     sentence_cutoff_threshold: 0.1
   engine:
     filters:
       - lua_filter@*pk_rerank
   ```

   Keep octagram as `grammar` for the drafting step.
3. **Filter (`pk_rerank.lua`).**
   - Collect candidates with `cand.type == "sentence"`.
   - Context: recent committed text (e.g. `context.commit_history`).
   - Score: `quality + w * log10P`.
   - Swap only past a gate and margin. Leave non-sentence candidates in place.
   - Skip reranking when any character is out of vocabulary.
4. **Harness.**
   - Replay `Project-Key/tests/fair` (1,629 sentences, Bopomofo input, no manual picks) through librime (e.g. a small `rime_api` driver).
   - Compare: octagram alone vs. octagram + rerank. Tune `w`, the gate and the margin.
5. **Measure first:** the oracle@N rate, i.e. how often the correct sentence appears anywhere in the top `max_sentences`. That's Plan A's ceiling and decides whether Plan B is worth building.
6. **Performance.**
   - Target: P95 under about 30 ms per key.
   - Verify the Lua C module loads under fcitx5-rime/ibus-rime (Linux), Weasel (Windows) and Squirrel (macOS). How each build's Lua was compiled is **unverified**.
   - Fallback: a local helper process. It works anywhere, but blocks on every key, since Lua has no async calls.

## Plan B: model as Grammar inside the beam search (librime patch)

1. **Patch librime.** Pass the full path text (preceding text + the whole line's text) to the grammar. Add a new overload or virtual that defaults to the current `Query` behaviour. Optionally add `QueryBatch(context, words[])`.
2. **Plugin** (`librime-pkgrammar`), modeled on octagram's structure: a `Grammar` component registered as `"grammar"`, loading the Plan A native library. Decide whether to wrap octagram and combine both scores.
3. **Cache.** Key it by full prefix. Each surviving line (≤7 per position) needs one forward step.
   - Single-character candidate: `log10Next`, a dot product.
   - Multi-character word: a few forward steps on top of the cached prefix.
   - Work therefore scales with about 7 × the number of syllables, not with the number of combinations. Pruned lines are never extended.
   - Free the cache between compositions.
4. **Scoring.** The model's probability already includes word frequency, so adding it to the entry weight partly counts frequency twice. Calibrate against octagram's −12/−24 scale on the same harness.
5. **Tuning.** Revisit beam width (`kMaxLineCandidates`, `max_sentences*3`). Log grammar calls, forward steps and P95 per key.
6. **Upstream.** Propose the interface change to rime/librime as its own small PR.

## Accelerators (optional, later)
The model is a standard `GPT2LMHeadModel`, so it can be exported (PKSM → HF → ONNX / GGUF) and run through:
- Core ML (Apple Neural Engine)
- DirectML/QNN (Windows NPUs)
- OpenVINO (Intel NPU)
- llama.cpp Metal/Vulkan/CUDA (llama.cpp supports the GPT-2 architecture)

This is only likely to pay off with batching (Plan B's `QueryBatch`). For a 30M model doing tiny one-at-a-time queries, the fixed cost of each dispatch probably exceeds the compute, so the CPU likely stays faster. Measure before committing.

## Open questions / unverified
- Whether librime-lua builds on each platform can `require` native C modules.
- Real per-token latency of the current model. Run `tools/corpus-evaluator` with the projectkey adapter.
- Whether Project Key's homophone-proposal step should be ported into Plan A's filter (Plan A can only choose among sentences the beam produced).
- How Rime's `cand.quality` compares in scale with Project Key's path score, to translate `kSentenceWeight = 3.0`, the gate and the margin.
- Simplified Chinese support would need retraining with `tools/lm-trainer`.
