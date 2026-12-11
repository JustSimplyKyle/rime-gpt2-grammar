# rime-pk-rerank

Reranks Rime's sentence candidates with [Project Key](https://github.com/KoukeNeko/Project-Key)'s
character-level GPT-2 sentence model (8 layers, 29.7M parameters, INT8, Taiwan Traditional Chinese).
This is Plan A of [rime-gpt-rerank-handoff.md](rime-gpt-rerank-handoff.md). librime is not patched:

1. With `translator/max_sentences: 10` (librime ≥ 1.17), the octagram beam search returns 10 sentences instead of 1.
2. The `pk_rerank` Lua filter scores them with the model, given the text written before.
3. The filter reorders them by `log10 weight + 8 × log10 P(sentence)`.

| Path | What |
|---|---|
| `native/pksentence.{h,cpp}` | C ABI around Project Key's `SentenceModel` (`pk_load`, `pk_score`, `pk_trim`) |
| `native/lua_pksentence.c` | Lua 5.2 module `pksentence.so`, loaded by the filter through `package.loadlib` |
| `native/pkscore.cpp` | CLI: score sentences from stdin |
| `rime/lua/pk_rerank.lua` | the filter |
| `rime/chasew.custom.yaml` | the schema patch for chasew (it also keeps chasew's existing key_binder patch) |
| `tools/replay.cpp` | `pk-replay`: replays Project Key's test sets through librime and dumps each menu as JSONL |
| `tools/tune.py` | simulates the filter offline over that JSONL: accuracy per setting, oracle, per-key latency |

Project Key, McBopomofo (for `MemoryMappedFile`) and the model (`models-2026-12-10/sentence.bin`, CC-BY-SA-4.0)
are pinned flake inputs and fetches. None of them is vendored.

## Results (chasew + octagram `zh-hant-t-essay-bgw`, librime 1.17.0)

Whole-sentence accuracy: the first candidate equals the sentence. Settings were tuned on the dev sets only
(`tests/corpus/benchmark.tsv` + `corpus.tsv`). The blind set (`tests/fair`, 1,629 sentences) was run once, with the
chosen settings, for reporting. Its README forbids using it for tuning.

| | dev (1,038) | blind (1,629) |
|---|---|---|
| octagram alone | 44.4% | 63.2% |
| + pk_rerank (w = 8, 10 sentences) | **70.1%** | **80.5%** |
| oracle@10 (the right sentence is among the 10) | 75.5% | 86.0% |

The live filter's first candidates match the offline simulation exactly (1,311/1,629).

Per syllable typed (blind set, 17,052 compositions, this machine): P50 0.29 → 3.42 ms, P95 0.82 → 8.35 ms. That is
well under the 30 ms budget.

Things tried on dev and not kept:
- Margins and confidence gates only lost sentences.
- 20–50 sentences raise the oracle to 85% but leave accuracy within a point (71.0%), and the everyday set gets
  worse (91.7% → 88.8%) as distractors grow.

## Use

```sh
nix develop                     # cmake, Lua 5.2, librime, PROJECT_KEY_SRC/MCBOPOMOFO_SRC
cmake -B build && cmake --build build

nix build .#rime-data           # share/rime-data/{lua/pk_rerank.lua, lua/pksentence.so, pk/sentence.bin}
echo 網頁太慢了 | nix run .#pkscore -- result/share/rime-data/pk/sentence.bin

# Replay through librime with chasew; --set dev for tuning, --set fair only to report
nix run .#replay -- ~/black-don-os/modules/core/chasew --set dev --keys > out/dev.jsonl
python3 tools/tune.py out/dev.jsonl
```

`--custom FILE` replays with another `chasew.custom.yaml`. The filter also reads the context properties `pk_weight`,
`pk_margin`, `pk_skip_gap`, `pk_rerank` (`0` turns it off), `pk_debug` and `pk_before`, so a front end or harness
can override settings without redeploying.

### Installing into black-don-os

1. Add this flake as an input, e.g. `rime-pk-rerank.url = "path:/home/kyle/coding/rime-gpt2-grammar";`.
2. In `modules/home/fcitx5.nix`, add `rime-pk-rerank.packages.${system}.rime-data` to `rimeDataPkgs`.
3. Replace `modules/core/chasew/chasew.custom.yaml` with `rime/chasew.custom.yaml`. Rime reads only one custom
   file per schema, and this one carries the key bindings over.
4. Rebuild, then redeploy Rime. The fcitx5 log shows `pk_rerank: loaded …` once the model is mapped.

## Limits

- The model reads Traditional Chinese only. A sentence with any character outside its vocabulary keeps Rime's
  order, and the filter runs before the `simplifier` filters.
- While you type, the text before comes from Rime's commit history, i.e. what Rime itself committed, back to the
  last key it passed through. It does not include the application's surrounding text.
- The filter can only choose among sentences the beam produced: 86% of the blind set is the ceiling. Project Key's
  own homophone proposals, or the model as Rime's `Grammar` (Plan B, which needs a librime patch), would lift it.
- The model is about 30 MB, memory-mapped once per process and shared by all sessions.
