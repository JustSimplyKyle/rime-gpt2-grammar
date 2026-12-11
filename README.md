# rime-pk-rerank

Reranks Rime's sentence candidates with [Project Key](https://github.com/KoukeNeko/Project-Key)'s
character-level GPT-2 sentence model (8 layers, 29.7M parameters, INT8, Taiwan Traditional Chinese).
It works with any schema whose translator composes sentences: pinyin, bopomofo, zhuyin, double pinyin and so on.
This is Plan A of [rime-gpt-rerank-handoff.md](rime-gpt-rerank-handoff.md). librime is not patched:

1. With `translator/max_sentences: 10` (librime ≥ 1.17), the beam search returns 10 sentences instead of 1.
2. The `pk_rerank` Lua filter scores them with the model, given the text written before.
3. The filter reorders them by `log10 weight + 8 × log10 P(sentence)`.

## Enabling it for a schema

Install this flake's `rime-data`, then put this in `<schema_id>.custom.yaml` (`rime/examples/` has
luna_pinyin, terra_pinyin, bopomofo, luna_pinyin_simp and chasew):

```yaml
patch:
  __include: pk_rerank:/patch
  # the schema's other patches; a key set after the include overrides the include's, e.g.
  # pk_rerank/opencc: pk/s2twp.json   # if the dictionary is Simplified
```

[`rime/pk_rerank.yaml`](rime/pk_rerank.yaml) is the patch. It sets `max_sentences` and inserts the filter
first in `engine/filters`, and `pk_rerank/*` holds the settings:

| key | default | |
|---|---|---|
| `weight` | 8.0 | log10 P weight; 6–12 is a plateau on every schema measured |
| `margin`, `skip_gap` | 0 | how far another sentence must beat Rime's first to replace it, and when to leave Rime's order alone; both only lost sentences |
| `show_sentences` | 2 | sentences left in the menu after reranking. All `max_candidates` are still read and reranked, so the first choice is unchanged. On chasew dev the right sentence is first for 70.1%, in the top 2 for 74.5%, top 3 75.0%, all 10 75.5% |
| `max_candidates` / `window` | 10 / 20 | sentences reordered, among the first `window` candidates. Sentences move only among their own slots, so a custom phrase listed first stays put |
| `opencc` | `""` | conversion applied before scoring, e.g. `pk/s2twp.json` for Simplified dictionaries (OpenCC's data ships under `opencc/pk/`) |
| `model`, `library` | `pk/sentence.bin`, `lua/pksentence.so` | looked up in the user, then the shared data directory |

Not every schema fits the defaults:

- **Translator name:** if the translator that composes sentences isn't named `translator` (e.g.
  `script_translator@pinyin`), also set `pinyin/max_sentences: 10`.
- **Simplifier filters:** the filter reads through them, scoring the Traditional text they started from. So
  `luna_pinyin_simp` needs no `opencc`, wherever the filter sits.
- **Octagram:** the reranker doesn't need it, but it helps the beam give better sentences.
  luna_pinyin, terra_pinyin and bopomofo already include `grammar:/hant?`, so they use octagram once
  `grammar.yaml` and the `.gram` files are installed.
- **Shape-based schemas** (cangjie, array, stroke) rarely produce more than one sentence, so there is little to
  rerank.

### NixOS (fcitx5-rime / ibus-rime)

1. Add the flake as an input, e.g. `rime-pk-rerank.url = "path:/home/kyle/coding/rime-gpt2-grammar";`.
2. Add `rime-pk-rerank.packages.${system}.rime-data` to `fcitx5-rime.override { rimeDataPkgs = [ … ]; }`.
3. Give each schema a `<schema>.custom.yaml` that includes `pk_rerank:/patch`. Rime reads only one custom file
   per schema, so merge the include into any custom file the schema already has (as
   `rime/examples/chasew.custom.yaml` does).
4. Rebuild, then redeploy Rime. The log shows `pk_rerank: loaded …`.

Without nix: run `cmake --install` into a prefix, then copy `share/rime-data/{lua,pk,pk_rerank.yaml}` into your Rime
user directory, along with the model from Project Key's `models-2026-12-10` release.

## Results

Whole-sentence accuracy: the first candidate equals the sentence. Weight 8 was chosen on the dev sets
(`tests/corpus/benchmark.tsv` + `corpus.tsv`, 1,038 sentences), where it is within 0.2 points of the best weight
for every schema. The blind set (`tests/fair`, 1,629) was run once per schema, for reporting only. Its README
forbids tuning on it.

| schema (input) | blind: Rime | blind: + pk_rerank | oracle@10 | dev: Rime → + pk_rerank |
|---|---|---|---|---|
| chasew (chord bopomofo, own dict + octagram) | 63.2% | **80.5%** | 86.0% | 44.4% → 70.1% |
| bopomofo (Dachen keys, terra dict + octagram) | 60.2% | **75.8%** | 82.9% | 42.2% → 59.9% |
| terra_pinyin (toned pinyin + octagram) | 59.7% | **76.1%** | 82.7% | 42.2% → 59.6% |
| luna_pinyin (toneless pinyin + octagram) | 41.4% | **59.5%** | 64.9% | 22.5% → 40.8% |

- **Compare dictionaries, not schemas:** chasew leads because of its dictionary (McBopomofo + essay, in Taiwan
  forms), not its keyboard. Swapping dictionaries on dev (reranked accuracy):

  | input \ dictionary | terra_pinyin | McBopomofo (chasew_ext) |
  |---|---|---|
  | bopomofo (every distinction typed) | 59.9% | **72.1%** |
  | chasew (ㄓ/ㄗ, ㄔ/ㄘ, ㄕ/ㄙ, ㄖ/ㄋ merged) | 57.9% | 70.1% |

  - **Merged keys:** chasew's merged keys cost 2 points.
  - **Dictionary:** worth 12. About 8.5 of those are spelling forms: terra/luna write 喫, 裏, 牀, 麪, 纔 where the
    test sets have 吃, 裡, 床, 麵, 才. With both sides normalized by OpenCC `t2tw`, bopomofo + terra rises to
    68.4% and McBopomofo to 73.4%.
  - **The rest:** about 5 points of vocabulary and weights. The test sets also favour McBopomofo: Project Key is
    built on its data, and both follow the MOE dictionary's readings.
- **chasew as typed:** with chasew's short chord forms (`format=chasew-fuzzy`: medial dropped, form digit,
  neutral tone as the first, e.g. `uo32S_41lo12…`), dev accuracy is 41.2% → 66.2% (oracle@10 71.0%), against
  44.4% → 70.1% with full spellings. Asking Rime for 20 sentences helps fuzzy input (68.3%, oracle 75.8%), but
  doubles the time: P95 per key 7.5 → 22 ms, max 35 → 82 ms. A schema can opt in with
  `translator/max_sentences: 20`, `pk_rerank/max_candidates: 20`, `pk_rerank/window: 40`.
- **Scoring in Taiwan forms:** converting terra/luna candidates with `t2tw` before scoring did worse on exact
  match (−2 points), so it isn't the default.
- **Per-key latency:** reranking adds 3.6 ms at P50 and 6.4 ms at P95 per syllable (luna_pinyin; chasew: 3.1 / 7.8 ms).
- **More sentences:** 20–50 raised the oracle but not accuracy, and hurt everyday sentences.

## Development

`just` (in the dev shell) wraps the common tasks; `just` alone lists them. For example:

```sh
just compare ㄨㄛˇ ㄒㄧㄝˇ ㄌㄜ˙ ㄧ ㄓㄥˇ ㄍㄜ˙ ㄓㄡ ㄇㄛˋ ㄉㄜ˙ ㄔㄥˊ ㄕˋ   # Rime alone vs with pk_rerank (this repo)
just compare-live ㄨㄛˇㄗㄞˋㄕㄤˋㄒㄧㄢˋ                          # the same on fcitx5's installed setup
just schema=bopomofo format=bopomofo before=我回家 compare ˙ㄉㄜ ㄕˊ ㄏㄡˋ
just score 我寫了程式 我寫了城市                                 # the model alone
just replay dev    # or bench, eval-all, check, redeploy
```

| path | |
|---|---|
| `native/pksentence.{h,cpp}` | C ABI around Project Key's `SentenceModel` (`pk_load`, `pk_score`, `pk_trim`) |
| `native/lua_pksentence.c` | Lua 5.2 module `pksentence.so` (librime-lua loads it with `package.loadlib`) |
| `native/pkscore.cpp` | CLI: score sentences from stdin |
| `rime/lua/pk_rerank.lua`, `rime/pk_rerank.yaml` | the filter and the patch schemas include |
| `tools/replay.cpp` | `pk-replay`: replays Project Key's test sets through librime, one JSON menu per sentence |
| `tools/tune.py` | simulates the filter offline over that JSONL: accuracy per setting, oracle, per-key latency |

```sh
nix develop && cmake -B build && cmake --build build
echo 網頁太慢了 | nix run .#pkscore -- "$(nix build .#rime-data --print-out-paths --no-link)/share/rime-data/pk/sentence.bin"

# FORMAT is how the schema's speller takes bopomofo: pinyin, terra, bopomofo or chasew.
# --data adds a directory of your own schema; --custom replaces rime/examples/<schema>.custom.yaml.
nix run .#replay -- --schema luna_pinyin --format pinyin --set dev --keys > out/luna.jsonl
nix run .#replay -- --schema chasew --format chasew --data ~/black-don-os/modules/core/chasew > out/chasew.jsonl
python3 tools/tune.py out/luna.jsonl
```

The filter also reads the context properties `pk_weight`, `pk_margin`, `pk_skip_gap`, `pk_rerank` (`0` turns it
off), `pk_debug` and `pk_before`, which the harness uses to tune without redeploying.

Project Key, McBopomofo (`MemoryMappedFile`), OpenCC data and the model (`models-2026-12-10/sentence.bin`,
CC-BY-SA-4.0) are pinned inputs and fetches. None of them is vendored.

## Limits

- **Traditional only:** the model reads only Traditional (Taiwan) Chinese. Simplified dictionaries need `opencc`.
  A sentence with characters outside the vocabulary leaves Rime's order alone.
- **Context:** the text before the sentence comes from Rime's commit history, i.e. what Rime itself committed,
  back to the last key it passed through. It does not include the application's surrounding text.
- **Ceiling:** the filter only chooses among sentences the beam produced (oracle@10 above). Lifting it needs
  Project Key's homophone proposals, or the model as Rime's `Grammar` (Plan B, a librime patch).
- **Memory:** the model is about 30 MB, memory-mapped once per process and shared by every session and schema.
