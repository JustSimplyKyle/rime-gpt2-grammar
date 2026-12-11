# rime-pk-rerank tasks; `just` lists them.
#
# Variables, set before the recipe: just schema=bopomofo format=bopomofo compare ㄨㄛˇ ㄒㄧㄝˇ ...
#   schema  Rime schema to drive (chasew, luna_pinyin, terra_pinyin, bopomofo, …)
#   format  how its speller takes bopomofo: chasew-fuzzy (short chord forms, as typed), chasew (full spelling),
#           bopomofo (Dachen keys), pinyin, terra. compare also takes the schema's raw input (uo32S_41lo12…)
#   before  text written before the input, the model's left context
#   top     sentences listed by compare

set shell := ["bash", "-euo", "pipefail", "-c"]

schema := "chasew"
format := "chasew-fuzzy"
before := ""
top := "5"
chasew := env("CHASEW_DIR", home_directory() / "black-don-os/modules/core/chasew")

# chasew is not in nixpkgs' rime-data: its sources come from black-don-os.
data := if schema == "chasew" { "--data " + quote(chasew) } else { "" }
# nix only sees files git tracks; the jj snapshot puts new ones in git's index.
snapshot := "jj st >/dev/null"
quiet := "grep -v -e 'Git tree' -e 'custom_phrase' >&2"

[private]
default:
    @just --list --unsorted

# Rime alone vs with pk_rerank for bopomofo you type (this repo's filter), e.g. just compare ㄨㄛˇ ㄒㄧㄝˇ ㄌㄜ˙
compare +zhuyin:
    @{{ snapshot }}
    @printf '%s\t%s\n' {{ quote(zhuyin) }} {{ quote(before) }} \
      | nix run .#replay -- --schema {{ schema }} --format {{ format }} {{ data }} --compare --top {{ top }} 2> >({{ quiet }})

# The same for a file of bopomofo lines (optionally TAB, then the text before)
compare-file file:
    @{{ snapshot }}
    @nix run .#replay -- --schema {{ schema }} --format {{ format }} {{ data }} --compare --top {{ top }} \
      < {{ quote(file) }} 2> >({{ quiet }})

# compare on the setup fcitx5 runs now: its installed Rime data and filter, and a copy of your learned user dictionary
compare-live +zhuyin:
    #!/usr/bin/env bash
    set -euo pipefail
    pid=$(pgrep -n fcitx5) || { echo "fcitx5 is not running" >&2; exit 1; }
    rime=$(grep -o '/nix/store/[a-z0-9]*-fcitx5-rime-[0-9.]*' "/proc/$pid/maps" | sort -u | head -1)
    [ -n "$rime" ] || { echo "fcitx5 has no fcitx5-rime loaded" >&2; exit 1; }
    work=$(mktemp -d)
    trap 'rm -rf "$work"' EXIT
    # A copy: the running fcitx5 holds the user dictionary's lock.
    cp -r "$HOME/.local/share/fcitx5/rime" "$work/user"
    chmod -R u+w "$work/user"
    {{ snapshot }}
    replay=$(nix build --no-link --print-out-paths .#pksentence 2> >({{ quiet }}))/bin/pk-replay
    echo "live data: $rime/share/rime-data" >&2
    printf '%s\t%s\n' {{ quote(zhuyin) }} {{ quote(before) }} \
      | "$replay" --shared "$rime/share/rime-data" --user "$work/user" --schema {{ schema }} --format {{ format }} \
          --compare --top {{ top }}

# What the model alone makes of sentences you write out, e.g. just score 我寫了程式 我寫了城市
[positional-arguments]
score +sentences:
    @{{ snapshot }}
    @model=$(nix build --no-link --print-out-paths .#rime-data 2> >({{ quiet }}))/share/rime-data/pk/sentence.bin; \
      printf '%s\n' "$@" | nix run .#pkscore -- "$model" {{ quote(before) }} 2> >({{ quiet }})

# Replay a test set through the schema into out/, then tune. set=dev to tune; set=fair only to report chosen settings
replay set="dev" *args:
    @{{ snapshot }}
    @mkdir -p out
    @nix run .#replay -- --schema {{ schema }} --format {{ format }} {{ data }} --set {{ set }} {{ args }} \
      > out/{{ schema }}-{{ set }}.jsonl 2> >({{ quiet }})
    @python3 tools/tune.py out/{{ schema }}-{{ set }}.jsonl

# Accuracy for a range of settings, from a replay's JSONL
tune file *args:
    @python3 tools/tune.py {{ quote(file) }} {{ args }}

# Per-key latency with and without pk_rerank (300 dev sentences, a composition per syllable)
bench limit="300":
    @{{ snapshot }}
    @mkdir -p out
    @nix run .#replay -- --schema {{ schema }} --format {{ format }} {{ data }} --set dev --keys --limit {{ limit }} \
      > out/{{ schema }}-bench.jsonl 2> >({{ quiet }})
    @python3 tools/tune.py out/{{ schema }}-bench.jsonl --weights 8 --margins 0 --gaps 0 --top 0 | tail -3

# Dev-set accuracy at the default settings for chasew, bopomofo, terra_pinyin and luna_pinyin, side by side
eval-all:
    @{{ snapshot }}
    @mkdir -p out
    @just schema=chasew format=chasew-fuzzy _eval & just schema=bopomofo format=bopomofo _eval & \
      just schema=terra_pinyin format=terra _eval & just schema=luna_pinyin format=pinyin _eval & wait
    @for s in chasew bopomofo terra_pinyin luna_pinyin; do \
      echo "== $s"; python3 tools/tune.py out/$s-dev.jsonl --weights 8 --margins 0 --gaps 0 --top 1 \
        | grep -E 'baseline|oracle|rerank' | cut -c1-58; done

[private]
_eval:
    @nix run .#replay -- --schema {{ schema }} --format {{ format }} {{ data }} --set dev \
      > out/{{ schema }}-dev.jsonl 2>/dev/null

# Build the Rime data package (filter, Lua module, model, pk_rerank.yaml) into ./result
build:
    @{{ snapshot }}
    @nix build .#rime-data

# Build the native code with CMake in the dev shell, into ./build
cmake:
    @nix develop -c bash -c 'cmake -B build && cmake --build build -j'

# nix flake check
check:
    @{{ snapshot }}
    @nix flake check

# Format flake.nix
fmt:
    @nix fmt flake.nix

# Ask fcitx5 to reload its Rime addon, which redeploys Rime (after a system rebuild or a .custom.yaml change)
redeploy:
    @busctl --user call org.fcitx.Fcitx5 /controller org.fcitx.Fcitx.Controller1 ReloadAddonConfig s rime

# Remove build output, replay output and result links
clean:
    @rm -rf build out result result-*
