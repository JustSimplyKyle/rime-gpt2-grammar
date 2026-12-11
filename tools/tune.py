#!/usr/bin/env python3
"""Measure and tune pk_rerank offline from pk-replay's JSONL.

    python3 tools/tune.py out/fair.jsonl [--weights 0,1,2,3] [--margins 0,0.05] [--gaps 0,3]

For each row it rebuilds Rime's own order (the "pk i=" index in each sentence's comment) and simulates
rime/lua/pk_rerank.lua for every (weight, margin, skip_gap), reporting whole-sentence accuracy:
  baseline  Rime's first candidate (octagram only)
  oracle@N  the sentence is among the sentence candidates Rime gave (the reranker's ceiling)
  rerank    what the filter would put first
and, when the rows were timed with --keys, per-key latency with reranking off and on.
"""
import argparse
import json
import re
import statistics
from collections import defaultdict

PK = re.compile(r"pk i=(\d+) rime=(\S+) lm=(\S+)")


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            sentences, slots = [], []
            for k, (text, comment) in enumerate(row["menu"]):
                m = PK.match(comment)
                if m:
                    lm = None if m.group(3) == "-" else float(m.group(3))
                    sentences.append((int(m.group(1)), float(m.group(2)), lm, text))
                    slots.append(k)
            sentences.sort()  # Rime's order
            row["sentences"] = sentences
            # The filter reorders sentences among the menu slots they hold; what comes first is the first
            # slot's candidate, or a sentence when the first slot is one of theirs.
            row["first_is_sentence"] = bool(slots) and slots[0] == 0
            row["set"] = row["file"].rsplit("/", 1)[-1].removesuffix(".tsv")
            rows.append(row)
    return rows


def first(row, weight, margin, gap):
    s = row["sentences"]
    if not row["first_is_sentence"]:  # no sentence, or another candidate (a phrase covering the input) leads
        return row["menu"][0][0] if row["menu"] else ""
    if len(s) == 1 or any(lm is None for _, _, lm, _ in s):
        return s[0][3]
    if gap > 0 and s[0][1] - s[1][1] >= gap:
        return s[0][3]
    fused = [r + weight * lm for _, r, lm, _ in s]
    best = max(range(len(s)), key=lambda i: (fused[i], -i))
    if best != 0 and fused[best] - fused[0] < margin:
        best = 0
    return s[best][3]


def floats(text):
    return [float(x) for x in text.split(",")]


def percentile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q / 100 * (len(values) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--weights", default="0.5,1,1.5,2,3,4,6")
    ap.add_argument("--margins", default="0,0.05,0.5,1")
    ap.add_argument("--gaps", default="0,2,3,5")
    ap.add_argument("--top", type=int, default=12, help="settings to list")
    args = ap.parse_args()
    rows = load(args.jsonl)
    sets = sorted({r["set"] for r in rows})

    def score(pick):
        hits = defaultdict(int)
        for r in rows:
            ok = pick(r) == r["sentence"]
            hits["all"] += ok
            hits[r["set"]] += ok
        return hits

    counts = {k: sum(1 for r in rows if k == "all" or r["set"] == k) for k in ["all", *sets]}

    def line(name, hits):
        parts = [f"{name:<34}"]
        for k in ["all", *sets]:
            parts.append(f"{k}: {hits[k]:4d}/{counts[k]:<4d} {100 * hits[k] / max(1, counts[k]):5.1f}%")
        return "  ".join(parts)

    print(line("baseline (octagram)", score(lambda r: first(r, 0, 0, 0))))
    oracle = defaultdict(int)
    for r in rows:
        ok = any(t == r["sentence"] for *_, t in r["sentences"]) or bool(r["menu"] and r["menu"][0][0] == r["sentence"])
        oracle["all"] += ok
        oracle[r["set"]] += ok
    print(line(f"oracle@{max(len(r['sentences']) for r in rows)}", oracle))
    no_sentence = sum(1 for r in rows if not r["first_is_sentence"])
    print(f"rows where no sentence comes first (a phrase covered the input, or no sentence): {no_sentence}")
    print()

    results = []
    for w in map(float, args.weights.split(",")):
        for m in map(float, args.margins.split(",")):
            for g in map(float, args.gaps.split(",")):
                results.append(((w, m, g), score(lambda r: first(r, w, m, g))))
    results.sort(key=lambda x: -x[1]["all"])
    for (w, m, g), hits in results[: args.top]:
        print(line(f"rerank w={w:g} margin={m:g} skip_gap={g:g}", hits))

    timed = [r for r in rows if "keys_on_ms" in r]
    if timed:
        off = [t for r in timed for t in r["keys_off_ms"]]
        on = [t for r in timed for t in r["keys_on_ms"]]
        print()
        for name, v in (("per key, rerank off", off), ("per key, rerank on", on)):
            print(f"{name:<22} P50 {percentile(v, 50):6.2f} ms  P95 {percentile(v, 95):6.2f} ms  max {max(v):7.2f} ms  (n={len(v)})")
        extra = [b - a for r in timed for a, b in zip(r["keys_off_ms"], r["keys_on_ms"])]
        print(f"{'added by rerank':<22} P50 {percentile(extra, 50):6.2f} ms  P95 {percentile(extra, 95):6.2f} ms  mean {statistics.mean(extra):.2f} ms")


if __name__ == "__main__":
    main()
