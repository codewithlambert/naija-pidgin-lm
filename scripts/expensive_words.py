"""Find the Pidgin words a tokenizer splits into the most pieces.

Lists the most expensive words in each WARRI corpus, and compares
spelling pairs (e.g. BBC "people" vs Wiki "pipul") so the cost of
spelling alone can be shown with concrete examples.

Run:  .venv/Scripts/python scripts/expensive_words.py
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

from token_cost import CACHE, CORPORA, RESULTS, load_pairs

TOKENIZER_ID = "unsloth/Llama-3.2-1B"  # Llama 3 tokenizer
TOP_N = 30
MIN_FREQ = 2  # ignore one-off words (names, typos)

# English-like spelling (BBC) -> phonetic spelling (Naija Wikipedia).
SPELLING_PAIRS = [
    ("people", "pipul"),
    ("language", "langwej"),
    ("because", "bikos"),
    ("children", "pikin"),
    ("and", "an"),
    ("well", "wel"),
    ("proverbs", "provab"),
    ("singer", "singa"),
    ("write", "rait"),
    ("use", "yuz"),
    ("person", "pesin"),
    ("America", "Amerika"),
    ("government", "gofment"),
    ("music", "myuzik"),
    ("school", "skul"),
    ("first", "fest"),
]


def clean(word: str) -> str:
    return word.strip(".,;:!?()[]\"'“”‘’-").lower()


def main() -> None:
    tok = AutoTokenizer.from_pretrained(TOKENIZER_ID, cache_dir=str(CACHE))

    def n_tokens(word: str) -> int:
        # Leading space: inside a sentence most words follow a space, and
        # byte-level tokenizers encode " word" differently from "word".
        return len(tok.encode(" " + word, add_special_tokens=False))

    def pieces(word: str) -> str:
        return " | ".join(tok.tokenize(" " + word))

    rows = []
    for corpus, path in CORPORA.items():
        freq = Counter(clean(w) for _, pcm in load_pairs(path) for w in pcm.split())
        freq.pop("", None)
        scored = [(w, n_tokens(w), c) for w, c in freq.items() if c >= MIN_FREQ]
        scored.sort(key=lambda x: (-x[1], -x[2]))

        print(f"\n== {corpus}: top {TOP_N} words by token count (seen >= {MIN_FREQ} times) ==")
        for w, n, c in scored[:TOP_N]:
            print(f"{n:>2} tokens  x{c:<3} {w:<20} {pieces(w)}")
            rows.append({"corpus": corpus, "word": w, "tokens": n, "count": c, "pieces": pieces(w)})

    with (RESULTS / "expensive_words.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Spelling pairs: only keep pairs where both spellings actually occur.
    words_by_corpus = {
        c: Counter(clean(w) for _, pcm in load_pairs(p) for w in pcm.split())
        for c, p in CORPORA.items()
    }
    print("\n== Same word, two spellings (Llama 3 tokens) ==")
    lines = ["| English-like spelling | Tokens | Phonetic spelling | Tokens | Seen (BBC / Wiki) |", "|---|---|---|---|---|"]
    for eng_like, phonetic in SPELLING_PAIRS:
        a, b = eng_like.lower(), phonetic.lower()
        seen_a, seen_b = words_by_corpus["bbc"][a], words_by_corpus["wiki"][b]
        if not (seen_a and seen_b):
            continue
        row = f"| {eng_like} | {n_tokens(eng_like)} | {phonetic} | {n_tokens(phonetic)} | {seen_a} / {seen_b} |"
        lines.append(row)
        print(f"{eng_like:<12} {n_tokens(eng_like)}  ->  {phonetic:<10} {n_tokens(phonetic)}   ({pieces(phonetic)})")
    (RESULTS / "spelling_pairs.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nWrote results/expensive_words.csv and results/spelling_pairs.md")


if __name__ == "__main__":
    main()
