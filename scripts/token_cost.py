"""Measure the tokenization cost of Nigerian Pidgin relative to English.

Uses the WARRI parallel test sets (same English sentences, two Pidgin
spellings: BBC Pidgin and Naija Wikipedia), so any difference in token
count comes from the language and its spelling, not the content.

Metrics per tokenizer and corpus:
  fertility  = tokens / whitespace words
  premium    = total Pidgin tokens / total English tokens on the same sentences
  premium_ci = 95% bootstrap interval over sentences

Variants:
  raw         the WARRI text exactly as released (default)
  normalized  a space restored after sentence-final full stops that are
              glued to the next sentence ("Stet.Na" -> "Stet. Na"), on both
              the English and the Pidgin side. Abbreviations are left alone.

Run:  .venv/Scripts/python scripts/token_cost.py [--variant raw|normalized]
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "warri"
RESULTS = ROOT / "results"
CACHE = ROOT / ".hf-cache"

CORPORA = {
    "bbc": DATA / "bbc_en_pcm.tsv",    # BBC Pidgin: English-like spelling
    "wiki": DATA / "wiki_en_pcm.tsv",  # Naija Wikipedia: phonetic spelling
}

# (label, kind, id). Only ungated repos, so no Hugging Face login is needed.
TOKENIZERS = [
    ("GPT-4 (cl100k)", "tiktoken", "cl100k_base"),
    ("GPT-4o / o-series (o200k)", "tiktoken", "o200k_base"),
    ("Llama 3", "hf", "unsloth/Llama-3.2-1B"),
    ("Gemma 3", "hf", "unsloth/gemma-3-1b-it"),
    ("Qwen 3", "hf", "Qwen/Qwen3-0.6B"),
    ("Mistral Tekken", "hf", "unsloth/Mistral-Nemo-Instruct-2407"),
    ("DeepSeek V3", "hf", "deepseek-ai/DeepSeek-V3"),
    ("BLOOM", "hf", "bigscience/bloom-560m"),
    ("Phi-3.5 (Llama 2 vocab)", "hf", "microsoft/Phi-3.5-mini-instruct"),
    ("AfroXLMR", "hf", "Davlan/afro-xlmr-base"),
    ("AfriBERTa (trained on Pidgin)", "hf", "castorini/afriberta_large"),
]

BOOTSTRAP = 1000
SEED = 13


# A full stop after a lowercase letter, digit, quote or bracket, directly
# followed by a capital that starts a word ("Stet.Na", "1990.E dey").
# Initials and degrees (A.A, G.B., Ph.D, B.sc) do not match.
GLUED_SENTENCE = re.compile(r'(?<=[a-z0-9"\)])\.(?=[A-Z](?:[a-z]|\s))')


def normalize(text: str) -> str:
    return GLUED_SENTENCE.sub(". ", text)


def load_pairs(path: Path, variant: str = "raw") -> list[tuple[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    pairs = [(r["en"].strip(), r["pcm"].strip()) for r in rows]
    if variant == "normalized":
        pairs = [(normalize(en), normalize(pcm)) for en, pcm in pairs]
    return [(en, pcm) for en, pcm in pairs if en and pcm]


def suffix(variant: str) -> str:
    return "" if variant == "raw" else f"_{variant}"


def make_counter(kind: str, ident: str):
    if kind == "tiktoken":
        import tiktoken

        enc = tiktoken.get_encoding(ident)
        return lambda text: len(enc.encode(text))
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(ident, cache_dir=str(CACHE))
    return lambda text: len(tok.encode(text, add_special_tokens=False))


def words(text: str) -> int:
    return len(text.split())


def bootstrap_ci(en_counts: list[int], pcm_counts: list[int]) -> tuple[float, float]:
    rng = random.Random(SEED)
    n = len(en_counts)
    ratios = []
    for _ in range(BOOTSTRAP):
        idx = [rng.randrange(n) for _ in range(n)]
        ratios.append(sum(pcm_counts[i] for i in idx) / sum(en_counts[i] for i in idx))
    ratios.sort()
    return ratios[int(0.025 * BOOTSTRAP)], ratios[int(0.975 * BOOTSTRAP) - 1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["raw", "normalized"], default="raw")
    variant = parser.parse_args().variant
    sfx = suffix(variant)

    RESULTS.mkdir(exist_ok=True)
    corpora = {name: load_pairs(path, variant) for name, path in CORPORA.items()}
    print(f"variant: {variant}")
    for name, pairs in corpora.items():
        print(f"{name}: {len(pairs)} sentence pairs")

    shared_en = {en for en, _ in corpora["bbc"]} & {en for en, _ in corpora["wiki"]}
    print(f"English sentences shared by both corpora: {len(shared_en)}")

    rows = []
    for label, kind, ident in TOKENIZERS:
        try:
            count = make_counter(kind, ident)
        except Exception as exc:  # gated, removed or offline: skip, keep going
            print(f"SKIP {label} ({ident}): {type(exc).__name__}: {str(exc)[:120]}")
            continue
        for name, pairs in corpora.items():
            en_tok = [count(en) for en, _ in pairs]
            pcm_tok = [count(pcm) for _, pcm in pairs]
            en_words = sum(words(en) for en, _ in pairs)
            pcm_words = sum(words(pcm) for _, pcm in pairs)
            lo, hi = bootstrap_ci(en_tok, pcm_tok)
            rows.append({
                "tokenizer": label,
                "id": ident,
                "group": "encoder" if ident in ("Davlan/afro-xlmr-base", "castorini/afriberta_large") else "LLM",
                "corpus": name,
                "en_words": en_words,
                "pcm_words": pcm_words,
                "en_fertility": round(sum(en_tok) / en_words, 3),
                "pcm_fertility": round(sum(pcm_tok) / pcm_words, 3),
                "premium": round(sum(pcm_tok) / sum(en_tok), 3),
                "premium_ci_low": round(lo, 3),
                "premium_ci_high": round(hi, 3),
                "en_tokens": sum(en_tok),
                "pcm_tokens": sum(pcm_tok),
            })
        print(f"done {label}")

    out_csv = RESULTS / f"token_cost{sfx}.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    by_tok: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_tok.setdefault(r["tokenizer"], {})[r["corpus"]] = r
    ordered = sorted(by_tok.items(), key=lambda kv: kv[1]["wiki"]["premium"])

    lines = [
        "| Tokenizer | Pidgin premium, BBC spelling | Pidgin premium, Naija Wikipedia spelling | Pidgin tokens/word (Wiki) |",
        "|---|---|---|---|",
    ]
    for label, c in ordered:
        b, w = c["bbc"], c["wiki"]
        lines.append(
            f"| {label} | {b['premium']:.2f}x ({b['premium_ci_low']:.2f}–{b['premium_ci_high']:.2f}) "
            f"| {w['premium']:.2f}x ({w['premium_ci_low']:.2f}–{w['premium_ci_high']:.2f}) "
            f"| {w['pcm_fertility']:.2f} |"
        )
    table = "\n".join(lines)
    out_md = RESULTS / f"token_cost_table{sfx}.md"
    out_md.write_text(table + "\n", encoding="utf-8")
    print("\n" + table)
    print(f"\nWrote {out_csv.relative_to(ROOT)} and {out_md.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
