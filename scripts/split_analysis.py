"""Split the Pidgin token premium into a length part and a per-word part.

premium = word_ratio * per_word_ratio, where
  word_ratio     = Pidgin words / English words         (translation length)
  per_word_ratio = Pidgin tokens/word / English tokens/word  (spelling and vocabulary)

The two WARRI corpora translate the same English sentences, so the English
side is identical and any gap between BBC and Wiki comes from the Pidgin side.

Run after token_cost.py:  .venv/Scripts/python scripts/split_analysis.py [--variant raw|normalized]
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["raw", "normalized"], default="raw")
    variant = parser.parse_args().variant
    sfx = "" if variant == "raw" else f"_{variant}"

    with (RESULTS / f"token_cost{sfx}.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    out = []
    for r in rows:
        en_words, pcm_words = int(r["en_words"]), int(r["pcm_words"])
        en_tokens, pcm_tokens = int(r["en_tokens"]), int(r["pcm_tokens"])

        premium = pcm_tokens / en_tokens
        word_ratio = pcm_words / en_words
        per_word_ratio = (pcm_tokens / pcm_words) / (en_tokens / en_words)
        assert math.isclose(word_ratio * per_word_ratio, premium, rel_tol=1e-9)

        # Share of the extra cost (in log space, so the two parts add up to 100%).
        log_p = math.log(premium)
        length_share = math.log(word_ratio) / log_p if log_p else float("nan")

        out.append({
            "tokenizer": r["tokenizer"],
            "group": r["group"],
            "corpus": r["corpus"],
            "premium": round(premium, 3),
            "word_ratio": round(word_ratio, 3),
            "per_word_ratio": round(per_word_ratio, 3),
            "length_share_of_premium": round(length_share, 3),
        })

    out_csv = RESULTS / f"token_cost_split{sfx}.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)

    lines = [
        "| Tokenizer | Group | Corpus | Premium | Word ratio | Per-word ratio | Length share |",
        "|---|---|---|---|---|---|---|",
    ]
    for o in sorted(out, key=lambda o: (o["corpus"], o["group"], o["premium"])):
        share = o["length_share_of_premium"]
        share_txt = f"{share:.0%}" if 0 <= share <= 1.5 else "n/a (premium ≈ 1)"
        lines.append(
            f"| {o['tokenizer']} | {o['group']} | {o['corpus']} | {o['premium']:.2f}x "
            f"| {o['word_ratio']:.3f} | {o['per_word_ratio']:.3f} | {share_txt} |"
        )
    table = "\n".join(lines)
    out_md = RESULTS / f"token_cost_split{sfx}.md"
    out_md.write_text(table + "\n", encoding="utf-8")
    print(table)
    print(f"\nWrote {out_csv.relative_to(ROOT)} and {out_md.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
