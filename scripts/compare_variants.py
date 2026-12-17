"""Show how much the full-stop spacing fix changes the results.

Reads results/token_cost.csv (raw) and results/token_cost_normalized.csv,
and reports, per tokenizer and corpus, the premium before and after and
the difference. Also counts how many fixes the normalizer made.

Run after both variants of token_cost.py:
  .venv/Scripts/python scripts/compare_variants.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from token_cost import CORPORA, GLUED_SENTENCE, RESULTS  # noqa: E402


def read(name: str) -> dict[tuple[str, str], dict]:
    with (RESULTS / name).open(encoding="utf-8") as f:
        return {(r["tokenizer"], r["corpus"]): r for r in csv.DictReader(f)}


def main() -> None:
    print("Fixes made by the normalizer (glued sentence boundaries):")
    for corpus, path in CORPORA.items():
        with path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
        en = sum(len(GLUED_SENTENCE.findall(r["en"])) for r in rows)
        pcm = sum(len(GLUED_SENTENCE.findall(r["pcm"])) for r in rows)
        print(f"  {corpus}: English {en}, Pidgin {pcm}")

    raw, norm = read("token_cost.csv"), read("token_cost_normalized.csv")
    lines = [
        "| Tokenizer | Corpus | Premium (raw) | Premium (normalized) | Change |",
        "|---|---|---|---|---|",
    ]
    out = []
    for key in sorted(raw, key=lambda k: (k[1], k[0])):
        r, n = raw[key], norm[key]
        pr, pn = float(r["premium"]), float(n["premium"])
        out.append({"tokenizer": key[0], "corpus": key[1], "premium_raw": pr,
                    "premium_normalized": pn, "change": round(pn - pr, 3)})
        lines.append(f"| {key[0]} | {key[1]} | {pr:.3f}x | {pn:.3f}x | {pn - pr:+.3f} |")

    with (RESULTS / "variant_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    table = "\n".join(lines)
    (RESULTS / "variant_comparison.md").write_text(table + "\n", encoding="utf-8")
    print("\n" + table)
    print("\nWrote results/variant_comparison.csv and results/variant_comparison.md")


if __name__ == "__main__":
    main()
