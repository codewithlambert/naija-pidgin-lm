"""How often is a Pidgin -> English output still Pidgin?

chrF++ gives credit for shared letters, so a model can raise its score while leaving
Pidgin words untranslated. For each outputs_*.csv this counts, per direction:
  leftover   output has at least two common Pidgin words
  unchanged  output is the input again (case and punctuation ignored)

The same check runs on the human English references. Those are all real English, so
whatever it flags there is its false-alarm rate. It is a word list, not a language
identifier: it misses leftovers that use other words.

Writes leftover_pidgin.{csv,md} next to the outputs.

Run:  .venv/Scripts/python scripts/leftover_pidgin.py --dir results/trained
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Words that are common in Pidgin and rare in English, in both spellings.
PIDGIN = set(
    "dey wey dem na im pipul pipo sabi wetin una wel tek yuz di dis dat naija "
    "pesin bikos dia fo dansa".split()
)
TASKS = {"BBC pcm->en": ("hyp_bbc2en", "pcm_bbc"), "Wiki pcm->en": ("hyp_wiki2en", "pcm_wiki")}


def words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (s or "").lower())


def is_leftover(s: str) -> bool:
    return sum(w in PIDGIN for w in words(s)) >= 2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="results/trained", help="folder with outputs_*.csv")
    base = ROOT / parser.parse_args().dir

    rows, refs = [], []
    for path in sorted(base.glob("outputs_*.csv")):
        with path.open(encoding="utf-8", newline="") as f:
            recs = list(csv.DictReader(f))
        refs = [r["en"] for r in recs]
        row = {"model": path.stem.removeprefix("outputs_").replace("__", "/"), "n": len(recs)}
        for task, (hyp, src) in TASKS.items():
            row[f"{task} leftover"] = sum(is_leftover(r[hyp]) for r in recs)
            row[f"{task} unchanged"] = sum(words(r[hyp]) == words(r[src]) for r in recs)
        rows.append(row)
    if not rows:
        raise SystemExit(f"no outputs_*.csv in {base}")

    with (base / "leftover_pidgin.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    cols = list(rows[0])[2:]
    lines = ["| Model | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    lines += [f"| {r['model']} | " + " | ".join(f"{r[c]}/{r['n']}" for c in cols) + " |" for r in rows]
    false_alarms = sum(is_leftover(s) for s in refs)
    text = "\n".join(lines) + f"\n\nFalse alarms: {false_alarms}/{len(refs)} human English references are flagged.\n"
    (base / "leftover_pidgin.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
