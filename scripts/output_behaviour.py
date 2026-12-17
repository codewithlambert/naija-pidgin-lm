"""Describe what the baseline models actually wrote for English -> Pidgin.

For each results/baseline/outputs_*.csv, counts:
  identical     output equals the English source (case and punctuation ignored)
  near_copy     not identical, but >= 80% word overlap (Jaccard) with the source
  repeat_loop   >= 12 words where one word makes up half or more (degenerate loop)
  pidgin_marker output contains at least one common Pidgin function word

The marker list is a rough signal, not a language identifier: English rarely
uses these words, but "na", "im", "don" and "dem" can appear in names.

Run:  .venv/Scripts/python scripts/output_behaviour.py
"""

from __future__ import annotations

import argparse
import collections
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "baseline"  # default; override with --dir results/trained
MARKERS = re.compile(r"\b(dey|wey|na|sabi|pipo|pipul|bikos|im|don|una|wetin|dem)\b")


def words(s: str) -> list[str]:
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).split()


def is_loop(s: str) -> bool:
    w = s.split()
    return len(w) >= 12 and collections.Counter(w).most_common(1)[0][1] >= 0.5 * len(w)


def main() -> None:
    global BASE
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default=str(BASE), help="folder with outputs_*.csv")
    BASE = Path(parser.parse_args().dir)
    if not BASE.is_absolute():
        BASE = ROOT / BASE
    rows = []
    for path in sorted(BASE.glob("outputs_*.csv")):
        with path.open(encoding="utf-8", newline="") as f:
            recs = list(csv.DictReader(f))
        identical = near = loops = pidgin = 0
        for r in recs:
            src, hyp = words(r["en"]), words(r["hyp_en2pcm"] or "")
            if src == hyp:
                identical += 1
            elif hyp:
                a, b = set(src), set(hyp)
                if len(a & b) / max(len(a | b), 1) >= 0.8:
                    near += 1
            loops += is_loop(r["hyp_en2pcm"] or "")
            pidgin += bool(MARKERS.search((r["hyp_en2pcm"] or "").lower()))
        rows.append({
            "model": path.stem.removeprefix("outputs_").replace("__", "/"),
            "n": len(recs), "identical": identical, "near_copy": near,
            "repeat_loop": loops, "pidgin_marker": pidgin,
        })

    with (BASE / "output_behaviour.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [
        "| Model | Identical to English | Near-copy | Repeat loop | Has a Pidgin marker word |",
        "|---|---|---|---|---|",
    ] + [
        f"| {r['model']} | {r['identical']}/{r['n']} | {r['near_copy']} | {r['repeat_loop']} | {r['pidgin_marker']} |"
        for r in rows
    ]
    table = "\n".join(lines)
    (BASE / "output_behaviour.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
