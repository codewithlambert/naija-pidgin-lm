"""Is model B really better than model A? Paired bootstrap on chrF++.

Resamples the 500 exam sentences with replacement (1000 times, seed 13), scores both
models on the same resample, and reports the 95% interval of the difference B - A.
If the interval excludes 0, the difference is unlikely to be luck.

Usage: python scripts/compare_models.py results/trained/outputs_A.csv results/trained/outputs_B.csv
Writes results/trained/compare_<A>_vs_<B>.md
"""
from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

from sacrebleu.metrics import CHRF

sys.stdout.reconfigure(encoding="utf-8")
TASKS = {  # name: (hypothesis column, reference column)
    "en->pcm (vs BBC ref)": ("hyp_en2pcm", "pcm_bbc"),
    "en->pcm (vs Wiki ref)": ("hyp_en2pcm", "pcm_wiki"),
    "BBC pcm->en": ("hyp_bbc2en", "en"),
    "Wiki pcm->en": ("hyp_wiki2en", "en"),
}
chrf = CHRF(word_order=2)


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sentence_stats(rows: list[dict], hyp: str, ref: str) -> list[list[int]]:
    return chrf._extract_corpus_statistics([r[hyp] for r in rows], [[r[ref] for r in rows]])


def score(stats: list[list[int]], idx: list[int]) -> float:
    total = [sum(stats[i][k] for i in idx) for k in range(len(stats[0]))]
    return chrf._compute_score_from_stats(total).score


def main() -> None:
    a_path, b_path = sys.argv[1:3]
    a, b = load(a_path), load(b_path)
    assert [r["en"] for r in a] == [r["en"] for r in b], "files must cover the same sentences in the same order"
    name = lambda p: Path(p).stem.removeprefix("outputs_")
    rng = random.Random(13)
    samples = [[rng.randrange(len(a)) for _ in a] for _ in range(1000)]
    full = list(range(len(a)))

    lines = [f"Paired bootstrap, chrF++, 1000 resamples of {len(a)} sentences. Difference = {name(b_path)} - {name(a_path)}.", "",
             f"| Task | {name(a_path)} | {name(b_path)} | Difference | 95% interval | Real? |", "|---|---|---|---|---|---|"]
    for task, (hyp, ref) in TASKS.items():
        sa, sb = sentence_stats(a, hyp, ref), sentence_stats(b, hyp, ref)
        diffs = sorted(score(sb, s) - score(sa, s) for s in samples)
        lo, hi = diffs[24], diffs[974]
        d = score(sb, full) - score(sa, full)
        real = "yes" if lo > 0 or hi < 0 else "no (could be luck)"
        lines.append(f"| {task} | {score(sa, full):.2f} | {score(sb, full):.2f} | {d:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {real} |")
    text = "\n".join(lines) + "\n"
    print(text)
    out = Path(a_path).parent / f"compare_{name(a_path)}_vs_{name(b_path)}.md"
    out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
