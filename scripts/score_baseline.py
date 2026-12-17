"""Re-score the baseline translations from the saved Colab outputs.

Reads results/baseline/outputs_*.csv (written by notebooks/01_baseline_translation.ipynb),
recomputes chrF++ and BLEU, and adds a "copy" baseline that returns the input
unchanged. Writes results/baseline/baseline_scores.{csv,md}.

Run:  .venv/Scripts/python scripts/score_baseline.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import sacrebleu

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "baseline"  # default; override with --dir results/trained


def score(hyps: list[str], refs: list[str]) -> tuple[float, float]:
    chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score
    bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    return round(chrf, 2), round(bleu, 2)


def tasks(en, bbc, wiki, h_en2pcm, h_bbc2en, h_wiki2en):
    return {
        "en->pcm (vs BBC ref)": score(h_en2pcm, bbc),
        "en->pcm (vs Wiki ref)": score(h_en2pcm, wiki),
        "BBC pcm->en": score(h_bbc2en, en),
        "Wiki pcm->en": score(h_wiki2en, en),
    }


def main() -> None:
    global BASE
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default=str(BASE), help="folder with outputs_*.csv")
    BASE = Path(parser.parse_args().dir)
    if not BASE.is_absolute():
        BASE = ROOT / BASE
    files = sorted(BASE.glob("outputs_*.csv"))
    rows, data = [], None
    for path in files:
        with path.open(encoding="utf-8", newline="") as f:
            recs = list(csv.DictReader(f))
        col = lambda k: [r[k] or "" for r in recs]
        data = (col("en"), col("pcm_bbc"), col("pcm_wiki"))
        model = path.stem.removeprefix("outputs_").replace("__", "/")
        for task, (chrf, bleu) in tasks(*data, col("hyp_en2pcm"), col("hyp_bbc2en"), col("hyp_wiki2en")).items():
            rows.append({"model": model, "task": task, "chrF++": chrf, "BLEU": bleu})

    # Copy baseline: output = input, no translation at all.
    en, bbc, wiki = data
    for task, (chrf, bleu) in tasks(en, bbc, wiki, en, bbc, wiki).items():
        rows.append({"model": "copy input (no translation)", "task": task, "chrF++": chrf, "BLEU": bleu})

    with (BASE / "baseline_scores.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    task_names = list(dict.fromkeys(r["task"] for r in rows))
    models = list(dict.fromkeys(r["model"] for r in rows))
    get = {(r["model"], r["task"]): r["chrF++"] for r in rows}
    lines = ["| Model | " + " | ".join(task_names) + " |", "|---" * (len(task_names) + 1) + "|"]
    for m in models:
        lines.append(f"| {m} | " + " | ".join(f"{get[(m, t)]:.2f}" for t in task_names) + " |")
    table = f"chrF++ on WARRI, {len(en)} sentences (higher is better)\n\n" + "\n".join(lines)
    (BASE / "baseline_scores.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
