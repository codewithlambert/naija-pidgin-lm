"""Add Naija Wikipedia (Pidgin-only text) to the open dataset.

Source: wikimedia/wikipedia, config 20231101.pcm, CC BY-SA (pinned revision below).
Monolingual: there is no English side, so it is for language modelling (e.g. the
tiny GPT notebooks), not translation pairs.

Cleaning, line by line:
  - remove editor leftovers ("Italic text", "Bold text", "Link title" ...)
  - drop lines under 4 words
  - drop lines that read as English: no Pidgin marker word and many English-only
    function words
  - drop any line sharing an 8-word run with the WARRI exam (its Wiki test set
    comes from Naija Wikipedia), so the dataset stays safe for evaluation work

Writes data/open/wiki_pcm.jsonl and adds an entry to data/open/manifest.json.
"""
from __future__ import annotations

import json
import re
import sys
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_training_data import grams, sha256, words  # noqa: E402
from token_cost import CORPORA, load_pairs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "open"
REV = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
URL = f"https://huggingface.co/datasets/wikimedia/wikipedia/resolve/{REV}/20231101.pcm/train-00000-of-00001.parquet"

EDITOR_JUNK = re.compile(r"\b(Italic text|Bold text|Link title|Heading text|Insert non-formatted text here)\b")
PIDGIN = {"na", "dey", "wey", "di", "dem", "im", "don", "fit", "bin", "bi", "sey", "dis", "dat", "wen",
          "pipul", "pipo", "una", "wetin", "an", "for", "kom", "go", "wan", "wit", "tok", "sabi"}
ENGLISH_ONLY = {"the", "is", "was", "are", "were", "which", "this", "that", "has", "have", "been", "its",
                "their", "who", "with", "from", "by", "also", "it"}


def english_like(ws: list[str]) -> bool:
    p = sum(w in PIDGIN for w in ws)
    e = sum(w in ENGLISH_ONLY for w in ws)
    return e >= 2 and e > p


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    raw = RAW / "wiki_pcm.parquet"
    if not raw.exists():
        print("downloading", URL)
        urllib.request.urlretrieve(URL, raw)

    exam = set()
    for path in CORPORA.values():
        for en, pcm in load_pairs(path):
            exam |= grams(words(en)) | grams(words(pcm))

    stats = {"articles": 0, "lines": 0, "short": 0, "english_like": 0, "exam_overlap": 0, "kept_lines": 0}
    out = []
    for art in pq.read_table(raw).to_pylist():
        stats["articles"] += 1
        kept = []
        for line in art["text"].splitlines():
            line = re.sub(r"\s+", " ", EDITOR_JUNK.sub("", line)).strip()
            if not line:
                continue
            stats["lines"] += 1
            ws = words(line)
            if len(ws) < 4:
                stats["short"] += 1
            elif english_like(ws):
                stats["english_like"] += 1
            elif grams(ws) & exam:
                stats["exam_overlap"] += 1
            else:
                kept.append(line)
        if kept:
            stats["kept_lines"] += len(kept)
            out.append({"id": f"wiki-{art['id']}", "title": art["title"], "url": art["url"],
                        "text": "\n".join(kept), "source": "naija-wikipedia", "license": "CC-BY-SA-4.0"})

    stats["kept_articles"] = len(out)
    stats["kept_letters"] = sum(len(r["text"]) for r in out)
    with (OUT / "wiki_pcm.jsonl").open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest_path = OUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sources"]["naija-wikipedia"] = {"repo": "wikimedia/wikipedia", "config": "20231101.pcm",
                                              "revision": REV, "license": "CC-BY-SA-4.0",
                                              "note": "Pidgin only (no English side), for language modelling"}
    manifest.setdefault("cleaning_monolingual", {})["naija-wikipedia"] = stats
    manifest["wiki_articles"] = len(out)
    manifest.setdefault("files_sha256", {})["wiki_pcm.jsonl"] = sha256(OUT / "wiki_pcm.jsonl")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
