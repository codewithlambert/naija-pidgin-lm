"""Build the training file for teaching a small model to translate into Pidgin.

Sources (downloaded, never committed):
  bbc  Tommy0201/pidgin-to-english   BBC Pidgin news with an English side that
       looks machine-translated. No licence stated: research use only; do not
       publish a model trained on it.
  bio  coderGit/Eng-PidginBioData     2,300 human-translated biology sentences,
       CC-BY-4.0.

Cleaning:
  - strip whitespace, drop empty rows, keep 3-80 words per side
  - drop rows where the Pidgin equals the English (nothing to learn)
  - drop any row sharing an 8-word run with the WARRI exam (either language)
  - drop duplicate Pidgin sentences

Directions:
  bbc  English -> Pidgin only, because its English side is unreliable as a target
  bio  both directions (human translations)

Output (in data/train/, git-ignored): train.jsonl, dev.jsonl and manifest.json
with row counts, source revisions and file hashes. Each line is a chat:
  {"messages": [{"role": "user", ...}, {"role": "assistant", ...}],
   "source": "bbc"|"bio", "direction": "en2pcm"|"pcm2en"}
The prompts are the same as in notebooks/01_baseline_translation.ipynb.

Run:  .venv/Scripts/python scripts/build_training_data.py [--bbc-rows 20000]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from token_cost import CORPORA, load_pairs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "train"

SOURCES = {
    "bbc": ("Tommy0201/pidgin-to-english", "eda81543b5625e9dbd15c74aa2605f5bdb95dd31", "pidgin", "english"),
    "bio": ("coderGit/Eng-PidginBioData", "658bc8d943650721a4ad9689e7e5650b9f3df1ba", "pcm", "en"),
}

PROMPTS = {
    "en2pcm": "Translate this English sentence into Nigerian Pidgin. Reply with the translation only.\n\n{src}",
    "pcm2en": "Translate this Nigerian Pidgin sentence into English. Reply with the translation only.\n\n{src}",
}

SEED = 13
DEV_SIZE = 500
NGRAM = 8


def words(s: str) -> list[str]:
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()


def grams(w: list[str]) -> set[tuple[str, ...]]:
    return {tuple(w[i:i + NGRAM]) for i in range(len(w) - NGRAM + 1)}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(name: str) -> Path:
    repo, _, _, _ = SOURCES[name]
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / f"{name}.parquet"
    if not path.exists():
        url = f"https://huggingface.co/api/datasets/{repo}/parquet/default/train/0.parquet"
        print(f"downloading {repo} ...")
        urllib.request.urlretrieve(url, path)
    return path


def clean(name: str, exam: set) -> tuple[list[tuple[str, str]], dict]:
    _, _, pcm_col, en_col = SOURCES[name]
    rows = pq.read_table(download(name)).to_pylist()
    stats = {"raw": len(rows), "empty_or_length": 0, "copy": 0, "exam_overlap": 0, "duplicate": 0}
    seen, kept = set(), []
    for r in rows:
        pcm, en = (r.get(pcm_col) or "").strip(), (r.get(en_col) or "").strip()
        wp, we = words(pcm), words(en)
        if not (3 <= len(wp) <= 80 and 3 <= len(we) <= 80):
            stats["empty_or_length"] += 1
            continue
        if wp == we:
            stats["copy"] += 1
            continue
        if (grams(wp) | grams(we)) & exam:
            stats["exam_overlap"] += 1
            continue
        key = " ".join(wp)
        if key in seen:
            stats["duplicate"] += 1
            continue
        seen.add(key)
        kept.append((en, pcm))
    stats["kept"] = len(kept)
    return kept, stats


def example(src: str, tgt: str, direction: str, source: str) -> dict:
    return {
        "messages": [
            {"role": "user", "content": PROMPTS[direction].format(src=src)},
            {"role": "assistant", "content": tgt},
        ],
        "source": source,
        "direction": direction,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bbc-rows", type=int, default=20000,
                        help="BBC pairs to keep for training (Colab-sized); 0 = all")
    args = parser.parse_args()
    rng = random.Random(SEED)

    exam = set()
    for path in CORPORA.values():
        for en, pcm in load_pairs(path):
            exam |= grams(words(en)) | grams(words(pcm))

    bbc, bbc_stats = clean("bbc", exam)
    bio, bio_stats = clean("bio", exam)
    rng.shuffle(bbc)
    rng.shuffle(bio)

    # Dev set: held-out pairs from both sources, English -> Pidgin.
    dev_bbc, bbc = bbc[: DEV_SIZE - 100], bbc[DEV_SIZE - 100:]
    dev_bio, bio = bio[:100], bio[100:]
    if args.bbc_rows:
        bbc = bbc[: args.bbc_rows]

    train = [example(en, pcm, "en2pcm", "bbc") for en, pcm in bbc]
    for en, pcm in bio:
        train.append(example(en, pcm, "en2pcm", "bio"))
        train.append(example(pcm, en, "pcm2en", "bio"))
    rng.shuffle(train)
    dev = [example(en, pcm, "en2pcm", "bbc") for en, pcm in dev_bbc] + \
          [example(en, pcm, "en2pcm", "bio") for en, pcm in dev_bio]

    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in (("train", train), ("dev", dev)):
        with (OUT / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for ex in data:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    manifest = {
        "seed": SEED,
        "bbc_rows_requested": args.bbc_rows,
        "sources": {
            name: {"repo": SOURCES[name][0], "revision": SOURCES[name][1],
                   "parquet_sha256": sha256(RAW / f"{name}.parquet"), "cleaning": stats}
            for name, stats in (("bbc", bbc_stats), ("bio", bio_stats))
        },
        "train_examples": len(train),
        "train_by_source_direction": {
            k: sum(1 for e in train if f"{e['source']}/{e['direction']}" == k)
            for k in sorted({f"{e['source']}/{e['direction']}" for e in train})
        },
        "dev_examples": len(dev),
        "files_sha256": {f"{n}.jsonl": sha256(OUT / f"{n}.jsonl") for n in ("train", "dev")},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
