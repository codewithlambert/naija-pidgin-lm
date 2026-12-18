"""Build the seed of an openly licensed English <-> Nigerian Pidgin dataset.

Only sources whose licence allows training AND sharing are used:
  - treebank: UD Naija-NSC (spoken Pidgin, recorded in Nigeria, with English
    translations), CC BY-SA 4.0
  - smol:     Google SMOL (professional translations, SmolSent + SmolDoc), CC BY 4.0
  - bio:      coderGit/Eng-PidginBioData, CC BY 4.0
Gatitos (SMOL's word/phrase list) goes to a separate lexicon file.

Same cleaning rules as the training-data builder: 3-80 words per side, no copies,
no pair sharing an 8-word run with the WARRI exam, de-duplicated on Pidgin.

Because the treebank is share-alike, the combined dataset is CC BY-SA 4.0; every
row still records its own source licence.

Writes data/open/pairs.jsonl, data/open/lexicon.jsonl and data/open/manifest.json.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_training_data import download, grams, sha256, words  # noqa: E402
from token_cost import CORPORA, load_pairs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "open"

TREEBANK_REV = "8877d801f1ad9e5e7eb52f509d83f25d6695c2e1"
TREEBANK_URL = f"https://raw.githubusercontent.com/UniversalDependencies/UD_Naija-NSC/{TREEBANK_REV}/pcm_nsc-ud-{{split}}.conllu"
SMOL_REV = "fdaff3a1a019f89fa30a562a85d7c1d3e9150444"
SMOL_URL = f"https://huggingface.co/datasets/google/smol/resolve/{SMOL_REV}/{{path}}"

LICENCES = {"treebank": "CC-BY-SA-4.0", "smol": "CC-BY-4.0", "bio": "CC-BY-4.0"}
REGISTER = {"treebank": "spoken", "smol": "written", "bio": "written"}


def fetch(url: str, name: str) -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / name
    if not path.exists():
        print("downloading", url)
        urllib.request.urlretrieve(url, path)
    return path


# NaijaSynCor transcription marks: # pause, // end of unit, //= end of a joined unit,
# < > prosodic boundaries, { | } lists and repairs (|c |r |a ||), [ ] embedded speech,
# + ^ & ~ truncations and other marks.
def clean_transcript(t: str) -> str:
    t = re.sub(r"\S*~\S*", " ", t)                 # truncated words (f~)
    t = re.sub(r"//=?", ",", t)
    t = re.sub(r"\|\|?(?:[a-z]\b)?", " ", t)
    t = re.sub(r"[#<>{}\[\]+^&]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"\s+([,?!.])", r"\1", t)
    t = re.sub(r"([,?!.])(?:\s*[,.])+", r"\1", t)   # collapse ", ," and "?,"
    t = t.strip(" ,")
    return (t[:1].upper() + t[1:] + ("" if t[-1:] in "?!." else ".")) if t else t


def treebank() -> list[dict]:
    rows = []
    for split in ("train", "dev", "test"):
        meta = {}
        for line in fetch(TREEBANK_URL.format(split=split), f"naija_nsc_{split}.conllu").read_text(encoding="utf-8").splitlines():
            if line.startswith("# ") and " = " in line:
                k, v = line[2:].split(" = ", 1)
                meta[k] = v.strip()
            elif not line.strip() and meta:
                if meta.get("text") and meta.get("text_en"):
                    rows.append({"en": meta["text_en"], "pcm": clean_transcript(meta["text"]),
                                 "source": "treebank", "source_ref": meta.get("sent_id"),
                                 "region": meta.get("speaker_birthplace")})
                meta = {}
    return rows


def smol() -> list[dict]:
    rows = []
    for path in ("smolsent/en_pcm.jsonl", "smolsent/pcm_en.jsonl", "smoldoc/en_pcm.jsonl", "smoldoc/pcm_en.jsonl"):
        for line in fetch(SMOL_URL.format(path=path), "smol_" + path.replace("/", "_")).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            en_first = r["sl"] == "en"
            if "srcs" in r:  # document: aligned sentence lists
                pairs = list(zip(r["srcs"], r["trgs"])) if len(r["srcs"]) == len(r["trgs"]) else []
            else:
                pairs = [(r["src"], r["trg"])]
            for i, (s, t) in enumerate(pairs):
                en, pcm = (s, t) if en_first else (t, s)
                rows.append({"en": en, "pcm": pcm, "source": "smol", "source_ref": f"{path}:{r['id']}:{i}",
                             "region": None})
    return rows


def bio() -> list[dict]:
    import pyarrow.parquet as pq
    return [{"en": r["en"] or "", "pcm": r["pcm"] or "", "source": "bio", "source_ref": str(i), "region": None}
            for i, r in enumerate(pq.read_table(download("bio")).to_pylist())]


def lexicon() -> list[dict]:
    out = []
    for line in fetch(SMOL_URL.format(path="gatitos/en_pcm.jsonl"), "smol_gatitos_en_pcm.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        out.append({"en": r["src"], "pcm": r["trgs"], "source": "smol-gatitos", "license": "CC-BY-4.0"})
    return out


def main() -> None:
    exam = set()
    for path in CORPORA.values():
        for en, pcm in load_pairs(path):
            exam |= grams(words(en)) | grams(words(pcm))

    stats, seen, kept = {}, set(), []
    for rows in (treebank(), smol(), bio()):
        src = rows[0]["source"]
        s = stats[src] = {"raw": len(rows), "empty_or_length": 0, "copy": 0, "exam_overlap": 0, "duplicate": 0}
        for r in rows:
            r["en"], r["pcm"] = r["en"].strip(), r["pcm"].strip()
            wp, we = words(r["pcm"]), words(r["en"])
            if not (3 <= len(wp) <= 80 and 3 <= len(we) <= 80):
                s["empty_or_length"] += 1
            elif wp == we:
                s["copy"] += 1
            elif (grams(wp) | grams(we)) & exam:
                s["exam_overlap"] += 1
            elif " ".join(wp) in seen:
                s["duplicate"] += 1
            else:
                seen.add(" ".join(wp))
                kept.append({
                    "id": hashlib.sha1(f"{r['en']}\t{r['pcm']}".encode()).hexdigest()[:12],
                    "en": r["en"], "pcm": r["pcm"],
                    "source": src, "source_ref": r["source_ref"], "license": LICENCES[src],
                    "register": REGISTER[src], "spelling": None, "region": r["region"],
                    "human_translated": True, "reviewed_by": [], "status": "seed",
                })
        s["kept"] = sum(1 for k in kept if k["source"] == src)

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "pairs.jsonl").open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lex = lexicon()
    with (OUT / "lexicon.jsonl").open("w", encoding="utf-8") as f:
        for r in lex:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "dataset_license": "CC-BY-SA-4.0",
        "sources": {
            "treebank": {"repo": "UniversalDependencies/UD_Naija-NSC", "revision": TREEBANK_REV, "license": LICENCES["treebank"]},
            "smol": {"repo": "google/smol", "revision": SMOL_REV, "license": LICENCES["smol"]},
            "bio": {"repo": "coderGit/Eng-PidginBioData", "license": LICENCES["bio"]},
        },
        "cleaning": stats,
        "pairs": len(kept),
        "lexicon_entries": len(lex),
        "files_sha256": {n: sha256(OUT / n) for n in ("pairs.jsonl", "lexicon.jsonl")},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
