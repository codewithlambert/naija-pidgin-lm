# Nigerian Pidgin tokenization cost

Research milestone: how many tokens Nigerian Pidgin (Naija) costs relative to
English across LLM tokenizers, and how much of that comes from spelling.
Preliminary results; not a finished paper.

## Data

`data/warri/`: the WARRI parallel test sets from
[McGill-NLP/Naija-representation-in-LLMs](https://github.com/McGill-NLP/Naija-representation-in-LLMs)
(Apache-2.0, licence copied alongside). Two files, 500 sentence pairs each,
translating the same English sentences:

| File | Pidgin spelling |
|---|---|
| `bbc_en_pcm.tsv` | BBC Pidgin, close to English spelling |
| `wiki_en_pcm.tsv` | Naija Wikipedia, phonetic spelling |

The two Pidgin versions are independent translations, not re-spellings,
so they differ in length and word choice as well as spelling.

## Reproduce

Python 3.11, packages pinned in `requirements.txt`. No GPU or Hugging Face
login needed; only tokenizer files are downloaded.

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python scripts\token_cost.py --variant raw
.venv\Scripts\python scripts\token_cost.py --variant normalized
.venv\Scripts\python scripts\split_analysis.py --variant raw
.venv\Scripts\python scripts\split_analysis.py --variant normalized
.venv\Scripts\python scripts\compare_variants.py
cd scripts && ..\.venv\Scripts\python expensive_words.py
```

## Scripts and outputs

| Script | Output in `results/` | What it measures |
|---|---|---|
| `token_cost.py` | `token_cost[_normalized].csv`, `token_cost_table[_normalized].md` | Per tokenizer and corpus: tokens/word, Pidgin÷English token premium, paired bootstrap 95% CI (1,000 resamples, seed 13) |
| `split_analysis.py` | `token_cost_split[_normalized].{csv,md}` | Premium = word ratio × per-word ratio; share of the premium due to length |
| `compare_variants.py` | `variant_comparison.{csv,md}` | Effect of the full-stop spacing fix on every premium |
| `expensive_words.py` | `expensive_words.csv`, `spelling_pairs.md` | Words split into the most Llama 3 tokens; hand-picked spelling pairs |

## Variants

- **raw**: the WARRI text exactly as released.
- **normalized**: a space restored where a sentence-final full stop is glued
  to the next sentence (`Stet.Na` → `Stet. Na`), on both the English and the
  Pidgin side. Initials and degrees (A.A, Ph.D, B.sc) are untouched.
  Fixes made: BBC 36 English / 3 Pidgin; Wiki 36 English / 97 Pidgin.
  Every premium changes by 0.002 or less, so the findings do not depend on it.

## Preliminary findings

- BBC-spelling Pidgin costs about the same as English: 1.02–1.04× for LLM tokenizers.
- Naija Wikipedia spelling costs 1.24–1.32× for LLM tokenizers.
- On the Wikipedia corpus, roughly half the extra cost comes from the
  translation using more words (word ratio 1.14) and half from more tokens
  per word (1.08–1.16).
- AfriBERTa, trained on Pidgin, has the lowest premium (0.96× BBC, 1.19× Wiki).
  It and AfroXLMR are encoder tokenizers and are reported as a separate group.

## Baseline translation (before any training)

`notebooks/01_baseline_translation.ipynb` runs on a free Colab or Kaggle T4.
It asks Qwen3 0.6B, Qwen3 1.7B and Gemma 3 1B (instruction-tuned, greedy
decoding, thinking off) to translate the 500 WARRI sentences both ways.
The saved outputs are in `results/baseline/outputs_*.csv`; Colab's own scores
are in `baseline_scores_colab.json`.

```
.venv\Scripts\python scripts\score_baseline.py     # chrF++/BLEU + copy baseline
.venv\Scripts\python scripts\output_behaviour.py   # what the models actually wrote
```

chrF++ (higher is better):

| Model | en→pcm vs BBC | en→pcm vs Wiki | BBC pcm→en | Wiki pcm→en |
|---|---|---|---|---|
| Qwen3 0.6B | 48.04 | 32.80 | 72.31 | 46.29 |
| Qwen3 1.7B | 65.79 | 43.92 | 77.35 | 52.90 |
| Gemma 3 1B | 47.15 | 33.71 | 64.62 | 45.61 |
| Copy input (no translation) | **71.38** | **47.23** | 70.50 | 47.60 |

- Returning the input unchanged beats every model at English→Pidgin, because
  BBC Pidgin shares most characters with English.
- Qwen3 1.7B, the top scorer, returns the English unchanged for 312/500
  sentences and uses a common Pidgin function word in only 10. Gemma 3 1B
  never copies and uses one in 332, but often changes the meaning.
- So chrF++ against WARRI rewards copying; any trained model must be compared
  with the copy baseline and checked by reading its output.

## Training data (not committed)

```
.venv\Scripts\python scripts\build_training_data.py   # writes data/train/ (git-ignored)
```

| Source | Licence | Used as | After cleaning |
|---|---|---|---|
| [Tommy0201/pidgin-to-english](https://huggingface.co/datasets/Tommy0201/pidgin-to-english) (BBC Pidgin news) | none stated | English→Pidgin only; 20,000 sampled | 112,896 of 116,331 kept |
| [coderGit/Eng-PidginBioData](https://huggingface.co/datasets/coderGit/Eng-PidginBioData) (biology, human-translated) | CC-BY-4.0 | both directions | 2,235 of 2,300 kept |

Rows sharing any 8-word run with the WARRI exam are dropped (10 from the BBC
set), as are copies, duplicates and very short or long rows. 500 held-out
pairs form `dev.jsonl`. `data/train/manifest.json` records the dataset
revisions, file hashes and counts. The BBC set has no stated licence, so it is
used for research only and no model trained on it is published. Its English
side appears machine-translated, which is why it is only used as the input.

## Caveats

- 500 sentences from two sources; Wikipedia biographies and BBC style.
- Words are counted by whitespace; punctuation stays attached.
- Token count is a proxy for inference cost, not a measurement of price or latency.
- The spelling pairs in `spelling_pairs.md` were chosen by hand and are
  illustrative; some pairs (children/pikin) are different words, not spellings.
- Names (mostly Yoruba) are the most expensive words in both corpora.
