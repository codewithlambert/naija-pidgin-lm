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

## Caveats

- 500 sentences from two sources; Wikipedia biographies and BBC style.
- Words are counted by whitespace; punctuation stays attached.
- Token count is a proxy for inference cost, not a measurement of price or latency.
- The spelling pairs in `spelling_pairs.md` were chosen by hand and are
  illustrative; some pairs (children/pikin) are different words, not spellings.
- Names (mostly Yoruba) are the most expensive words in both corpora.
