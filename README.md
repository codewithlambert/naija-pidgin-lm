# naija-pidgin-lm

**Teaching small language models Nigerian Pidgin (Naija).**

Nigerian Pidgin is spoken by tens of millions of people across Nigeria, but
AI models handle it poorly. Small open models either copy the English back or
write something that isn't real Pidgin. This project measures that gap, closes
part of it with cheap fine-tuning on free GPUs, and builds an open dataset so
anyone can push it further.

Everything here runs on a laptop without a GPU, or on a free Kaggle/Colab T4.

![English to Pidgin chrF++: Gemma 3 1B went from 47.2 to 83.1 and Qwen3 1.7B from 65.8 to 83.4 after LoRA; copying the English scores 71.4](social/results_chart.png)

**Known problem:** going from Pidgin to English, both trained models often leave
Pidgin words untranslated, and the score hides it. See
[Known problem: leftover Pidgin](#known-problem-leftover-pidgin).

## Why it matters

- **For people building for Nigerian users:** chatbots, support agents and
  voice apps need to understand and reply in the way people actually talk.
  This shows which small models do that, how to make them better, and what it
  costs.
- **For cost:** language models charge per token. This project measures how
  many extra tokens Pidgin costs compared with English, and why.
- **For honest evaluation:** it shows that the usual translation score
  (chrF++) can be beaten by doing nothing (just copying the English), so
  any Pidgin model has to be checked against that and read by a human.
- **For the community:** the open dataset (13,669 sentence pairs, a 4,001-word
  word list and cleaned Naija Wikipedia text) is free to use and add to.

## What's inside

| Part | Question | Headline result |
|---|---|---|
| 1. Tokenizer cost | How many more tokens does Pidgin cost than English? | BBC-style spelling: about the same (1.02–1.04×). Wikipedia-style phonetic spelling: 1.24–1.32× |
| 2. Baseline test | Can small models translate Pidgin out of the box? | Not really. Copying the English input beats all three models at English→Pidgin |
| 3. Fine-tuning (LoRA) | Can a free GPU teach them? | Yes. Gemma 3 1B and Qwen3 1.7B both beat the copy baseline on all four tests after about an hour of training |
| 4. Tiny GPT from scratch | What can a 3M-parameter model learn from Pidgin text alone? | It learns Pidgin-looking words and rhythm in about 2 minutes, then hits a data ceiling |
| 5. Open dataset | What can everyone train on legally? | 13,669 English–Pidgin pairs, a word list and Naija Wikipedia text, with each row's licence kept |

### Fine-tuning results (chrF++, higher is better)

Scored on the 500-sentence WARRI test set, in both Pidgin spellings.

| Model | en→pcm (BBC) | en→pcm (Wiki) | pcm→en (BBC) | pcm→en (Wiki) |
|---|---|---|---|---|
| Copy input (no translation) | 71.38 | 47.23 | 70.50 | 47.60 |
| Gemma 3 1B, before | 47.15 | 33.71 | 64.62 | 45.61 |
| **Gemma 3 1B + LoRA** | **83.09** | **52.92** | **78.77** | **52.43** |
| Qwen3 1.7B, before | 65.79 | 43.92 | 77.35 | 52.90 |
| **Qwen3 1.7B + LoRA** | **83.42** | **53.07** | **79.29** | **54.68** |

After training, the two models are level. The only gap that a paired
bootstrap shows is not luck is Wiki-style Pidgin→English, where Qwen is ahead
by 2.25 points.

### Known problem: leftover Pidgin

`scripts/leftover_pidgin.py` counts Pidgin→English outputs that still contain two
or more common Pidgin words (500 sentences per test):

| Model | BBC-style | Wiki-style |
|---|---|---|
| Gemma 3 1B, before | 8 | 6 |
| Gemma 3 1B + LoRA | 40 | 168 |
| Qwen3 1.7B, before | 15 | 96 |
| Qwen3 1.7B + LoRA | 33 | 127 |

So after training, the score went up and the leftovers went up with it. For
example, Qwen3 1.7B + LoRA gave "Adesua and Banky bon boy pikin" as English. The
check wrongly flags 5 of the 500 human English references, so small
differences mean little.

The likely cause, not yet tested: the only Pidgin→English training pairs were
biology text. The next version should train on `data/open/` in both directions
and report this count next to chrF++.

### Tiny GPT results

A character-level GPT written from scratch (4 layers, 256-wide, 4 attention
heads, 256-letter context, about 3.3M parameters), trained on the open
treebank and SMOL Pidgin text on a Kaggle T4. Validation loss (lower is
better):

| Run | Val loss | Note |
|---|---|---|
| Baseline, 2,500 steps | 1.39 | Down from 4.69 at the start, in 2.2 min |
| 3× longer (7,500 steps) | 1.32 (best) | Training loss fell to 0.93: it started memorising |
| Bigger (10.8M parameters) | 1.35 | No better: the data, not the model size, is the limit |
| Spoken text only | 1.28 | Easier to predict |
| Written text only | 1.51 | Phonetic spellings such as "kompany" are harder |

Notebook 06 adds the Naija Wikipedia text and compares a 256-letter context
with a 1,024-letter one.

## Recreate it

### 1. Set up (no GPU needed)

Python 3.11.

```bash
git clone https://github.com/codewithlambert/naija-pidgin-lm.git
cd naija-pidgin-lm
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Tokenizer cost study (laptop)

```bash
python scripts/token_cost.py --variant raw
python scripts/token_cost.py --variant normalized
python scripts/split_analysis.py --variant raw
python scripts/split_analysis.py --variant normalized
python scripts/compare_variants.py
cd scripts && python expensive_words.py && cd ..
```

Only tokenizer files are downloaded; no Hugging Face login is needed.
Outputs go to `results/`.

### 3. Baseline and fine-tuning (free GPU)

Open the notebooks on [Kaggle](https://www.kaggle.com/) or
[Colab](https://colab.research.google.com/) with a **T4 GPU**:

| Notebook | What it does | Training time on a T4 |
|---|---|---|
| `01_baseline_translation.ipynb` | Tests Qwen3 0.6B, Qwen3 1.7B and Gemma 3 1B before training | none |
| `02_train_gemma_lora.ipynb` | LoRA-trains Gemma 3 1B, then retakes the test | ~35 min |
| `03_train_qwen_lora.ipynb` | Same for Qwen3 1.7B | ~54 min |

Notebooks 02 and 03 need `train.jsonl` and `dev.jsonl`. Build them on your
laptop and upload them to the notebook:

```bash
python scripts/build_training_data.py    # writes data/train/ (not committed)
```

Pick a single T4 GPU. Notebook 03 also works on Kaggle's "T4 x2" by using only one of them.

Score the downloaded outputs on your laptop:

```bash
python scripts/score_baseline.py --dir results/trained     # chrF++ / BLEU + copy baseline
python scripts/output_behaviour.py --dir results/trained   # copies, Pidgin words used
python scripts/leftover_pidgin.py --dir results/trained    # Pidgin left in the English output
python scripts/compare_models.py results/trained/outputs_A.csv results/trained/outputs_B.csv
```

### 4. Tiny GPT from scratch (free GPU)

`04_tiny_gpt_from_scratch.ipynb`, `05_tiny_gpt_experiments.ipynb` and
`06_tiny_gpt_1k_context.ipynb` download their data themselves. Open one on
Kaggle with a T4 and run all cells. Notebook 04 takes a few minutes.

### 5. Rebuild the open dataset (laptop)

```bash
python scripts/build_open_seed.py    # pairs.jsonl + lexicon.jsonl
python scripts/build_open_wiki.py    # wiki_pcm.jsonl
```

Source datasets are pinned to exact revisions, so the output matches the
committed files (hashes are in `data/open/manifest.json`).

## Contribute to the dataset

`data/open/pairs.jsonl` has one sentence pair per line:

```json
{"id": "07edadea34ba", "en": "How are you now?", "pcm": "How you dey now?",
 "source": "treebank", "license": "CC-BY-SA-4.0", "register": "spoken",
 "region": "Niger", "human_translated": true, "reviewed_by": [], "status": "seed"}
```

Ways to help:
- **Add pairs** you translated yourself, or from a source whose licence allows
  sharing and training. Open a pull request or an issue.
- **Review pairs:** flag sentences that aren't natural Pidgin or that lose the
  meaning.
- **Add spellings and regions:** Pidgin varies by place. Noting where a
  phrasing comes from makes the data more useful.

Don't add text copied from news sites or other sources without a clear open
licence.

## Repository layout

```
data/open/      open dataset (pairs, word list, Naija Wikipedia text)
data/warri/     WARRI test sets (Apache-2.0, licence included)
notebooks/      Kaggle/Colab notebooks 01–06
scripts/        data building, scoring and comparison
results/        all scores, model outputs and training logs
social/         images used when sharing the project
```

Not included: the BBC Pidgin training text (no stated licence; used for
research only) and the trained LoRA adapters made from it. Rebuild the
training data with `scripts/build_training_data.py`.

## Licences

- Code (scripts and notebooks): [MIT](LICENSE).
- Data is not covered by the MIT licence; each dataset keeps its own:
  - `data/open/`: CC BY-SA 4.0 overall. Each row keeps its source licence
    (UD Naija-NSC CC BY-SA 4.0, Google SMOL CC BY 4.0, Eng-PidginBioData
    CC BY 4.0, Naija Wikipedia CC BY-SA).
  - `data/warri/`: Apache-2.0, from
    [McGill-NLP/Naija-representation-in-LLMs](https://github.com/McGill-NLP/Naija-representation-in-LLMs).

## Detailed results

### Test data

`data/warri/` holds the WARRI parallel test sets: two files, 500 sentence
pairs each, translating the same English sentences.

| File | Pidgin spelling |
|---|---|
| `bbc_en_pcm.tsv` | BBC Pidgin, close to English spelling |
| `wiki_en_pcm.tsv` | Naija Wikipedia, phonetic spelling |

The two Pidgin versions are independent translations, not re-spellings,
so they differ in length and word choice as well as spelling.

### Tokenizer study: scripts and outputs

| Script | Output in `results/` | What it measures |
|---|---|---|
| `token_cost.py` | `token_cost[_normalized].csv`, `token_cost_table[_normalized].md` | Per tokenizer and corpus: tokens/word, Pidgin÷English token premium, paired bootstrap 95% CI (1,000 resamples, seed 13) |
| `split_analysis.py` | `token_cost_split[_normalized].{csv,md}` | Premium = word ratio × per-word ratio; share of the premium due to length |
| `compare_variants.py` | `variant_comparison.{csv,md}` | Effect of the full-stop spacing fix on every premium |
| `expensive_words.py` | `expensive_words.csv`, `spelling_pairs.md` | Words split into the most Llama 3 tokens; hand-picked spelling pairs |

### Variants

- **raw**: the WARRI text exactly as released.
- **normalized**: a space restored where a sentence-final full stop is glued
  to the next sentence (`Stet.Na` → `Stet. Na`), on both the English and the
  Pidgin side. Initials and degrees (A.A, Ph.D, B.sc) are untouched.
  Fixes made: BBC 36 English / 3 Pidgin; Wiki 36 English / 97 Pidgin.
  Every premium changes by 0.002 or less, so the findings do not depend on it.

### Preliminary findings

- BBC-spelling Pidgin costs about the same as English: 1.02–1.04× for LLM tokenizers.
- Naija Wikipedia spelling costs 1.24–1.32× for LLM tokenizers.
- On the Wikipedia corpus, roughly half the extra cost comes from the
  translation using more words (word ratio 1.14) and half from more tokens
  per word (1.08–1.16).
- AfriBERTa, trained on Pidgin, has the lowest premium (0.96× BBC, 1.19× Wiki).
  It and AfroXLMR are encoder tokenizers and are reported as a separate group.

### Baseline translation (before any training)

`notebooks/01_baseline_translation.ipynb` runs on a free Colab or Kaggle T4.
It asks Qwen3 0.6B, Qwen3 1.7B and Gemma 3 1B (instruction-tuned, greedy
decoding, thinking off) to translate the 500 WARRI sentences both ways.
The saved outputs are in `results/baseline/outputs_*.csv`; Colab's own scores
are in `baseline_scores_colab.json`.

```
python scripts\score_baseline.py     # chrF++/BLEU + copy baseline
python scripts\output_behaviour.py   # what the models actually wrote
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

### Training data (not committed)

```
python scripts\build_training_data.py   # writes data/train/ (git-ignored)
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

### First fine-tune: Gemma 3 1B + LoRA

`notebooks/02_train_gemma_lora.ipynb` on a free Colab T4: LoRA (rank 16, all
linear layers, 13.0M trainable parameters, 1.3% of the model), 8,000 lessons,
1 epoch, learning rate 2e-4, float32, loss on answers only, seed 13. Training
took 35 min; validation loss fell from 1.132 (step 150) to 0.966 (step 500).
Outputs and Colab's scores are in `results/trained/`.

```
python scripts\score_baseline.py --dir results/trained
python scripts\output_behaviour.py --dir results/trained
```

chrF++ on the same 500 WARRI sentences:

| | en→pcm vs BBC | en→pcm vs Wiki | BBC pcm→en | Wiki pcm→en |
|---|---|---|---|---|
| Gemma 3 1B before | 47.15 | 33.71 | 64.62 | 45.61 |
| **Gemma 3 1B + LoRA** | **83.09** | **52.92** | **78.77** | **52.43** |
| Copy input | 71.38 | 47.23 | 70.50 | 47.60 |

- The fine-tuned model beats the copy baseline on all four tasks, and beats the
  untrained Qwen3 1.7B (65.79 / 43.92 / 77.35 / 52.90).
- It returns the English unchanged for 2/500 sentences; 359/500 contain a
  Pidgin function word (before: 332).
- Gains are largest against the BBC-style reference, which matches the
  BBC-news training data.
- First human check (`human_eval_first10.csv`, the first 10 sentences, one
  native Pidgin-speaking rater): 7 real Pidgin with the meaning kept, 2
  understandable but English-like, 1 still English. The misses are long,
  formal sentences with names and dates. Ten items is a small sample.

The adapter is research-only (trained partly on unlicensed BBC text) and is
kept out of git in `adapters/`.

### Second fine-tune: Qwen3 1.7B + LoRA

`notebooks/03_train_qwen_lora.ipynb` on a Kaggle T4, with the same lessons, seed
and settings as Gemma (batch split as 4 × 4 instead of 8 × 2, still 16 lessons
per step; 17.4M trainable parameters, 1.0% of the model). Training took 54 min;
validation loss fell from 0.924 (step 150) to 0.789 (step 500), still falling at
the end. Loss is not comparable across the two models because their tokenizers
differ.

| | en→pcm vs BBC | en→pcm vs Wiki | BBC pcm→en | Wiki pcm→en | Identical to English | Pidgin marker |
|---|---|---|---|---|---|---|
| Qwen3 1.7B before | 65.79 | 43.92 | 77.35 | 52.90 | 312/500 | 10 |
| **Qwen3 1.7B + LoRA** | **83.42** | **53.07** | **79.29** | **54.68** | 5/500 | 357 |
| Gemma 3 1B + LoRA | 83.09 | 52.92 | 78.77 | 52.43 | 2/500 | 359 |
| Copy input | 71.38 | 47.23 | 70.50 | 47.60 | | |

- Before training Qwen led Gemma by 18.6 points on English→Pidgin, mostly by
  copying the English. After training the two are level.
- Paired bootstrap (`scripts/compare_models.py`, `compare_*.md`): the only
  difference that is not luck is Wiki-style Pidgin→English, where Qwen is ahead
  by 2.25 (95% interval +1.21 to +3.22). The other three gaps include 0.

### Open dataset seed

`scripts/build_open_seed.py` builds `data/open/` from sources that allow
training and sharing: the UD Naija-NSC treebank (spoken Pidgin with English
translations, CC BY-SA 4.0), Google SMOL (CC BY 4.0) and Eng-PidginBioData
(biomedical text, CC BY 4.0). Same cleaning and WARRI 8-gram filter as the
training data. Result: 13,669 pairs (treebank 8,182, SMOL 3,252, bio 2,235)
and a 4,001-entry word list from SMOL Gatitos. The combined set is
CC BY-SA 4.0 because of the treebank; each row keeps its own licence.

`scripts/build_open_wiki.py` adds `data/open/wiki_pcm.jsonl`: Pidgin-only text
from Naija Wikipedia (CC BY-SA, pinned revision) for language modelling. Editor
leftovers, English-looking lines, lines under 4 words and any line sharing an
8-gram with WARRI (whose Wiki test set comes from Naija Wikipedia) are removed:
1,185 articles, 10,449 lines, 1.6M letters.

### Caveats

- 500 sentences from two sources; Wikipedia biographies and BBC style.
- Words are counted by whitespace; punctuation stays attached.
- Token count is a proxy for inference cost, not a measurement of price or latency.
- The spelling pairs in `spelling_pairs.md` were chosen by hand and are
  illustrative; some pairs (children/pikin) are different words, not spellings.
- Names (mostly Yoruba) are the most expensive words in both corpora.
