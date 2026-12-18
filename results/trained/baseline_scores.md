chrF++ on WARRI, 500 sentences (higher is better)

| Model | en->pcm (vs BBC ref) | en->pcm (vs Wiki ref) | BBC pcm->en | Wiki pcm->en |
|---|---|---|---|---|
| gemma-3-1b-pidgin-lora | 83.09 | 52.92 | 78.77 | 52.43 |
| qwen3-1.7b-pidgin-lora | 83.42 | 53.07 | 79.29 | 54.68 |
| Qwen/Qwen3-1.7B | 65.79 | 43.92 | 77.35 | 52.90 |
| unsloth/gemma-3-1b-it | 47.15 | 33.71 | 64.62 | 45.61 |
| copy input (no translation) | 71.38 | 47.23 | 70.50 | 47.60 |
