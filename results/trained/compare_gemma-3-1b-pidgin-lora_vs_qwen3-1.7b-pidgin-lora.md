Paired bootstrap, chrF++, 1000 resamples of 500 sentences. Difference = qwen3-1.7b-pidgin-lora - gemma-3-1b-pidgin-lora.

| Task | gemma-3-1b-pidgin-lora | qwen3-1.7b-pidgin-lora | Difference | 95% interval | Real? |
|---|---|---|---|---|---|
| en->pcm (vs BBC ref) | 83.09 | 83.42 | +0.34 | [-0.30, +0.95] | no (could be luck) |
| en->pcm (vs Wiki ref) | 52.92 | 53.07 | +0.14 | [-0.23, +0.56] | no (could be luck) |
| BBC pcm->en | 78.77 | 79.29 | +0.52 | [-0.75, +1.68] | no (could be luck) |
| Wiki pcm->en | 52.43 | 54.68 | +2.25 | [+1.21, +3.22] | yes |
