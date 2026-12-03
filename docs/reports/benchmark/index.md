# Benchmark: the stock Qwen3-1.7B against the Stage 4 model

Stage 6 of zubaan puts the stock Qwen3-1.7B and the Stage 4 model (Urdu tokens, continued pretraining, chat repair) side by side, on the same hardware and the same prompts, with quality next to speed. Built by `zubaan report bench` from saved results.

## Summary

- **The Stage 4 model writes Urdu 2.45x to 2.92x as fast as the stock Qwen3-1.7B** at the same quantization (words per second, prompt included, laptop CPU), over every workload.
- **English is unchanged:** 1.01x to 1.03x on summarization, where both models write about the same replies. The chat ratios for English (in the table) compare different reply texts.
- **Prompts cost less:** an Urdu passage takes 3.25 tokens per word on the stock tokenizer and 1.41 on the extended one, so the first word of a summary comes after 1.85 s instead of 4.32 s (Q4_K_M, median).
- **Fastest Urdu setup:** Stage 4 Q4_K_M + n-gram, 12.77 words per second on greedy chat. Without a drafter, Stage 4 Q4_K_M answers Urdu at 9.21 words per second, about the speed the stock model answers English (8.24).
- **Quality next to speed:** Urdu bits per character on FLORES falls from 2.339 (stock) to 1.735 (Stage 4; lower is better). Belebele Urdu is 0.334 and 0.351, with overlapping intervals: no detectable change in reading comprehension.

## How it was measured

- **Machine:** Intel Core i5-8400H laptop, Windows, 4 threads, llama-server (llama.cpp b12477), one request at a time, thinking off, `--cache-ram 0` so every request pays its own prefill.
- **Models:** the stock model at Q8_0 (Qwen's file) and Q4_K_M (quantized here with the same Urdu importance matrix as the Stage 4 model, since Qwen publishes no Q4_K_M), and the Stage 4 model at both, each alone and with n-gram drafting.
- **Workloads:**
  - `chat_greedy`: 58 chat-check prompts (39 Urdu, 19 English), greedy, at most 256 tokens.
  - `chat_sampled`: 15 Urdu and 15 English chat prompts, Qwen3's non-thinking sampling (temperature 0.7, top-p 0.8, top-k 20) with a fixed seed per request, at most 512 tokens.
  - `summarize`: 20 Belebele passages in Urdu and the same 20 in English, each with a request to summarize it in two or three sentences, greedy, at most 192 tokens.
- **Words per second** = reply words / request seconds, prompt included; words and not tokens, because the two tokenizers cut Urdu differently. Comparisons pair the prompts and give a 95% bootstrap interval.

## Speed on a laptop CPU

![Urdu and English words per second by setup](speed.png)

Words per second, prompt included:

| Setup | chat_greedy Urdu | chat_greedy English | chat_sampled Urdu | chat_sampled English | summarize Urdu | summarize English |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| stock Q8_0 | 2.25 | 5.75 | 2.25 | 5.76 | 1.96 | 4.80 |
| stock Q8_0 + n-gram | 2.91 | 5.44 | 3.01 | 4.36 | 2.30 | 4.79 |
| Stage 4 Q8_0 | 6.57 | 6.43 | 6.58 | 6.22 | 4.81 | 4.83 |
| Stage 4 Q8_0 + n-gram | 7.35 | 6.11 | 6.42 | 6.18 | 5.30 | 4.72 |
| stock Q4_K_M | 3.24 | 8.24 | 3.40 | 7.67 | 2.69 | 6.92 |
| Stage 4 Q4_K_M | 9.21 | 8.89 | 9.39 | 8.85 | 7.00 | 7.11 |
| Stage 4 Q4_K_M + n-gram | 12.77 | 7.70 | 8.59 | 8.81 | 10.40 | 8.33 |

### Stage 4 against stock, same quantization

| Stage 4 setup | against | Workload | Urdu [95% CI] | English [95% CI] |
| --- | --- | --- | --- | --- |
| Stage 4 Q8_0 | stock Q8_0 | chat_greedy | **2.92x [2.64, 3.24]** | 1.12x [1.04, 1.19] |
| Stage 4 Q8_0 | stock Q8_0 | chat_sampled | **2.92x [2.68, 3.15]** | 1.08x [1.01, 1.16] |
| Stage 4 Q8_0 | stock Q8_0 | summarize | **2.45x [2.36, 2.54]** | 1.01x [0.98, 1.03] |
| Stage 4 Q8_0 + n-gram | stock Q8_0 + n-gram | chat_greedy | **2.52x [2.22, 2.88]** | 1.12x [1.04, 1.21] |
| Stage 4 Q8_0 + n-gram | stock Q8_0 + n-gram | chat_sampled | **2.13x [1.98, 2.29]** | 1.42x [1.25, 1.59] |
| Stage 4 Q8_0 + n-gram | stock Q8_0 + n-gram | summarize | **2.31x [2.13, 2.49]** | 0.99x [0.91, 1.06] |
| Stage 4 Q4_K_M | stock Q4_K_M | chat_greedy | **2.84x [2.58, 3.18]** | 1.08x [0.99, 1.18] |
| Stage 4 Q4_K_M | stock Q4_K_M | chat_sampled | **2.76x [2.30, 3.20]** | 1.15x [1.07, 1.25] |
| Stage 4 Q4_K_M | stock Q4_K_M | summarize | **2.60x [2.47, 2.74]** | 1.03x [0.99, 1.07] |

### The prompt: summarization

The same passages in both languages, so the time to first token shows what each tokenizer costs on the prompt.

| Setup | Language | Prompt tokens per word | Time to first token, median s | Reading speed, prompt words/s |
| --- | --- | ---: | ---: | ---: |
| stock Q8_0 | Urdu | 3.25 | 7.23 | 14.1 |
| stock Q8_0 | English | 1.46 | 2.43 | 31.2 |
| Stage 4 Q8_0 | Urdu | 1.41 | 3.02 | 32.1 |
| Stage 4 Q8_0 | English | 1.46 | 2.45 | 31.7 |
| stock Q4_K_M | Urdu | 3.25 | 4.32 | 22.8 |
| stock Q4_K_M | English | 1.46 | 1.42 | 51.7 |
| Stage 4 Q4_K_M | Urdu | 1.41 | 1.85 | 53.3 |
| Stage 4 Q4_K_M | English | 1.46 | 1.46 | 52.5 |

### n-gram drafting

Against the same model without a drafter. Identical replies: with greedy decoding the drafter should not change the text.

| Setup | Workload | Urdu vs no drafter [95% CI] | English vs no drafter [95% CI] | Identical replies |
| --- | --- | --- | --- | ---: |
| stock Q8_0 + n-gram | chat_greedy | 1.29x [1.21, 1.38] | 0.95x [0.93, 0.97] | 36/39 + 18/19 |
| stock Q8_0 + n-gram | chat_sampled | 1.34x [1.23, 1.45] | 0.76x [0.72, 0.81] |  |
| stock Q8_0 + n-gram | summarize | 1.17x [1.10, 1.23] | 1.00x [0.95, 1.04] | 15/20 + 19/20 |
| Stage 4 Q8_0 + n-gram | chat_greedy | 1.12x [1.04, 1.20] | 0.95x [0.92, 0.99] | 39/39 + 19/19 |
| Stage 4 Q8_0 + n-gram | chat_sampled | 0.98x [0.95, 1.02] | 0.99x [0.96, 1.04] |  |
| Stage 4 Q8_0 + n-gram | summarize | 1.10x [1.04, 1.16] | 0.98x [0.92, 1.03] | 19/20 + 19/20 |
| Stage 4 Q4_K_M + n-gram | chat_greedy | 1.39x [1.20, 1.59] | 0.87x [0.71, 1.02] | 13/39 + 12/19 |
| Stage 4 Q4_K_M + n-gram | chat_sampled | 0.92x [0.84, 1.01] | 1.00x [0.89, 1.09] |  |
| Stage 4 Q4_K_M + n-gram | summarize | 1.49x [1.40, 1.59] | 1.17x [1.11, 1.22] | 8/20 + 8/20 |

n-gram drafting pays with greedy decoding; with sampling it gives about nothing. At Q4_K_M the replies change from llama.cpp's kernel batch variance (found in Stage 5), not from the drafter.

## Quality next to speed

| Model | Precision | Urdu FLORES bits/char | English FLORES bits/char | Belebele Urdu | Belebele English | Mean KLD from f16 (Urdu) | Same top token (Urdu) |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: |
| stock Qwen3-1.7B | float | 2.339 | 1.208 | 0.334 [0.304, 0.366] | 0.447 [0.414, 0.479] |  |  |
| stock Qwen3-1.7B | Q4_K_M | 2.376 (est.) | 1.213 (est.) |  |  | 0.0718 | 87.5% |
| Stage 3 | float | 1.718 | 1.066 | 0.340 [0.310, 0.372] | 0.459 [0.427, 0.492] |  |  |
| Stage 4 | float | 1.735 | 1.074 | 0.351 [0.321, 0.383] | 0.500 [0.467, 0.533] |  |  |
| Stage 4 | Q4_K_M | 1.744 (est.) | 1.082 (est.) |  |  | 0.0288 | 87.3% |
| Stage 4 | Q8_0 | 1.736 (est.) | 1.074 (est.) |  |  | 0.0015 | 97.1% |

Bits per character: lower is better, and it compares across tokenizers. Belebele: accuracy scored per answer character, with a 95% interval; chance is 0.25. Quantized rows: bits per character estimated from the float value and llama.cpp's perplexity ratio on the same FLORES text (`bench/quality_table.py`).

## Several requests at once: vLLM on a T4

vLLM 0.34.0 on one Tesla T4 (Kaggle), float16, no drafter, the chat and summarization prompts at 1, 4, 16 requests in flight, greedy, thinking off. The two models were served one after the other. Prefix caching was on (vLLM's default), so later runs reused earlier prompts' prefill; time to first token from this run is not reported.

| Workload | In flight | Language | Stage 4 / stock, words/s [95% CI] | Decode tokens/s, stock | Decode tokens/s, Stage 4 | At equal token rate |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| chat_c1 | 1 | Urdu | 2.97x [2.73, 3.22] | 62.0 | 62.7 | 2.96x |
| chat_c1 | 1 | English | 1.31x [1.22, 1.39] | 55.5 | 61.2 | 1.20x |
| summarize_c1 | 1 | Urdu | 2.54x [2.46, 2.62] | 53.9 | 58.1 | 2.35x |
| summarize_c1 | 1 | English | 1.22x [1.19, 1.25] | 47.5 | 57.6 | 1.02x |
| chat_c4 | 4 | Urdu | 3.00x [2.77, 3.24] | 51.0 | 53.0 | 2.92x |
| chat_c4 | 4 | English | 1.22x [1.13, 1.30] | 52.2 | 53.9 | 1.20x |
| summarize_c4 | 4 | Urdu | 2.57x [2.48, 2.66] | 45.4 | 50.1 | 2.35x |
| summarize_c4 | 4 | English | 1.11x [1.09, 1.14] | 46.2 | 50.4 | 1.02x |
| chat_c16 | 16 | Urdu | 3.22x [2.97, 3.48] | 36.8 | 40.9 | 2.92x |
| chat_c16 | 16 | English | 1.18x [1.06, 1.30] | 42.0 | 42.2 | 1.19x |
| summarize_c16 | 16 | Urdu | 2.81x [2.71, 2.91] | 29.3 | 35.6 | 2.35x |
| summarize_c16 | 16 | English | 1.24x [1.21, 1.27] | 29.1 | 35.7 | 1.02x |

*At equal token rate:* the stock model's reply tokens per word over the Stage 4 model's, the speedup the two would show if both decoded tokens equally fast. It does not depend on the GPU's clock.

**Drift check failed.** The two models share the English tokenizer and the architecture, yet their English decode rates differ by up to 23%. The T4 runs at its power cap and slows as it heats, and the run that wrote more tokens ran hotter. The words-per-second ratios above include that drift, so the English ratios are not a speedup, and the Urdu ratio is claimed only where both models decoded at the same rate (Urdu chat at one request in flight: 62.0 and 62.7 tokens per second, 2.97x against 2.96x at equal token rate). The column at equal token rate is the drift-free number.

Throughput over each batch (all reply words / wall seconds), both languages:

| Setup | Workload | In flight | Throughput, words/s | SM clock, MHz (median) |
| --- | --- | ---: | ---: | ---: |
| stock (float16) | chat_c1 | 1 | 21.8 | 938 |
| stock (float16) | summarize_c1 | 1 | 21.8 | 735 |
| stock (float16) | chat_c4 | 4 | 69.9 | 1080 |
| stock (float16) | summarize_c4 | 4 | 72.8 | 1170 |
| stock (float16) | chat_c16 | 16 | 179.1 | 1080 |
| stock (float16) | summarize_c16 | 16 | 158.4 | 1230 |
| Stage 4 (float16) | chat_c1 | 1 | 50.8 | 975 |
| Stage 4 (float16) | summarize_c1 | 1 | 41.7 | 750 |
| Stage 4 (float16) | chat_c4 | 4 | 154.4 | 1110 |
| Stage 4 (float16) | summarize_c4 | 4 | 142.4 | 1125 |
| Stage 4 (float16) | chat_c16 | 16 | 362.9 | 1110 |
| Stage 4 (float16) | summarize_c16 | 16 | 349.2 | 1170 |

The clock differs between concurrencies, so compare the two models at the same concurrency and do not read scaling from one concurrency to the next.

## Limitations

- **The stock model loops in Urdu.** Urdu greedy chat replies stopped at the token limit: stock Q8_0 27 of 39, Stage 4 Q8_0 6 of 39; stock Q4_K_M 30 of 39, Stage 4 Q4_K_M 7 of 39. Most of those are the same phrase repeated, so the two models are timed on different texts. Words per second stays fair across tokenizers, but a loop is not a useful reply.
- **Drift:** the first setup's first workload (chat_greedy), run again at the end, gave 0.90 (Urdu) and 0.88 (English) times its first words per second, with 58 of 58 replies identical. Pairs that are compared ran close together where possible; the Stage 4 against stock ratios are far larger than this drift.
- **One laptop, one GPU type.** The CPU numbers are from one Intel i5-8400H; the GPU numbers from one Kaggle T4 at its power cap. Other hardware will give other speeds; the ratios should carry over better than the absolute numbers.
- **The Urdu summarization instruction was written by Claude,** not a native speaker, and the replies were read by Claude, not by an Urdu speaker.
- **Speed is not correctness.** Stage 4's Urdu replies are better than the stock model's but often wrong on facts (Stage 4 report).
