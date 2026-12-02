# Extending Qwen/Qwen3-1.7B with Urdu tokens

Two things were measured for each vocabulary size: what Urdu costs in tokens, and what it does to
quality. A cost saving is only a result if quality is shown next to it.

## Summary

- Adding 10,000 Urdu tokens cuts the cost of Urdu from **3.14x** to **1.29x** the tokens of the same English text (3.12 to 1.29 tokens per Urdu word). English tokenization is byte-for-byte unchanged and Urdu round-trips, at every size.
- The new embeddings are initialized, not trained, so Urdu quality is worse for now: bits per character on held-out Urdu goes from 2.31 (base) to 3.57 (`10,000` tokens, mean-of-pieces init), 55% higher. Stage 3 (continued pretraining) is what should close this gap.
- Belebele Urdu accuracy is 33.4% (30.4% to 36.6%) for the base model. Every extended variant scores between 24.9% and 27.0%, against a chance level of 25%.
- English is almost untouched: bits per character moves from 1.208 to between 1.210 and 1.214.
- GGUF export passes the tokenizer parity check: llama.cpp `b12477` and Hugging Face give identical token ids on 2,041 of 2,045 texts, and the other 4 differ only because the text is not in NFC form (see the GGUF section).
- After stage 3 training, the extended model needs **2.43x fewer tokens** for the same FLORES Urdu text and scores **0.62 fewer bits per character** than the base (2.339 to 1.718). Belebele Urdu is 34.0% against the base's 33.4%. Whether the gain comes from the new tokens or from the extra Urdu training is not yet known (see the stage 3 section).
- Stage 4 (a short chat fine-tune) **restored thinking mode**: with thinking on it answered 60 of 60 prompts, against 13 for Stage 3 and 58 for the base. 5 of 5 success checks pass, and FLORES Urdu stays at 1.735 bits per character (Stage 3 1.718). Its Urdu answers are better than the base's but not reliable (read by Claude, not a native speaker).
- Stage 5 built drafters that share the extended vocabulary. On a laptop CPU the fastest, Stage 4 + n-gram, makes Urdu 1.350 [1.235, 1.465] times as fast as the same model alone. Urdu runs at 8.17 words per second against 2.19 for the stock pair (3.7x), and Urdu words per second divided by English goes from 0.41 to 1.30. Distillation raised the 0.6B drafter's Urdu acceptance from 0.14 (untrained) to 0.75, but on the CPU it gives 1.017 [0.949, 1.093]: the drafter is too large next to a 1.7B target.

## What was done

1. Merges were learned from Urdu Wikipedia on top of the base tokenization (continued BPE), and
   only merges that contain Arabic-script bytes are allowed, so English text cannot be affected.
2. The merges were appended to the base tokenizer as real BPE merges, not as added tokens. The
   base pre-tokenizer is unchanged, and special tokens keep their ids.
3. The embedding matrix (input and tied output head) was resized and each new row initialized
   one of three ways: **mean of pieces** (the mean of the embeddings of the base tokens the new
   token replaces), **FOCUS-style** (a sparsemax-weighted mean of similar old tokens, using
   co-occurrence vectors from the Urdu corpus; see `docs/decisions.md`) and **random** (a control:
   noise with the old rows' per-dimension mean and spread).
4. **Nothing was trained.** The new rows are only initialized.

## Token cost

Measured on FLORES-200 devtest, 1,012 parallel sentences (`urd_Arab` and `eng_Latn`), after Urdu
normalization. English tokens per word is 1.24 in
every row, because English tokenizes identically.

![Urdu tokens per word against the number of new tokens](extension_cost.png)

| New tokens | Vocabulary | Urdu tokens/word | Urdu chars/token | Cost multiplier | English changed | Round-trip failures |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 151,669 | 3.12 | 1.50 | **3.14x** | 0 | 0 |
| 5,000 | 156,669 | 1.39 | 3.36 | **1.40x** | 0 | 0 |
| 10,000 | 161,669 | 1.29 | 3.64 | **1.29x** | 0 | 0 |
| 20,000 | 171,669 | 1.22 | 3.83 | **1.22x** | 0 | 0 |
| 32,000 | 183,669 | 1.19 | 3.93 | **1.20x** | 0 | 0 |

The cost multiplier is Urdu tokens divided by English tokens for the same sentences. The curve
flattens: each extra token buys less, while each one is an embedding row that stage 3 must train.

## Quality next to cost

Bits per character is total cross-entropy over characters, so it can be compared across
tokenizers (per-token perplexity cannot). Texts are the first 1000
(held-out Urdu Wikipedia lines never used to learn merges), 1000
(FLORES Urdu) and 1000 (FLORES English, a control). Belebele is the
Urdu and English reading-comprehension set, 900
questions each, scored by answer log-probability divided by answer length in characters
(`acc_char`), with Wilson 95% intervals. Chance is 25%.

![Bits per character per variant on held-out Urdu](extension_quality.png)

| Variant | Urdu bits/char (held-out) | Urdu bits/char (FLORES) | English bits/char | Belebele Urdu | Belebele English |
| --- | ---: | ---: | ---: | ---: | ---: |
| `base` | 2.310 | 2.339 | 1.208 | 33.4% (30.4% to 36.6%) | 44.7% (41.4% to 47.9%) |
| `n10000-mean` | 3.570 | 3.562 | 1.210 | 25.4% (22.7% to 28.4%) | 44.7% (41.4% to 47.9%) |
| `n10000-random` | 5.265 | 5.452 | 1.211 | 27.0% (24.2% to 30.0%) | 44.7% (41.4% to 47.9%) |
| `n10000-focus` | 3.629 | 3.715 | 1.210 | 24.9% (22.2% to 27.8%) | 44.7% (41.4% to 47.9%) |
| `n20000-mean` | 3.630 | 3.600 | 1.211 | 25.2% (22.5% to 28.2%) | 44.7% (41.4% to 47.9%) |
| `n20000-random` | 5.146 | 5.283 | 1.214 | 26.4% (23.7% to 29.4%) | 44.7% (41.4% to 47.9%) |
| `n20000-focus` | 3.601 | 3.683 | 1.211 | 25.7% (22.9% to 28.6%) | 44.7% (41.4% to 47.9%) |

### Initialization methods

- 10,000 new tokens (held-out, FLORES bits per character): mean 3.57, 3.56; focus 3.63, 3.71; random 5.26, 5.45
  FOCUS-style had an auxiliary vector for 9,277 of 10,000 new tokens; the other 723 fell back to the mean of pieces.
- 20,000 new tokens (held-out, FLORES bits per character): mean 3.63, 3.60; focus 3.60, 3.68; random 5.15, 5.28
  FOCUS-style had an auxiliary vector for 15,442 of 20,000 new tokens; the other 4,558 fell back to the mean of pieces.

Random initialization is the worst in every comparison. Mean of pieces and FOCUS-style differ by at most 0.15 bits per character. The Belebele intervals of all extended variants overlap, so Belebele cannot separate them and bits per character is the more informative column.

## GGUF export

Exported model: `Qwen/Qwen3-1.7B` with the same 10,000 new tokens. Qwen3-0.6B shares Qwen3-1.7B's
tokenizer exactly, so the tokenizer results carry over; the quality numbers above are for 1.7B.
llama.cpp release `b12477`. The converter's pre-tokenizer type is
`qwen2` (fingerprint `e636dc30a262dcc0...`). The converter recognized the extended tokenizer without any change. This is only
valid because the extension leaves the pre-tokenizer untouched, which is checked in code.

**Tokenizer parity:** 2,041 of 2,045 texts (FLORES Urdu,
FLORES English and a stress set with emoji, numbers, mixed script, an empty string and very long
lines) tokenize to identical ids with Hugging Face and llama.cpp. The other 4 texts are not in Unicode NFC form (Arabic diacritics stacked in a different order than NFC puts them). Qwen's tokenizer normalizes to NFC before tokenizing and llama.cpp's BPE tokenizer does not, so the ids differ for such text. For every one of them llama.cpp gives exactly Hugging Face's ids once the text is NFC-normalized first, so the vocabulary and merges are identical. This comes from the base model and llama.cpp, not from the extension. Normalize Urdu to NFC before sending it to a GGUF model (`zubaan.text.normalize_urdu` does). Quantized files:
`qwen3-1.7b-urdu-Q4_K_M.gguf`, `qwen3-1.7b-urdu-Q8_0.gguf`, calibrated with an importance matrix built from Urdu Wikipedia (training split).

## Stage 3: training the new tokens

The extended model (10,000 new tokens, mean-of-pieces initialization) was trained by continued
pretraining on a Kaggle T4 in fp16: 100 steps that train only the new embedding rows, then 700
steps of LoRA (rank 64 on all attention and MLP projections) plus the new rows. Each step is 32
blocks of 1,024 tokens; the data is Urdu Wikipedia (16.05M tokens with the extended tokenizer)
with 10% English Wikipedia mixed in, after removing every line that overlaps FLORES or Belebele.
The old embedding rows were never changed. Design and reasons: `docs/decisions.md`, 2026-11-18.

All three models were then scored on the same texts as the table above (1000 held-out Urdu, 1000 FLORES Urdu and 1000
FLORES English texts, all 900 Belebele questions per language,
float32). The base model reproduced its stage 2 bits per character to three decimals.

![Bits per character of the three models on three text sets](adaptation_quality.png)

| Model | Vocabulary | Urdu tokens/char (FLORES) | Urdu bits/char (held-out) | Urdu bits/char (FLORES) | English bits/char | Belebele Urdu | Belebele English |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` | 151,669 | 0.668 | 2.310 | 2.339 | 1.208 | 33.4% (30.4% to 36.6%) | 44.7% (41.4% to 47.9%) |
| `extended-untrained` | 161,669 | 0.275 | 3.570 | 3.562 | 1.210 | 25.3% (22.6% to 28.3%) | 44.7% (41.4% to 47.9%) |
| `adapted` | 161,669 | 0.275 | 1.486 | 1.718 | 1.066 | 34.0% (31.0% to 37.2%) | 45.9% (42.7% to 49.2%) |

Success checks set before training (`docs/decisions.md`):

- **PASS**: English bits per character within tolerance of the base. 1.066 vs 1.208 (difference -0.142, allowed +0.020).
- **PASS**: Urdu held-out bits per character below the untrained model (must). 1.486 vs 3.570.
- **PASS**: Urdu held-out bits per character at or below the base (stretch). 1.486 vs 2.310.
- **PASS, within noise**: Belebele Urdu acc_char above the base. 0.340 [0.310, 0.372] vs 0.334 [0.304, 0.366]; intervals overlap: not distinguishable from noise.

### How to read it

- **Training repaired the damage of the untrained rows and went past the base.** FLORES Urdu went 2.339 (base), 3.562 (untrained), 1.718 (adapted).
- **FLORES Urdu is the cleaner Urdu number.** The held-out lines come from the same Wikipedia dump as the training text, so they are in-domain and flatter the result (1.486 held-out against 1.718 FLORES).
- **The lower English number (1.208 to 1.066) is not evidence that English got better.** The base is a chat model, whose plain-text likelihood is weaker than a model tuned on plain text, and the English replay is Wikipedia, close to FLORES in style. Neither cause was tested. What it does show is that English was not damaged on this metric.
- **Understanding did not measurably change.** Belebele Urdu is 34.0% (31.0% to 37.2%) against 33.4% (30.4% to 36.6%) for the base; the intervals overlap. Better likelihood from a small continued-pretraining run did not turn into better multiple-choice answers.
- **The gain is not attributed to the tokenizer.** The adapted model trained on 16M tokens of Urdu that the base never saw. The compute-matched control (the base model with its own tokenizer, the same recipe and the same number of tokens, notebook 11) answers whether the new tokens help or hurt at equal cost. It has not been run yet.

### Serving the adapted model

**GGUF.** llama.cpp `b12477`, pre-tokenizer `qwen2` recognized without a converter patch. Tokenizer parity: 2,041 of 2,045 texts give identical ids, the other 4 differ only because the text is not NFC, and 0 differ for real. Training does not touch the tokenizer, so this matches stage 2. Files: `qwen3-1.7b-urdu-adapted-Q4_K_M.gguf`, `qwen3-1.7b-urdu-adapted-Q8_0.gguf`, with an importance matrix from Urdu Wikipedia (training split).

**Quantization cost against the f16 file** (llama.cpp KL-divergence mode, 20 chunks of 512 tokens). All files share one tokenizer, so these per-token numbers compare the files with each other; they are not a language comparison.

| Text | Quantization | Mean KL divergence | Same top token | Perplexity ratio |
| --- | --- | ---: | ---: | ---: |
| FLORES Urdu | Q8_0 | 0.0017 | 96.7% | 1.0036 |
| FLORES Urdu | Q4_K_M | 0.0341 | 85.9% | 1.0247 |
| FLORES English | Q8_0 | 0.0018 | 97.2% | 1.0033 |
| FLORES English | Q4_K_M | 0.0320 | 89.8% | 1.0271 |

**CPU generation speed** (llama.cpp, 4 threads, greedy (temperature 0), median over the sample prompts, tokens per second): F16 6.0, Q4_K_M 14.9, Q8_0 10.6. This compares the files with each other on one Kaggle CPU session; it is not a benchmark.

**vLLM** 0.34.0 on a Tesla T4 (`dtype half`): passed; tokenization identical to `tokenizer.json` on 5 test texts, and an Urdu chat question with thinking off gets an answer in Urdu script. **With thinking allowed, the model wrote an English reasoning block and ended the turn inside it, with no closing tag and no answer** (one greedy sample). Training the chat model on plain text taught it to end documents; serve it with thinking off.

**Ollama** 0.40.16 on a laptop CPU (Q4_K_M, greedy (temperature 0), num_predict 300): with thinking on (Ollama's default) the model answered **1 of 4** prompts; the others ended after the reasoning with no answer. With `think: false` it answered 4 of 4, and 1 of them ran to the token limit. 9 to 13 tokens per second. Ollama used the chat template embedded in the GGUF, not the Modelfile's, so thinking has to be turned off per request (`think: false`, or `ollama run --think=false`).

**Generated text, read by a person** (greedy decoding, details in `docs/decisions.md`): fluent Urdu that answers simple questions, but with repetition loops on open-ended prompts and invented facts (for example Islamabad called the largest city, and inconsistent population figures). This is a 1.7B model after a small continued-pretraining run, not a source of facts.

## Stage 4: restoring chat behavior

Stage 3 trained a chat model on plain text, and with thinking on (Qwen3's default) it then
usually ended its turn after the reasoning, with no answer. Stage 4 fine-tuned the Stage 3 model
on 9,854 conversations (80% Urdu, 20% English, about half with thinking) written by Qwen3-14B-AWQ
and grounded in Urdu Wikipedia passages of the Stage 3 training split, with the loss on the reply
only: LoRA rank 64 on all attention and MLP projections, the new embedding rows frozen, 2 epochs
(140 steps of 16 rows of 4,096 packed tokens) on one T4 in fp16. A sample of 150 conversations was
read before training: 71% passed (Urdu 66%, English 90%), so the training data has wrong words and
facts in about one Urdu answer in three. Design and reasons: `docs/stage4-plan.md` and
`docs/decisions.md`.

**Chat behavior** on 60 hand-written prompts (40 Urdu, 20 English, never shown to the teacher),
greedy decoding, at most 2,048 new tokens with thinking and 768 without. "Answered" means any
reasoning block was closed and an answer followed. A loop is an 8-word run repeated more than
twice.

| Model | Served by | Thinking | Answered | Urdu prompts in Urdu | Ran to the limit | Loops |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| base | vLLM 0.34.0, float16, Tesla T4 | on | 58/60 | 32/39 | 22 | 29 |
| base | vLLM 0.34.0, float16, Tesla T4 | off | 60/60 | 37/39 | 22 | 26 |
| Stage 3 | vLLM 0.34.0, float16, Tesla T4 | on | 13/60 | 8/39 | 8 | 11 |
| Stage 3 | vLLM 0.34.0, float16, Tesla T4 | off | 60/60 | 37/39 | 12 | 12 |
| Stage 4 | vLLM 0.34.0, float16, Tesla T4 | on | 60/60 | 38/39 | 9 | 23 |
| Stage 4 | vLLM 0.34.0, float16, Tesla T4 | off | 60/60 | 38/39 | 7 | 13 |
| Stage 4 Q4_K_M | llama-server, CPU | on | 60/60 | 38/39 | 11 | 18 |
| Stage 4 Q4_K_M | llama-server, CPU | off | 60/60 | 39/39 | 5 | 10 |

**Quality** with the Stage 3 protocol (same texts, float32). The base row is from Stage 3.

| Model | Urdu bits/char (FLORES) | Urdu bits/char (held-out) | English bits/char | Belebele Urdu | Belebele English |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 2.339 | 2.310 | 1.208 | 33.4% (30.4 to 36.6) | 44.7% (41.4 to 47.9) |
| Stage 3 | 1.718 | 1.486 | 1.066 | 34.0% (31.0 to 37.2) | 45.9% (42.7 to 49.2) |
| Stage 4 | 1.735 | 1.534 | 1.074 | 35.1% (32.1 to 38.3) | 50.0% (46.7 to 53.3) |

Success checks set before training (`docs/stage4-plan.md`):

- **PASS**: 1. Thinking on: answer rate within 10 points of the base. 100.0% vs base 96.7% (Stage 3 21.7%).
- **PASS**: 2. Thinking off: at least 95% answered. 100.0%.
- **PASS**: 3. Urdu prompts answered in Urdu script (at least 90% in each mode). thinking on 97.4%, thinking off 97.4%.
- **PASS**: 4. Replies stopped at the token limit: no more than the base. 16 vs base 44.
- **PASS**: 5. Stage 3 gains kept. FLORES Urdu 1.735 (Stage 3 1.718, base 2.339); FLORES English 1.074 (base 1.208); Belebele Urdu 0.351 [0.321, 0.383] (base interval from 0.304). Failed: none.

### How to read it

- **Plain-text likelihood barely moved.** FLORES Urdu went from 1.718 (Stage 3) to 1.735 bits per character, held-out Urdu from 1.486 to 1.534, English from 1.066 to 1.074. Chat tuning traded a little likelihood of Wikipedia-style text for answering questions.
- **The base is a weak bar for Urdu here.** Under greedy decoding the base Qwen3-1.7B loops on most open-ended Urdu prompts, so the token-limit check is easy to pass. The thinking-on answer rate and the reading below say more.
- **Answered is not right.** A fluent wrong answer counts as answered.
- **What a reader sees** (all 240 base and Stage 4 replies, read side by side by Claude, not a native speaker): Stage 4 writes readable, on-topic Urdu where the base mostly loops, and short facts and sums are right. Long answers still slide into repetition and facts are often wrong (the capital of Punjab given as Islamabad, Iqbal born in Multan). The reasoning is in English, as the teacher's was. With thinking off, English reasoning prompts got worse: 1 of 4 right, against 4 of 4 for the base, because the training answers without thinking were short and direct.

### Serving the Stage 4 model

**GGUF.** llama.cpp `b12477`, pre-tokenizer `qwen2` recognized without a converter patch. Tokenizer parity: 2,041 of 2,045 texts give identical ids, the other 4 differ only because the text is not NFC, and 0 differ for real. Training does not touch the tokenizer, so this matches stage 2. Files: `qwen3-1.7b-urdu-chat-Q4_K_M.gguf`, `qwen3-1.7b-urdu-chat-Q8_0.gguf`, with an importance matrix from Urdu Wikipedia (training split).

**Quantization cost against the f16 file** (llama.cpp KL-divergence mode, 20 chunks of 512 tokens). All files share one tokenizer, so these per-token numbers compare the files with each other; they are not a language comparison.

| Text | Quantization | Mean KL divergence | Same top token | Perplexity ratio |
| --- | --- | ---: | ---: | ---: |
| FLORES Urdu | Q8_0 | 0.0015 | 97.1% | 1.0032 |
| FLORES Urdu | Q4_K_M | 0.0288 | 87.3% | 1.0229 |
| FLORES English | Q8_0 | 0.0018 | 97.2% | 0.9999 |
| FLORES English | Q4_K_M | 0.0296 | 89.9% | 1.0270 |

**CPU generation speed** (llama.cpp, 4 threads, greedy (temperature 0), median over the sample prompts, tokens per second): F16 6.3, Q4_K_M 15.0, Q8_0 10.7. This compares the files with each other on one Kaggle CPU session; it is not a benchmark.

**vLLM** 0.34.0 served the merged model in float16 on a Tesla T4 for the chat check above, with the chat template from the model folder; thinking is switched per request with `"chat_template_kwargs": {"enable_thinking": false}`.

**The Q4_K_M file through llama-server** (the same 60 prompts and limits, greedy, 72 minutes on 4 CPU threads): checks 1 to 4 against the base model's vLLM numbers, all pass. The runtimes differ, so small differences from the float16 rows are expected.

- **PASS**: 1. Thinking on: answer rate within 10 points of the base. 100.0% vs base 96.7%.
- **PASS**: 2. Thinking off: at least 95% answered. 100.0%.
- **PASS**: 3. Urdu prompts answered in Urdu script (at least 90% in each mode). thinking on 97.4%, thinking off 100.0%.
- **PASS**: 4. Replies stopped at the token limit: no more than the base. 16 vs base 44.

**Ollama** 0.40.16 on a laptop CPU (Q4_K_M, greedy (temperature 0); num_predict 2048 with thinking, 768 without (notebook 15 limits)): with thinking on (Ollama's default) it answered 4 of 4 prompts (reasoning shown in 4); with `think: false` it answered 4 of 4 prompts. 10 to 15 tokens per second. Ollama uses the chat template embedded in the GGUF, so thinking is on by default and is turned off per request (`think: false`, or `ollama run --think=false`).

## Stage 5: drafters for the Urdu model

In speculative decoding a small *drafter* proposes the next few tokens and the *target* checks
them all in one forward pass; with greedy decoding the target keeps a drafted token only if it is
its own top choice. A drafter must share the target's vocabulary exactly, so the stock Qwen3-0.6B
cannot draft for the Stage 4 model. Stage 5 built two kinds of drafter:

- **A model drafter:** Qwen3-0.6B extended with the same 10,000 Urdu merges, then trained in two
  phases on Kaggle T4s: continued pretraining with the Stage 3 recipe (Urdu Wikipedia with English
  replay, 423 steps), then distillation on 9,854 replies the Stage 4 model wrote itself to the
  Stage 4 training prompts (loss 1 - sum min(p, q), one epoch, the target frozen on the second
  T4).
- **An n-gram drafter:** the runtimes' built-in prompt lookup, which copies a continuation of an
  earlier match of the last few tokens. It needs no model.

Design and reasons: `docs/stage5-plan.md` and `docs/decisions.md`.

**Acceptance** (teacher-forced, per drafted token, against the Stage 4 model) on its Urdu chat
answers without loops, with 95% intervals:

| Drafter | Thinking off | Thinking on |
| --- | --- | --- |
| Qwen3-0.6B extended, untrained | 0.142 [0.073, 0.227] | 0.243 [0.160, 0.315] |
| after continued pretraining | 0.637 [0.594, 0.683] | 0.657 [0.616, 0.687] |
| after distillation | 0.751 [0.710, 0.794] | 0.768 [0.736, 0.795] |

**Speed on a laptop CPU** (llama-server b12477, 4 threads of an Intel Core i5-8400H, Q8_0 unless
named). 58 hand-written chat prompts (39 Urdu, 19 English), greedy, thinking off, at most 256 new
tokens, one request at a time, each setup right after its baseline. Speedup is words per second
against the same target without a drafter, with a paired bootstrap interval over prompts; words
per second, not tokens per second, because the tokenizers differ.

![Words per second per setup on the laptop CPU](drafting_speed.png)

| Setup | Urdu words/s | English words/s | Urdu speedup [95% CI] | English speedup [95% CI] | Replies unchanged |
| --- | ---: | ---: | --- | --- | ---: |
| Stage 4, no drafter | 6.05 | 6.56 |  |  |  |
| Stage 4 + distilled drafter | 6.15 | 6.02 | 1.017 [0.949, 1.093] | 0.919 [0.885, 0.959] | 58/58 |
| Stage 4 + n-gram | 8.17 | 6.30 | 1.350 [1.235, 1.465] | 0.961 [0.939, 0.997] | 58/58 |
| stock Qwen3-1.7B, no drafter | 2.27 | 5.86 |  |  |  |
| stock Qwen3-1.7B + Qwen3-0.6B | 2.19 | 5.29 | 0.965 [0.919, 1.008] | 0.903 [0.850, 0.955] | 54/58 |
| Stage 4 Q4_K_M, no drafter | 10.55 | 9.70 |  |  |  |
| Stage 4 Q4_K_M + distilled Q4_K_M | 9.06 | 8.57 | 0.858 [0.769, 0.952] | 0.884 [0.823, 0.937] | 24/58 |

The Urdu speedups split by whether the baseline reply loops (an 8-word run repeated more than twice) or runs to the token limit. Loops are easy to draft:

| Setup | No loop | Loop or limit |
| --- | --- | --- |
| Stage 4 + distilled drafter | 0.917 [0.853, 0.989], n 27 | 1.083 [0.998, 1.180], n 12 |
| Stage 4 + n-gram | 1.151 [1.086, 1.218], n 27 | 1.495 [1.339, 1.655], n 12 |
| stock Qwen3-1.7B + Qwen3-0.6B | 0.915 [0.835, 0.979], n 10 | 0.972 [0.922, 1.024], n 29 |
| Stage 4 Q4_K_M + distilled Q4_K_M | 0.818 [0.742, 0.915], n 31 | 0.937 [0.758, 1.086], n 8 |

**On a GPU** (vLLM 0.34.0 on one Tesla T4, float16, the same prompts and
settings, k 3 unless named). A target pass is one forward pass of the 1.7B model;
words per pass = words / (generated tokens - accepted drafted tokens).

| Setup | Urdu tokens per pass | Urdu words per pass | English words per pass | Replies unchanged | SM clock (MHz) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stage 4, no drafter | 1 | 0.835 | 0.806 |  | 465 |
| Stage 4 + continued-pretraining drafter | 2.678 | 2.214 | 2.083 | 53/58 | 1020 |
| Stage 4 + distilled drafter | 2.958 | 2.460 | 2.232 | 53/58 | 1020 |
| Stage 4 + distilled drafter, k 5 | 3.691 | 3.110 | 2.701 | 53/58 | 1005 |
| Stage 4 + n-gram | 1.759 | 1.457 | 0.857 | 53/58 | 960 |
| stock Qwen3-1.7B, no drafter | 1 | 0.282 | 0.674 |  | 480 |
| stock Qwen3-1.7B + Qwen3-0.6B | 2.882 | 0.827 | 1.821 | 49/58 | 1035 |

**Are the replies unchanged?** On llama.cpp 194 of 232 drafted replies are identical to the same target's replies without a drafter, so success check 1 fails as the plan defined it. By setup: Stage 4 + distilled drafter 58/58, Stage 4 + n-gram 58/58, stock Qwen3-1.7B + Qwen3-0.6B 54/58, Stage 4 Q4_K_M + distilled Q4_K_M 24/58.

A diagnostic run on the Q4_K_M file found the cause: without any drafter, the Q4_K_M target's replies with llama.cpp's weight repacking on and off are identical in only 17 of 58; n-gram drafting, which loads no second model, changes replies too (25 of 58 identical); with `--no-repack` the distilled drafter's replies are identical in 57 of 58. llama.cpp's CPU kernels on this build are not batch-invariant: checking several drafted tokens in one batch takes another kernel path, which rounds differently, strongly so in the repacked Q4_K path and rarely at Q8_0. The acceptance rule (keep a token only if it is the target's top token) is unchanged, so a changed reply is still the target's own greedy text, under different rounding.

On vLLM 90.0% of drafted replies are identical (reported, not judged). The 4 drafter setups of the Stage 4 model wrote the same 58 replies as each other, n-gram included, so the differences come from the target's verification pass, not from the drafters.

Success checks set before training (`docs/stage5-plan.md`):

1. **Lossless** (fail): 194 of 232 replies identical on llama.cpp (see above).
2. **Vocabulary** (pass): same tokenizer, 161,669 embedding rows in drafter and target, 0 real GGUF parity mismatches in 2,045 texts.
3. **Distillation helps** (pass): Urdu acceptance 0.142 < 0.637 < 0.751 (thinking off) and 0.243 < 0.657 < 0.768 (on), intervals separated.
4. **Real speedup** (pass): Stage 4 + n-gram 1.350 [1.235, 1.465] in Urdu on the laptop CPU.
5. **The Urdu gap** (reported): Urdu/English words per second 0.413 for the stock pair, 1.297 for Stage 4 + n-gram.

### How to read it

- **The n-gram drafter carries the CPU speedup, and not only through loops.** On Urdu prompts whose reply does not loop it is 1.151 [1.086, 1.218]. It costs almost nothing per step, and Urdu replies repeat more of themselves and of the prompt than English ones do.
- **The distilled drafter is accepted often but does not pay on a CPU** (1.017 [0.949, 1.093]). A 0.6B draft step costs about a third of a 1.7B target step, which the plan named as its main risk. The stock pair does no better (0.965 [0.919, 1.008]).
- **Most of the Urdu gain is the tokenizer.** Without any drafter, Urdu/English words per second goes from 0.387 (stock) to 0.923 (Stage 4); Stage 4 + n-gram takes it to 1.297.
- **Drift.** The first setup, run again at the end of the suite, ran 1.080 times as fast in Urdu and 0.992 in English, with 58 of 58 replies identical. Differences of a few percent between setups far apart in the run are not resolved; each drafter ran right after its own baseline.
- **On a GPU, Urdu now needs fewer target passes per word than English.** With the distilled drafter the Stage 4 model writes 2.46 Urdu words per target pass (2.23 English); the stock pair writes 0.83 (1.82 English). Tokens per pass cannot be compared across tokenizers; words per pass can.
- **No vLLM speedup is claimed.** The T4 ran at its power cap throughout; the runs without a drafter got a median SM clock of 465 to 480 MHz and the drafter runs 960 to 1035, so their words-per-second ratios mix the drafter's gain with the clock (notebook 18).

### Serving the Stage 4 model with a drafter

The drafter GGUFs (Q8_0 and Q4_K_M) passed the same tokenizer parity check as the target. With
llama.cpp's `llama-server` (b12477), n-gram drafting, the fastest Urdu setup measured on CPU:

```bash
llama-server -m qwen3-1.7b-urdu-chat-Q8_0.gguf --jinja -c 4096 \
  --spec-type ngram-simple --spec-ngram-simple-size-n 2 --spec-ngram-simple-size-m 4
```

With the distilled drafter (no speedup on the laptop CPU; on vLLM it made the most words per pass
at k 3):

```bash
llama-server -m qwen3-1.7b-urdu-chat-Q8_0.gguf --jinja -c 4096 \
  -md qwen3-0.6b-urdu-drafter-distilled-Q8_0.gguf --spec-type draft-simple --spec-draft-n-max 3
```

At Q4_K_M, add `--no-repack` if replies must match the no-drafter replies exactly; it costs
speed. With vLLM (float16 on a T4), the drafter folder or n-gram goes in `--speculative-config`:

```bash
vllm serve stage4 --dtype half --max-model-len 4096 --speculative-config \
  '{"method": "draft_model", "model": "drafter", "num_speculative_tokens": 3}'
```

Here `stage4` and `drafter` are the two model folders (notebook 14's `tuned/model/` and notebook
21's `distilled/run/model/`). For n-gram the config is
`{"method": "ngram", "num_speculative_tokens": 3, "prompt_lookup_min": 2, "prompt_lookup_max": 4}`.

Ollama 0.40.16 stores a `DRAFT` model but does not use it, so it serves the target alone.

## Limitations

- The stage 2 rows are untrained; the stage 3 section shows the trained model. It is one
  small continued-pretraining run (one seed, 26M tokens, one T4), its gain is not yet
  attributed to the tokenizer, and its chat behavior has known problems (see above).
- Stage 4 is one short chat fine-tune on teacher-written data that is about two thirds
  clean in Urdu; its replies were judged by Claude, not a native speaker, and its
  chat numbers are behavior counts on 60 prompts, not a benchmark.
- Stage 5's speeds are one laptop CPU and one power-capped T4, 58 prompts with greedy
  decoding and short replies (at most 256 tokens); other hardware, batching or sampling
  can change which drafter wins.
- Belebele zero-shot is a coarse test for a 1.7B model: the base model is only a few points above
  chance, and the intervals of the variants overlap.
- One seed and one Urdu corpus (Wikipedia, which is formal register). Social-media or
  conversational Urdu may tokenize differently.
- Bits per character was measured on 1000 texts of at most
  400 characters per set, in float32.

## Reproduce

Hardware and software: Linux-6.18.55+-x86_64-with-glibc2.39, Python 3.13.16,
zubaan 0.0.1, transformers 5.20.2, tokenizers 0.23.3, torch 2.11.0+cu130, huggingface_hub 1.33.0, datasets 4.8.5. Model revision
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.

```bash
uv run zubaan extend learn   --config configs/extend-qwen3.yaml
uv run zubaan extend sweep   --config configs/extend-qwen3.yaml
# GPU, see notebooks/02_extend_quality_qwen3.ipynb
uv run zubaan extend quality --config configs/extend-qwen3.yaml
uv run zubaan report extend
# stage 3 (GPU, notebooks 07 to 10): adapt prepare, run, merge, eval; export all and check
# stage 4 (notebooks 12 to 16): tune check, tune filter (laptop), tune run, tune merge, export all
# stage 5 (notebooks 17 to 22): draft build, adapt (drafter), draft replies, draft distill,
#   draft merge, audit acceptance; draft suite and draft evaluate on the laptop
```
