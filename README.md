# zubaan

**Urdu users pay more and wait longer for AI than English users. zubaan measures that gap and produces a faster, cheaper model you can actually deploy.**

zubaan is a CLI and Python library that takes a model from "how much does Urdu cost here?" to a deployable GGUF, Ollama or vLLM model that reads and writes Urdu with far fewer tokens, plus drafters for speculative decoding and a benchmark that compares it fairly with the original. Urdu is the flagship language and the Qwen3 family the tested models; the code is language-agnostic where it can be.

## The problem

LLM tokenizers were built mostly from English. An Urdu word is often split into several tokens where an English word needs one, so the same message in Urdu:

- costs more (you pay per token),
- generates more slowly (one forward pass per token),
- fills the context window faster.

On Qwen3, the same FLORES-200 sentences cost 3.14 times as many tokens in Urdu as in English.

Speculative decoding, the standard way to speed up generation, also works worse for low-resource languages: small draft models predict them poorly, so fewer drafted tokens are accepted (Qwen3-0.6B drafting for Qwen3-1.7B: 0.573 acceptance in Urdu against 0.632 in English).

Research has shown fixes for both: extend the tokenizer with target-language tokens and adapt the model, and train a drafter for the language. What was missing is a practical path from those papers to a model a developer can deploy. zubaan is that path.

## Results

Qwen3-1.7B, extended with 10,000 Urdu tokens, adapted and chat-tuned on free Kaggle T4 GPUs, against the stock Qwen3-1.7B.

| Measure | Stock Qwen3-1.7B | zubaan model |
| --- | ---: | ---: |
| Urdu token cost relative to the same English text (FLORES-200) | 3.14x | 1.29x |
| Urdu prompt tokens per word (summarization set) | 3.25 | 1.41 |
| FLORES Urdu bits per character (lower is better) | 2.339 | 1.735 |
| FLORES English bits per character | 1.208 | 1.074 |
| Belebele Urdu accuracy | 33.4% | 35.1% (no detectable change) |
| Urdu chat, words per second, Q4_K_M, laptop CPU | 3.24 | 9.21 |
| Urdu chat with n-gram drafting, words per second, Q4_K_M | | 12.77 |
| Urdu time to first token, summarization, Q4_K_M | 4.32 s | 1.85 s |
| Urdu quality lost to Q4_K_M quantization (bits per character, estimate) | 0.037 | 0.009 |

- **Speed.** At the same quantization the zubaan model answers Urdu 2.45 to 2.92 times as fast as the stock model in words per second, prefill included, across greedy chat, sampled chat and summarization. English speed is unchanged. The zubaan Q4_K_M answers Urdu as fast as the stock model answers English.
- **Chat behavior.** It answers with thinking on and off (60 of 60 prompts each) and answers Urdu questions in Urdu (38 to 39 of 39), also as a 4-bit GGUF in llama.cpp and Ollama.
- **Drafters.** n-gram drafting (no second model) adds 1.35x to 1.49x on greedy Urdu generation on a CPU. A distilled 0.6B drafter with the extended vocabulary is accepted 0.75 per token in Urdu (0.14 untrained) and saves the most target passes on a GPU (2.46 Urdu words per pass against 0.83 for the stock pair), but costs too much to pay on a CPU.
- **Tokenizer safety.** English tokenization is byte-for-byte identical to the base, Urdu round-trips, and the GGUF files give the same token ids as Hugging Face on 2,041 of 2,045 test texts (the other 4 differ only because they are not in Unicode NFC form).

Hardware and versions: speed on a laptop CPU (Intel Core i5-8400H, 4 threads, 8 GB RAM) with llama-server b12477, thinking off, one request at a time, 95% paired bootstrap intervals in `docs/decisions.md`. Training on one Kaggle T4 (fp16). vLLM 0.34.0 and Ollama 0.40.16 serve the model.

### Limitations

- **A research artifact, not a reliable assistant.** The Urdu answers are better than the base model's but often wrong on facts, and long answers can loop. English reasoning with thinking off got slightly worse after chat tuning.
- **Tested on Qwen3 only** (byte-level BPE, tied embeddings, ChatML). Other model families need more work.
- **The quality gain is not yet attributed to the tokenizer.** A compute-matched control run (the base model trained with the same recipe) is ready but optional; see [docs/stage3-control-run.md](docs/stage3-control-run.md).
- **The stock model loops on many Urdu prompts** (27 of 39 hit the reply limit), so the two models are timed on different texts. Words per second remains fair across tokenizers.
- **Generated data was reviewed by Claude, not a native Urdu speaker** (71% of a 150-conversation sample passed).
- **No GPU speed claims.** The Kaggle T4's power cap holds plain decoding at a low clock, so GPU results are reported in target passes, not seconds.
- **n-gram drafting helps only with greedy or low-temperature decoding**; with Qwen3's default sampling it gives 0.92x to 0.98x.

## Pipeline

One command per stage. Every command is driven by a YAML config in `configs/` and prints JSON with `--json`. GPU steps run on Kaggle through the notebooks in `notebooks/`, which install this package and call the same functions.

| Command | What it does | Guide |
| --- | --- | --- |
| `zubaan data` | Downloads FLORES-200 and builds a cleaned Urdu Wikipedia corpus with FLORES and Belebele overlap removed | [Stage 1](docs/stage1-usage.md) |
| `zubaan audit` | Tokens per word and cost multiplier on parallel text, the same for several tokenizers, and draft/target acceptance rates | [Stage 1](docs/stage1-usage.md) |
| `zubaan extend` | Learns Urdu BPE merges that cannot touch English, adds them as real merges, initializes the new embeddings, saves and verifies the model | [Stage 2](docs/stage2-usage.md) |
| `zubaan export` | GGUF with a tokenizer parity check and an Urdu importance matrix, Q4_K_M and Q8_0, Ollama Modelfile, vLLM config | [Stage 2](docs/stage2-usage.md) |
| `zubaan adapt` | Continued pretraining on one free GPU: the new rows first, then LoRA, with English replay; merge and verify | [Stage 3](docs/stage3-usage.md) |
| `zubaan tune` | Restores chat behavior: a chat check for any server, generated Urdu and English conversations with thinking traces from Qwen3-14B, short LoRA SFT | [Stage 4](docs/stage4-usage.md) |
| `zubaan draft` | Drafters that share the extended vocabulary (distilled Qwen3-0.6B, n-gram), acceptance on chat replies, a speed suite with paired speedups | [Stage 5](docs/stage5-usage.md) |
| `zubaan bench` | End-to-end benchmark through llama-server: words per second, time to first token, reading speed, paired comparisons, and a quality table next to speed | [Stage 6](docs/stage6-plan.md) |
| `zubaan report` | Markdown reports with charts from saved results | [Reports](#reports) |

## Fair metrics

Tokens per second cannot be compared across tokenizers, because a better tokenizer packs more text into each token. zubaan reports words per second instead:

**Words per second = tokens per second ÷ tokens per word**

For example, 40 tokens/s at 4.0 tokens per word is 40 ÷ 4.0 = 10 words/s, while 38 tokens/s at 1.8 tokens per word is 38 ÷ 1.8 ≈ 21 words/s. The second model is slower per token but twice as fast for the reader.

Quality is compared with bits per character for the same reason: per-token perplexity rewards a tokenizer that cuts text into more, easier pieces.

## Install

From source, with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/Hashir-Aziz123/zubaan.git && cd zubaan
uv sync --extra audit                       # audits and tokenizer work
uv sync --extra audit --extra report        # plus charts
uv sync --extra audit --extra export        # plus GGUF export (needs llama.cpp b12477, see Stage 2)
uv sync --extra train                       # training, usually on Kaggle
uv sync --extra bench                       # benchmarking running servers
```

The core install (`typer`, `rich`, `pydantic`, `pyyaml`) runs on a CPU-only machine; heavy dependencies are optional extras.

## Quick start

Measure the tax for any Hugging Face tokenizer:

```bash
uv run zubaan data flores
uv run zubaan audit fertility \
  --tokenizer Qwen/Qwen3-1.7B \
  --corpus data/flores_urd.txt \
  --reference data/flores_eng.txt
uv run zubaan audit compare --config configs/audit-compare.yaml
```

Extend a model and export it:

```bash
uv run zubaan extend run --config configs/export-qwen3-0.6b.yaml
uv run zubaan export all --config configs/export-qwen3-0.6b.yaml
```

Serve the exported model:

```bash
llama-server -m qwen3-1.7b-urdu-chat-Q4_K_M.gguf --jinja -c 4096
# or, next to the generated Modelfile:
ollama create qwen3-urdu-chat -f Modelfile
```

Normalize Urdu to NFC before sending it to a GGUF model (`zubaan.text.normalize_urdu` does this); llama.cpp has no NFC normalizer. To turn thinking off per request, send `"chat_template_kwargs": {"enable_thinking": false}` to llama-server or vLLM, or `"think": false` to Ollama. For n-gram drafting in llama-server and vLLM, see [Stage 5](docs/stage5-usage.md).

Benchmark the result against the stock model:

```bash
uv run zubaan bench prompts --n 20
uv run zubaan bench run --config configs/bench-laptop.yaml
uv run zubaan bench quality
```

## Reproducing the model

Each stage's guide lists its commands, configs and Kaggle notebooks. In order:

1. Stage 1: audit the base model ([guide](docs/stage1-usage.md)).
2. Stage 2: extend Qwen3-1.7B with 10,000 Urdu tokens and export it (notebook 03, Kaggle CPU).
3. Stage 3: continued pretraining, about 9.4 hours on one T4 (notebooks 05 to 10).
4. Stage 4: generate conversations with Qwen3-14B-AWQ and run SFT (notebooks 12 to 16).
5. Stage 5: extend, train and distill the Qwen3-0.6B drafter (notebooks 17 to 22).
6. Stage 6: the laptop benchmark (`configs/bench-laptop.yaml`).

The whole pipeline fits in the free Kaggle allowance (P100 or 2x T4, about 30 GPU hours a week) plus an 8 GB laptop.

## Reports

- [The Urdu language tax](docs/reports/urdu-language-tax/index.md): what Urdu costs across popular tokenizers, and draft acceptance in Urdu and English.
- [Tokenizer extension](docs/reports/tokenizer-extension/index.md): cost, quality, adaptation, chat repair and drafting, with charts.
- [Decisions](docs/decisions.md): every design decision and measured result, with dates and reasons.
- [Roadmap](docs/roadmap.md).

## Development

```bash
uv sync --group dev
uv run pytest                 # offline, CPU, seconds; slow and gpu markers are skipped
uv run ruff check . && uv run ruff format .
```

See [CLAUDE.md](CLAUDE.md) for architecture rules and conventions.

## References

- Sandler et al. 2025, *The Disparate Impacts of Speculative Decoding* (arXiv 2510.02128).
- Paudel et al. 2026, *Speculative Decoding Across Languages* (arXiv 2605.30580).
- Yamaguchi et al. 2025, *How can we effectively expand the vocabulary of LLMs with 0.01GB of target language text?* (Computational Linguistics).

## License

Apache License 2.0.
