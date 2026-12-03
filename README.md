# zubaan

**Urdu users pay more and wait longer for AI than English users. zubaan measures that gap and produces a faster, cheaper model you can actually deploy.**

## The problem

LLM tokenizers were built mostly from English. An Urdu word is often split into several tokens where an English word needs one, so the same message in Urdu costs more, generates more slowly, and fills the context window faster. On Qwen3, the same sentences cost 3.14 times as many tokens in Urdu as in English.

Speculative decoding, the standard way to speed up generation, also works worse for low-resource languages, because small draft models predict them poorly.

zubaan extends the tokenizer with Urdu tokens, trains the model to use them, restores its chat behavior, builds drafters that share the new vocabulary, and exports the result to GGUF, Ollama and vLLM.

## Results

Qwen3-1.7B, stock against zubaan, on a laptop CPU (Intel Core i5-8400H, 4 threads) with llama-server b12477:

| | Stock Qwen3-1.7B | zubaan |
| --- | ---: | ---: |
| Urdu token cost relative to English | 3.14x | 1.29x |
| Urdu chat, words per second (Q4_K_M) | 3.24 | 9.21 |
| Urdu chat with n-gram drafting, words per second (Q4_K_M) | | 12.77 |
| Urdu time to first token, summarization (Q4_K_M) | 4.32 s | 1.85 s |
| FLORES Urdu bits per character (lower is better) | 2.339 | 1.735 |

The zubaan model answers Urdu 2.5x to 2.9x as fast as the stock model at the same quantization, with English speed unchanged. On vLLM (one T4), Urdu chat is 2.97x as fast with both models decoding at the same token rate. Speed is reported in words per second, not tokens per second, so the two tokenizers are compared fairly.

The whole project in one page: [final report](https://github.com/Hashir-Aziz123/zubaan/blob/main/docs/reports/final-report/index.md). The benchmark in detail: [benchmark report](https://github.com/Hashir-Aziz123/zubaan/blob/main/docs/reports/benchmark/index.md).

## CLI

| Command | What it does |
| --- | --- |
| `zubaan data` | Download FLORES-200 and build an Urdu Wikipedia corpus |
| `zubaan audit` | Tokenizer cost and draft acceptance rates, Urdu against English |
| `zubaan extend` | Add Urdu merges to a tokenizer and initialize the new embeddings |
| `zubaan export` | GGUF (with a tokenizer parity check), Ollama and vLLM configs |
| `zubaan adapt` | Continued pretraining so the model learns its new tokens |
| `zubaan tune` | Short instruction tuning that restores chat behavior |
| `zubaan draft` | Drafters that share the extended vocabulary, and a speed suite |
| `zubaan bench` | End-to-end benchmark: words per second, time to first token, quality |
| `zubaan report` | Markdown reports with charts |

Every command takes a YAML config (`--config`, examples in `configs/`) and supports `--json`. GPU steps run on Kaggle through the notebooks in `notebooks/`.

## Install

```bash
git clone https://github.com/Hashir-Aziz123/zubaan.git && cd zubaan
uv sync --extra audit      # add --extra export, train, bench or report as needed
```

## Quick start

```bash
uv run zubaan data flores
uv run zubaan audit fertility \
  --tokenizer Qwen/Qwen3-1.7B \
  --corpus data/flores_urd.txt \
  --reference data/flores_eng.txt

uv run zubaan extend run --config configs/export-qwen3-0.6b.yaml
uv run zubaan export all --config configs/export-qwen3-0.6b.yaml
```

Serve the exported model:

```bash
llama-server -m qwen3-1.7b-urdu-chat-Q4_K_M.gguf --jinja -c 4096
# or
ollama create qwen3-urdu-chat -f Modelfile
```

Detailed guides for each stage are in [docs/](https://github.com/Hashir-Aziz123/zubaan/blob/main/docs/index.md).

## Development

```bash
uv sync --group dev
uv run pytest
uv run ruff check .
```

## License

Apache License 2.0.
