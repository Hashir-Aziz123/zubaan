# Stage 6 usage: benchmark the stock and zubaan models end to end

Stages 2 to 5 each measured their own step. Stage 6 puts the stock Qwen3-1.7B and the Stage 4 model side by side on the same hardware and the same prompts, with what a deployment cares about: words per second with the prompt included, time to first token on long prompts, sampled replies, several requests at once, and quality in the same report.

**Read this first.** On a laptop CPU the Stage 4 model answers Urdu **2.45x to 2.92x** as fast as the stock model at the same quantization, and English at the same speed. An Urdu passage costs 1.41 prompt tokens per word instead of 3.25, so the first word of a summary comes 2.3x sooner. Quality improves (Urdu bits per character 2.339 to 1.735). The fastest Urdu setup is Stage 4 Q4_K_M with n-gram drafting, 12.8 words per second on greedy chat; the stock model gets 3.2.

Status (2026-12-03): **Stage 6 is done.** Publishing (PyPI, the two Hugging Face repositories, the docs site, the blog post) is prepared in `release/` and waits for the author. Results and reasons: `docs/decisions.md`; report: `docs/reports/benchmark/`; the whole project in one page: `docs/reports/final-report/`.

## What is measured

| Metric | Definition | Why |
| --- | --- | --- |
| Words per second | reply words / request seconds, prompt included | the speed a user sees; words, not tokens, because the tokenizers differ |
| Decode words per second | reply words / seconds after the first token | the generation speed alone |
| Time to first token (TTFT) | seconds from the request to the first reply text | mostly the prompt's prefill |
| Reading speed | prompt words / TTFT | where the tokenizer shows before any reply is written |
| Prompt tokens per word | the server's prompt token count / prompt words | the prompt's cost |
| Stage 4 / stock | words per second ratio on the same prompts, 95% paired bootstrap interval | the comparison |

Groups are summed, not averaged over ratios, so a long reply weighs more than a short one. Example: two Urdu requests with 100 and 300 prompt words and TTFTs of 1 s and 2 s read (100 + 300) / (1 + 2) = 133 words per second.

## Run it on a laptop

```bash
uv sync --group dev --extra audit --extra report
# the summarization set: the first 20 Belebele passages in Urdu and the same 20 in English
uv run zubaan bench prompts --n 20
# every setup on every workload through llama-server (resumable)
uv run zubaan bench run --config configs/bench-laptop.yaml
# quality next to speed, from saved results of earlier stages
uv run zubaan bench quality
# the report: docs/reports/benchmark/index.md and a chart
uv run zubaan report bench
```

`configs/bench-laptop.yaml` lists the setups (a GGUF, optionally an n-gram or draft-model drafter), the workloads and which setup is compared with which (`references`, `baseline`). The GGUFs come from Stage 4's export (`outputs/adapted-export/`), Qwen's official `Qwen3-1.7B-Q8_0.gguf`, and a stock Q4_K_M made with the same Urdu importance matrix (`zubaan export all --config configs/export-base-qwen3-1.7b.yaml`).

Two settings matter:

- **`--cache-ram 0`** (the default in `server_args`): llama-server b12477 otherwise keeps earlier prompts in RAM, and a prompt sent again skips its prefill.
- **Resumable:** each setup and workload is saved as `<setup>__<workload>.json`; a stopped run continues where it stopped, and a saved result measured with other settings is refused, not reused.

The full laptop run takes about 5 hours (i5-8400H, 4 threads). The first setup's first workload runs again at the end to measure drift.

## Run it on vLLM (Kaggle)

`notebooks/23_bench_vllm.ipynb` serves both models with vLLM on one T4 (float16, no drafter) and sends the chat and summarization prompts at 1, 4 and 16 requests in flight. Input: the output of notebook 14 (`tuned/model/`); accelerator GPU T4 x2; internet on; about 1 GPU hour. Download `bench_vllm.zip`, unzip it into `reports/bench_vllm/`, and `zubaan report bench` adds the vLLM section.

The T4 runs at its power cap and slows as it heats, so the second version of the notebook:

- serves both models at once and runs every workload on both back to back, in alternating order, after a 3-minute heat soak;
- turns off prefix caching (`--no-enable-prefix-caching`);
- alternates Urdu and English prompts;
- reports decode tokens per second per language. The two models share the English tokenizer and the architecture, so their English rates should match; the report says whether they did and claims only what survives that check.

## Results

Laptop CPU, Intel Core i5-8400H, 4 threads, llama-server b12477, words per second with the prompt included:

| Workload | Stage 4 / stock, Urdu, Q8_0 | Q4_K_M | English, Q8_0 | Q4_K_M |
| --- | --- | --- | --- | --- |
| Greedy chat (58 prompts) | 2.92x [2.64, 3.24] | 2.84x [2.58, 3.18] | 1.12x | 1.08x |
| Sampled chat (30 prompts) | 2.92x [2.68, 3.15] | 2.76x [2.30, 3.20] | 1.08x | 1.15x |
| Summarization (20 passages per language) | 2.45x [2.36, 2.54] | 2.60x [2.47, 2.74] | 1.01x | 1.03x |

English chat ratios compare different reply texts; on summarization, where the replies are most alike, English is unchanged.

vLLM on one T4 (first run, models served one after the other): Urdu chat at one request in flight 2.97x, with both models decoding at the same token rate (62 tokens per second), so the laptop result carries over to the GPU. The other vLLM ratios include GPU drift and are reported as numbers at equal token rate (`docs/reports/benchmark/`).

## Which setup to serve

- **Urdu on a CPU:** the Stage 4 Q4_K_M. Add n-gram drafting (`--spec-type ngram-simple`) for greedy or low-temperature decoding; with sampling it does not help.
- **English:** either model; the speed is the same.
- **Quality:** the Stage 4 Q4_K_M loses an estimated 0.009 Urdu bits per character to quantization (the stock Q4_K_M 0.037).

```bash
llama-server -m qwen3-1.7b-urdu-chat-Q4_K_M.gguf --jinja -c 4096 \
  --spec-type ngram-simple --spec-ngram-simple-size-n 2 --spec-ngram-simple-size-m 4
```

## Limitations

- The stock model loops on most Urdu greedy chat prompts (27 of 39 hit the token limit at Q8_0), so the two models are timed on different texts. Words per second stays fair across tokenizers; a loop is not a useful reply.
- One laptop and one GPU type. The ratios should carry over better than the absolute speeds.
- The Urdu summarization instruction was written by Claude, not a native speaker.
- Speed is not correctness: Stage 4's Urdu answers are often wrong on facts.
