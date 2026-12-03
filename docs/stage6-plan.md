# Stage 6 plan: benchmark and release

Written 2026-12-02. The author approved the chunk list in conversation the same day and asked for chunks 1 to 4 and the chunk 5 notebook to be done in one go; this file records the design behind them. Decisions and results go to `docs/decisions.md`.

## Why this stage exists

Stages 1 to 5 each measured their own step: the tokenizer's cost (Stage 2), quality after training (Stage 3), chat behavior (Stage 4), drafters (Stage 5). Stage 6 puts the stock Qwen3-1.7B and the Stage 4 model side by side end to end, on the same hardware and prompts, with the measurements a deployment cares about and Stage 5 left out: time to first token on longer prompts, longer replies, sampling, and several requests at once. Quality goes in the same report as speed.

No training and no new model.

## Decisions

1. **Laptop first.** llama-server b12477 on the laptop CPU (4 threads) carries the speed claims, as in Stage 5. One optional Kaggle notebook (chunk 5) measures vLLM with several requests in flight; the T4's power cap means its numbers come with the GPU clock and are not speed claims.
2. **Setups (laptop).** The stock model and the Stage 4 model at the same quantization, each alone and with n-gram drafting:
   - Q8_0: stock (Qwen's official file) and Stage 4, each with and without n-gram.
   - Q4_K_M: stock and Stage 4, plus Stage 4 with n-gram. Qwen publishes no Q4_K_M, so the stock one is quantized here with the same Urdu imatrix and settings as the Stage 4 model (`configs/export-base-qwen3-1.7b.yaml`). Neither model is favored by its calibration.
   - The distilled drafter is left out: Stage 5 measured it at 1.02x on this CPU. n-gram needs no second model, so the stock model gets it too; that makes "Stage 4 against stock" fair for the best setup of each.
3. **Workloads (laptop), all with thinking off and one request at a time:**
   - `chat_greedy`: the 58 chat-check prompts with a reply language, greedy, 256 tokens. The Stage 5 setting, so the two stages can be checked against each other.
   - `chat_sampled`: 15 Urdu and 15 English of them, Qwen3's non-thinking sampling (temperature 0.7, top-p 0.8, top-k 20), a fixed seed per request, 512 tokens. Longer replies, and the decoding most users run.
   - `summarize`: the first 20 Belebele passages in Urdu and the same 20 in English, each with a request to summarize it in two or three sentences, greedy, 192 tokens. A parallel set: the same content in both languages, so the time to first token shows what each tokenizer costs on the prompt. The Urdu instruction was written by Claude, not a native speaker.
4. **Metrics,** all per request and summed per language (sums, not means of ratios):
   - words per second (reply words over request seconds, prefill included) and decode words per second;
   - time to first token (TTFT) and **reading speed** = prompt words / TTFT;
   - prompt tokens per word (from the server's usage counts);
   - comparisons by paired bootstrap over prompts (`draft.suite.paired_speedup`): against the same model without a drafter, and against the stock model at the same quantization (`references` in the config), for words per second and for TTFT.
   - The drift repeat of Stage 5: the first setup's first workload runs again at the end.
   - With greedy decoding, the share of replies identical to the setup's baseline.
5. **Quality next to speed, from saved results only** (`zubaan bench quality`): bits per character and Belebele of the float models (Stages 3 and 4), and the quantization cost of the GGUFs (mean KL divergence from f16 and same top token, `zubaan export check`). For quantized files, bits per character is estimated from the float value and llama.cpp's perplexity ratio on the same FLORES text, and labelled as an estimate. The stock Q4_K_M's cost is measured on the laptop with the same check notebook 16 ran on Stage 4.
6. **Concurrency (chunk 5, notebook 23):** vLLM 0.34 on one T4, float16, no drafter, the stock and Stage 4 models, the chat and summarization sets at 1, 4 and 16 requests in flight. Throughput = all reply words / wall seconds of the batch.

## Chunks

0. Plan (this file).
1. **Benchmark runner** (`bench/runner.py`, `zubaan bench run`): workloads from a config, streamed and timed requests with optional concurrency, per-setup llama-server, resumable results, summaries and comparisons, Markdown. Tested offline with fake streams.
2. **Prompt sets** (`zubaan bench prompts`): the summarization set from Belebele, matched across languages by passage; the chat set is the Stage 4 chat check.
3. **Quality table** (`bench/quality_table.py`, `zubaan bench quality`).
4. **The laptop runs** (`configs/bench-laptop.yaml`): about 5 hours of CPU, in several sittings if needed.
5. **vLLM concurrency** (notebook 23, about 1 to 1.5 GPU hours, optional).
6. **The final report:** the whole story from the Stage 1 audit to the benchmark.
7. **Release:** docs site, README, PyPI (TestPyPI first), Hub decisions, blog post; anything public only with the author's go-ahead.

## Risks

- **The laptop has 8 GB of RAM** and Claude Code stops long background jobs when memory runs low. The run is resumable per setup and workload.
- **Drift over hours.** The drift repeat measures it; comparisons are between setups that ran close together where possible (each drafter right after its baseline).
- **Sampling makes replies differ between setups,** so sampled comparisons are words per second over different texts, paired by prompt, not identical-reply checks.

## Status

- [x] Chunk 0: plan (2026-12-02)
- [x] Chunk 1: runner (2026-12-02)
- [x] Chunk 2: prompt sets (2026-12-02)
- [x] Chunk 3: quality table (2026-12-02)
- [x] Chunk 4: laptop runs (2026-12-02; results in `docs/decisions.md`)
- [x] Chunk 5: notebook 23 run on Kaggle (2026-12-02); reviewed, and a second version written (2026-12-03, `docs/decisions.md`): its rerun is optional
- [x] Chunk 6: final report (`docs/reports/final-report/`) and benchmark report (`zubaan report bench`, 2026-12-03)
- [x] Chunk 7: release prepared (2026-12-03): docs site builds, package 0.1.0 builds and passes `twine check`, Hub decision and model cards, blog post draft (`release/`). Publishing (PyPI, Hub, Pages) waits for the author
