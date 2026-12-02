# Where we left off (2026-12-02)

Stages 1 to 5 are done. **Stage 6 (benchmark and release) is in progress:** chunks 0 to 4 are done, and notebook 23 (chunk 5) is written and waiting to run on Kaggle. The plan is in `docs/stage6-plan.md`, and every decision and result is in `docs/decisions.md` (see the last three entries). Everything is committed and pushed to `main`. To resume, tell Claude: "read continue.md and pick up from there".

## Next steps

1. **Run notebook 23 on Kaggle (the author; optional, about 1 to 1.5 GPU hours).** It serves the stock and Stage 4 models on vLLM and sends the chat and summarization prompts with 1, 4 and 16 requests in flight.
   - Notebook: `notebooks/23_bench_vllm.ipynb`, pinned to `e67cc99`.
   - Input (**Add Input > Notebooks**): the output of `14_tune_sft` (`tuned/model/`).
   - Accelerator **GPU T4 x2**, internet **on**, no secret.
   - Run it with **Save Version > Save & Run All**, then put `bench_vllm.zip` from the Output tab in `reports/`.
   - Claude then checks it and records the result. The T4's power cap means the numbers come with the GPU clock and are a comparison of the two models, not a speed claim.
2. **Optional rerun (laptop, about 40 minutes):** `stage4_q8` and `stage4_q8_ngram` back to back. A memory stop put them 3.5 hours apart, so the 1.1x n-gram gain at Q8_0 is not claimed. Delete the six files `reports/bench/stage4_q8__*.json` and `reports/bench/stage4_q8_ngram__*.json`, then run `uv run zubaan bench run --config configs/bench-laptop.yaml`. Note that the stock Q8_0 to Stage 4 Q8_0 comparison then spans more time.
3. **Chunk 6, the final report:** the whole story from the Stage 1 audit to the benchmark, with quality next to speed. No compute needed, unless the report should include notebook 23.
4. **Chunk 7, release:** docs site, README, PyPI (TestPyPI first), Hub decisions, blog post. Nothing public without the author's go-ahead.

## Stage 6 results so far (laptop CPU, i5-8400H, 4 threads, llama-server b12477)

Stage 4 against the stock Qwen3-1.7B at the same quantization, Urdu words per second with the prompt's prefill included:

| Workload | Q8_0 | Q4_K_M |
| --- | ---: | ---: |
| chat_greedy (58 prompts, 256 tokens) | 2.92x | 2.84x |
| chat_sampled (30 prompts, Qwen3 sampling, 512 tokens) | 2.92x | 2.76x |
| summarize (20 Belebele passages per language) | 2.45x | 2.61x |

- **English:** about the same speed on both models (1.01x to 1.03x on summarization).
- **Fastest setup:** Stage 4 Q4_K_M with n-gram drafting, 12.8 Urdu words per second on chat. The stock model gets 2.25 at Q8_0 and 3.24 at Q4_K_M.
- **Prompts:** Urdu prompt tokens per word fall from 3.25 to 1.41, so the first word comes 2.3x sooner. Stage 4 reads Urdu prompts as fast as English ones.
- **n-gram drafting:** it only pays with greedy decoding. With sampling it gives 0.92x to 0.98x on Stage 4. At Q4_K_M the replies differ from the no-drafter ones (13/39 identical), from the kernel batch variance found in Stage 5.
- **Quality:** quantizing to Q4_K_M costs the stock model an estimated 0.037 Urdu bits per character and Stage 4 0.009, with the same Urdu imatrix. The table is in `reports/bench/quality.md`.
- **Caveats:**
  - The stock model loops on 27 of 39 Urdu chat prompts, so the two models are timed on different texts.
  - The laptop drifted about 10% slower over the 7-hour run (measured by the repeat run).
- **Setup facts:**
  - llama-server needs `--cache-ram 0` (the default in `BenchConfig.server_args`). Otherwise a repeated prompt skips its prefill.
  - The stock Q4_K_M made here has an untied `output.weight`. The compute is the same, and the file is about 160 MB larger.

## Files you have locally (gitignored)

- **`reports/bench/`:** one JSON file per setup and workload, `bench_summary.md` and `.json`, `quality.md` and `.json`, and the server logs. The run log is `reports/bench_run.log`.
- **`data/bench/summarize_v1.jsonl`:** the summarization set (sha256 `e2c1df92...`). Rebuild it with `uv run zubaan bench prompts --n 20`.
- **`outputs/base-gguf/`:**
  - Qwen's official `Qwen3-1.7B-Q8_0.gguf`.
  - `quantized/`: the stock F16 and Q4_K_M GGUFs with the Urdu imatrix, plus `export_summary.json` and `export_check.json`. Config: `configs/export-base-qwen3-1.7b.yaml`.
- **`outputs/adapted-export/`:**
  - Stage 4 `qwen3-1.7b-urdu-chat-Q8_0.gguf` and `-Q4_K_M.gguf`, with `Modelfile.chat`.
  - The Stage 3 Q4_K_M and Q8_0.
- **`outputs/drafter/`, `outputs/distilled/`:** the Stage 5 drafters and their GGUFs.
- **Stage 4 and 5 reports:**
  - Stage 4: `reports/tune_eval/`, `reports/export_16/`, `reports/ollama_check_chat.json`.
  - Stage 5: `reports/draft_*`, `reports/distilled/`.
- **The extension report:** `uv run zubaan report extend` rebuilds it from these files. Missing ones are left out with a note.

## Earlier stages in short

- **Stage 5 (drafters):**
  - On the laptop CPU, n-gram drafting makes Stage 4 Urdu 1.35x as fast.
  - The distilled 0.6B drafter gives no CPU speedup (1.02x). On vLLM it saves the most target passes (2.46 Urdu words per pass, against 0.83 for the stock pair).
  - Write-up: `docs/stage5-usage.md`.
- **Stage 4 (chat repair):** answers with thinking on and off (60/60 each), Urdu prompts answered in Urdu 38 to 39 of 39. Urdu answers are better than the base model's but often wrong on facts.
- **Stage 3 (adapt):** 2.43x fewer tokens on FLORES Urdu, Urdu bits per character 2.339 to 1.718, English not damaged. Not attributed to the tokenizer until the optional control run (notebook 11, `docs/stage3-control-run.md`).

## Kaggle and Hub facts

- **Hub repos (all private):**
  - `hashiraziz21/zubaan-qwen3-ckpt` (Stage 3).
  - `hashiraziz21/zubaan-qwen3-tune-ckpt` (Stage 4) and its `-smoke` twin.
  - `hashiraziz21/zubaan-drafter-ckpt` (Stage 5).
  - The token is only ever a Kaggle secret.
- **Notebook pins:** 23 `e67cc99`, 22 and 21 as recorded in `docs/decisions.md`, 14 `c5c1309`, 16 `aebd864`.
- **Notebook outputs that must stay saved, because later notebooks take them as inputs:**
  - notebook 07's output (`adapted/model/`);
  - notebook 14's output (`tuned/model/`, the Stage 4 model);
  - notebook 19's output (`drafter_cpt/model/`);
  - notebook 21's output (`distilled/run/model/`).
- **Settings:** GPU notebooks need the accelerator set in Session options. vLLM notebooks need GPU T4 x2 and internet on.

## Notes for Claude

- **Before starting:**
  - Read `CLAUDE.md`, `docs/roadmap.md`, `docs/stage6-plan.md` and `docs/decisions.md` first.
  - Record each design decision and each result in `docs/decisions.md` with the date and the reason.
  - Run `uv sync --group dev --extra audit --extra report --extra export --extra train`.
- **Talking to the author:**
  - The author is not an Urdu speaker. Claude reads the Urdu output and says so wherever that reading is recorded.
  - When the author asks for a plan or an explanation, give only that and take no action.
  - Explain in short, plain terms, and say clearly when the author's help is needed.
- **Long runs:** when Claude Code stops a long resumable run for low memory (`zubaan bench run`, export checks, suites), **restart it right away without asking** and say so in one line. The author asked for this explicitly. Run one heavy job at a time on the 8 GB laptop. Starting Claude Code with `CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1` turns these stops off.
- **Checks before saying a task is done:** `uv run pytest` (810 pass) and `uv run ruff check .`. Run `ruff format` only on files you changed.
- **Rules:**
  - Never load real models in default tests.
  - Never push to Hugging Face or publish to PyPI without asking.
  - Gitignored: `reports/`, `data/`, `outputs/`, `tools/`. Use `newline="\n"` when writing from Python on Windows. No em dashes.
- **Notebooks:**
  - Generators are `notebooks/make_NN_notebook.py`. The author wants new notebooks rather than edits to old ones.
  - Kaggle installs zubaan from a pinned commit, so push first and regenerate after.
- **Tools:**
  - Kaggle CLI: `uvx --with six kaggle ...`, after `kaggle auth login`.
  - GitHub pushes sometimes time out; retrying works.
