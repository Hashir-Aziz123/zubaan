# Where we left off (2026-12-03)

Stages 1 to 6 are done. **Only publishing is left, and each step waits for the author's go-ahead:** PyPI (TestPyPI first), the two Hugging Face model repositories, the docs site on GitHub Pages, and the blog post. Everything needed is in `release/README.md`. The plan is `docs/stage6-plan.md`; every decision and result is in `docs/decisions.md` (the last two entries cover 2026-12-03). Everything is committed and pushed to `main`, and CI (tests on Python 3.10 and 3.12, lint, format) and the Docs workflow pass. To resume, tell Claude: "read continue.md and pick up from there".

## Next steps (all optional or waiting for the author)

1. **Publish** (author's call, `release/README.md`):
   - PyPI: `uv build`, then `uv publish` to TestPyPI, try the install, then PyPI. Package 0.1.0 builds and passes `twine check`.
   - Hugging Face: `hashiraziz21/zubaan-qwen3-1.7b-urdu` (the float Stage 4 model, from notebook 14's output on Kaggle) and `hashiraziz21/zubaan-qwen3-1.7b-urdu-GGUF` (Q8_0, Q4_K_M and the Modelfile, from the laptop). The model cards are in `release/hub/`.
   - Docs site: Settings > Pages > Source "GitHub Actions", then Actions > Docs > Run workflow.
   - Blog post: `release/blog-post.md` (a draft).
2. **Optional: rerun notebook 23** (about 1 GPU hour; second version, pinned to `9c22607`). It serves both models at once on one T4 and runs every workload on both back to back in alternating order, after a heat soak, with prefix caching off. The first run's Urdu result (2.97x on chat at one request in flight, both models at the same token rate) already stands. A rerun would add clean English and concurrency numbers. Put `bench_vllm.zip` into `reports/`, unzip it over `reports/bench_vllm/` (move the old folder away first), and run `uv run zubaan report bench`.
3. **Optional: rerun `stage4_q8` and `stage4_q8_ngram` back to back on the laptop** (about 40 minutes). A memory stop put them 3.5 hours apart, so the 1.1x n-gram gain at Q8_0 is not claimed. Delete their six result files in `reports/bench/`, run `uv run zubaan bench run --config configs/bench-laptop.yaml`, then `uv run zubaan report bench`.
4. **Optional: the Stage 3 control run** (about 10 GPU hours, `docs/stage3-control-run.md`). It is the only way to tell whether the quality gain comes from the new tokens or from the extra Urdu training.

## Stage 6 results

- **Laptop CPU** (i5-8400H, 4 threads, llama-server b12477). Stage 4 against stock at the same quantization, Urdu words per second with the prompt included:
  - Q8_0: 2.92x greedy chat, 2.92x sampled chat, 2.45x summarization.
  - Q4_K_M: 2.84x, 2.76x and 2.60x.
  - English: 1.01x to 1.03x on summarization.
- **Prompts:** Urdu prompt tokens per word fall from 3.25 to 1.41, and time to first token from 4.32 s to 1.85 s at Q4_K_M.
- **Fastest setup:** Stage 4 Q4_K_M with n-gram, 12.8 Urdu words per second on greedy chat (stock Q4_K_M 3.2). n-gram drafting only helps with greedy decoding.
- **Quality:** Urdu bits per character 2.339 (stock) and 1.735 (Stage 4). Q4_K_M costs the stock model an estimated 0.037 and Stage 4 0.009.
- **vLLM on one T4:** Urdu chat 2.97x at one request in flight, with both models at the same token rate. The English ratios (1.1x to 1.3x) were GPU drift: the stock model's longer run heated the T4. The report's drift check uses the English decode rates, which must match because both models share the English tokenizer.
- **Reports:**
  - `docs/reports/benchmark/` (`uv run zubaan report bench`);
  - `docs/reports/final-report/` (the whole project in one page);
  - `docs/stage6-usage.md`.

## Files you have locally (gitignored)

- **`reports/bench/`:** one JSON file per setup and workload, `bench_summary.md` and `.json`, `quality.md` and `.json`, and the server logs. The run log is `reports/bench_run.log`.
- **`reports/bench_vllm/`:** notebook 23's first run (unzipped `bench_vllm.zip`).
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
- **Notebook pins:** 23 `9c22607` (second version; the first run used `e67cc99`), 22 and 21 as recorded in `docs/decisions.md`, 14 `c5c1309`, 16 `aebd864`.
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
- **Checks before saying a task is done:** `uv run pytest` (822 pass, 20 deselected), `uv run ruff check .` and `uv run ruff format --check .` (CI runs all three), and `uv run mkdocs build --strict` after docs changes. Run `ruff format` only on files you changed.
- **Rules:**
  - Never load real models in default tests.
  - Never push to Hugging Face or publish to PyPI without asking.
  - Gitignored: `reports/`, `data/`, `outputs/`, `tools/`. Use `newline="\n"` when writing from Python on Windows. No em dashes.
- **Notebooks:**
  - Generators are `notebooks/make_NN_notebook.py`. The author wants new notebooks rather than edits to old ones, unless asked otherwise (notebook 23 was rewritten in place on request, 2026-12-03).
  - `ruff format` skips notebooks and Markdown (`pyproject.toml`); format the generators instead.
  - Kaggle installs zubaan from a pinned commit, so push first and regenerate after.
- **CI:** `.github/workflows/ci.yml` (tests, lint, format) and `docs.yml` (strict site build; the Pages deploy runs only when started by hand). Check with `gh run list` after a push. CI was red from at least 2026-12-01 until 2026-12-03 (format check, then two tests that failed only in CI's colored output); both are fixed.
- **Tools:**
  - Kaggle CLI: `uvx --with six kaggle ...`, after `kaggle auth login`.
  - GitHub pushes sometimes time out; retrying works.
