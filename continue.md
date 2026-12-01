# Where we left off (2026-11-30)

Stages 1 to 4 are done. **Stage 5 (drafters) is in progress:** the plan (`docs/stage5-plan.md`) was approved on 2026-11-29 with two changes (chunk 1 before chunk 0; distillation puts the frozen target on the second T4). Every decision and result: `docs/decisions.md`. To resume, tell Claude: "read continue.md and pick up from there". Everything is committed and pushed (`main`).

Done on 2026-11-29:
- **Chunk 1, drafter build:** `zubaan draft build` / `zubaan draft check` (`draft/build.py`). The laptop drafter (`outputs/drafter/model`) has exactly the Stage 4 model's vocabulary (checked against the Stage 4 GGUF: 161,669 tokens, 161,387 merges, 0 differ). GGUF export in `outputs/drafter/export/` (parity 2,041/2,045, 0 real mismatches).
- **Chunk 0, laptop half:** `zubaan draft speed` (`draft/speed.py`). llama-server runs the stand-in drafter on the extended vocabulary (needs `--spec-type draft-simple`; `-md` alone does nothing in b12477); lossless 6 of 6. Ollama 0.40.16 stores a `DRAFT` layer but does not use it.
- **Chunk 2:** `zubaan audit acceptance --chat` (acceptance on the target's own chat replies, reply tokens only, think and answer parts, all replies and no-loop replies) and `zubaan draft ngram` (vLLM and llama.cpp n-gram lookups replayed on the replies, `configs/draft-ngram.yaml`). Laptop replay, Stage 4 Urdu answers without loops, thinking off: 1.29 tokens per pass with the trial's vLLM setting (n 2 to 4, k 3), 1.41 with n 1 to 3; English 1.06 and 1.10; llama.cpp's default `ngram-simple` drafts almost nothing. Upper bounds; results in `reports/draft_ngram/` (gitignored).
- **Chunk 0, vLLM half (notebook 17, `reports/draft_trial/`):**
  - **Runtime support confirmed.** vLLM 0.34 runs the extended drafter (`method: draft_model`) and n-gram on the Stage 4 model, all at the first attempt, and the drafter gate passed against the real Stage 4 folder.
  - **The replay is validated.** The n-gram replay predicts vLLM's accepted tokens almost exactly (Stage 4 Urdu 1,786 against 1,735).
  - **Tokens per pass, from vLLM's counters:** stock pair 2.88 Urdu and 2.71 English; Stage 4 with the untrained stand-in 1.12 and 2.68; Stage 4 with n-gram 1.76 and 1.06. vLLM's "accepted" share counts padded draft slots, so `draft speed` now also reports tokens per pass.
  - **The no-drafter baselines are invalid.** They ran about 3.4x slower per token, on a different fp16 path (the two drafter runs agree 58 of 58), so no speedup from that run is used. Cause found by notebook 18 (below).
- **Notebook 18 (2026-11-30, `reports/vllm_baseline/`): chunk 0 closed.** No vLLM setting fixed the slow baseline. The cause is the T4's software power cap (clock reason `0x4`): plain decoding sat at 300 to 400 MHz of 1,590, while the n-gram run held about 700 and eager mode about 1,400. Same speed first and last, so not drift. Decision: llama.cpp on CPU carries the speedup claims; vLLM reports tokens per pass with the GPU clock logged, and no vLLM speedup is claimed unless clocks match. Full write-up: `docs/decisions.md`, "chunk 0 result: the T4's power cap".
- **GPU probe ready:** `probe_gpu_limits` in `draft/speed.py`, cell `GPU_PROBE` in `notebooks/draft_cells.py`. It records power limits and whether Kaggle allows raising the power limit or locking the clock, then resets both. Goes into the chunk 3 notebook (19).
- Kaggle GPU time used in Stage 5 so far: about 10.4 hours (notebooks 17 to 21), of the 10 to 12 planned (ceiling 15).

- **Chunk 3 closed (notebook 19 main run, `reports/drafter_cpt/`).** 100 + 323 steps in one session (about 3.6 GPU hours). Acceptance against the Stage 4 model, Urdu chat answers without loops, thinking off: 0.142 untrained, 0.637 after (English 0.705); FLORES Urdu 0.114 to 0.606. English chat and thinking text slightly lower (about 0.05), FLORES English higher. Decision: distillation next, no longer pretraining for now. Write-up: `docs/decisions.md`, "chunk 3 result".

## Next steps

1. **Chunks 4 and 5 are done.** Notebook 20 (`reports/distill_data/`): 9,854 greedy replies, 0 failed, 3.6M new tokens; 23% loop (46% of the tokens), kept. `draft/distill.py` and `zubaan draft distill | merge` are tested on CPU. **Chunk 6 closed (notebook 21 main run, `reports/distilled/`):** tvd, 1 epoch, 196 steps. Urdu chat answers without loops: acceptance 0.142 untrained, 0.637 after pretraining, 0.751 distilled (thinking off; on: 0.243, 0.657, 0.768); success check 3 passes. English chat 0.769. The merged drafter is in notebook 21's output (`distilled/run/model/`): keep it saved. Next: **chunk 7, evaluation**: the author downloads the distilled drafter to `outputs/distilled/model/`; Claude exports its GGUF (parity check) and measures words per second with llama-server on the laptop CPU (the speedup claims), and builds notebook 22 (vLLM tokens per pass and the lossless share), the last Kaggle notebook of Stage 5.
2. Then chunks 6 to 8 in order (plan, "Chunks"). Chunk 7 should try the short n-gram settings the replay favours (vLLM n 1 to 3; llama `ngram-simple` n 2 or 3) next to the defaults. Budget about 10 to 12 GPU hours, ceiling 15; about 10.4 used.

Optional, any time: the Stage 3 compute-matched control run (notebook 11, guide `docs/stage3-control-run.md`, about 10 Kaggle GPU hours, needs a new private Hub repo). Optional later Stage 4 data round (not a blocker).

## Stage 5 in short (from the plan)

- **Why:** a drafter must share the target's exact vocabulary, so no existing small model can draft for the Stage 4 model; and small drafters are weak in Urdu (Stage 1: acceptance 0.573 Urdu against 0.632 English for the stock pair, best modelled speedup 1.17x against 1.21x).
- **What:** a Qwen3-0.6B drafter with the same 10,000 Urdu tokens, trained in two phases (the Stage 3 recipe, then distillation on the Stage 4 model's own replies), and an n-gram drafter (runtime built-in, no training). Measured by teacher-forced acceptance (same tokenizer only) and by real words per second on vLLM (T4) and llama.cpp (CPU), Urdu against English, against today's stock setup.
- **Honest expectation:** a 0.6B drafter costs about a third of a 1.7B step, so speedups may be modest; the nearly free n-gram drafter may win. Both get reported.
- **Key risk to check first:** whether vLLM 0.34 and llama.cpp run a separate draft model with the extended vocabulary (chunk 0, before any training).

## Stage 4 in short

| | Thinking on: answered | Thinking off: answered | Urdu prompts in Urdu (on / off) | FLORES Urdu bpc |
| --- | --- | --- | --- | --- |
| Base | 58/60 | 60/60 | 32/39, 37/39 | 2.339 |
| Stage 3 | 13/60 | 60/60 | 8/39, 37/39 | 1.718 |
| Stage 4 (float16, vLLM) | 60/60 | 60/60 | 38/39, 38/39 | 1.735 |
| Stage 4 Q4_K_M (llama-server) | 60/60 | 60/60 | 38/39, 39/39 | |

- Checks 1 to 5 pass; check 6 (reading the replies, by Claude, not a native speaker): Urdu clearly better than the base but repeats on long answers and gets facts wrong; English reasoning with thinking off got worse (1 of 4, base 4).
- Ollama on the laptop: thinking works with Ollama's default (4 of 4 prompts, Stage 3 1 of 4), 10 to 15 tokens per second.
- GGUF parity 2,041/2,045 (4 NFC-only, 0 real). Q4_K_M costs Urdu about what it costs English (KLD 0.029 and 0.030).
- About 15 Kaggle GPU hours against 10 budgeted.

## Stage 3 result in short

2.43x fewer tokens on FLORES Urdu and 0.62 fewer bits per character than the base (2.339 to 1.718), English not damaged, Belebele no change. Not attributed to the tokenizer until the control run. Full write-up: `docs/stage3-usage.md`.

## Kaggle and Hub facts

- Hub repos (private): `hashiraziz21/zubaan-qwen3-ckpt` (Stage 3), `hashiraziz21/zubaan-qwen3-tune-ckpt` (Stage 4) and its `-smoke` twin. Token only as a Kaggle secret.
- Notebook pins: 21 `6dc45ef` (smoke and main, done), 20 `d61ff35`, 19 `d4dbac8` (main run, done; smoke ran on `515da08`), 18 `4618956`, 17 `b240293`, 06 and 07 `98fb1a5`, 08 `8d16b47`, 09 and 10 `59f2708`, 11 `ad7692d`, 12 `751ae11`, 13 `4c73860`, 14 `c5c1309`, 15 `2e0634e`, 16 `aebd864`.
- Notebook 07's output (`adapted/model/`), notebook 14's output (`tuned/model/`, the Stage 4 model) notebook 19's output (`drafter_cpt/model/`) and notebook 21's output (`distilled/run/model/`, the distilled drafter) must stay saved; later notebooks take them as inputs.
- Hub repo `hashiraziz21/zubaan-drafter-ckpt` (private): notebook 19's checkpoints.
- GPU notebooks need the accelerator set in Session options. vLLM notebooks need GPU T4 x2 and internet on.

## Files you have locally (gitignored)

- `outputs/adapted-export/`: Stage 3 Q4_K_M and Q8_0 with `Modelfile`; Stage 4 `qwen3-1.7b-urdu-chat-Q4_K_M.gguf` with `Modelfile.chat`. Ollama models `zubaan-urdu-adapted` and `zubaan-urdu-chat` in `tools/ollama-models` (start the portable server with `OLLAMA_MODELS` set to that folder).
- `reports/tune_eval/` (notebook 15), `reports/export_16/` (notebook 16), `reports/ollama_check_chat.json` (Stage 4 Ollama check); `reports/teacher_trial/`, `reports/tune_data_shard0/`, `reports/tune_data_shard1/` (notebooks 12 and 13); `reports/smoke_report.json`, `reports/tune_summary.json`, `reports/probe.json` (notebook 14).
- `data/tune/`: `conversations.jsonl`, `curate_report.json`, `review.md`, `review.csv` (marked).
- Stage 3: `reports/notebook7_logs.txt`, `reports/export_*_09.json`, `reports/vllm_check_adapted.json`, `reports/ollama_check_adapted.json`.
- `uv run zubaan report extend` rebuilds the extension report from these files; missing ones are left out with a note.

## Notes for Claude

- Read `CLAUDE.md`, `docs/roadmap.md` and `docs/decisions.md` first. Record each design decision and each result in `docs/decisions.md` with date and reason.
- The author is not an Urdu speaker. Claude reads Urdu output and says so wherever that read is recorded.
- When the author asks for a plan or an explanation, give only that and take no action. Explain in short, plain terms and say clearly when the author's help is needed.
- `uv sync --group dev --extra audit --extra report --extra export --extra train` before working; `uv run pytest` (720 pass) and `uv run ruff check .` before saying a task is done. Run `ruff format` only on files you changed (it reformats old notebooks and Markdown code blocks).
- Never load real models in default tests. Never push to Hugging Face or PyPI without asking. Do not restart a run the host stopped for memory without asking.
- Gitignored: `reports/`, `data/`, `outputs/`, `tools/`. Use `newline="\n"` when writing from Python on Windows. No em dashes.
- Notebooks: generators `notebooks/make_NN_notebook.py`; the user wants new notebooks rather than edits to old ones. Kaggle installs zubaan from a pinned commit, so push first and regenerate after. `make_14_notebook.py` takes `COMMIT HUB_REPO`; leaving out the second argument blanks the Hub repo.
- Kaggle CLI: `uvx --with six kaggle ...`, after `kaggle auth login`. GitHub pushes sometimes time out; retrying works. Do not chain `git push` after other steps with `&&` and `tail`.
- Throughput note: `tokens_per_s` in a training log covers the time since the last log line, so the line after an eval or upload reads low.
