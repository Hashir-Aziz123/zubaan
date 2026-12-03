# Roadmap

Each stage ends with something usable and public. Estimates assume part-time work.

## Stage 1: audit (about 2 weeks)

- [x] Urdu normalization and word splitting
- [x] Fertility: tokens per word, chars per token, cost multiplier on parallel corpora
- [x] Acceptance-rate and speedup math (dependency-free)
- [x] Data script: `zubaan data flores` downloads FLORES-200 devtest `urd_Arab` and `eng_Latn` into `data/`
- [x] First real audit: Qwen3-1.7B fertility on FLORES, with sanity checks and provenance (Urdu 3.12 vs English 1.24 tokens per word, 3.14x cost)
- [x] Multi-model audit: `zubaan audit compare` across popular tokenizers, CSV and JSON table (Qwen3 3.14x is among the worst; BLOOM 1.35x is the best measured)
- [x] `audit acceptance`: draft/target acceptance on Urdu and English. Qwen3-0.6B vs 1.7B run on Kaggle: alpha 0.573 (Urdu) vs 0.632 (English)
- [x] Report: "The Urdu language tax" (Markdown plus charts) in `docs/reports/urdu-language-tax/`. Tokenizer and acceptance sections done

## Stage 2: extend and export (2 to 3 weeks)

- [x] Urdu training corpus: Urdu Wikipedia, cleaned, FLORES-overlap removed, held-out split (`zubaan data urdu`)
- [x] Learn Urdu merges on top of the base tokenization; select merges that cannot touch English (`zubaan extend learn`)
- [x] Merge into base tokenizer as real merges; English-unchanged and Urdu round-trip tests pass on Qwen3 (special token ids pinned)
- [x] Token cost sweep (`zubaan extend sweep`), tokenizer only, no quality yet. Qwen3-1.7B Urdu cost multiplier 3.14x -> 1.40x (5k new tokens), 1.29x (10k), 1.22x (20k), 1.20x (32k), English unchanged
- [x] Resize embeddings and LM head; mean-of-pieces, random and FOCUS-style initialization (own FOCUS implementation: `langsfer` conflicts with the pinned transformers and numpy). Validated on Qwen3-0.6B (CPU smoke run, 25 texts per set)
- [x] Quality next to cost: bits per character (held-out Urdu, FLORES Urdu, FLORES English) and Belebele `urd_Arab`/`eng_Latn` (`zubaan extend quality`)
- [x] Full quality run on Qwen3-1.7B (Kaggle T4, `notebooks/02_extend_quality_qwen3.ipynb`): bits per character on held-out Urdu 2.31 (base) -> 3.57 (10k, mean of pieces); Belebele Urdu back to chance. English unchanged. Untrained rows cost quality, as expected; stage 3 trains them
- [x] Save the extended model and verify the folder (`zubaan extend run`); built and verified on Qwen3-0.6B locally (10,000 new tokens, 161,669 rows, English identical and Urdu round-trip on 1,012 FLORES texts)
- [x] GGUF export code: pinned llama.cpp `b12477`, pre-tokenizer fingerprint handling, HF vs llama.cpp parity test, Urdu importance matrix, Q4_K_M and Q8_0 (`zubaan export gguf`). Unit-tested with a fake llama.cpp
- [x] Ollama Modelfile and vLLM config generation (`zubaan export ollama`, `export vllm`); snapshot tests, no `bfloat16`, stop tokens checked against the vocabulary
- [x] One command each way: `zubaan extend run` and `zubaan export all`, config driven, `--json`
- [x] Docs: `docs/stage2-usage.md`, report `docs/reports/tokenizer-extension/`, decisions
- [x] **Real GGUF run on Qwen3-0.6B with 10,000 new tokens** (llama.cpp `b12477`): converter recognized the tokenizer as `qwen2` with no patch; HF vs llama.cpp parity on 2,045 texts: 2,041 identical, 4 differ only because the text is not NFC (llama.cpp has no NFC normalizer), 0 real mismatches. F16 1.2 GB, Q8_0 651 MB, Q4_K_M 405 MB (Urdu imatrix)
- [x] Q4_K_M loads and generates on CPU with `llama-completion` (34 tokens/s, 4 threads, 0.6B). The Urdu prompt "the capital of Pakistan" is 3 tokens (13 with the base tokenizer); the text itself is nonsense and drifts into Bengali, as expected for untrained rows
- [x] Kaggle notebook for the 1.7B: `notebooks/03_extend_export_qwen3.ipynb` (CPU session, extend, verify, GGUF with parity, Q4_K_M and Q8_0, Modelfile, vLLM config). Needs the pinned commit pushed first; run on Kaggle: 1.7B parity passed
- [x] `ollama create` accepts the generated Modelfile and chat works through its ChatML template (Ollama 0.40.16, Q4_K_M of the 0.6B; both stop tokens registered). The reply is a `<think>` block in English that misreads the Urdu question, as expected for untrained rows
- [x] Kaggle notebook for the vLLM check: `notebooks/04_vllm_check_qwen3.ipynb` (GPU T4, takes the 03 output as an input; starts vLLM with the generated config, compares vLLM tokenization of Urdu with the extended `tokenizer.json`, requests a completion). Run on a Kaggle T4: vLLM 0.34.0 passed (tokenization identical, completion and chat work)
- [x] 04 notebook run on a Kaggle T4: vLLM serves the extended 1.7B (see above)
- [x] 03 notebook run on Kaggle: Qwen3-1.7B extended and exported, parity passed (2,041 of 2,045 identical, 4 NFC-only, 0 real mismatches), no converter patch, Q4_K_M and Q8_0 built
- [x] Chat template fix (2026-11-18): saved models now carry `tokenizer_config.json`

## Stage 3: adapt (2 to 3 weeks)

**Done (closed 2026-11-25).** Write-up: `docs/stage3-usage.md`; results: the Stage 3 section of the extension report. The control run below is an optional follow-up, not part of closing the stage.

Plan and decisions: `docs/stage3-plan.md` (written in `continue.md`, moved 2026-11-28) and `docs/decisions.md` (2026-11-18). Start from the extended Qwen3-1.7B, train the 10,000 new rows then LoRA, Urdu Wikipedia plus 10% English Wikipedia, fp16 on a Kaggle T4, private Hub checkpoints.

- [x] Environment check: versions install together, fp16 LoRA steps stable on a T4 (notebook 05 `check` and `smoke`, chunk 0)
- [x] Training data: pack Urdu and English replay into token blocks, FLORES (dev and devtest) and Belebele overlap guard (`adapt/data.py`, `zubaan adapt prepare`, chunk 1). Real corpus: 16.05M Urdu tokens in 15,677 blocks (more than the 14M estimate), 2,613 English blocks, 47 Urdu lines dropped by the wider guard
- [x] Trainable parameters: new rows as their own tensor, LoRA, tied head, merge (`adapt/params.py`, chunk 2)
- [x] Training loop with phases, fp16, NaN guard, checkpoint and resume, `zubaan adapt prepare|run` (`adapt/cpt.py`, `adapt/pipeline.py`, chunk 3); exact-resume test on a tiny model passes
- [x] Kaggle smoke run (05), speed trial (06) and main run (07): 800 steps (100 + 700) at micro batch 1, 850 tokens/s, about 9.4 h wall time, Hub checkpoints, merged model saved (chunks 4 and 5). In-run held-out Urdu bits per character fell 2.41 (step 100) to 1.52 (step 800), English 1.21 to 1.08; not yet comparable with the Stage 2 table, see decisions
- [x] Merge, save and verify (`adapt/finalize.py`, `zubaan adapt merge`, chunk 6): float32 merge, logits must match, old rows identical, Stage 2 folder verification. Tested on a tiny model; run at the end of notebook 07: verified, max logit difference 6.5e-05
- [x] Quality (chunk 7, notebook 08, 2026-11-19): FLORES Urdu bits per character 2.339 (base) / 3.562 (untrained) / 1.718 (adapted), held-out Urdu 2.310 / 3.570 / 1.486, FLORES English 1.208 / 1.210 / 1.066, Belebele Urdu acc_char 0.334 / 0.253 / 0.340 (intervals overlap with the base: no detectable change). Tokens per Urdu character 0.643 to 0.281 (held-out)
- [x] Quality report section and chart in `docs/reports/tokenizer-extension/` (`report/adaptation.py`, 2026-11-25): table, success checks, derived reading, serving results
- [x] Re-export (chunk 8, notebook 09, 2026-11-24): GGUF parity 2,041/2,045 (4 NFC-only, 0 real), Q4_K_M and Q8_0 with the Urdu imatrix, quantization cost on Urdu about the same as on English
- [x] vLLM check (chunk 8, notebook 10, 2026-11-25): tokenization identical, Urdu completion and chat work with thinking off; with thinking allowed the model ends inside `<think>` with no answer
- [x] Local Ollama chat check with the adapted Q4_K_M file (2026-11-25, Ollama 0.40.16, laptop CPU): with thinking on 1 of 4 prompts answered, with `think: false` 4 of 4; Ollama uses the GGUF's embedded template, so thinking is turned off per request
- [x] Write-up (chunk 9): `docs/stage3-usage.md`, CLAUDE.md stage table (2026-11-25)

Optional follow-up:

- [ ] Compute-matched control run (decision 6): base model with its own tokenizer, same recipe and token count. Code, config and notebook 11 are ready (guide `docs/stage3-control-run.md`); needs about 10 Kaggle GPU hours. It is the only way to attribute the quality gain to the tokenizer. Stage 4 does not change the continued-pretraining recipe, so the control stays valid and can run at any time.

## Stage 4: restore chat behavior (done 2026-11-28)

Added 2026-11-25. Stage 3's plain-text training left the adapted model unable to answer with thinking on (3 of 4 prompts in Ollama) and none of its checks caught it. A short instruction-tuning step on generated Urdu and English conversations, with thinking traces from a larger Qwen3 teacher, repairs this before drafters are built on the model. Full plan: `docs/stage4-plan.md`. Decisions: `docs/decisions.md`, 2026-11-25. Stage numbers changed on that date: draft was Stage 4 and is now 5; bench and release was 5 and is now 6.

- [x] Chunk 0: teacher trial (notebook 12, 2026-11-26): Qwen3-14B-AWQ picked; standalone questions only with thinking off; mix of 10,000 conversations fixed (`docs/decisions.md`)
- [x] Chunk 1: chat-behavior check (answer rate with thinking on and off, Urdu-script share, closed think blocks, loops) on a hand-written prompt set. `zubaan tune check` and prompt set v1 (approved by the author) ready 2026-11-26. The laptop was too slow and short of memory for the baseline, so the base and Stage 3 baselines run in the chunk 7 notebook on Kaggle
- [x] Chunk 2: prompt generation grounded in Urdu Wikipedia passages, contamination guard. Chunks 2 and 3 ran together in notebook 13 (2 shards, about 3.6 h each, 2026-11-27)
- [x] Chunk 3: teacher responses with and without thinking (vLLM on Kaggle): 11,502 answers
- [x] Chunk 4: filters with counts, and 150 conversations read (2026-11-27). 9,854 conversations kept. The read was done by Claude, not a native Urdu speaker: 71% pass (English 90%, Urdu 66%), recorded as a limitation
- [x] Chunk 5: SFT code (chat template rendering, assistant-only loss, packing with a leak check, LoRA, resume, merge), tested on a tiny model (`zubaan tune run | merge`, 2026-11-26)
- [x] Chunk 6: smoke and main SFT run on a T4, merge and verify. Smoke run done 2026-11-27 (658 tokens/s, 12.4 GB peak, Hub resume works, packing check in float32 after a fix); main run finished 2026-11-28 (140 steps, held-out loss 1.060 to 0.970, merged and saved; a first look answered 8 of 8 probe replies, think blocks closed)
- [x] Chunk 7: evaluation against the success checks (notebook 15, 2026-11-28): checks 1 to 5 PASS (thinking on 60/60 answered against Stage 3's 13/60, Urdu prompts answered in Urdu 97%, FLORES Urdu 1.735 against Stage 3's 1.718). Check 6, read by Claude: Urdu clearly better than the base but loops on long answers and gets facts wrong; English reasoning with thinking off got worse
- [x] Chunk 8: re-export (notebook 16, Kaggle CPU, 2026-11-28): GGUF parity 2,041/2,045 (4 NFC-only, 0 real), Q4_K_M and Q8_0 with the Urdu imatrix; the chat check on Q4_K_M passes checks 1 to 4 (60/60 answered in each mode). Ollama on the laptop: thinking works with the default (4 of 4, Stage 3 1 of 4). vLLM served the model in notebook 15
- [x] Chunk 9: write-up `docs/stage4-usage.md` with the scope note (tested on Qwen3 only), Stage 4 section of the extension report (`zubaan report extend`), stage closed 2026-11-28

Later, not part of this stage: support for other model families (SentencePiece tokenizers, untied embedding and head, non-ChatML chat formats).

## Stage 5: draft (done 2026-12-02)

Was Stage 4 before 2026-11-25. The target is the Stage 4 model. Plan (approved 2026-11-29): `docs/stage5-plan.md`; about 10 to 12 Kaggle GPU hours, ceiling 15.

- [x] Runtime support (chunk 0): llama-server and vLLM 0.34 both run a drafter with the extended vocabulary, and n-gram; Ollama 0.40.16 stores a drafter but does not use it
- [x] vLLM no-drafter baseline (chunk 0, closed 2026-11-30): notebook 18 found the T4's software power cap holds plain decoding at 300 to 400 MHz, so vLLM speedups are not claimed; llama.cpp on CPU carries the speedup numbers, vLLM reports tokens per pass with the GPU clock logged
- [x] Extend Qwen3-0.6B with the same tokenizer (chunk 1, drafter gate passed against the Stage 4 model)
- [x] Train the drafter: continued pretraining (chunk 3: Urdu chat acceptance 0.14 to 0.64), then distillation on the Stage 4 target's own replies (chunks 4 to 6, done 2026-12-01: 0.75; English chat 0.77)
- [x] n-gram drafter, offline replay (chunk 2): matches vLLM's measured accepted tokens; measured speed in chunk 7
- [x] Acceptance on chat replies, reply tokens only (chunk 2, code); runs for every drafter in chunk 7
- [x] Acceptance and words per second before and after, Urdu versus English (chunk 7, 2026-12-02): on the laptop CPU n-gram makes Stage 4 Urdu 1.35x as fast (1.15x without loops); the distilled drafter gives no CPU speedup (1.02x) but on vLLM saves the most target passes (2.46 Urdu words per pass, stock pair 0.83); Urdu/English words per second 0.41 (stock pair) to 1.30. Replies change at Q4_K_M and on vLLM from kernel batch variance, not the drafters
- [x] Drafter GGUF (Q8_0, Q4_K_M) with the parity check, serving commands, `docs/stage5-usage.md`, report section (chunk 8)

## Stage 6: bench and release (done 2026-12-03, publishing waits for the author)

Was Stage 5 before 2026-11-25. Plan (approved 2026-12-02): `docs/stage6-plan.md`.

- [x] Benchmark runner (`zubaan bench run`): words per second with prefill, TTFT, reading speed (prompt words / TTFT), prompt tokens per word, paired comparisons against the same model without a drafter and against the stock model, drift repeat; resumable (chunks 1 and 2, 2026-12-02)
- [x] Quality table next to speed (`zubaan bench quality`, chunk 3), including the stock Q4_K_M's quantization cost
- [x] llama.cpp on CPU (laptop, chunk 4, 2026-12-02): Stage 4 answers Urdu 2.45x to 2.92x as fast as the stock Qwen3-1.7B at the same quantization (words per second), English unchanged; Urdu prompt tokens per word 3.25 to 1.41
- [x] vLLM at 1, 4 and 16 requests in flight on Kaggle (chunk 5, 2026-12-03): Urdu chat at one request in flight 2.97x, both models at the same token rate; the other ratios include GPU drift, found by the English decode-rate check. Notebook 23 rewritten (both models at once, alternating, prefix cache off); rerun optional
- [x] Final report (chunk 6): `docs/reports/final-report/` and `zubaan report bench` (`docs/reports/benchmark/`)
- [x] Release prepared (chunk 7): docs site (`mkdocs build --strict`, a Pages workflow started by hand), package 0.1.0 built and checked, Hub decision and model cards, blog post draft, all in `release/`
- [ ] Publish: PyPI (TestPyPI first), the two Hub repositories, the docs site, the blog post. Each only with the author's go-ahead (`release/README.md`)
