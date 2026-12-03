# Decisions

Append new decisions at the bottom with the date and the reason.

## 2026-11-12: Project scope and name

zubaan is a developer tool, not an app: measure the language tax, then produce a deployable model with a matching drafter. Urdu is the flagship language; code stays language-agnostic where it is cheap to do so.

## 2026-11-12: Python package with optional extras

Core install is light (typer, rich, pydantic, pyyaml) so the CLI runs on CPU-only machines. Heavy libraries live in extras (`audit`, `train`, `bench`, `docs`) and are imported lazily.

## 2026-11-12: Tokenizer-fair metrics

Speed is reported as words per second and quality as bits per character. Tokens per second and per-token perplexity are not comparable across tokenizers.

## 2026-11-12: Default models

Qwen3-1.7B as the target and Qwen3-0.6B as the drafter. Sized for free Kaggle GPUs (T4/P100, 16 GB, no BF16) and an 8 GB RAM local machine.

## 2026-11-12: Extension via real merges

New tokens are added as BPE merges with the base pre-tokenizer unchanged, not as `added_tokens`. This keeps tokenization natural and makes GGUF export possible by mapping to the base pre-tokenizer type.

## 2026-11-13: Evaluation data is FLORES-200 devtest, from Meta's archive by default

All Stage 1 measurements use the 1,012 `devtest` sentences in `urd_Arab` and `eng_Latn`. The `dev` split stays unused so it can serve later as held-out data (for example imatrix calibration) without touching the test set. The default source is the original FLORES-200 archive from Meta: it needs no login, never changes (its SHA-256 is recorded in `data/flores_meta.json`), and is the version used by the papers we compare against. FLORES+ (`openlanguagedata/flores_plus`, gated) is available with `--source hf`; mixing sources silently would make results depend on who ran them, so `auto` is opt-in.

## 2026-11-13: Every audit result carries sanity checks and provenance

A low token count is only good news if no text was lost, so fertility results include unknown-token counts, a decode(encode(x)) round-trip check, and UTF-8 bytes per token. Saved results (`--out`) include the tokenizer commit hash, package versions, platform and the FLORES source, so any number in a report can be traced and reproduced.

## 2026-11-13: Tokenizers in the comparison

`configs/audit-compare.yaml` compares Qwen3 (our target), Gemma 3, Llama 3.2, Mistral 7B v0.3 (32k SentencePiece), Mistral Nemo (Tekken), Phi-4-mini, gpt-oss and BLOOM (trained with Urdu, used as an "Urdu-aware" reference). Only tokenizer files are downloaded, and the tokenizer is shared across sizes within a family, so the smallest repo of each family is used. A model that cannot be loaded (gated, missing) becomes a `skipped` row with the reason; the run continues. A tokenizer with unknown tokens or failed round trips is marked `lossy`, because its low count would hide lost text. transformers warns that the Mistral Nemo tokenizer has an incorrect regex; loading it with `fix_mistral_regex=True` gave identical counts on FLORES devtest, so the default loader is kept.

## 2026-11-13: How acceptance is measured

`zubaan audit acceptance` feeds both models the same FLORES sentence (teacher forcing) and computes alpha = sum(min(p_target, p_draft)) at every position, which is the exact acceptance probability of speculative sampling. The pure-Python `acceptance_rate()` stays the reference; model code uses a vectorized `torch.minimum(p, q).sum(-1)` that a test checks against it. We also report the greedy top-1 match rate (acceptance under greedy decoding). The mean is pooled over all positions, with a 95% bootstrap interval that resamples whole sentences, because positions inside one sentence are not independent. If Urdu and English intervals overlap, the report says "no clear difference".

Models used: `Qwen/Qwen3-0.6B` drafting for `Qwen/Qwen3-1.7B` (the post-trained models people serve), raw normalized text, no chat template. The two tokenizers must have identical vocabularies or the command stops. Softmax always runs in float32. Locally (8 GB RAM, no GPU) models run in bfloat16, since float32 for 1.7B needs about 8 GB; `--mode sequential` holds one model at a time. The full 1,012-sentence run uses float32 on a Kaggle T4 (`notebooks/01_audit_acceptance_qwen3.ipynb`), since T4 has no bfloat16 and float16 risks overflow.

Speedup is modelled, not measured: speedup = E / (1 + gamma x c), with c estimated as draft parameters / target parameters (token generation mostly reads every weight once). torch is added to the `audit` extra (CPU build on Windows by default).

## 2026-11-16: Report the best draft length, not a fixed gamma = 4

The first report used gamma = 4 drafted tokens for every language. With a draft costing about 35% of the target, that understates the achievable speedup, especially for the language with the lower alpha, where shorter drafts win. The acceptance command now sweeps gamma = 1 to 6 and the report shows the best gamma and its modelled speedup per language (`best_speedup` in `audit/acceptance.py`). The speedup is still modelled, not measured.

## 2026-11-13: Reports live in docs/

`reports/` is gitignored scratch output. `zubaan report tax` writes the published report and its PNG charts to `docs/reports/urdu-language-tax/`, which is committed and shown on the MkDocs site. Every number in it is read from the saved JSON results, never typed by hand. Charts use a validated categorical palette with Urdu always in slot 1 (blue) and English in slot 2 (orange), bars starting at zero, and direct value labels. matplotlib lives in a new `report` extra.

## 2026-11-16: Stage 2 tokenizer extension design

**Corpus.** Urdu Wikipedia (`wikimedia/wikipedia`, `20231101.ur`, CC BY-SA 3.0 and GFDL), cleaned with `normalize_urdu`, lines under 5 words or under 70% Arabic-block characters dropped, exact duplicates dropped, and any line that shares 8 consecutive words with a FLORES devtest sentence dropped (16 lines in the full file, 2 within the 100 MB cap). 1% of lines go to a held-out file by a hash of the line. Training text is capped at 100 MB. CC-100 is only added if the cost-versus-size curve is still dropping, which it is not (see below).

**Merges are learned on top of the base tokenization ("continued BPE").** A merge appended to the base merge list only sees text the base has already split as far as it can. Merges learned from raw bytes can name pairs that never occur, so they would never fire. Instead every word is first split by the base BPE, then the most frequent adjacent pair of those pieces is merged, repeatedly. Each merge is therefore applied exactly as learned, and a test replays the merges by hand and checks the tokenizer gives the same pieces. The Hugging Face `BpeTrainer` is not used. One long run serves every vocabulary size, because the first k merges of a run equal a run asked for k (tested).

**English is unchanged by construction, not by luck.** A new merge is only allowed if the merged token contains a UTF-8 lead byte 0xD8 to 0xDB. Those four bytes occur only in characters U+0600 to U+06FF (checked for every Unicode code point in a test), so a new token can only appear in text that has an Arabic-block character. Any text without one tokenizes exactly as before. Tests cover FLORES English, 4,500 random strings over Latin, Cyrillic, Hebrew, Devanagari, CJK and emoji, and a mutation check that sneaks in an English merge and confirms the test fails. The rule is stricter than needed (Arabic Supplement, presentation forms and ZWNJ-only merges are not allowed) and can be relaxed later.

**Special token ids must be pinned in `model.vocab`.** The `tokenizers` library ignores the stored id of an added token that is not in `model.vocab` and assigns it `len(vocab) + position`. Appending 100 merges to Qwen3 moved `<|im_end|>` from 151645 to 151745 with a naive append. The extended `tokenizer.json` therefore also lists the 26 added token strings in `model.vocab` at their original ids. New Urdu ids start at 151669, the first id used by neither the vocabulary nor an added token, not at the padded embedding size 151,936.

**Training text is normalized, evaluation is reported both ways.** Merges are learned from normalized text, matching the audit. The sweep reports cost on normalized FLORES Urdu and on raw FLORES Urdu, and the two agree within 0.02x, so skipping normalization at inference costs almost nothing.

**Vocabulary sizes.** Sweep of 5k, 10k, 20k and 32k new tokens. See the Stage 2 results in the roadmap. Choice for Stage 3 is a separate decision, recorded when made.

## 2026-11-16: Stage 2 embeddings and quality evaluation design (chunks 6 to 8)

**Sizes and methods.** Evaluate 10,000 and 20,000 new tokens, each initialized three ways: mean of pieces (required), FOCUS-style, and random (control). 10k is the recommended size; 20k is included because it buys a lower cost (1.22x against 1.29x) and quality may or may not justify it.

**Where it runs.** Everything is validated locally on Qwen3-0.6B (fp32 on CPU). The 0.6B model is also the Stage 4 drafter, and it shares Qwen3-1.7B's tokenizer exactly (`same_tokenizer` checks vocabulary, merges, added tokens, normalizer, pre-tokenizer and decoder), so one set of merges serves both. The 1.7B numbers come from `notebooks/02_extend_quality_qwen3.ipynb` on a Kaggle T4, which saves after every variant and resumes if the session stops.

**Resizing.** New rows start at id 151,669, not at the padded matrix size 151,936. Rows below 151,669 are kept bit for bit (tested), and the rows between 151,669 and 151,936 that already existed as padding are overwritten. Qwen3-0.6B and 1.7B tie the input embedding and the output head, so one matrix is resized; the code also handles untied models by initializing the head from the head's own rows. The matrix is sized exactly to the new vocabulary, not rounded up.

**Mean of pieces** uses the base tokens each new token was merged from, found by expanding the merge tree, so it is exactly what the extended tokenizer replaces. Computed in float32.

**FOCUS is our own implementation, not `langsfer`.** Installing `langsfer` would downgrade `transformers` from 5.22 to 4.57, `numpy` from 2.4 to 1.26 and `tokenizers`, so it was not added. FOCUS here follows Dobler and de Melo (2023): new rows are a sparsemax-weighted sum of the old embeddings whose auxiliary vectors are most similar. The auxiliary vectors come from a positive-PMI co-occurrence matrix with a truncated SVD over the extended tokenization of the Urdu corpus, not from fastText. Results are labelled FOCUS-style. A token with no auxiliary vector falls back to mean of pieces and is counted.

**Random control** draws each new row from a normal with the per-dimension mean and standard deviation of the old rows, so the scale is right and the content is arbitrary.

**Quality metrics.** Bits per character (total cross-entropy over characters x ln 2) on three sets: held-out Urdu Wikipedia lines, FLORES Urdu, and FLORES English as a control. Every text gets the end-of-text token as one token of context so every real token is predicted. Texts are filtered by character count (at most 400), never by token count, so each tokenizer scores the same texts, and an over-long text raises instead of being silently cut. Belebele (`urd_Arab` and `eng_Latn`, 900 questions each) is scored zero-shot: the log-probability of each answer as a continuation of "P: passage Q: question A:". It is reported two ways: the plain sum (`acc`) and the sum divided by the answer's character count (`acc_char`). The sum favors tokenizers that need fewer tokens for an answer, so `acc_char` is the number to compare across tokenizers. Intervals are Wilson 95%; chance is 0.25.

**Expected outcome, stated before measuring.** The new rows are untrained, so Urdu quality should be no better than the base and may be worse. English bits per character can only get worse (the new rows add probability mass to the softmax and English hidden states are unchanged). A cost saving is never reported without these numbers next to it.

**Smoke run on Qwen3-0.6B (2026-11-16, fp32, CPU, 25 texts per set, 5 Belebele questions).** Not a result: samples are tiny and Belebele with 5 questions says nothing. It confirmed the pipeline on real weights and the expected direction. Urdu bits per character, held-out lines: base 2.80, mean of pieces 3.68, FOCUS-style 3.67, random 5.01. English FLORES: 1.273 base against 1.274 (mean), 1.275 (random), 1.277 (FOCUS-style), so English is almost untouched. Tokens per character on Urdu fell from 0.640 to 0.279. FOCUS-style had vector support for 8,952 of 10,000 new tokens (the rest fell back to mean) from only 20,000 corpus lines. Mean and FOCUS-style are indistinguishable at this sample size; both are far better than random and worse than the base, as expected for untrained rows. The 1.7B run on Kaggle with the full 1,000 texts per set and all 900 Belebele questions decides this. Local CPU cost: about 3 minutes per variant at this size, which is why the full run is on Kaggle.


## 2026-11-17: Stage 2 results and export design (chunks 9 to 12)

**Qwen3-1.7B quality results (Kaggle T4, float32, 1,000 texts per set, 900 Belebele questions per language).** Bits per character on held-out Urdu: base 2.31; 10k new tokens 3.57 (mean of pieces), 3.63 (FOCUS-style), 5.27 (random); 20k new tokens 3.63, 3.60, 5.15. English FLORES moves from 1.208 to at most 1.214. Belebele Urdu (`acc_char`) is 33.4% for the base and 24.9% to 27.0% for every extended variant, against 25% chance. Mean of pieces and FOCUS-style are within 0.1 bits per character of each other and neither is consistently better; random is clearly worst. The numbers and charts are in `docs/reports/tokenizer-extension/`.

**Default for stage 3: 10,000 new tokens, mean of pieces.** 20k buys 1.22x against 1.29x cost but adds 10,000 more rows to train, and quality is no better. Mean of pieces is the simpler method and FOCUS-style gave no consistent gain here. FOCUS stays available (`init_method: focus`). Revisit after stage 3: untrained rows are a poor guide to how well training will go.

**The converter fingerprint did not change.** `CLAUDE.md` and the stage 2 plan expected "BPE pre-tokenizer was not recognized". On llama.cpp `b12477` the converter's test string (`chktxt`) has no Arabic-script characters, and every new merge must contain an Arabic-block byte, so the extended tokenizer produces the same ids and the same hash as the base: `e636dc30a262dcc0d8c323492e32ae2b70728f4df7dfe9737d9f920a282b8aea`, which the converter maps to `qwen2`. Checked on Qwen3-1.7B's tokenizer against the 10k-token extension. The consequence cuts both ways: no patch is needed, but the converter's own check says nothing about the Urdu merges, so the HF vs llama.cpp parity test is the only proof. The code still handles the unknown-hash case (`plan_pretokenizer`, `patch_converter_source`) because a different base model or a future release can differ. Mapping the hash to the base type is only allowed after `assert_same_pretokenizer` passes.

**llama.cpp is pinned and not a dependency.** Release `b12477` (2026-11-17), source tree for `convert_hf_to_gguf.py` (in this release the fingerprint code lives in `conversion/base.py`, so `find_pretokenizer_source` searches both) plus the prebuilt `llama-quantize`, `llama-imatrix` and `llama-tokenize`. It lives in `tools/` (gitignored). The converter's Python imports go into a new `export` extra.

**Parity method.** `llama-tokenize -f <file> --ids --no-bos --no-escape --log-disable`, once per text, with the text written byte for byte (the tool's `-p` processes escape sequences, `-f` with `--no-escape` does not). Compared with `AutoTokenizer.encode(add_special_tokens=False)` on the saved model folder. Texts: all FLORES Urdu and English lines plus a stress set. The export stops before quantizing if one id differs.

**Importance matrix** is built from Urdu Wikipedia training text (200,000 characters, 40 chunks of 512 by default), per the project rule. Quantization runs with it for every type.

**Ollama and vLLM.** The Modelfile uses Qwen's ChatML template (no tool calls) and stops on `<|im_end|>` and `<|im_start|>`; `check_stop_tokens` requires both in the extended vocabulary at their base ids. The vLLM config is `dtype: half` plus `--tokenizer` pointing at the model folder; a check refuses any text containing `bfloat16` or `bf16`. Neither has been run against the real servers yet (see the roadmap).

**Commands.** `zubaan extend run` (learn if needed, build, save, verify) and `zubaan export gguf|ollama|vllm|all` are thin wrappers over `extend/pipeline.py` and `export/pipeline.py`, config driven, with `--json`. Models are saved in bfloat16 (Qwen3's dtype); embedding math is float32. `zubaan_extension.json` in the saved folder records `trained: false`.

**Local runs use Qwen3-0.6B.** It shares Qwen3-1.7B's tokenizer exactly, so the merges file is the same. The 8 GB laptop built and verified the 0.6B model in about 40 seconds.

## 2026-11-17: First real parity run found an NFC gap in llama.cpp

Converting the extended Qwen3-0.6B (f16) and comparing 2,045 texts (FLORES Urdu and English plus the stress set) gave identical ids on 2,041. The other 4 are FLORES Urdu lines that contain stacked diacritics in non-NFC order (shadda U+0651, combining class 33, before damma U+064F, class 31). In each, the same two ids are swapped, 64604 and 73771, and the lengths are equal. Qwen's tokenizer.json has an `NFC` normalizer, which reorders the marks; llama.cpp's BPE tokenizer has no normalizer. Checked without running llama.cpp: Hugging Face with the normalizer removed reproduces llama.cpp's ids at the mismatch, and FLORES Urdu has exactly 4 non-NFC lines.

**Decision.** A parity mismatch is excused only if the text is not NFC and llama.cpp, given the NFC form, gives Hugging Face's exact ids. It is recorded as `n_nfc_only`, never as a pass for the raw text, and every other mismatch still stops the export (`check_parity`, tested including the cases that must still fail). Not a bug in the extension: the vocabulary and merges agree, and the same gap would exist for the base model's GGUF. That last point is not tested on a base GGUF yet. Practical rule: normalize Urdu to NFC before sending it to a GGUF model, which `normalize_urdu` already does.

Also fixed on the way: the converter imports `sentencepiece` for Qwen before it checks for `tokenizer.model`, so `sentencepiece` joined the `export` extra.

## 2026-11-17: Stage 2 checks on the exported 0.6B, and the 1.7B notebook

**Generation.** `llama-completion` on the Q4_K_M (4 CPU threads): the prompt "the capital of Pakistan" in Urdu is 3 tokens with the extended tokenizer and 13 with the base one; generation ran at 34 tokens per second. The text is nonsense and drifts into Bengali, which is what untrained rows should give. `llama-cli` in this release opens an interactive chat, so the docs use `llama-completion`.

**Ollama.** Ollama 0.40.16 (portable build, model store inside `tools/`) accepted the Modelfile with `ollama create` and answered a chat request through the ChatML template: 14 prompt tokens, both stop parameters registered. The reply was an English `<think>` block that misread the Urdu question, so the quality loss is visible in practice too. The Modelfile does not suppress `<think>`; revisit when stage 3 gives a model worth serving.

**1.7B is built by a notebook, on CPU.** `notebooks/03_extend_export_qwen3.ipynb` runs `extend learn`, `extend run` and `export gguf|ollama|vllm` for Qwen3-1.7B. It needs no GPU (about 12 GB RAM, 20 GB disk, about 1 hour) and the 8 GB laptop cannot hold the 1.7B. It installs zubaan from one pinned commit, checks the installed commit, the machine and the llama.cpp tools before the long steps, asserts that parity passed, deletes the f16 intermediate to stay under Kaggle's 20 GB output limit, and keeps the extended Hugging Face model folder because stage 3 starts from it. The vLLM check is an optional cell that is off by default. Not yet run on Kaggle: only its commands were exercised locally, on the 0.6B.

## 2026-11-18: Extended model folders must carry the chat template

The first vLLM run on a Kaggle T4 (vLLM 0.34.0, `dtype half`) started, tokenized 5 of 5 sentences exactly like the extended `tokenizer.json`, and completed text, but `/v1/chat/completions` returned HTTP 400. Cause: `find_local_files` downloaded only `config.json` and `tokenizer.json` from the Hub, so `tokenizer_config.json` (which holds Qwen's `chat_template`) was never copied into the saved model. It now also fetches `tokenizer_config.json`, `generation_config.json` and `special_tokens_map.json` when they exist. Notebook 04 repairs folders exported before the fix by linking the weights and fetching the two tokenizer config files from the base model, so the 1.7B export from notebook 03 does not need to be rerun. The GGUF files are unaffected (the Modelfile has its own template).

Result of the rerun (2026-11-18): `vllm_check.json` passed on a Tesla T4 (compute capability 7.5), vLLM 0.34.0, `dtype half`, 5 of 5 tokenizations identical, completion and chat both returned text. vLLM serving of the extended model is verified.

## 2026-11-18: Stage 3 (adapt) design decisions

All defaults from the stage 3 plan in `continue.md` (moved to `docs/stage3-plan.md` on 2026-11-28) were accepted. Values marked "start" are starting points to be checked in the smoke run, not tuned numbers.

**Starting model.** The existing extended `Qwen/Qwen3-1.7B` (the post-trained chat model), not `Qwen3-1.7B-Base`. Reason: no rework, and the Stage 2 exports, Ollama and vLLM setups, and the Stage 4 and 5 plans all target it. Cost: training on raw Urdu text will weaken instruction following and `<think>` behavior. The report must say so. Our metrics (bits per character, Belebele log-likelihood scoring, speed, acceptance) do not need chat ability.

**What is trainable.** Two phases. Phase A trains only the 10,000 new embedding rows (the head rows are the same tensor, since the model ties them). Phase B adds LoRA and keeps training the new rows. Old embedding rows stay frozen, implemented as a separate trainable tensor for the new rows rather than a gradient mask, so optimizer state is not allocated for the full matrix. Reason: fits a 16 GB T4 (about 20.5M embedding parameters), and English cannot drift through the embeddings.

**LoRA (start).** Rank 64, alpha 128, dropout 0.05, all attention and MLP linear layers. Learning rate about 2e-4 for LoRA and about 1e-3 for the new rows.

**Data.** Urdu: Wikipedia only (`data/urdu_train.txt`), about 14M tokens (estimate, to be measured). Add a larger source only if held-out Urdu bits per character is still falling when the data runs out. English replay: English Wikipedia, 10% of blocks. Documents are joined with `<|endoftext|>`, matching how the quality harness frames texts.

**Control experiment.** Base Qwen3-1.7B with the base tokenizer, same recipe, matched on compute (same number of tokens), run after the main run if GPU hours allow. Matching on text would cost 8 to 17 GPU hours; matching on compute about 4 to 7. It shows whether gains come from the new tokens or from training on more Urdu.

**Precision.** fp16 autocast with a gradient scaler. The T4 has no BF16. Fall back to fp32 base weights only if the smoke run shows NaN or inf.

**Hugging Face Hub.** A private repo for training checkpoints, token stored as a Kaggle secret. Approved by the user on 2026-11-18 for checkpoints only. Nothing is made public without a separate decision.

**Success checks.** English FLORES bits per character at most 0.02 above the base 1.208. Held-out Urdu bits per character below the untrained 3.57 (must) and at or below the base 2.31 (stretch). Belebele Urdu `acc_char` above the base 33.4%, reported with its Wilson interval (about plus or minus 3 points at 900 questions, so a gain under about 4 points is not distinguishable from noise). GPU budget for the main run: about 10 hours.

**Defaults taken without a question.** Block size 1024, one T4, gradient checkpointing on, plain `transformers` loop instead of `trl`, notebook number 05.

## 2026-11-18: Stage 3 implementation choices (chunks 1 to 3)

**New rows live outside the model.** `adapt/params.py` keeps the trained rows in their own float32 parameter (`AdaptHandle.new_rows`, 10,000 x 2048 for Qwen3-1.7B) and applies them with two forward hooks: the input embedding output is replaced at ids at or above `first_new_id`, and the last `N` columns of the head's logits are replaced by `hidden @ new_rows^T`. The model's own tensors and state_dict are never touched in training, so old rows stay bit for bit identical (tested), no optimizer state is allocated for the other 310M embedding values, and the hooks sidestep peft's handling of tied weights. `merge_new_rows` writes the rows back into the tied matrix and removes the hooks, so the saved folder is an ordinary model. Models with a separate output head are refused (Qwen3-0.6B and 1.7B tie it).

**One optimizer, two phases.** A single AdamW holds a group for the new rows and one for LoRA. LoRA tensors have no gradient in phase A and AdamW skips them, so the new rows keep their moments across the switch. Each phase has its own warmup and cosine schedule (floor 10% of the peak). Default length: 150 steps of phase A and 800 of phase B; each step is 2 x 16 blocks of 1,024 tokens, about 33k tokens, so 950 steps is about 2 epochs if the corpus is about 14M tokens. To be set from the measured token count and speed.

**Data layout.** Each corpus line is one document, written as `<|endoftext|>` plus its tokens, packed end to end into blocks of 1,024 ids; the partial last block is dropped and counted. Urdu and English blocks are separate files (raw little-endian uint32). Each epoch contains every Urdu block once plus English blocks drawn without replacement so that English is 10% of all blocks; epoch `e` shuffles with seed + `e`. The position in the stream is a pure function of the step number, which is what makes resume exact. `blocks_meta.json` records the tokenizer's sha256, and training refuses blocks made with a different tokenizer.

**Contamination guard widened.** The Stage 2 corpus builder checked only FLORES devtest. Belebele passages are FLORES-200 text, so `zubaan adapt prepare` also checks the FLORES dev split and the Belebele passages (Urdu for the Urdu lines, English for the English replay), by the same 8-consecutive-word test. Offending lines are dropped and counted in the metadata (`drop_overlaps`), and the remainder is checked again; a surviving overlap raises.

**Resume.** A checkpoint holds the step, the new rows, the LoRA weights, the optimizer, the gradient scaler and the random state, and is written to a temporary folder and renamed. A test runs 10 steps straight and as 6 plus a resumed 4 and requires identical new rows and LoRA weights (bit for bit on CPU). The newest checkpoint is pushed to `<repo>/last` in the private Hub repo, and a run with no local checkpoint resumes from there. Nothing is pushed unless `hub_repo` is set.

**Guards.** The loop stops with `TrainingDiverged` as soon as a loss is not finite, with a message to switch to fp32. In-training evaluation reports held-out Urdu bits per character and an English FLORES control with the same harness as the Stage 2 quality run (same one-token end-of-text context).

**Dependencies.** `trl` was removed from the `train` extra (own loop). `peft` 0.21 and `accelerate` 1.15 installed next to the pinned `transformers` 5.22 without changing it.

**Measured corpus size (2026-11-18, extended tokenizer, block size 1,024).** Urdu: 295,858 documents, 16,053,605 tokens, 15,677 blocks (357 tokens dropped). English replay: 21,674 paragraphs (12 MB), 2,676,343 tokens, 2,613 blocks. The wider guard (FLORES dev and devtest, Belebele passages) dropped 47 Urdu lines that the Stage 2 devtest-only check had let through, and no English lines. One epoch is 15,677 Urdu blocks plus 1,742 English blocks (10%), 17,419 blocks, 544 steps of 32 blocks. The default 950 steps is therefore about 1.75 epochs. The 14M-token estimate in the plan was low by about 15%.

## 2026-11-18: Merge, resume safety and the notebook (chunks 0, 4 and 6)

**Merge in float32, then cast.** `zubaan adapt merge` loads the extended model in float32, restores the checkpoint, folds LoRA into the weights, writes the trained rows into the tied matrix, and only then casts to bfloat16 (Qwen3's dtype). It refuses to save if the merged logits differ from the adapter-and-hook model by more than 1e-3 on a probe input, or if any old embedding row differs from the extended model. The saved folder then passes the Stage 2 verification (tokenizer diff, English identical, Urdu round-trip, embedding rows) and carries the chat template files, fetched from the base model if the extended export lacked them. `zubaan_extension.json` gets `trained: true` and the stage 3 details, so the Stage 2 export tools work on it unchanged.

**Resume refuses a different run.** A checkpoint stores its config. Resuming with a different phase length, batch shape, seed, block size, replay ratio, LoRA shape, learning rate or precision raises, because the step number selects the data and the learning rate and a changed field would silently continue a different run. Logging and checkpoint cadence may change.

**Notebook 05 has three modes and keeps smoke and main apart.** `check` (versions, GPU, five fp16 steps over both phases), `smoke` (a 30-step schedule stopped at step 20, local checkpoints deleted, resumed from the Hub, then speed, peak memory and a projection of the main run's hours), `main` (950 steps, then merge). Smoke runs use `<repo>-smoke` as the Hub repo, so a main run can never resume from a smoke checkpoint. The notebook rebuilds the Urdu corpus, FLORES and the blocks on Kaggle (about 10 minutes) instead of depending on files from notebook 03.

## Stage 3: checkpoint-first main run and speed trial (2026-11-18)

The smoke run on a T4 gave a median 582 tokens/s at micro batch 2 with gradient checkpointing, which projects to 14.9 h for the planned 950 steps: over the 10 h cap and the 12 h session limit. Peak memory was 9.29 GB of 15, so there is room to trade memory for speed.

- **Speed trial before the main run.** Notebook mode `speed` runs 8 real steps under four settings (micro batch 2, 4 with checkpointing; 1, 2 without), each in its own process so an out-of-memory error cannot affect the others, and names the fastest that fits. Each step always sees 32 blocks (`grad_accum = 32 / micro_batch`), so the optimization is the same whichever setting wins.
- **Train and watch instead of a fixed hour budget.** The main run gets a generous schedule (default 100 + 700 steps, set from the speed trial), a Hub checkpoint every 50 steps, an eval every 100, and a permanent copy of every 200th checkpoint under `<repo>/milestones/step-NNNNNNN` (`milestone_every`). Any milestone can be merged and evaluated with `zubaan adapt merge --milestone STEP`.
- **Why not "stop whenever".** The cosine learning rate is tied to the total step count, and resume refuses a changed schedule. A run stopped early has a learning rate that has not decayed, so its weights are usable but noisier than an annealed run. Milestones are the fallback, not the plan.
- **A failed Hub upload warns and training continues.** The local checkpoint exists and the next upload retries; losing a 10 h run to a network error is worse.

## Stage 3: speed trial and main run completed (2026-11-19)

- **Speed trial result (notebook 06, T4).** Micro batch 2 with gradient checkpointing: 592 tokens/s, 9.28 GB. Micro batch 4 with checkpointing, and micro batch 2 without: out of memory. Micro batch 1 without checkpointing: 850 tokens/s, 13.26 GB, 44% faster, so it became the main-run setting (`MICRO_BATCH = 1`, `GRAD_CHECKPOINT = False`). Each step still sees 32 blocks.
- **Schedule cut from 950 to 800 steps** (100 new-rows-only plus 700 LoRA and rows), about 1.47 passes over the 16.05M Urdu tokens, to fit a 10 h budget.
- **Main run finished (notebook 07, T4).** All 800 steps ran and the notebook wrote `adapted/checkpoints/ckpt-0000800` and the merged `adapted/model/model.safetensors` (3.48 GB). Wall time of the whole notebook was about 33,800 s (9.4 h), inside the 10 h cap and the 12 h session limit.
- **Training curve (in-run eval: 200 held-out Urdu texts and only the first 100 FLORES English lines, same texts every time).** Held-out Urdu bits per character: 2.413 (step 100, end of phase A), 1.799, 1.679, 1.616, 1.569, 1.547, 1.534, 1.523 (step 800). FLORES English: 1.213, 1.099, 1.094, 1.085, 1.086, 1.084, 1.082, 1.080. Urdu was still falling slowly at the end (gain of 0.011 over the last 100 steps, 0.014 over the 100 before). Training loss went from 6.94 (step 10) to about 2.6 to 2.8 (steps 700 to 800). Gradient norms settled at about 0.5. No NaN, no loss-scaler trouble, no Hub upload warnings. Throughput 817 to 840 tokens/s (850 in the trial), about 9.4 h wall time for the whole notebook.
- **Do not compare this curve with the Stage 2 numbers yet.** The in-run eval uses 200 texts; the Stage 2 table (Urdu 2.31 base, 3.57 untrained, English 1.208) used a different sample. English falling from 1.213 to 1.080 while training mostly on Urdu is larger than expected and is probably a sample effect or domain adaptation to English Wikipedia, so it is not evidence that English improved. The chunk 7 evaluation scores base, untrained and adapted on the same texts.
- **Merge and verify passed.** Merged in float32 into `adapted/model` (step 800): max logit difference between merged and unmerged model 6.5e-05, "Saved and verified". The merged weights are saved as bfloat16 (`merged_dtype`), which is fine for storage, but T4 serving and evaluation must load them as float16. A harmless warning about `special_tokens_map.json` from `Qwen/Qwen3-1.7B` appeared during save.

## Stage 3: evaluation design (2026-11-19)

- **One protocol, three models.** `zubaan adapt eval` (`adapt/evaluate.py`, config section `evaluate`, notebook 08) scores the base model, the extended model before training and the adapted model on the same texts with their own tokenizers: 1000 texts of at most 400 characters per set (held-out Urdu, FLORES Urdu, FLORES English), all 900 Belebele questions per language, float32. The base model is rerun instead of copied from Stage 2 and must reproduce the Stage 2 numbers within 0.01 bits per character, or the notebook stops: that proves the protocol did not drift. The held-out file's hash is checked against the one Stage 2 used.
- **Success checks are code, not prose.** `success_checks` returns PASS or FAIL for the four tests of decision 9, and says when a Belebele gain has overlapping 95% intervals (then it is reported as noise, not a gain). The English tolerance edge is inclusive with a 1e-9 float margin (a test found 1.228 - 1.208 evaluating to slightly above 0.02).

## Stage 3: evaluation results (2026-11-19, notebook 08, Kaggle T4, float32, commit 8d16b47)

Same texts for all three models (1000 per set, at most 400 characters; Belebele 900 questions per language). The base model reproduced its Stage 2 numbers exactly (2.310, 2.339, 1.208), and the held-out file matched Stage 2's hash.

| Model | Tokens per char (Urdu) | BPC Urdu held-out | BPC Urdu FLORES | BPC English FLORES | Belebele Urdu acc_char | Belebele English acc_char |
| --- | --- | --- | --- | --- | --- | --- |
| Base Qwen3-1.7B | 0.643 | 2.310 | 2.339 | 1.208 | 0.334 [0.304, 0.366] | 0.447 [0.414, 0.479] |
| Extended, untrained | 0.281 | 3.570 | 3.562 | 1.210 | 0.253 [0.226, 0.283] | 0.447 [0.414, 0.479] |
| Extended, adapted (800 steps) | 0.281 | 1.486 | 1.718 | 1.066 | 0.340 [0.310, 0.372] | 0.459 [0.427, 0.492] |

Checks (decision 9): English within tolerance PASS (1.066 vs 1.208); Urdu below untrained PASS; Urdu at or below base PASS (stretch); Belebele Urdu above base is numerically above (0.340 vs 0.334) but **the intervals overlap, so it is no detectable change, not a gain**. Belebele English is also unchanged.

How to read it, and what is not shown:

- **Cost and quality together.** The same Urdu text needs 2.29x fewer tokens (0.281 vs 0.643 per character) and the adapted model scores 0.62 fewer bits per character than the base on FLORES Urdu (2.339 to 1.718). FLORES Urdu is the cleaner Urdu number: the held-out Wikipedia lines come from the same dump as the training text, so they are in-domain and flatter the result.
- **The English gain (1.208 to 1.066) is not evidence that English got better.** The likely causes are that the base is a chat model, whose raw-text likelihood is worse than a model tuned on plain text, and that the replay text is English Wikipedia, close to FLORES in style. Neither cause is tested here. What the result does show is that English was not damaged by this metric.
- **Not attributable to the tokenizer.** The gain comes from adding 16M tokens of Urdu training, which the base never had. Whether the extended tokenizer helps or hurts quality against the same training on the base tokenizer is exactly what the compute-matched control (decision 6) answers, and it has not been run.
- **Understanding did not improve.** Belebele Urdu is at the base level, about 0.34, with an interval of about 6 points. This is a small continued-pretraining run, so better likelihood has not turned into better multiple-choice answers. Chat and instruction behavior was not measured and may have degraded.

## Stage 3: re-export of the adapted model (2026-11-24, notebook 09, Kaggle CPU, commit 59f2708)

`zubaan export all` and `zubaan export check` on the merged adapted model (notebook 07 output, step 800), llama.cpp `b12477`, 4 CPUs, no GPU, about 94 min wall. Results: `reports/export_summary_09.json` and `reports/export_check_09.json` (gitignored, local).

- **Tokenizer parity passed.** 2,041 of 2,045 texts give identical ids in Hugging Face and llama.cpp; the 4 others differ only because the input is not NFC (two combining marks swap order), 0 real mismatches. Same counts as Stage 2, as expected: training does not touch the tokenizer. Pre-tokenizer recognized as `qwen2` from the fingerprint, converter not patched.
- **Files.** Q4_K_M 1.12 GB and Q8_0 1.86 GB, both quantized with the Urdu importance matrix (200,056 characters of Urdu Wikipedia, 40 chunks of 512). The f16 file (3.5 GB) was only used for the checks and deleted.
- **Quantization cost against f16** (llama.cpp KL-divergence mode, FLORES devtest, 20 chunks of 512 tokens). All three files share one tokenizer, so per-token numbers compare between them; they must not be compared with the base model.

| Text | Quant | Mean KLD | Same top token | PPL ratio |
| --- | --- | --- | --- | --- |
| FLORES Urdu (f16 PPL 55.5) | Q8_0 | 0.0017 | 96.7% | 1.0036 |
| FLORES Urdu | Q4_K_M | 0.0341 | 85.9% | 1.0247 |
| FLORES English (f16 PPL 20.3) | Q8_0 | 0.0018 | 97.2% | 1.0033 |
| FLORES English | Q4_K_M | 0.0320 | 89.8% | 1.0271 |

  Mean KLD is about the same for both languages, so quantization does not hurt Urdu more than English. Q4_K_M keeps the top token less often on Urdu (85.9% vs 89.8%). The two perplexities are per token on different text and tokenizations, so they are not a language comparison.
- **Generation speed** (llama-completion, greedy, 80 new tokens, 4 Kaggle CPUs): f16 about 6 tokens/s, Q8_0 about 10.5, Q4_K_M about 15. This compares the quantizations with each other on one machine only.
- **Generated text (greedy, read by a person).** Every file answers Urdu prompts in fluent Urdu script and names Islamabad as the capital; English completion still works. Problems: repetition loops on open-ended prompts in all three files (worst in Q4_K_M, which repeats "علامہ اقبال" until the token limit) and invented facts (Islamabad's population as 21,000,000 and "largest city", 1.25 billion native Urdu speakers). With thinking allowed, the model reasons in English inside `<think>`, as base Qwen3 does. Greedy decoding on a 1.7B model makes loops more likely; sampling settings were not tested.
- **Bug found and fixed.** The first run failed its Urdu-script check (0.769 on an answer that was entirely Urdu) because `urdu_letter_share` counted the letters of the `<|endoftext|>` text llama.cpp prints. Special-token text and `<think>` tags are now removed before counting (commit 59f2708, with a test using that exact answer). The measurements of the first run were identical to this one.

## Stage 3: vLLM check of the adapted model (2026-11-25, notebook 10, Kaggle T4, commit 59f2708)

vLLM 0.34.0 served the merged adapted model (notebook 07 output, step 800) on one Tesla T4 (compute capability 7.5) with `dtype half`, using the config `zubaan export vllm` writes. Result: `reports/vllm_check_adapted.json` (gitignored, local). The check passed.

- **Tokenization identical.** vLLM's `/tokenize` gives the same ids as the extended `tokenizer.json` for all 5 test sentences (Urdu, mixed Urdu and English with digits, English).
- **Completion works.** Greedy, prompt "پاکستان کا دارالحکومت" (3 tokens): 60 new tokens of fluent Urdu in 1.48 s for one request, including request overhead. This is a smoke number, not a benchmark, and it is per token of the extended tokenizer.
- **Chat with thinking off works.** The Urdu question "What is the capital of Pakistan?" gets a fully Urdu answer (Urdu letter share 1.0) naming Islamabad, ending normally (`finish_reason: stop`, 99 tokens).
- **Chat with thinking allowed gives no answer.** The model writes an English `<think>` block that reaches the right answer, then ends the turn (`finish_reason: stop` at 178 of 200 allowed tokens) without closing `</think>` and without an answer. One greedy sample, so this is an observation, not a rate. It fits the known cost of training the chat model on plain text (decision of 2026-11-18): the model learned to end documents, and thinking mode now ends before the answer. Until this is measured or fixed, serve the adapted model with thinking off (`enable_thinking: false` in vLLM, and the matching setting in Ollama).
- **Invented facts, as in notebook 09.** The answers call Islamabad Pakistan's largest city (it is Karachi) and give inconsistent populations (1,000,000 in the completion, over 21,000,000 and "15% of the country" in the chat answer). Fluent Urdu is not correct Urdu content; a 1.7B model after a small continued-pretraining run should not be presented as a source of facts.

## Stage 3: compute-matched control run, design (2026-11-25, notebook 11)

Decision 6 (2026-11-18) asked for the base model with the base tokenizer, the same recipe, matched on compute. The adapted model's 0.62 bits per character gain on FLORES Urdu cannot be credited to the tokenizer without it.

- **What is matched.** Tokens processed: 800 optimizer steps of 32 blocks of 1,024 tokens, as in the main run (100 + 700). Same LoRA (rank 64, alpha 128, all seven projections), learning rate 2e-4, warmup 50, cosine to 10%, fp16, micro batch 1 without gradient checkpointing, 10% English replay, seed 0, the same Urdu Wikipedia text and contamination guard, and the same in-run eval (200 held-out Urdu lines every 100 steps).
- **What differs, and why.** The base model has no new rows, so there is no phase A and all 800 steps train LoRA (the main run trained LoRA for 700). This can only help the control, so an adapted model that still wins has won fairly. The base tokenizer needs about 2.29x more tokens for the same Urdu, so the control covers about 0.64 epochs of the Urdu text where the main run covered 1.47. That is the point of matching on compute: at equal cost, which tokenizer makes better use of the training.
- **English replay text** grows from 12 to 20 MB: the sampler keeps every Urdu block in an epoch and fills 10% with English drawn without replacement, and the base tokenizer's Urdu needs about 3,980 English blocks per epoch, more than the 2,613 that 12 MB gives. English tokenizes identically with both tokenizers.
- **Code.** `adapt.control: true` makes `model_path` the base model; the code refuses an extended folder in a control run, a base folder in a main run, a phase A in a control run, and resuming across the two kinds of checkpoint (`control` is a resume field, and a checkpoint with or without `new_rows.pt` must match the model). The merge checks that every embedding row and the tokenizer files equal the base, and writes `zubaan_adapt.json` instead of `zubaan_extension.json`, so the export and vLLM notebooks never mistake it for an extended model.
- **Shorter option.** `STOP_AT_STEP = 400` (about 4.5 h) stops at the step of the main run's milestone 400, which had seen the same number of tokens. The learning rate schedules differ at that point (the main run's cosine restarted after phase A), so a 400-step comparison is weaker than the full one; a later session continues the same run to 800.
- **Comparison.** Bits per character only (never per-token numbers across tokenizers), on the notebook 08 texts, plus Belebele `acc_char`. The notebook scores the control at the end if the session has time left (about 45 minutes); otherwise in a separate session.

## Stage 3: serve the adapted model with thinking off; report section (2026-11-25)

- **Withdrawn the same day: a Modelfile that turns thinking off.** A `no_think` option (empty `<think>` block in the Modelfile `TEMPLATE`) was added and then removed. The check that seemed to confirm it on the 0.6B was wrong: it compared a prompt of 19 tokens with a stage 2 count of 14 for a different question, and only read the reply's `content`, not Ollama's separate `thinking` field. The real test on the adapted model (below) showed that Ollama ignores the Modelfile template for these GGUFs.
- **Report.** The Stage 3 section of the extension report (`report/adaptation.py`) reads every measured number from `reports/adapt_quality.json`, `export_summary_09.json`, `export_check_09.json` and `vllm_check_adapted.json`, and derives each direction word (better, overlapping) from the numbers. A Belebele check that passes inside overlapping intervals is labeled "PASS, within noise". The tokens-per-character ratio in the report is on FLORES Urdu (0.668 to 0.275, 2.43x); the 2.29x quoted earlier is on the held-out lines (0.643 to 0.281). Both are correct for their text.

## Stage 3: local Ollama check of the adapted model (2026-11-25)

Q4_K_M from notebook 09 (`qwen3-1.7b-urdu-adapted-Q4_K_M.gguf`), Ollama 0.40.16 (portable build, model store in `tools/`), the 8 GB laptop's CPU, greedy decoding, at most 300 new tokens. Replies: `reports/ollama_check_adapted.json` (gitignored, local).

- **Ollama uses the GGUF's own chat template.** `/api/show` lists the Qwen3 Jinja template embedded in the GGUF, with the capabilities `tools`, `thinking` and `completion`. Two models built from Modelfiles with different `TEMPLATE`s gave identical prompts (20 tokens) and identical replies, so the Modelfile template had no effect, and `PARAMETER think` is rejected ("unknown parameter"). Thinking can only be turned off per request: `"think": false` in the API, or `ollama run --think=false`. The same probably applied to the stage 2 Ollama test of the 0.6B, which was described as going "through its ChatML template".
- **Thinking on (Ollama's default): 1 of 4 prompts answered.** For the Urdu capital, Lahore and English France prompts, the model wrote an English reasoning block (Ollama returns it in a separate `thinking` field) and ended the turn with no answer, the failure the vLLM check first showed. The one prompt that got an answer ran to the token limit. The reasoning itself had errors: it placed Lahore in "the state of Punjab in northern India".
- **`think: false`: 4 of 4 answered.** "پاکستان کا دارالحکومت اسلام آباد ہے۔" (8 tokens, correct); Lahore in Punjab and its capital (correct); France: "The capital of France is Paris." The request for three sentences about Urdu gave fluent Urdu with false claims (the most spoken language in the world, founded on religious teachings) and then repeated one sentence until the limit.
- **Speed:** 9 to 13 tokens per second on the laptop CPU, per token of the extended tokenizer.
- **Not tested:** the base model in the same setup, so how much of the thinking failure stage 3 caused is not measured; sampling instead of greedy decoding, which usually reduces repetition loops.

## Stage 3 closed (2026-11-25)

Stage 3 is closed with the four goals met (Urdu quality past the base on bits per character, token saving kept, English not damaged, model served by llama.cpp, Ollama and vLLM) and three known limits stated in `docs/stage3-usage.md` (no Belebele gain, degraded chat and thinking behavior, gain not yet attributed to the tokenizer).

- **The control run is a follow-up, not a blocker.** It costs about 10 of the weekly 30 Kaggle GPU hours, and Stage 4 does not depend on its outcome: the drafter must share the adapted model's vocabulary whatever the control shows. It stays ready (notebook 11) and its result will be added to the report and decisions when run.
- **The adapted model is the Stage 4 and 5 target, served with thinking off.** Its in-domain quality is what speculative decoding acceptance depends on; chat polish is not needed for those measurements.

## Stage 4: restore chat behavior; stages renumbered (2026-11-25)

**Problem.** Stage 3's plain-text training damaged the chat model: with thinking on it usually ends its turn without an answer, and no Stage 3 check measured chat behavior. This affects any chat model put through `zubaan adapt`, so it is a defect of the pipeline, not only of this model. Full plan: `docs/stage4-plan.md`.

- **A new Stage 4 fixes it before the drafters are built.** The drafter stage distills from the target and measures acceptance against it; fixing the target first means that work runs once. **Renumbering:** draft was Stage 4 and is now Stage 5; bench and release was Stage 5 and is now Stage 6. Entries above this one use the old numbers.
- **Repair after training (short SFT), not prevention during it (retraining with chat replay).** It keeps Stage 3's training, costs about 10 GPU hours instead of about 15, and teaches Urdu replies directly. Replay stays possible later if SFT is not enough.
- **Thinking mode is supported,** so the training data needs reasoning traces.
- **The data is generated by a larger open Qwen3** (8B, or a 4-bit 14B), grounded in Urdu Wikipedia passages from the training split, mixed across thinking on, thinking off and English, filtered automatically, and sampled by a person. Not Aya: it has no reasoning traces. Not a commercial API model: their terms generally restrict training on outputs. The teacher is chosen after reading its Urdu (chunk 0).
- **Chat behavior becomes a measured check** for any training of a chat model, against the base model, on hand-written prompts that the teacher never sees. Rule added to `CLAUDE.md`.
- **The Stage 3 control run stays valid.** The continued-pretraining recipe is unchanged, so it can run whenever there is quota.
- **Scope.** Stage 4 states plainly that the pipeline is tested on Qwen3 only. Broader model support (SentencePiece tokenizers, untied embedding and head, other chat formats) is a separate later item.


## Stage 4, chunk 0: teacher trial design (2026-11-26, notebook 12)

- **Two conversation formats, both tried.** *Grounded*: the user turn holds the passage and a request about it (summarize, explain, list, factual); the training conversation is exactly what the teacher saw. *Standalone*: a question that makes sense without the passage (factual, explain, compare, open-ended); the teacher sees the passage as background in a system message, told never to mention it, and the training conversation keeps only the question and the reply. Reason: grounded alone teaches reading comprehension but not ordinary questions; standalone alone risks training the student to state facts it cannot know. The background keeps the teacher's facts tied to the passage instead of its memory. Its risk is replies that say "according to the passage"; a word-list check (`filters.mentions_source`) counts them, as a flag for reading, not as proof. The mix of the two is chosen after reading the trial.
- **Both teachers in one session, on the same questions.** Qwen3-8B (float16) and Qwen3-14B-AWQ, each with vLLM tensor parallel 2 over the two T4s (the plan had the 14B on one T4; two give room for the KV cache and are faster). The 8B writes the questions with thinking off; both answer every question with thinking on and off. A fair side-by-side for reading costs about 1 to 1.5 GPU hours instead of two sessions. Question quality is therefore judged on the 8B's questions only.
- **Sampling.** Qwen3's model card settings: thinking 0.6 / top-p 0.95 / top-k 20, thinking off 0.7 / 0.8 / 20; at most 3,072 new tokens with thinking and 1,024 without. Each request has a fixed seed from its id. The server runs without a reasoning parser, so replies keep their raw `<think>` block, which is the training format.
- **Passages** are training-split paragraphs of 60 to 250 words, checked against FLORES devtest and dev and the Belebele passages with the 8-word shingle test (the Stage 3 guard). Held-out lines are never used.
- **English is not in the trial.** Qwen3's English is not in doubt; the trial is about the teacher's Urdu. English conversations (20% in the plan) use the same code with English passages.
- **Automatic counts per teacher, format and mode:** closed think blocks, non-empty answers, replies stopped at the token limit, loops (an 8-word run repeated more than twice), answers at least 90% Urdu script, source mentions, median reply length. Nothing is retried, so failures are counted honestly.
- **Code.** `tune/client.py` is a standard-library client for OpenAI-compatible servers (concurrent requests, thinking switched with `chat_template_kwargs`); the chunk 1 chat check will reuse it against llama.cpp and vLLM. `tune/generate.py` holds passages, prompts, parsing, the summary and the reading file; `tune/filters.py` the reply checks. A test runs the notebook's own cells end to end against a fake teacher.

## Stage 4, chunk 1: chat-behavior check (2026-11-26)

- **Prompt set v1, hand-written** (`src/zubaan/tune/prompts/chat_check_v1.yaml`, packaged so Kaggle installs carry it): 40 Urdu prompts (8 factual, 7 explain, 8 writing, 6 reasoning with one checkable answer each, 5 conversation, 2 translation, 4 two-turn) and 20 English controls. Each Urdu prompt has an English gloss. Drafted by Claude, never by the teacher model; reviewed and approved without changes by the author (an Urdu speaker) on 2026-11-26, before the baseline run. Any edit after the baseline needs a new version, since it changes the measurement. The SFT data (chunk 4) must be checked for near-duplicates of these prompts.
- **What is measured, per thinking mode and language:** answered (any reasoning block closed and an answer follows), complete (answered and stopped by itself), hit the token limit, loops (an 8-word run more than twice), and right language (Urdu: at least 90% of answer letters in Urdu script; English: at most 10%; a translation prompt whose answer mixes scripts is not judged; an unanswered prompt counts as a miss). Greedy decoding, so a run is reproducible on one runtime; Qwen advises against greedy decoding with thinking (it can loop), and that cost is the same for every model compared. Limits: 2,048 new tokens with thinking, 768 without. Behavior only: a fluent wrong answer counts as answered. Every reply is written to a Markdown file for reading.
- **Only non-empty reasoning counts as reasoning.** With thinking off, Qwen3's template pre-fills an empty `<think></think>`. llama-server (with `--reasoning-format none`) echoes it into the reply and vLLM does not; treating an empty block as no block makes the two runtimes score alike.
- **llama-server runs with `--jinja --reasoning-format none`**, so the reply keeps its raw `<think>` block. With a reasoning parser, an unclosed block (the Stage 3 failure) would come back looking like a closed one.
- **Found while testing: a GGUF without Qwen3's chat template silently ignores the thinking switch.** The Stage 2 Qwen3-0.6B GGUF has no `tokenizer.chat_template` (it was exported before `tokenizer_config.json` was copied), so llama-server falls back to plain ChatML and both modes give identical replies with a `<think>` block. The Stage 3 1.7B GGUF embeds Qwen3's template (4,168 characters) and the switch works through `chat_template_kwargs`. `check_thinking_switch` now renders a prompt through `/apply-template` with thinking off and on before every llama-server run and refuses a template that ignores the switch.
- **The base model GGUF.** The plan named a base Q4_K_M from Qwen's official GGUF, but `Qwen/Qwen3-1.7B-GGUF` only has `Qwen3-1.7B-Q8_0.gguf`. Comparing it with the Stage 3 Q4_K_M would mix quantization into the comparison.
- **Smoke run (not the baseline): Stage 3 Q4_K_M, first 4 Urdu prompts, laptop CPU, llama-server b12477, 98 s.** Thinking on: 0 of 4 answered. Each reply is English reasoning that reaches an answer and then ends the turn (`finish_reason: stop`, 148 to 284 tokens) without `</think>`, the failure the Ollama and vLLM checks saw, now caught by the check. Thinking off: 4 of 4 answered, all in Urdu, 8 to 20 tokens, with two false facts (water boils at 0 degrees; the shortest month is January). About 7 to 10 tokens per second.

## Stage 4, chunk 0 result: teacher and data mix (2026-11-26, notebook 12)

Notebook 12 ran on Kaggle (2x Tesla T4, vLLM 0.34.0, tensor parallel 2). 50 Urdu passages, 200 questions written by Qwen3-8B (0 of 100 question requests failed), each answered by both teachers with thinking on and off: 400 answers per teacher. Results: `reports/teacher_trial/` (gitignored, local).

| per teacher (400 answers) | Qwen3-8B fp16 | Qwen3-14B-AWQ |
| --- | --- | --- |
| failed requests | 0 | 0 |
| thinking replies with a closed block | 199 of 200 | 200 of 200 |
| answers at least 90% Urdu script | 394 | 393 |
| replies with a loop (8-word run more than twice) | 32 | 18 |
| replies cut off at the token limit | 22 | 19 |
| new tokens per second (64 requests in flight) | 284 | 291 |

- **Teacher: Qwen3-14B-AWQ.** The author delegated the pick to Claude. The counts are close; the 14B loops about half as often at the same speed. A side-by-side read of standalone answers found both fluent and both with factual slips (for example both name Vijay Hazare for twin Test centuries, with different years), and one 14B error a filter will not catch: "حضرت عمر ﷺ", an honorific reserved for the Prophet. The 8B misspelled فاروق as فاروک. Claude is not a native Urdu reader; the person-read sample in chunk 4 is the real check.
- **Standalone questions only with thinking off.** With thinking on, the reasoning of standalone replies names the hidden background in 90% (14B) to 98% (8B) of cases ("the background says ..."), while the final answers never do. Training on that reasoning would teach the student to reason about a text the user never gave. Every thinking conversation is therefore grounded, where the passage is in the user turn and referring to it is correct. `check_mix` refuses a standalone slot with thinking on.
- **Longer limits.** 18% of grounded answers with thinking off were cut off at 1,024 tokens: not loops, but long structured answers to "explain" questions (about 350 words with headings). The limits become 2,048 without thinking and 4,096 with thinking (the 14B needed at most 2,476); anything still cut off is dropped by the filters.
- **Question wording.** One 8B question said "اس اردو پاسز میں" (a transliterated "passage"); grounded requests are now told to say "اس متن".
- **Mix (`DEFAULT_MIX`), 10,000 conversations kept:** Urdu 4,000 grounded with thinking, 2,000 grounded without, 2,000 standalone without; English 1,000 grounded with thinking, 500 grounded without, 500 standalone without. Each question is answered once, in one mode, chosen by a hash of the question id so the share with thinking matches the mix (2/3 of grounded questions). 15% extra is generated for the filters: 3,450 grounded and 1,150 standalone Urdu passages, 863 and 288 English. Single-turn only; two-turn conversations are left out of this round, and the chat check's four two-turn prompts measure whether that matters.
- **Generation (notebook 13)** runs as 2 shards (passages split by a hash of their id), each about 3 to 4 hours on 2x T4 at 128 requests in flight, and saves every answer as it arrives. Estimated from the trial's speed and reply lengths; about 7 GPU hours in all, above the plan's 3 to 5.

## Stage 4, chunk 1: resumable runs (2026-11-26)

The first base-model baseline run was stopped by the host after 1 of 120 replies because the laptop (8 GB) ran low on memory while a 1.8 GB download was in progress; nothing was saved. `zubaan tune check` now appends every reply to `<output>.partial.jsonl` and resumes from it; the file's first line names the run (label, prompt set hash, settings, GGUF), and a file from a different run is refused. Failed requests are asked again on resume.

## Stage 4: baselines move to Kaggle; chunk 5 SFT design (2026-11-26)

- **The chat-check baselines run on Kaggle, not the laptop.** The base-model run on the laptop (Q8_0, llama-server, CPU) was stopped a second time by the host for low memory, after 15 of 120 replies. Replies with thinking took 3 to 5 minutes each (many reach the 2,048-token limit), so the two baselines would take about 12 hours of laptop time. The 15 replies are kept in `reports/chat_check_base.partial.jsonl`, and the run resumes from them if it is restarted. The base, Stage 3 and Stage 4 models will instead be checked together in the chunk 7 evaluation notebook, with the same runtime and settings for all three. The comparison the success checks need is the same, and it costs minutes of GPU time.
- **Rendering uses the model folder's own chat template** (`tokenizer.apply_chat_template` with `enable_thinking`). The prompt is the template applied to every message but the reply, with the generation prompt. The code requires it to be a prefix of the whole rendered conversation, and requires tokenizing the two separately to agree at that boundary. With thinking off, Qwen3's template pre-fills an empty think block in the prompt, so the model learns to answer straight after it, as served. With thinking on, the model learns to write `<think>` itself. A test runs Qwen3's real template (`tests/fixtures/qwen3_chat_template.jinja`).
- **Loss only on the reply, including the end-of-turn token.** Whitespace after `<|im_end|>` is dropped, since a server stops there. The loss is the mean over all reply tokens in an optimizer step, not a mean of micro-batch means, so every reply token weighs the same however the rows fall. Logits are computed only at positions whose next token is trained (`logits_to_keep`), which saves memory with a 160k vocabulary.
- **Packing, checked before training.** Conversations are packed first-fit decreasing into rows of 4,096 tokens, and position ids restart at 0 for each one. Transformers reads that as packed sequences and keeps attention inside each conversation. Older versions do not, so `check_packing` compares a conversation's logits alone and packed behind another one on the real model before step 1, and stops the run if they differ. A test shows that the packed loss equals the sum of each conversation's own loss. Conversations longer than 4,096 tokens are dropped and counted, never cut.
- **A held-out loss.** 2% of passages (a hash of the passage id, so no passage is on both sides) are held out. Loss per reply token on them is the curve to watch for overfitting.
- **Starting settings, to check in the smoke run:** LoRA rank 64, alpha 128 on all projections (as Stage 3), learning rate 1e-4 with 20 warmup steps and cosine decay to 10%, 16 rows per step (about 60 conversations), 2 epochs, fp16 autocast, gradient checkpointing. The new embedding rows stay frozen (`train_new_rows: false`), as the plan says. Training them is one config switch and reuses Stage 3's separate row tensor.
- **Merge** folds LoRA into the Stage 3 weights in float32 and refuses to save if the logits change by more than 1e-3, if a frozen embedding row changed, or if the tokenizer files differ from the Stage 3 folder. It keeps the Stage 3 metadata and adds a `stage4` entry, so the Stage 2 export tools work unchanged.

## Stage 4, chunk 4: filters (2026-11-26)

`zubaan tune filter` (`tune/curate.py`) reads the shards' answers, drops each failing record under the first reason that applies, keeps at most each mix slot's target, and writes `conversations.jsonl`, `curate_report.json` and a review sample (`review.md` to read, `review.csv` to mark pass or fail). Reasons in order: failed request, hit the token limit, unclosed think block, think block in the wrong mode, no answer, answer under 3 words, wrong language (the 90% and 10% Urdu-script rules of the chat check), mixed-script word, loop, source mention in a standalone answer, duplicate user turn, near copy of a chat-check prompt.

- **A new check, mixed-script words, found by testing the filters on the trial's answers.** Words where Urdu and Latin letters touch ("تómہ", "سULTAN", "امplitude") are decoding glitches of the AWQ teacher. They are in 19 of the 14B's 400 trial answers (8B: 10), and the language rule misses most of them because the rest of the answer is Urdu. An English term in brackets, "(mutation)", is not affected.
- **The language rule stays at 90%,** although it also drops some good answers that add many bracketed English terms (5 of 300 distinct trial conversations). The 15% spare covers it, and the rule is the same as the chat check's.
- **Near copies of the chat-check prompts:** word-set Jaccard of at least 0.6 with any user turn of the prompt set. On the trial's standalone questions the highest score was 0.33, so the threshold leaves a wide margin, and the matches are listed in the report for reading.
- **Expected yield.** On the trial (14B, its shorter 1,024 and 3,072 token limits, one mode per question as in the real run), 189 of 240 distinct conversations passed (79%). Most drops were cut-off replies, which the higher limits should reduce. If a slot still comes up short of its target, training uses what passed and the report states the shortfall.
- **The person-read sample** is 150 conversations, spread over the slots in proportion to their size. The author marks each pass or fail with a short note, and the pass rate is recorded here.

## Stage 4, chunks 6 and 7: notebooks 14 and 15 (2026-11-26)

- **Notebook 14 (SFT)** has a smoke mode (20 steps, local checkpoints deleted, resumed from the Hub to step 30, then speed, peak memory, held-out loss and the main run's projected hours) and a main mode (2 epochs, merge, then greedy replies to 4 chat-check prompts with thinking on and off as a first look). Checkpoints go to a new private Hub repo for Stage 4 every 25 steps; the smoke run uses its own `-smoke` repo. Gradient checkpointing is on, because rows are 4,096 tokens, twice Stage 3's 2 x 1,024. The smoke run's peak memory decides whether it can be switched off.
- **Notebook 15 (evaluation)** serves the base, Stage 3 and Stage 4 models in turn with vLLM (float16, tensor parallel 2, no reasoning parser) and runs the full chat check on each. Every model goes through the same runtime with the same settings, and this run also gives the chat baselines. Quality uses the Stage 3 protocol on the Stage 3 and Stage 4 models only. The base model's numbers are the recorded notebook 08 ones, and the notebook stops if the Stage 3 model no longer reproduces its notebook 08 numbers within 0.01. `tune/evaluate.py` turns the results into PASS or FAIL for checks 1 to 5. Check 3 is applied to each thinking mode separately, and an unanswered Urdu prompt counts as a miss. Check 6, the person read, stays manual.

## Stage 4, chunks 3 and 4: the training data (2026-11-27)

Notebook 13 ran as 2 shards on Kaggle (Qwen3-14B-AWQ, vLLM 0.34.0, 2x T4, about 3.6 hours each) and wrote 11,502 answers. `zubaan tune filter` passed 10,429 and kept 9,854 after balancing.

- **Drops:** loop 504, mixed-script word 214, failed request 203, wrong language 114, hit the token limit 19, think block in the wrong mode 10, source mention 9. No duplicate user turns, and no near copies of a chat-check prompt.
- **The 203 failed requests are all client timeouts, all with thinking on** (3.5% of thinking requests). They are the longest reasoning traces, so the kept data leans slightly towards shorter reasoning. Not regenerated: the median thinking reply is about 620 tokens, and no kept slot depends on very long traces.
- **Slots:** every slot reached its target except Urdu grounded with thinking, 3,854 of 4,000 (short by 146, 3.7%). Training uses what passed, as decided for chunk 4.
- **Tokenized with the Stage 3 tokenizer** (same as Stage 2's): 9,669 training and 185 held-out conversations (2% of passages), none over 4,096 tokens (longest 2,707), median 422 tokens. 4.57M training tokens, 3.31M of them in replies. Packed into 1,116 rows of 4,096 (99.9% full), so 2 epochs at 16 rows per step is 140 optimizer steps. 49% of training conversations have thinking on.

## Stage 4: the packing check runs in float32 (2026-11-27)

The first smoke run of notebook 14 stopped before step 1: the packing check found a largest logit difference of 0.082 against a tolerance of 0.05, in fp16 on a T4. On the laptop the same comparison is below 1e-7 in float32 with the training setup, so this was fp16 rounding (two input shapes round differently through 28 layers), not attention crossing conversations. The tolerance had been a guess.

- **The check now runs in float32 on the GPU before the weights are cast to fp16** (tolerance 1e-2 on GPU, 1e-3 on CPU). A leak moves logits by about 0.1 even on the tiny test model, and by far more on a real one. Casting through float32 gives the same fp16 weights as loading in fp16. The fp32 copy takes about 7 GB for a moment, and the peak-memory counter is reset afterwards, so the smoke report shows training's peak.
- **Found while testing it: Transformers 5.22 keeps packed conversations apart only when no generation cache is passed** (`masking_utils`: packed sequences are detected only when the attention mask and the cache are both absent). The saved config has `use_cache: true`, so a bare model leaks (0.14 on the tiny model). Training was not affected, because `prepare_model` sets `use_cache = False`, but the loss and the check now pass `use_cache=False` on every call instead of relying on the config. A test shows the leak with the cache and the check catching it.

## Stage 4: notebook 14 smoke run (2026-11-27)

Kaggle T4, commit c5c1309, rows of 4,096 tokens, 16 rows per step, gradient checkpointing on. The packing check in float32 gave a largest logit difference of 1.06e-4 (tolerance 1e-2). Held-out loss per reply token: 1.060 at step 20 and 1.032 at step 30. Deleting the local checkpoints and resuming from the Hub at step 20 worked. Median speed 658 tokens per second, so the 140-step main run is projected at 3.9 hours. Peak GPU memory was 12.4 GB of the T4's 15 GB, so gradient checkpointing stays on. Main run settings are unchanged: 2 epochs, LoRA learning rate 1e-4, new rows frozen.

## Stage 4: the person-read review of the training data (2026-11-27)

**Reviewed by Claude, not by a native Urdu speaker.** The author asked Claude to read and mark the 150-conversation sample (`data/tune/review.md`, verdicts in `review.csv`). A fail is anything the model should not copy: a wrong fact, a misreading of the passage, a garbled or wrong Urdu word, a wrong honorific, a reply that does not answer. The answer was judged; the reasoning only where it was shown (first 600 characters).

| Slot | Pass | Fail | Pass rate |
| --- | --- | --- | --- |
| English, passage, thinking off | 8 | 0 | 100% |
| English, passage, thinking on | 12 | 3 | 80% |
| English, standalone, thinking off | 8 | 0 | 100% |
| Urdu, passage, thinking off | 20 | 10 | 67% |
| Urdu, passage, thinking on | 37 | 22 | 63% |
| Urdu, standalone, thinking off | 21 | 9 | 70% |
| **All** | **106** | **44** | **71%** (English 28 of 31, Urdu 78 of 119) |

- **The Urdu answers are the weak part.** Most Urdu fails are wrong or invented words that a fluent reader would stop at ("ہیروں" for producers, "مورخہ" for morale, "شرط" for "شرح", "جوڑی", "میٹرکول"), misread passages (who did what, which year), and verb errors ("ادا کرے" for "ادا کیا"). Some state wrong facts with confidence (a childless man's wife inheriting everything; the Republic of China for the People's Republic). The English answers are mostly sound. The 14B AWQ teacher writes fluent-looking Urdu with about one answer in three flawed, and the automatic filters cannot see meaning.
- **Two faults can be found by pattern, and were counted over all 7,854 Urdu training conversations:** the Prophet's honorific ﷺ written after a companion's name (95 matches, nearly all real; samples 35 and 133) and letters from other scripts inside Urdu words, such as Thai or Devanagari (87, of which 6 also appear in the prompt and are legitimate). Together about 2% of the Urdu data.
- **The main run was not stopped.** Removing the pattern faults would take out about 2% of the data and would not touch the semantic faults, and a changed data file means starting the 4-hour run again. The Stage 4 goal is chat behavior (answering with thinking on and off, replying in Urdu), which notebook 15 measures, plus check 6, a read of the replies next to the base model's. The data quality is a limitation to report: the student is trained on Urdu that is about two thirds clean, so it can learn the teacher's word errors and honorific errors.
- **For any later regeneration:** add the honorific and foreign-script checks to `tune filter`, and consider a stronger Urdu teacher or a second-pass check of Urdu answers.

## Stage 4: notebook 14 main run (2026-11-28)

Kaggle T4, commit c5c1309, the settings of the smoke run: 2 epochs, 140 steps, LoRA rank 64, learning rate 1e-4, new rows frozen. The run finished in one session without a resume (`resumed_from_step` 0). Packing check in float32: 1.06e-4. The merge ran and saved `tuned/model` (it refuses to save if the merged logits move by more than 1e-3, and the probe loads the saved folder).

| step | held-out loss per reply token |
| --- | --- |
| 20 (smoke) | 1.060 |
| 50 | 1.002 |
| 100 | 0.977 |
| 140 | 0.970 |

The held-out loss still falls at the end and flattens (0.007 over the last 40 steps), so there is no sign of overfitting and little to gain from a third epoch.

**First look (not the evaluation): 4 chat-check prompts, greedy, thinking on and off.** All 8 replies answered, every think block closed, every reply stopped by itself, no loops, Urdu prompts answered in Urdu. The Stage 3 model answered none of its Urdu prompts with thinking on. Read by Claude:

- Capital of Pakistan: Islamabad in both modes. With thinking, one grammar slip ("پاکستان کی ... مرکز", for "کا") and a loose claim that Islamabad is the economic centre.
- Lahore's province and its capital: with thinking, correct (Punjab, Lahore). **Without thinking, wrong:** "the capital of the province is Islamabad".
- English prompts: correct in both modes.
- The reasoning is in English for every prompt, as the teacher's was, and holds small factual slips (Islamabad "established in 1956") that the answers do not repeat.

Chat behavior looks repaired on this tiny sample; facts stay at the level of a 1.7B model. Notebook 15 measures it on all 60 prompts against the base and Stage 3 models.

## Stage 4: evaluation results (2026-11-28, notebook 15, 2x Tesla T4, vLLM 0.34.0, commit 2e0634e)

The base, Stage 3 and Stage 4 models were served in turn by vLLM (float16, tensor parallel 2, no reasoning parser) and given the 60 prompts of set v1, greedy, thinking on and off. Quality used the Stage 3 protocol in float32. The Stage 3 model reproduced its notebook 08 numbers within 0.01, so the protocol did not drift. Files: `reports/tune_eval/` (gitignored).

| Model | Mode | Answered | Urdu prompts in Urdu | Hit the limit | Loops |
| --- | --- | --- | --- | --- | --- |
| base | thinking on | 58/60 | 32/39 | 22 | 29 |
| base | thinking off | 60/60 | 37/39 | 22 | 26 |
| Stage 3 | thinking on | 13/60 | 8/39 | 8 | 11 |
| Stage 3 | thinking off | 60/60 | 37/39 | 12 | 12 |
| Stage 4 | thinking on | 60/60 | 38/39 | 9 | 23 |
| Stage 4 | thinking off | 60/60 | 38/39 | 7 | 13 |

| | Urdu FLORES bpc | Urdu held-out bpc | English FLORES bpc | Belebele Urdu | Belebele English |
| --- | --- | --- | --- | --- | --- |
| base (notebook 08) | 2.339 | 2.310 | 1.208 | 0.334 [0.304, 0.366] | |
| Stage 3 | 1.718 | 1.486 | 1.066 | 0.340 [0.310, 0.372] | 0.459 [0.427, 0.492] |
| Stage 4 | 1.735 | 1.534 | 1.074 | 0.351 [0.321, 0.383] | 0.500 [0.467, 0.533] |

**Checks 1 to 5: all PASS.** (1) Thinking on: 100% answered, against the base's 96.7% (Stage 3: 21.7%). (2) Thinking off: 100%. (3) Urdu prompts answered in Urdu script: 97.4% in each mode. (4) 16 replies at the token limit, against the base's 44. (5) FLORES Urdu 1.735, 0.017 above Stage 3 and far below the base; English 1.074; Belebele Urdu inside the base's interval. Measured but not part of check 5: held-out Urdu rose 0.048 bits per character (1.486 to 1.534), and Belebele English rose 4.1 points with overlapping intervals (not a detectable change).

**The base model loops a lot here.** With greedy decoding through vLLM, 22 of its replies in each mode run to the token limit, almost all on Urdu prompts (its median Urdu reply is 2,048 tokens with thinking and 768 without, which are the limits). Many base Urdu answers are degenerate repetition. Check 4 compares against that, so passing it is easy: the base is a weak bar for Urdu.

**Check 6, the person read: done by Claude, not by a native Urdu speaker** (the author does not read Urdu). All 240 base and Stage 4 replies were read side by side.

- **Urdu: Stage 4 is clearly better than the base.** Most Stage 4 Urdu answers are readable sentences on topic. Most base Urdu answers to explain, write and chat prompts are repetition or nonsense. Short factual and arithmetic answers are right in both modes (water boils at 100 degrees, February, the heart, 8 pens cost 200 rupees, 13 apples, 3 hours, "علم طاقت ہے").
- **But Stage 4's Urdu is far from good.** Longer answers (explanations, the leave application, the story, the tea recipe, the exam advice) still slide into repetition. Facts are often wrong: the capital of Punjab given as Islamabad, the Atlantic as the largest ocean, Iqbal born in Multan, invented book titles, rain and short winter days explained wrongly, photosynthesis missing from how plants make food. The polite-rewrite prompt fails in both modes (it returns the same sentence), and with thinking on the Urdu greeting loops in Arabic.
- **English: about the base's level with thinking on, worse at reasoning with thinking off.** On the 4 English reasoning prompts with checkable answers, Stage 4 with thinking off got 1 right (base 4): it answers in one line without working (median English reply 36 tokens, base 81) and gives 12:45, Saturday and "Ali". With thinking on it got 4 of 4 (base 3; one reply never closed its think block), though it also called Antarctica the largest continent. On the 6 Urdu reasoning prompts both models got 4 of 6 in each mode.
- **Why thinking-off reasoning got worse, most likely:** the teacher's thinking-off answers in the training data are short and direct, so the student learned to answer at once, while Qwen3's own thinking-off replies write out steps. A later data round could add worked thinking-off answers to reasoning prompts. Until then, use thinking on for reasoning.

**Verdict.** Stage 4 met its goal: the model answers again with thinking on, replies to Urdu in Urdu, and keeps the Stage 3 gains, all measured. Its Urdu answers are better than the base's but not reliable: repetition on long answers and frequent wrong facts, as expected from a 1.7B model trained on teacher Urdu that was about two thirds clean. Both this and the English thinking-off reasoning regression are stated limitations.

**Correction to an earlier entry.** "Stage 4, chunk 1: chat-behavior check" says prompt set v1 was approved by "the author (an Urdu speaker)", and the comment at the top of `chat_check_v1.yaml` says the same. The author does not read Urdu and approved the set from its English glosses. The prompt file is left unchanged so the measured set stays identical.

## Stage 4, chunk 8: notebook 16 design (2026-11-28)

- **Re-export on Kaggle CPU, reusing notebook 09.** The merged Stage 4 model is only in notebook 14's output, so the export runs on Kaggle like Stage 3's: GGUF with the parity check, Q4_K_M and Q8_0 with the Urdu importance matrix, Modelfile, vLLM config, generation samples and the quantization cost. Notebook 16 reuses notebook 09's cells and picks the model folder whose metadata has a `stage4` entry.
- **The chat check on the Q4_K_M file runs on the same CPU session, through llama-server** (`--jinja --reasoning-format none`, the GGUF's own template, the thinking switch checked first). Same 60 prompts, greedy, same limits as notebook 15. Notebook 09 measured about 15 tokens per second for Q4_K_M on 4 Kaggle CPUs, and the Stage 4 model wrote 53,097 tokens in the notebook 15 check, so about 1 to 1.5 hours. A GPU build of llama.cpp is not needed for that and would cost GPU hours.
- **Checks 1 to 4 are applied to the Q4_K_M file** (`quantized_checks`), against the base model's notebook 15 numbers (thinking-on answer rate 58/60, 44 replies at the token limit). The runtime differs (llama.cpp on a 4-bit file against vLLM in float16), so a small gap from Stage 4's float16 numbers is expected; the question is whether the file still behaves.
- **vLLM is already covered** by notebook 15, which served the merged Stage 4 folder with vLLM 0.34.0. Ollama is checked on the laptop with the downloaded Q4_K_M, as in Stage 3, to answer whether thinking works with Ollama's default.

## Stage 4, chunk 8: re-export results (2026-11-28, notebook 16, Kaggle CPU, commit aebd864)

Files: `reports/export_16/` (gitignored): `export_summary.json`, `export_check.json`, `Modelfile`, `chat_check_q4.json` and its Markdown and server log.

- **Tokenizer parity: passed.** 2,041 of 2,045 texts give identical ids with Hugging Face and llama.cpp `b12477`. The other 4 are the same NFC-only texts as in Stages 2 and 3, and 0 differ for real. Pre-tokenizer `qwen2`, recognized without a converter patch. Training did not touch the tokenizer, so this was expected; it is now shown.
- **Quantization cost** against the f16 file (llama.cpp KL-divergence mode, 20 chunks of 512 tokens), next to the Stage 3 model's numbers from notebook 09. Both models use the same tokenizer, so these per-token numbers compare across the two models.

| Text | File | Mean KL divergence | Same top token | Perplexity ratio | Stage 3 (KLD, same top) |
| --- | --- | ---: | ---: | ---: | --- |
| FLORES Urdu | Q4_K_M | 0.0288 | 87.3% | 1.0229 | 0.0341, 85.9% |
| FLORES Urdu | Q8_0 | 0.0015 | 97.1% | 1.0032 | 0.0017, 96.7% |
| FLORES English | Q4_K_M | 0.0296 | 89.9% | 1.0270 | 0.0320, 89.8% |
| FLORES English | Q8_0 | 0.0018 | 97.2% | 0.9999 | 0.0018, 97.2% |

  Q4_K_M costs Urdu about what it costs English, as in Stage 3, and slightly less than for the Stage 3 model. The f16 perplexity is 50.4 on FLORES Urdu (Stage 3 55.5) and 19.7 on English (20.3), per token of the same tokenizer. CPU generation speed on 4 Kaggle threads: F16 6.3, Q4_K_M 15.0, Q8_0 10.7 tokens per second.
- **Chat check on the Q4_K_M file** (llama-server, `--jinja --reasoning-format none`, one slot, 4 threads, 72 minutes; same 60 prompts, greedy, same limits as notebook 15). Checks 1 to 4 against the base's notebook 15 numbers: **all PASS** (thinking on 100% answered against the base's 96.7%; thinking off 100%; Urdu prompts in Urdu 97.4% and 100%; 16 replies at the limit against 44).

| File | Mode | Answered | Urdu prompts in Urdu | Hit the limit | Loops |
| --- | --- | --- | --- | --- | --- |
| Stage 4 float16 (vLLM, notebook 15) | thinking on | 60/60 | 38/39 | 9 | 23 |
| Stage 4 float16 (vLLM, notebook 15) | thinking off | 60/60 | 38/39 | 7 | 13 |
| Stage 4 Q4_K_M (llama-server) | thinking on | 60/60 | 38/39 | 11 | 18 |
| Stage 4 Q4_K_M (llama-server) | thinking off | 60/60 | 39/39 | 5 | 10 |

  The differences from the float16 rows go both ways and are small; a different runtime and a 4-bit file change greedy paths, so the replies are not identical. The 4-bit file keeps the restored behavior.

## Stage 4: local Ollama check of the chat model (2026-11-28)

The Q4_K_M from notebook 16 (`outputs/adapted-export/qwen3-1.7b-urdu-chat-Q4_K_M.gguf`), Ollama 0.40.16 (portable build, model store in `tools/`, model `zubaan-urdu-chat`), the 8 GB laptop's CPU, the four prompts of the Stage 3 check, greedy, at most 2,048 new tokens with thinking and 768 without (the notebook 15 limits; Stage 3's check used 300). Replies: `reports/ollama_check_chat.json` (gitignored, local).

- **Ollama again used the chat template embedded in the GGUF** (capabilities `tools`, `thinking`, `completion`), so thinking is on by default and is switched off per request with `"think": false`.
- **Thinking on (Ollama's default): 4 of 4 answered,** against 1 of 4 for the Stage 3 model in the same check. Each reply has an English reasoning block (Ollama's `thinking` field), then the answer in the language of the question. 114 to 179 tokens, nothing near the limit.
- **`think: false`: 4 of 4 answered,** 8 to 72 tokens.
- **No loops, nothing at the token limit.** 9.7 to 15.4 tokens per second.
- **Read by Claude** (not a native speaker): the three factual answers are right in both modes (Islamabad, Lahore in Punjab, Paris). The thinking-on Islamabad answer adds that it is the economic and cultural center, which is wrong for the economic part (Karachi), and the Lahore answer adds a muddled second sentence. Both three-sentence answers about Urdu are vague and have grammar slips (for example "کا تاریخی اہمیت" where "کی" is needed); the thinking-off one repeats a word ("اداروں اور اداروں"). Stage 3's thinking-off answer to the same prompt fell into a loop; this one stops by itself.
- Ollama's `create` reported "using existing layer" for the small parameters layer only; the model layer is the new file (sha256 `4b01906b...`), not the Stage 3 one (`53f4156e...`).

## Stage 4: report section (2026-11-28)

- **The Stage 4 section of the extension report** (`report/tuning.py`, added to `zubaan report extend`) reads every number from notebook 15's `stage4_checks.json` and `tune_quality.json`, notebook 16's export summary, export check and Q4_K_M chat check, and the Ollama check. Direction words (barely moved, got worse) and PASS or FAIL are derived from the numbers. The training recipe and check 6 (Claude's read) are prose. The GGUF, quantization-cost and speed paragraphs are shared with the Stage 3 section (`adaptation.gguf_parts`).
- **Notebook 16 regenerated at the same pin `aebd864`** after ruff flagged its version-check cell (an import out of order and a name imported twice). Only that import line changed; the run used the earlier cell, and both import the same code.

## Stage 4 closed (2026-11-28)

Stage 4 is closed with its goal met: the model answers again with thinking on (60 of 60 prompts, Stage 3 13), replies to Urdu in Urdu, keeps the Stage 3 gains, and keeps that behavior as a 4-bit GGUF in llama.cpp and Ollama, where thinking now works with Ollama's default. Write-up: `docs/stage4-usage.md`; report: `docs/reports/tokenizer-extension/`.

- **Known limits, stated in the write-up:** the Urdu was judged by Claude, not a native speaker; the training data is about two thirds clean in Urdu; Urdu answers still repeat on long replies and get facts wrong; English reasoning with thinking off got worse than the base's; single-turn data, one run, 60 prompts; safety behavior not measured; tested on Qwen3 only.
- **Cost:** about 15 Kaggle GPU hours against the 10 budgeted, mainly because generation used longer reply limits (7.2 hours instead of 3 to 5). The re-export ran on CPU.
- **The Stage 4 model (`qwen3-1.7b-urdu-chat`) is the target for Stage 5.** Its tokenizer is the Stage 3 extended tokenizer, so the drafter plan is unchanged: a drafter must share it exactly. Thinking can stay on when serving it.
- **Possible later rounds, not blockers:** worked thinking-off answers for reasoning prompts, the two pattern filters from the data review, a stronger Urdu teacher or a second checking pass, multi-turn data.

## Stage 5: plan approved (2026-11-29)

The author approved `docs/stage5-plan.md` (written 2026-11-28) with two changes. The eight decisions in the plan now hold:

1. The target is the Stage 4 model (`qwen3-1.7b-urdu-chat`): notebook 14's merged folder for vLLM, the Q4_K_M GGUF for llama.cpp.
2. The model drafter is Qwen3-0.6B extended with exactly the target's merges; `same_tokenizer` against the target is a hard gate.
3. Two training phases for the drafter, measured after each: (a) the Stage 3 continued-pretraining recipe, (b) distillation on the Stage 4 model's own replies to the Stage 4 prompts.
4. The distillation loss matches the target's next-token distribution (acceptance at a position is the sum of min(p_target, p_draft)); cross-entropy on the target's tokens is the baseline and fallback, chosen in the smoke run.
5. The n-gram drafter is the runtimes' built-in prompt lookup; zubaan adds only an offline acceptance simulation.
6. Teacher-forced acceptance compares drafters for the same target and tokenizer only; comparisons across tokenizers use measured words per second.
7. Measurement texts are never trained on (FLORES devtest, the 60 chat-check prompts); distillation prompts are checked for near-copies.
8. The drafter gets the lossless check instead of the chat check: it is never served alone, and greedy output of the target is unchanged. The Stage 4 model is not retrained.

The five success checks of the plan are adopted unchanged. Budget about 10 to 12 Kaggle GPU hours, ceiling 15.

**Changes to the plan:**

- **Chunk 1 (drafter build) comes before chunk 0 (runtime trial).** The runtime trial needs an extended 0.6B as a stand-in drafter, and the old Stage 2 one has no chat template. Notebook 17 builds the stand-in by calling `zubaan draft build` against the real Stage 4 folder, instead of repeating the logic in the notebook.
- **Distillation uses both T4s of a Kaggle session:** the drafter trains on one GPU, the frozen fp16 target runs on the other. This makes the distribution loss (decision 4) less likely to run out of memory at no extra GPU hours. It is a deliberate two-GPU setup in the sense of `CLAUDE.md`; what moves between the GPUs (hidden states or logits in chunks) is decided with the distillation code in chunk 5. One GPU with a chunked loss stays the fallback.

## Stage 5, chunk 1: drafter build (2026-11-29)

- **`zubaan draft build`** (`draft/build.py`) extends the drafter's base model with the merges that the target's own `tokenizer.json` adds on top of the base tokenizer, not with `outputs/extend/merges.json`. Reading them from the target means the drafter cannot pick up a different list by accident; the step first checks that the target is the drafter base's tokenizer with merges appended and nothing else changed (the Stage 2 `assert_only_model_changed`). Init is mean of pieces, as in Stage 2 and 3 (`focus` is refused: it needs a corpus and was not better in Stage 2). The target's `tokenizer_config.json` (chat template) and `special_tokens_map.json` replace the base's, which fixes the missing chat template of the Stage 2 0.6B folder. Metadata stays in `zubaan_extension.json` (with `role: drafter` and the target) so the Stage 3 tools treat the drafter as an extended model.
- **The drafter gate** (`check_drafter_matches_target`, `zubaan draft check`, success check 2): the two `tokenizer.json` files must tokenize identically (`same_tokenizer`) and, when the target folder has a `config.json`, both models must have the same embedding rows. A different chat template is reported, not an error, because drafting never applies it.
- **Laptop build** (Qwen3-0.6B from the Hub, target `outputs/extend/tokenizer`, the Stage 3 extended tokenizer; 36 seconds on the CPU): 10,000 merges, 161,669 ids and embedding rows, English tokenization unchanged on 1,012 FLORES sentences, Urdu round-trips on 1,012, chat template matches. Saved to `outputs/drafter/model` (gitignored).
- **Checked against the real target:** the drafter's ids and merges were compared with the vocabulary inside the Stage 4 Q4_K_M GGUF (`outputs/adapted-export/qwen3-1.7b-urdu-chat-Q4_K_M.gguf`, read with llama.cpp b12477's `gguf-py`): 161,669 tokens, 0 differ; 161,387 merges, identical; pre-tokenizer `qwen2`. On Kaggle, notebook 17 rebuilds the drafter with `--target` set to notebook 14's merged folder, which adds the embedding-row comparison.

## Stage 5, chunk 0: laptop half of the runtime trial (2026-11-29)

The llama.cpp and Ollama parts of the runtime trial need no GPU, so they ran on the laptop (8 GB RAM, 8 logical CPUs, Windows 10, llama.cpp b12477 prebuilt CPU binaries, Ollama 0.40.16 portable). The vLLM part is notebook 17.

- **`zubaan draft speed`** (`draft/speed.py`): greedy, thinking off, one request at a time, each reply streamed and timed. Words per second = answer words / request seconds, per reply language (also after the first token, and tokens per second for same-tokenizer comparisons only). Prompts: the chat-check v1 prompts that have a reply language (39 Urdu, 19 English; the two without one are left out). It keeps llama-server's `draft_n` and `draft_n_accepted`, and reads vLLM's `spec_decode` Prometheus counters before and after each language's pass (they cover the whole server, so Urdu and English run as separate passes). The lossless check is `compare_outputs`.
- **Drafter GGUF** (`configs/export-drafter-0.6b.yaml`, `zubaan export gguf`): parity 2,041 of 2,045 texts identical, 4 differ only because the text is not NFC, 0 real mismatches (the same as the target). Q8_0 650 MB, Q4_K_M 405 MB, Urdu imatrix.
- **llama-server with a separate draft model works on the extended vocabulary.** In b12477, `-md` alone loads the draft model but does not use it ("no implementations specified for speculative decoding"); `--spec-type draft-simple` is needed. `zubaan` passes it whenever a draft GGUF is given.
- **Smoke measurement** (Stage 4 Q4_K_M target, untrained extended 0.6B Q8_0 as stand-in drafter, 3 draft tokens by default, 3 Urdu and 3 English factual prompts, at most 128 tokens; the replies are short, 6 to 19 words, so these numbers only show that the setups run):

| Setup | Urdu words/s | English words/s | Draft tokens accepted (Urdu, English) | Replies identical to no drafter |
| --- | ---: | ---: | --- | --- |
| no drafter | 7.79 | 7.87 | | |
| stand-in drafter | 2.54 | 5.21 | 0.029, 0.529 | 6 of 6 |
| `ngram-simple` (defaults) | 7.20 | 7.73 | nothing drafted | 6 of 6 |

  The untrained drafter's Urdu acceptance is near zero, as expected: its 10,000 new rows are only initialized, and Urdu text is mostly new tokens. Its English acceptance (0.529) comes from unchanged rows. `ngram-simple` with its defaults (12-token lookup, 48-token draft) found no match in short replies; the n-gram settings are chosen in chunk 7 (vLLM's trial uses a 2 to 4 token lookup).
- **Ollama 0.40.16 accepts a drafter but does not use it.** A Modelfile `DRAFT <gguf>` line stores the drafter as an `application/vnd.ollama.image.draft` layer, and Ollama starts its bundled llama-server with `--spec-draft-model` and `--spec-draft-n-max 4`, but without `--spec-type`, so the server logs "no implementations specified for speculative decoding". Replies and decode times were the same with and without the drafter (one English and one Urdu prompt, greedy). No Ollama option was found that turns it on. Ollama is reported as not supporting a separate drafter in this version; llama-server is the CPU runtime for Stage 5.

## Stage 5, chunk 2: acceptance on chat text and the offline n-gram replay (2026-11-29)

**Acceptance on chat replies** (`zubaan audit acceptance --chat <chat check JSON>`, `audit/chat_text.py`, `chat_acceptance_report` in `audit/acceptance_lm.py`):

- The texts are the target's own greedy replies from a chat check (notebook 15's `chat_check_stage4.json` for the Stage 4 model): the 60 prompts of `chat_check_v1.yaml`, thinking on and off. The prompt file's sha256 must match the one the check recorded.
- Each reply is rebuilt as the target saw it: the chat template on the conversation with the generation prompt and the same thinking switch, then the reply tokenized on its own (the model generated it after the prompt, so it is not merged with the prompt's last token), then `<|im_end|>` if the reply stopped by itself. With thinking off, an empty think block that llama-server echoes into the reply is removed (vLLM does not echo it).
- Acceptance counts reply tokens only. It is reported separately for the think part (up to and including `</think>`) and the answer, because the thinking traces are mostly English even for Urdu prompts. Pooling them would hide the Urdu answer.
- Replies without a reply language (the two code-switching prompts), with an error or empty are skipped and counted.
- Every row is given twice, for all replies and for replies without a loop (`tune.filters.has_loop`). Loops are what the target really does, and drafters speed them up a lot, so both numbers are needed. In the Stage 4 replies, 13 of 39 Urdu answers with thinking off loop, and they make 6,538 of the 7,853 answer tokens.
- Only the logits needed are computed (`logits_to_keep`), so a long prompt with the 161,669-token vocabulary does not cost memory for positions that are not scored.
- Besides alpha (Stage 1 method), each row records `draft_hit` and `target_hit`: whether each model's top token equals the reply's token. `target_hit` near 1 means the reply really is the target's greedy output in this precision, which makes the greedy replay below exact.

**Greedy replay** (`draft/simulate.py`):

- With greedy decoding the target's output is fixed. On the target's own greedy reply a whole speculative run can be replayed without running the target: the drafter proposes, the longest matching prefix is accepted, and the target adds one token.
- Tokens per target pass is the speedup if drafting and checking were free, so it is an upper bound.
- For a greedy model drafter the replay follows from `draft_hit` and is exact, because while its guesses match, its context is the reply itself. The chat acceptance report gives tokens and words per pass and the modelled speedup (tokens per pass / (1 + k x draft cost)) for k = 1 to 6.

**N-gram drafters** (`zubaan draft ngram`, `draft/ngram.py`, `configs/draft-ngram.yaml`):

- **llama.cpp `ngram-simple`:** ported from `common_ngram_simple_draft` in b12477. It looks up exactly n tokens, takes the most recent earlier match and drafts up to m tokens. It drafts nothing until the text is longer than n + m + 1 tokens, or when fewer than n tokens follow the match. A test checks the indexed version against a line-by-line port of the C++ loop on random sequences.
- **vLLM `ngram`:** the longest suffix match between `prompt_lookup_min` and `prompt_lookup_max` tokens, at its earliest occurrence, drafting up to k tokens. Claude wrote this rule from memory of vLLM's `NgramProposer`. vLLM is not installed on the laptop, so it was not checked against the 0.34 source. Chunk 7 compares the replay with vLLM's measured `spec_decode` counters.
- Only the tokenizer is loaded, so the replay ran on the laptop in seconds.

**Laptop results, n-gram replay** (Stage 4 replies with the Stage 4 tokenizer; stock Qwen3-1.7B replies from the same chat check with the stock tokenizer; answers with thinking off; tokens per pass with 95% interval over replies; words per pass = answer words / passes, comparable across tokenizers):

| Model | Replies | Drafter | Urdu tokens/pass | Urdu words/pass | English tokens/pass | English words/pass |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Stage 4 | no loop (26 Urdu, 19 English) | none | 1.000 | 0.780 | 1.000 | 0.806 |
| Stage 4 | no loop | vLLM n 2 to 4, k 3 (trial setting) | 1.294 [1.204, 1.382] | 1.010 | 1.060 [1.030, 1.121] | 0.854 |
| Stage 4 | no loop | vLLM n 1 to 3, k 3 | 1.405 [1.294, 1.516] | 1.096 | 1.100 [1.064, 1.175] | 0.887 |
| Stage 4 | no loop | llama `ngram-simple` n 12, m 48 (default) | 1.041 [1.007, 1.089] | 0.812 | 1.000 | 0.806 |
| Stage 4 | no loop | llama `ngram-simple` n 2, m 4 | 1.314 [1.218, 1.410] | 1.025 | 1.063 [1.031, 1.125] | 0.857 |
| Stage 4 | all (39 Urdu, 19 English) | vLLM n 2 to 4, k 3 | 2.328 [1.916, 2.625] | 1.987 | 1.060 | 0.854 |
| stock | no loop (13 Urdu, 19 English) | none | 1.000 | 0.293 | 1.000 | 0.685 |
| stock | no loop | vLLM n 1 to 3, k 3 | 1.725 [1.564, 1.866] | 0.505 | 1.157 [1.104, 1.200] | 0.793 |

What the replay says, and its limits:

- The n-gram drafter helps Urdu answers more than English ones on both models. A likely reason, not tested: an Urdu word spans more tokens, so once its first token is written the rest can often be found earlier in the text. The stock tokenizer, with more tokens per Urdu word, gains more tokens per pass (1.73 against 1.41), but the Stage 4 model still writes about twice as many Urdu words per pass (1.10 against 0.51).
- With llama.cpp's defaults (n 12, m 48), `ngram-simple` drafts almost nothing on these replies, which matches the laptop speed trial. Shorter settings (n 2 to 3) are the candidates for chunk 7.
- Looping replies dominate token counts and give large n-gram gains (Urdu all replies: 2.3 tokens per pass). A speedup measured on all replies is mostly a speedup of loops, so `no_loop` is the honest headline.
- Each model is replayed on its own replies, so the stock and Stage 4 rows are not paired texts. The stock no-loop Urdu set has only 13 replies, because 26 of 39 loop.
- Tokens per pass is an upper bound: drafting is taken as free, and checking k tokens is taken to cost as much as writing one. Measured words per second (chunk 7) decides.

**Not run on the laptop:** acceptance of the model drafter on chat replies needs the 1.7B target and the 0.6B drafter together. It runs in chunk 7 on Kaggle; the code is tested on tiny local models (`tests/test_chat_acceptance.py`).

## Stage 5, chunk 0: vLLM half of the runtime trial (notebook 17, 2026-11-29)

Notebook 17, pinned to `b240293`, ran on Kaggle: vLLM 0.34.0, one Tesla T4, fp16. Each setup was served one at a time, with greedy decoding, thinking off, at most 256 tokens and one request at a time. It used the 58 chat-check prompts that have a reply language (39 Urdu, 19 English). The drafter was rebuilt against notebook 14's merged Stage 4 folder. Results: `reports/draft_trial/` (gitignored).

**Runtime support: the main risk of the stage is retired.**

- The drafter gate passed against the real Stage 4 folder: same tokenizer, 161,669 embedding rows in both models, and the same chat template.
- vLLM 0.34 started all six setups at the first attempt, including `{"method": "draft_model", "model": <extended 0.6B>, "num_speculative_tokens": 3}` on the Stage 4 target. A separate draft model with the extended vocabulary works, so the fallback form was never needed.
- n-gram (`{"method": "ngram", "prompt_lookup_min": 2, "prompt_lookup_max": 4}`, k 3) works on both targets.

**Tokens per target pass, from vLLM's counters** (1 + accepted tokens / drafting steps; same-tokenizer comparisons only):

| Target | Drafter | Urdu | English |
| --- | --- | ---: | ---: |
| stock Qwen3-1.7B | Qwen3-0.6B | 2.88 | 2.71 |
| stock Qwen3-1.7B | n-gram | 1.98 | 1.09 |
| Stage 4 | untrained extended 0.6B (stand-in) | 1.12 | 2.68 |
| Stage 4 | n-gram | 1.76 | 1.06 |

- The stand-in drafter is near useless for Urdu (1.12), as expected from its untrained new rows, and as good as the stock drafter for English, whose rows are unchanged.
- Many replies hit the 256-token limit in loops, especially the stock model's Urdu replies. That inflates the stock pair's Urdu figure (2.88).

**The n-gram replay is validated.** `draft.ngram`'s vLLM rule, replayed on the no-drafter run's own replies, predicts vLLM's measured accepted tokens almost exactly:

| Target, language | Accepted tokens, replay | Accepted tokens, vLLM |
| --- | ---: | ---: |
| Stage 4, Urdu | 1,786 | 1,735 |
| Stage 4, English | 73 | 74 |
| stock, Urdu | 3,876 | 4,051 |
| stock, English | 166 | 166 |

Tokens per pass also agree: 1.77 replayed against 1.76 measured for Stage 4 Urdu. The rule written from memory (longest match, earliest occurrence) holds for vLLM 0.34.

**vLLM's acceptance counter is not acceptance per proposal.** `spec_decode_num_draft_tokens_total` adds k on every step, also when the lookup found nothing. So the share it gives for n-gram (Stage 4 English 0.021) mostly measures how rarely a match exists. `draft speed` now reports tokens per pass (`tokens_per_pass`) next to it.

**The no-drafter baselines are not valid, so no speedup from this run is reported.**

- The no-drafter servers decoded at about 16 tokens per second, both in vLLM's own throughput log and in the client.
- The same target with n-gram on English, where almost nothing is accepted (1.06 tokens per pass), decoded at about 55. Every step there is still a full target pass, and it verifies 4 positions instead of 1.
- The stock no-drafter server started near 52 tokens per second and fell to 15 within about 90 seconds. The servers with a drafter stayed fast for their whole runs.
- Outputs point the same way. The two drafter runs of each target agree with each other on 58 of 58 replies. Each differs from the no-drafter run on the same prompts at the same character (Stage 4: 5 prompts; stock: 9). So the no-drafter server runs a different numerical path, and that is also the slow one.
- Per pass, from the drafter runs: a Stage 4 target pass takes about 19 ms (n-gram runs). With the 0.6B drafting 3 tokens, a pass takes about 44 ms, so each draft step costs about 8 ms.
- The speedups of 2.8x to 5.4x in `trial_summary.md` are mostly the slow baseline, so they are not used.
- The cause is not known. The server configurations match: the same attention backend (TRITON_ATTN), CUDA graphs captured, torch.compile. A greedy request still leaves the model's `generation_config.json` top_k 20 as a server default, and the drafter runs carry the same default, so it does not obviously explain the gap.
- The baseline is measured again, with diagnostics, before any speedup is claimed. Chunk 0 stays open on this point only.

**Lossless check on vLLM.** The drafter runs agree with each other exactly, so speculative decoding itself does not change outputs here. The differences against the no-drafter run come from the different fp16 path. That is the risk the plan names for vLLM, and success check 1 stays exact only on llama.cpp CPU.

## Stage 5, chunk 0: notebook 18, the vLLM baseline check (2026-11-29)

Built to find why notebook 17's vLLM servers without a drafter were slow, before any speedup is claimed. It is pinned to `4618956`; results in the next section.

- **Diagnosis.** The Stage 4 target is served without a drafter in several versions, one setting changed at a time, on 16 prompts each (the first 8 Urdu and 8 English):
  - the default, as notebook 17, run first and again last, to tell a setting from drift;
  - `--generation-config vllm`, which drops the model's top_k 20 default;
  - async scheduling off;
  - prefix caching off;
  - `--enforce-eager`;
  - FLEX_ATTENTION instead of TRITON_ATTN.

  Settings the installed vLLM does not list in `vllm serve --help=all` are skipped and recorded. Two more servers run as references: the n-gram server, the known-fast control, and the stock 1.7B, whose speed fell during notebook 17.
- **Monitoring.** A monitor logs GPU 0's SM clock, temperature, power, utilization, active clock-slowdown reasons and the CPU load every 2 seconds for the whole run.
- **What each version records.** Per-request decode rate in run order (`rate_profile`: median, first and last quarter), time to first token, and the GPU summary of its time window (`gpu_window`).
- **The rule.** A version counts as fixing the baseline when its median decode rate reaches 0.8x the n-gram control's English rate. The control drafts almost nothing in English (1.06 tokens per pass in notebook 17), so its rate is about one full target pass per token.
- **If one fixes it,** all six setups of notebook 17 are measured again on the 58 prompts, every server with that version's settings, so drafter and no-drafter runs take the same path. If none does, the diagnosis is the result, and the plan's fallback applies: llama.cpp carries the speed measurement and the vLLM gap is stated.

## Stage 5, chunk 0 result: the T4's power cap, not a vLLM setting (notebook 18, 2026-11-30)

Notebook 18 ran on Kaggle (vLLM 0.34.0, one Tesla T4 of two, fp16, 16 prompts per version: the first 8 Urdu and 8 English chat-check prompts, greedy, thinking off, at most 256 tokens). The GPU monitor covers about 31 minutes. Results: `reports/vllm_baseline/` (gitignored).

**No version fixed the baseline,** so the full rerun was skipped (`chosen.json`: `fixed: false`). The rule needed 0.8 x 57.0 = 45.6 decode tokens per second.

| Version (Stage 4 target unless noted) | Decode tokens/s, median | SM clock MHz, median | GPU busy, median |
| --- | ---: | ---: | ---: |
| default | 16.6 | 308 | 100% |
| `--generation-config vllm` | 16.7 | 300 | 100% |
| async scheduling off | 18.3 | 330 | 97% |
| FLEX_ATTENTION | 19.4 | 330 | 100% |
| `--enforce-eager` | 30.1 | 1,365 | 46% |
| default, again at the end | 16.5 | 300 | 100% |
| n-gram control (k 3, n 2 to 4) | 59.2 | 712 | 100% |
| stock Qwen3-1.7B, default | 22.7 | 330 | 100% |

Prefix caching off was not run: the notebook used `--no-enable-prefix-caching`, and vLLM 0.34 spells it `--disable-prefix-caching`. The other results make it unlikely to matter.

**What the monitor shows:**

- **The GPU throttles itself.** The T4's maximum SM clock is 1,590 MHz. Every plain decode run sat at 300 to 400 MHz, the clock the card also shows at idle, and every sample in those windows reports clock event reason `0x4`, the software power cap. Power read 55 to 68 W.
- **Not drift.** The default version measured 16.6 first and 16.5 last, about 19 minutes apart.
- **The fast runs had higher clocks.** The n-gram control was also under the power cap but held about 700 MHz, and decoded about 3.6 times faster, even in English, where it drafts almost nothing. Eager mode leaves the GPU idle about half the time waiting for the CPU and held about 1,400 MHz; it is then limited by the CPU at about 30 tokens per second.
- **The card runs hot.** Between servers, with no work, it drew about 33 W at 585 MHz and warmed from 38 to about 72 C. Under load it reached 80 to 84 C.
- **Not explained:** why the driver gives plain decoding a lower clock than the drafter runs at similar power. That is below what zubaan can observe.

**Consequences:**

- On this hardware, a vLLM speedup in words per second mixes speculative decoding with how hard the power cap throttles each kind of run. Notebook 17's 2.8x to 5.4x were mostly the second, and stay unused.
- **Tokens per target pass (notebook 17) are unaffected:** they count tokens, not time. So is the n-gram replay check.
- **The likely reason for notebook 17's different outputs** with and without a drafter: with a drafter, vLLM verifies 4 positions per step instead of 1, so it runs different matrix kernels with different fp16 rounding. Both drafter runs use k 3, which fits their agreeing 58 of 58. Likely, not proven.

**Decision: the plan's fallback applies, and chunk 0 is closed.**

- **llama.cpp on CPU carries the speedup claims** (success check 4 and the Urdu gap, check 5). Its speed does not depend on a GPU's power management, and its lossless check is exact. A laptop can also slow down when hot, so chunk 7 repeats its first setup at the end to catch drift.
- **vLLM on the T4 reports tokens per pass** for every drafter, plus measured words per second **with the GPU clock logged next to each run** and this caveat. A vLLM speedup is not claimed unless the clocks of the compared runs match.
- **A cheap probe in the next Kaggle notebook (chunk 3):** `probe_gpu_limits` (`draft/speed.py`, cell `GPU_PROBE` in `notebooks/draft_cells.py`) records the power limits and whether Kaggle allows raising the power limit or locking the SM clock, and resets both. It costs seconds. If either is allowed, chunk 7 can try equal-clock vLLM runs. A clock lock alone may not help, because the power cap overrides it; the probe records the limits so that can be judged.
- GPU time: notebook 18 used about 1 hour (estimate: the monitor's 31 minutes plus install and drafter build; the full rerun was skipped). Stage 5 so far: about 2 hours of the 10 to 12 planned.

## Stage 5, chunk 3: drafter continued pretraining, design (notebook 19, 2026-11-30)

Notebook 19 gives the extended Qwen3-0.6B drafter the Stage 3 training, so it learns its 10,000 new Urdu tokens, and measures acceptance against the Stage 4 model before and after.

- **The Stage 3 recipe, unchanged except for the model.** The config is notebook 07's: phase A 100 steps (new rows only), phase B 700 steps (LoRA rank 64, alpha 128, plus the new rows), 32 blocks of 1,024 tokens per step, learning rates 1e-3 (rows) and 2e-4 (LoRA), fp16, 10% English replay, the same FLORES and Belebele guard. A test checks that every config field except the model, output folder, Hub repo and saved dtype matches notebook 07. Reason: the plan says "the Stage 3 recipe", and changing two things at once would hide which one mattered.
- **The same token blocks as Stage 3.** The drafter's `tokenizer.json` is byte-identical to the Stage 3 extended tokenizer (sha256 `0505647d...`, checked on the laptop), so data preparation gives the same blocks (laptop reference: 15,677 Urdu blocks).
- **The drafter is rebuilt in each session** with `zubaan draft build` against notebook 14's Stage 4 folder, as in notebook 17, instead of being a separate input. Mean initialization is deterministic; the notebook prints the weights' sha256 so a resumed run can be checked against the first session.
- **Two modes.** `smoke` (about 45 minutes): the five-step fp16 check, a speed trial of four memory settings (micro batch 1, 2 and 4 without gradient checkpointing, 8 with it), and the untrained drafter's acceptance. `main`: the full schedule with Hub checkpoints, merge, the drafter gate, and acceptance of both drafters.
- **No kill-and-resume test in the smoke run.** The adapt resume code does not depend on the model and passed on Kaggle in notebook 05 (deleted local checkpoints, resumed from the Hub), with a bit-for-bit CPU test; the main run's Hub preflight still proves the repo is private and writable. This saves about 10 GPU minutes, and the smoke run writes nothing to the Hub, so only one Hub repo is needed.
- **Step rule, fixed before the smoke run:** keep 100 + 700 steps if the speed trial projects at most 2.75 hours of training; otherwise shorten phase B to fit 2.75 hours. Phase B's learning rate then decays over the shorter schedule. This keeps the chunk inside its 3 to 4 GPU hours, with about 25 minutes per session for install, build, data, merge and acceptance.
- **The merged drafter is saved in float16,** like notebook 17's stand-in: a T4 has no bfloat16. The merge itself runs in float32.
- **Acceptance** (`zubaan audit acceptance`, teacher-forced, float16, on the second T4): all 1,012 FLORES devtest sentences in Urdu and English, and the Stage 4 model's own chat-check replies from notebook 15 (reply tokens only, think and answer parts, thinking on and off). Both drafters share the target's tokenizer, so their per-token acceptance can be compared. These numbers start success check 3 (untrained < continued pretraining < distilled).
- **The GPU probe** (`GPU_PROBE`) runs near the top of both modes and saves `gpu_probe.json`.

## Stage 5, chunk 3: smoke run result and the main run's settings (notebook 19, 2026-11-30)

Smoke run on Kaggle (2x Tesla T4, commit `515da08`, torch 2.11.0+cu130, transformers 5.20.2, peft 0.21.2). It stopped at the projection cell because of a generator bug: `make_19_notebook.py` built a corrected speed-trial cell but put notebook 06's original into the notebook, whose report went to another folder. The test checked the variable, not the built notebook; a test of the built notebook now covers it. The untrained drafter's acceptance did not run. About 10 GPU minutes.

**What ran and what it showed:**

- **GPU probe:** both T4s have power limit 70 W, enforced 70 W, maximum 70 W, so it cannot be raised. Locking the SM clock is refused ("The current user does not have permission to change clocks"). So vLLM runs on Kaggle cannot be put on equal clocks: chunk 7 reports vLLM tokens per pass, with words per second only as a logged-clock note, and the speedup claims stay on llama.cpp (as decided for notebook 18).
- **Drafter build:** gate passed against the Stage 4 folder (161,669 rows in both). Weights sha256 `eedd53c7...`; `tokenizer.json` sha256 equals the Stage 3 tokenizer's.
- **Data:** 15,677 Urdu blocks, 16,053,605 tokens, 2,613 English blocks, 47 Urdu lines dropped by the guard: exactly the laptop's Stage 3 numbers.
- **fp16 check:** five steps, finite losses (8.76, 7.85, 7.17, 5.63, 8.23); the loss scaler skipped the first step (infinite gradient) and step 4 had a NaN gradient norm, which the scaler also skips. Early skips are normal while the scale settles; the main run's log shows whether they continue.
- **Speed trial** (phase B steps, 1,024-token blocks):

| Setting | Tokens/s | Peak GPU GB | Hours per 100 steps |
| --- | ---: | ---: | ---: |
| micro batch 1, checkpointing off | 1,398 | 8.74 | 0.65 |
| micro batch 2, checkpointing on | 1,087 | 6.17 | 0.84 |
| micro batch 4, checkpointing on | 1,081 | 10.27 | 0.84 |
| micro batch 2, checkpointing off | out of memory | | |

  The 0.6B model is only 1.6 times as fast as the 1.7B in Stage 3 (850 tokens/s). Likely reasons, not measured: the output layer over 161,669 tokens is a large share of a 0.6B model's compute, and the T4's power cap (notebook 18) applies to training too.

**Main run settings, from the rule fixed before the smoke run:** the full 100 + 700 steps would take about 5.2 hours of training, above the 2.75-hour limit. So phase B is shortened to fit: total steps = 2.75 / 0.65 x 100 = 423 (rounded down), phase B = 423 - 100 = 323. Micro batch 1, gradient checkpointing off. That is 423 x 32 = 13,536 blocks, about 0.78 of an epoch (Stage 3's target model saw about 1.47). The drafter therefore gets less training than the target did; this is recorded next to its acceptance. The full schedule stays possible later if the acceptance gain looks unfinished (about 5.6 GPU hours).

**Notebook changes:** the untrained drafter's acceptance now runs before training in both modes, so a problem there shows in minutes; the trained drafter's after the merge. The smoke run is not repeated: the main run measures everything the smoke run would still have shown. A Hub repo given to the generator also sets `MODE = "main"`.

## Stage 5, chunk 3 result: continued pretraining of the drafter (notebook 19, 2026-11-30)

Main run on Kaggle (2x Tesla T4, commit `d4dbac8`, the smoke run's versions). Drafter weights sha256 `eedd53c7...`, the same as the smoke run, so the rebuild is deterministic. Training ran 100 + 323 steps to the end in one session, no resume. Results: `reports/drafter_cpt/` (gitignored).

**Training.**

- About 3.0 hours of training against the 2.75 projected. Phase B ran at about 1,290 tokens/s, against the speed trial's 1,398; the evals and Hub uploads add the rest. The session took about 3.6 hours with install, build, data, merge and both acceptance runs.
- Peak GPU memory 7.6 GB in phase A, 8.7 GB in phase B. Every logged loss and gradient norm is finite; the loss went from 6.9 (step 10) to about 3.0 (step 423).
- Held-out Urdu Wikipedia, bits per character: 2.445 after phase A (step 100), then 1.882, 1.730, 1.674 and 1.668 (steps 200, 300, 400, 423). The 1.7B target in Stage 3 read 2.413, 1.799, 1.679 and 1.616 at the same steps, on a longer schedule. The curve is flattening but not flat: 0.056 from step 300 to 400, 0.006 over the last 23 steps at the lowest learning rate.
- English FLORES bits per character: 1.282 after phase A, 1.182 at the end. Phase A changes only the new rows, so the step-100 value is close to the stock model's; English was not damaged.
- The merged drafter passed the drafter gate against the Stage 4 model.

**Acceptance against the Stage 4 model** (teacher-forced, float16, T4; alpha is the mean per-token acceptance with its 95% interval; "no loop" leaves out the replies that loop):

| Text | Untrained | After continued pretraining |
| --- | --- | --- |
| FLORES Urdu (1,012 sentences) | 0.114 [0.112, 0.116] | **0.606** [0.604, 0.608] |
| FLORES English | 0.627 [0.623, 0.630] | **0.679** [0.676, 0.682] |
| Chat, Urdu answers, thinking off, no loop (26 replies) | 0.142 [0.073, 0.227] | **0.637** [0.594, 0.683] |
| Chat, Urdu answers, thinking on, no loop (17) | 0.243 [0.160, 0.315] | **0.657** [0.616, 0.687] |
| Chat, Urdu thinking text, no loop (17) | 0.751 [0.719, 0.785] | 0.714 [0.679, 0.749] |
| Chat, English answers, thinking off (19) | 0.742 [0.722, 0.762] | 0.705 [0.687, 0.731] |
| Chat, English answers, thinking on, no loop (18) | 0.792 [0.770, 0.822] | 0.754 [0.730, 0.786] |
| Chat, English thinking text, no loop (18) | 0.783 [0.751, 0.807] | 0.721 [0.674, 0.757] |

All replies, loops included, give Urdu answers 0.867 (thinking off) and 0.881 (on): the drafter predicts the target's loops easily. The no-loop rows are the honest figure and the ones reported.

**What it shows:**

- **The first half of success check 3 passes.** On the Stage 4 model's Urdu chat answers, the drafter after continued pretraining is above the untrained one with non-overlapping 95% intervals, thinking off and on.
- **Urdu is now close to English on the same drafter.** Thinking off, no loop: Urdu answers 0.637, English 0.705 (untrained: 0.142 against 0.742). On FLORES: 0.606 against 0.679. Both languages share the tokenizer, but an Urdu token covers more text, so these are per-token rates, not a speed comparison.
- **English chat and thinking text went down a little** (0.04 to 0.06 in every such row; each pair of intervals overlaps, but the direction is the same in all five). FLORES English went up. Likely reason: training on Wikipedia text moved the drafter toward encyclopedic prose and away from the chat model's style. Distillation on the target's own replies is meant for exactly this; its data is 20% English and half thinking on (Stage 4 conversations: 4,000 Urdu off, 3,854 Urdu on, 1,000 English off, 1,000 English on).
- **Modelled speedup** (Stage 1 formula, draft cost 0.348 from the parameter ratio, best draft length): Urdu answers, no loop, from 0.83 to 1.21 (thinking off) and 0.90 to 1.21 (on), at k = 1; English stays at about 1.35. Modelled, not measured: chunk 7 measures words per second on llama.cpp.

**Decision: go on to distillation with this drafter; no longer continued pretraining for now.**

- Reasons: the step that matters (Urdu chat acceptance) improved by about 0.5 and passes its check; the remaining gap is on chat-style text, which distillation trains directly; and finishing the full schedule would cost about 2.5 more GPU hours for a curve that is already flattening.
- If the distilled drafter's Urdu FLORES acceptance stays well below English, the longer schedule can be run later from the Hub checkpoint.
- The notebook 19 output (the merged drafter, `drafter_cpt/model/`) must stay saved: it is the distillation notebook's input.
- GPU time: about 3.6 hours (main run). Stage 5 so far: about 5.8 of the 10 to 12 planned (ceiling 15). Chunk 3 used about 3.8 against 3 to 4.

## Stage 5, chunk 4: distillation data, design (notebook 20, 2026-11-30)

Notebook 20 has the Stage 4 model answer the user turn of every Stage 4 training conversation; the replies are the distillation text. Code: `draft/replies.py`.

- **The prompts:** all 9,854 Stage 4 conversations (`data/tune/conversations.jsonl`, the dataset notebook 14 used): Urdu 4,000 without thinking and 3,854 with, English 1,000 and 1,000. Each is asked in its own thinking mode, with only its user turn (standalone questions never had the passage; grounded ones show it in the user turn, as in training). The teacher's answers are discarded.
- **Greedy decoding, not the Qwen3 sampling settings.** The plan said "a fixed seed per request", which assumed sampling. Greedy is chosen because the drafter is measured and served with greedy decoding (the lossless check needs it), so the target's greedy text is exactly the text the drafter will meet; the measurement texts (the target's chat-check replies) were written greedily too; and the distribution loss trains on the target's whole next-token distribution at each position anyway, so sampling's extra variety matters less.
- **The chat check's limits:** at most 2,048 new tokens with thinking, 768 without. Greedy thinking loops more (Stage 4 chat check: 22 of 40 Urdu thinking replies looped, 9 hit the limit). As the plan says, loops and cut-off replies are kept, because the target really writes them, and counted. Whether training should down-weight them is decided with the distillation code (chunk 5).
- **Prompt lengths** (extended tokenizer, chat template applied): median 129 tokens, longest 490. So every request fits a 4,096-token context, and the longest training row is about 2,540 tokens.
- **Near-copies of the measurement texts (plan decision 7), checked on the laptop:** no prompt has a word-set Jaccard of 0.6 or more with a chat-check prompt (highest 0.444; Stage 4's curation rule) and none shares 8 consecutive words with FLORES devtest (Urdu or English). The notebook repeats the check on its input and stops if either is found.
- **Two vLLM servers, one per T4** (the 1.7B model fits one card), float16, no reasoning parser (replies keep their raw `<think>` block), requests split by a hash of the conversation id. Plan estimate 1 to 2 GPU hours; about 4 to 5 million new tokens expected.
- **Kept:** every reply; failed requests are dropped and counted, never retried. Records keep the Stage 4 conversation format (`teacher` = `stage4`), plus `finish_reason` and token counts.
- **Found while testing:** the Stage 4 loader (`tune/data.py`, `check_record`) refuses a thinking reply without a closed think block followed by an answer. The target's replies cut at 2,048 tokens inside the thinking are exactly that, so chunk 5's loader must accept them instead of reusing that check.

## Stage 5, chunk 5: distillation code (draft/distill.py, 2026-11-30)

`zubaan draft distill` (`run_distill`) trains the chunk 3 drafter to predict the Stage 4 model's next-token distribution on the Stage 4 model's own replies (notebook 20); `zubaan draft merge` (`merge_distilled`) folds the result into the weights. Example config: `configs/draft-distill.yaml`.

- **The training text has the measurement's layout.** Each reply is turned into tokens by `audit.chat_text`, the function the acceptance measurement uses: the chat template on the prompt (generation prompt, the record's thinking switch), then the reply exactly as the server returned it, tokenized on its own, then the end-of-turn token only if the reply stopped by itself. Two reasons. Drafter and measurement then see identical token sequences. And a reply cut at the limit, often inside the thinking, trains no end token the target never wrote; Stage 4's renderer would have closed it. Its record check would also have refused those replies (found in chunk 4), so distillation has its own (`check_reply_record`).
- **Three losses, one chosen in the smoke run.** At each reply position, with target probabilities p and drafter probabilities q: `fkl` = KL(p || q), the usual distillation loss (default); `tvd` = 1/2 sum |p - q| = 1 - sum min(p, q), one minus the acceptance probability of speculative sampling, so it targets that directly; `ce` = -log q of the reply's next token, the plan's baseline.
- **What greedy serving accepts is the top token.** With greedy decoding a drafted token is accepted when it is the target's top token. The replies are greedy, so the reply's next token is the target's top token, and `ce` trains exactly that. A distribution loss gives more signal per position (the whole distribution, not one token). So every step and every evaluation logs `alpha` (mean sum min(p, q), the quantity of success check 3 and of `zubaan audit acceptance`) and `top1` (the drafter's top token is the target's), and the smoke run compares the losses on both, Urdu first.
- **Also logged:** `target_agree`, the share of positions where the target's own top token, computed in training, is the reply's next token. It should be close to 1. A low value would mean the training forward pass differs from the server's (fp16 kernels, packing, tokenization), which makes it a data check at no cost.
- **Two GPUs, as decided on 2026-11-29.** The drafter trains on `cuda:0`; the frozen fp16 target runs on `cuda:1`. The target's final hidden states stay on its GPU; for each chunk of `loss_chunk` positions (256) its output head computes the fp16 logits there, and only those cross to `cuda:0` (256 x 161,669 x 2 bytes = 83 MB per chunk). Setting both devices the same runs on one GPU.
- **The 161,669-column logits are never held for a whole row.** The drafter's hidden states are cut from the graph; each chunk's loss is backpropagated into them and into the new rows. Then the collected gradient goes through the drafter's body in one backward pass. A test checks that this gives the same gradients as the plain full-logit loss, for all three losses (tiny Qwen3, CPU, float32). The fp16 and two-GPU paths are first run in the chunk 6 smoke run.
- **Recipe:**
  - LoRA rank 64, alpha 128 on the attention and MLP projections, plus the new rows in their own tensor (`tune.sft.prepare_model`), both at learning rate 2e-4 (the drafter already learned its rows in chunk 3, at 1e-3).
  - 10 warmup steps, then cosine to 10%.
  - Rows of 3,072 tokens (the longest reply row is about 2,540), 8 per step, 1 epoch.
  - fp16 with a loss scaler; gradient checkpointing on until the smoke run shows it can be turned off.
  - Checkpoints every 25 steps to a private Hub repo.
  - These are starting values for the smoke run, not results.
- **Held-out replies:** Stage 4's split rule (2% of passages, by a hash of the passage id), so these are the passages Stage 4 also held out: the target never trained on them. They are evaluated per language and thinking mode. `--eval-only` measures the chunk 3 drafter on them before training, as the curve's starting point.
- **Loops are not down-weighted.** The target writes them, so a drafter that predicts them is right. With `fkl`, a position the drafter already predicts well adds almost no gradient anyway. Their counts are in the data summary (`loops`, `cut_at_limit`).
- **Reused from Stage 4 unchanged:** packing and the packing check, the row sampler, schedule, fp16 scaler, NaN guard, checkpoints, Hub upload, resume (which refuses a changed loss, recipe or data file) and the merge checks (logits unchanged by merging, frozen rows unchanged, tokenizer files unchanged). `merge_tuned` and `check_resume_compatible` gained parameters for this; Stage 4's behaviour is unchanged. The merged drafter's metadata gets a `stage5_distill` entry.

## Stage 5, chunk 4 result: the distillation data (notebook 20, 2026-11-30)

Run on Kaggle (2x Tesla T4, commit `d61ff35`, vLLM 0.34.0, one server per GPU). Input `conversations.jsonl` sha256 `c73ee1a4...`, the same file as the laptop's and notebook 14's. Results: `reports/distill_data/` (gitignored).

- **Every request answered:** 9,854 replies, 0 failed, all kept. 3,619,261 new tokens in 57 minutes (about 1,060 tokens/s over both T4s, half my estimate's low end); the session took about 1.2 GPU hours. The vLLM "EngineDeadError" at the end of one log is the shutdown after the last reply.
- **Prompts near the measurement texts:** none (Jaccard at most 0.444 against the chat-check prompts; no 8-word overlap with FLORES devtest), as on the laptop.
- **Counts:**

| Group | Replies | Median new tokens | Cut at the limit | Loops |
| --- | ---: | ---: | ---: | ---: |
| Urdu grounded, thinking | 3,854 | 431 | 97 | 1,045 |
| Urdu grounded, no thinking | 2,000 | 127 | 65 | 501 |
| Urdu standalone, no thinking | 2,000 | 83 | 210 | 533 |
| English grounded, thinking | 1,000 | 443 | 9 | 145 |
| English grounded, no thinking | 500 | 117 | 1 | 4 |
| English standalone, no thinking | 500 | 83 | 0 | 2 |
| All | 9,854 | 303 | 382 | 2,230 |

- **Thinking:** 4,822 of the 4,854 thinking replies close their think block and answer; 32 were cut inside the thinking (kept, with no end token, as chunk 5's layout does). The thinking is in English for 3,853 of 3,854 Urdu prompts, as in the Stage 4 data. No reply with thinking off has think tags.
- **Reply language:** Urdu answers with at least 90% Urdu letters: 3,976 of 4,000 with thinking off, 3,768 of 3,854 with thinking on.
- **Loops are a large share of the tokens.** 2,230 replies (23%) loop, and they hold 46% of the new tokens: a loop runs on to the limit. That is the greedy target as it is; the honest acceptance figure stays the no-loop one.
- **Decision: loops stay in the training data, as planned.** They cost training time, not exposure: in one epoch every non-loop token is still seen once. If the smoke run's speed says one epoch does not fit about 2 hours, trimming each looping reply after its loop starts (a prefix of the real output, no end token) is the first cut, before fewer epochs.
- **Read by Claude (not a native speaker), four random replies:** a short correct-looking Urdu factual answer; an Urdu summary of a passage with English thinking, coherent; an Urdu standalone answer that repeats one sentence until the limit (and calls Hazrat Ali "رضی اللہ تعالی عنہا", the feminine form); an English grounded answer, coherent. The drafter learns to predict the target, errors included, so errors in the text do not matter here.
- GPU time: about 1.2 hours. Stage 5 so far: about 7.0 of the 10 to 12 planned (ceiling 15).

## Stage 5, chunk 6: distillation runs, design and the smoke run's rule (notebook 21, 2026-12-01)

Notebook 21 runs `zubaan draft distill` on Kaggle's two T4s (drafter on the first, frozen target on the second). Inputs: notebook 19's drafter (`drafter_cpt/model`), notebook 20's replies, the Stage 4 model (notebook 14) and its chat-check replies (notebook 15). Main-run checkpoints go to the private Hub repo `hashiraziz21/zubaan-distill-ckpt` (the author's choice).

- **Loop trimming measured, and left off.** `trim_loops` (new in `DistillConfig`) cuts each looping training reply after an 8-word run occurs for the third time, keeping a prefix of the real reply with no end token. On the real replies it cuts one epoch from 4.79 to 4.09 million tokens, only 15%, not the 40% that the loops' 46% of new tokens suggested. Many replies the loop test flags are thinking traces that repeat a phrase three times and then carry on, so trimming would also cut real reasoning. It stays off. If the main run must be shortened, it is shortened in epochs.
- **One epoch:** 9,669 training replies, 4.79 million tokens, 1,561 rows of 3,072 tokens (99.97% full), 196 steps of 8 rows. Held out: 185 replies, 71,277 reply tokens (Urdu 77 without thinking, 69 with; English 15 and 24).
- **Smoke run (about 1.25 hours):**
  1. The chunk 3 drafter is measured on the held-out replies (`--eval-only`); the run stops if `target_agree` is below 0.9.
  2. A 4-step memory trial without gradient checkpointing; if it runs out of memory, checkpointing is on for the rest.
  3. Each loss (fkl, tvd, ce) trains 25 steps from the same drafter, data order and seed, and is then evaluated on the held-out replies.
- **The rule for the loss, fixed before the run:** the highest held-out Urdu `top1`, pooled over the two Urdu groups by positions, because the drafter's top token matching the target's is what greedy speculative decoding accepts. Within 0.005: the higher Urdu `alpha`. Within 0.005 again: fkl. Twenty-five steps is about 13% of an epoch, so this picks the loss that learns fastest early, not proof of the best final loss; that limit is noted with the result.
- **The rule for the length:** one epoch if the chosen loss's measured step time projects at most 2.0 hours of training; otherwise the share of an epoch that fits, rounded down to 0.01.
- **Main run:** Hub preflight, training (resumes from the Hub), `zubaan draft merge`, the drafter gate, then acceptance of the distilled drafter on FLORES devtest and the chat-check replies, measured exactly as notebook 19 measured the untrained and the continued-pretraining drafters. Notebook 19's acceptance files are read from its output so one table holds all three. This finishes success check 3; chunk 7 then measures speed.
- Each smoke step runs `zubaan draft distill` as its own process, so GPU memory is freed between runs and an out-of-memory trial cannot poison the next.

## Stage 5, chunk 6: smoke run result and the main run's settings (notebook 21, 2026-12-01)

Smoke run on Kaggle (2x Tesla T4, commit `6dc45ef`). Results: `reports/distill_smoke/` (gitignored). Every run finished; no non-finite loss.

- **The data matches the target.** `target_agree` is 0.996 to 0.999 in every held-out group: the training forward pass of the fp16 target picks the reply's next token almost everywhere, so layout, packing and tokenization agree with the vLLM server that wrote the replies.
- **Memory and speed:** gradient checkpointing off fits. Drafter GPU peak 11.3 to 11.7 GB, target GPU 3.7 GB. 24.6 to 25.5 seconds per step (8 rows of 3,072 tokens), about 960 to 1,000 tokens/s, the same for all three losses.
- **Held-out replies after 25 steps** (pooled over the Urdu groups; Urdu 53,576 positions, English 17,701):

| Drafter | Urdu top1 | Urdu alpha | English top1 |
| --- | ---: | ---: | ---: |
| Chunk 3 drafter, before distillation | 0.7226 | 0.6951 | 0.7607 |
| fkl | **0.7981** | 0.7871 | 0.8111 |
| tvd | 0.7957 | **0.7971** | 0.8085 |
| ce | 0.7957 | 0.7912 | 0.8111 |

- **25 steps (13% of an epoch) already lift held-out Urdu top1 by 0.075 and alpha by about 0.1,** with every loss. English rises too (0.761 to about 0.81), so the chunk 3 drop on English chat text is being repaired, as expected.
- **The losses are nearly tied.** Urdu top1 differs by 0.0024, inside the rule's 0.005, so the rule falls to Urdu alpha. tvd leads there by 0.006 over ce and 0.010 over fkl; tvd optimizes alpha directly, so leading on alpha is what it should do. By the rule fixed beforehand: **tvd.** This is a choice between near-equals after 25 steps, not evidence that tvd is better at the end of an epoch.
- **Main run, from the rules:** loss tvd, gradient checkpointing off, 1 epoch. The projection is 196 steps x 25.5 s = 1.39 hours of training, under the 2.0-hour limit. The session should take about 2 hours with loading, 4 evaluations, merge and acceptance. Hub repo `hashiraziz21/zubaan-distill-ckpt`.
- GPU time: about 1.2 hours (estimate). Stage 5 so far: about 8.2 of the 10 to 12 planned (ceiling 15). The main run (about 2) and notebook 22 (about 1.5 to 2) bring it to about 12.

## Stage 5, chunk 6 result: the distilled drafter (notebook 21 main run, 2026-12-01)

Main run on Kaggle (2x Tesla T4, commit `6dc45ef`, loss tvd, 1 epoch, Hub `hashiraziz21/zubaan-distill-ckpt`). 196 of 196 steps in one session, no resume. Merged in float16, drafter gate passed. Results: `reports/distilled/` (gitignored).

- **Run facts:**
  - Packing check: 6.8e-05 (float32).
  - `target_agree` at least 0.995 at every logged step.
  - Gradient norms at most 0.31, all losses finite.
  - Training loss (1 - acceptance on the training batch) from about 0.21 to 0.16.
- **Gradient checkpointing ran on, not off as the smoke run chose** (`run.yaml`). The first cell was probably edited by hand after the first attempt stopped on an empty `HUB_REPO`, and this one value kept its smoke default. It changes speed and memory, not the result: checkpointing recomputes the same activations. Cost: 32.2 s per step instead of 25.5, about 1.75 hours of training instead of 1.39. Drafter GPU peak 3.8 GB, against 11.5 without checkpointing. Session about 2.2 GPU hours.
- **Held-out replies (alpha):**

| Step | Urdu, no thinking | Urdu, thinking | English, no thinking | English, thinking |
| ---: | ---: | ---: | ---: | ---: |
| 0 (chunk 3 drafter) | 0.767 | 0.674 | 0.726 | 0.742 |
| 50 | 0.848 | 0.795 | 0.797 | 0.821 |
| 100 | 0.854 | 0.804 | 0.801 | 0.827 |
| 150 | 0.859 | 0.808 | 0.805 | 0.830 |
| 196 | 0.861 | 0.811 | 0.805 | 0.832 |

  Most of the gain comes in the first 50 steps; the last 96 add about 0.007. A second epoch would add little.

- **Acceptance against the Stage 4 model, all three drafters** (`zubaan audit acceptance`, teacher-forced, float16; chat rows are replies without loops; 95% intervals):

| Text | Untrained | Continued pretraining | Distilled |
| --- | --- | --- | --- |
| Chat, Urdu answers, thinking off | 0.142 [0.073, 0.227] | 0.637 [0.594, 0.683] | **0.751** [0.710, 0.794] |
| Chat, Urdu answers, thinking on | 0.243 [0.160, 0.315] | 0.657 [0.616, 0.687] | **0.768** [0.736, 0.795] |
| Chat, Urdu prompts' thinking text | 0.751 [0.719, 0.785] | 0.714 [0.679, 0.749] | **0.811** [0.788, 0.832] |
| Chat, English answers, thinking off | 0.742 [0.722, 0.762] | 0.705 [0.687, 0.731] | **0.769** [0.748, 0.802] |
| Chat, English answers, thinking on | 0.792 [0.770, 0.822] | 0.754 [0.730, 0.786] | **0.801** [0.777, 0.835] |
| Chat, English thinking text | 0.783 [0.751, 0.807] | 0.721 [0.674, 0.757] | **0.801** [0.770, 0.824] |
| FLORES Urdu | 0.114 [0.112, 0.116] | 0.606 [0.604, 0.608] | **0.627** [0.625, 0.630] |
| FLORES English | 0.627 [0.623, 0.630] | **0.679** [0.676, 0.682] | 0.672 [0.669, 0.675] |

- **Success check 3 passes.** On the Stage 4 model's Urdu chat answers the distilled drafter is above the continued-pretraining drafter, which is above the untrained one. All three 95% intervals are separated, with thinking off and on.
- **The Urdu gap on chat text is nearly closed** for the same drafter: Urdu answers 0.751 against English 0.769 with thinking off, 0.768 against 0.801 with thinking on. Untrained, it was 0.142 against 0.742. These are per-token rates with one tokenizer, and an Urdu token carries more text; the speed comparison is chunk 7's.
- **Chunk 3's English chat drop is repaired:** every English chat row is now above the untrained drafter's.
- **FLORES English fell slightly** (0.679 to 0.672, intervals just apart): distillation on chat text moves the drafter a little away from encyclopedic English prose. FLORES Urdu still rose.
- **Greedy top-token match** (what greedy speculative decoding accepts), Urdu answers without loops: 0.649 to 0.745 with thinking off, 0.671 to 0.762 with it on.
- **Modelled speedup** (Stage 1 formula, draft cost 0.348 from the parameter ratio, best draft length): Urdu answers 1.21 to 1.31 (thinking off, k = 2) and 1.21 to 1.34 (on); English 1.39 to 1.43. Including the replies that loop, Urdu answers reach 1.68 and 1.77. Modelled only; chunk 7 measures.
- **Chunk 6 is closed.** The merged drafter is in notebook 21's output (`distilled/run/model/`, float16), which must stay saved.
- GPU time: about 2.2 hours. Stage 5 so far: about 10.4 of the 10 to 12 planned (ceiling 15).

## Stage 5: the distilled drafter on the laptop and its GGUF (2026-12-01)

- **Download checked:** notebook 21's `distilled/run/model/` is in `outputs/distilled/model/` (gitignored), downloaded file by file through Kaggle's signed links.
  - `model.safetensors` loads with 310 tensors and 606,016,512 parameters, float16, all finite.
  - `tokenizer.json` sha256 `0505647d...`, the Stage 3 extended tokenizer's.
  - The drafter gate passes against the laptop's Stage 4 tokenizer folder.
  - The metadata records step 196 of 196, tvd, merge logit difference 3.2e-05.
- **The original rows never moved:** the drafter's first 151,669 embedding rows are bit-identical to the untrained drafter's (bfloat16 there, float16 here: equal after conversion). Only the 10,000 new rows changed (mean absolute change 0.011).
- **GGUF** (`configs/export-drafter-distilled.yaml`, llama.cpp b12477, laptop):
  - Parity 2,041 of 2,045 texts identical; the other 4 differ only because their text is not NFC, so 0 real mismatches, as for the target.
  - Urdu imatrix (200,056 characters, 40 chunks).
  - Q8_0 650 MB, Q4_K_M 405 MB, in `outputs/distilled/export/`.
  - The first attempt was stopped by Claude Code when the laptop ran low on memory, during the imatrix step; the rerun with other programs closed finished.

## Stage 5, chunk 7: the laptop speed suite, design (2026-12-01)

- **Every model is Q8_0 (decided by the author, 2026-12-01).** The stock target is Qwen's official `Qwen3-1.7B-Q8_0.gguf` and its official repo has no Q4_K_M, so the stock pair (with the official `Qwen3-0.6B-Q8_0.gguf`), the Stage 4 target (notebook 16's Q8_0) and the distilled drafter all run at Q8_0, and quantization does not differ between the setups compared. One extra pair, Stage 4 Q4_K_M with the distilled drafter Q4_K_M against Stage 4 Q4_K_M alone, is the deployment setting: it gets its own speedup, and is not used for the stock comparison.
- **`zubaan draft suite`** (`draft/suite.py`, `configs/draft-suite-laptop.yaml`) runs the setups one after another, each with its own llama-server, so only one model pair is in memory. A finished setup's JSON is kept when its settings match, so the suite can be stopped and continued; a result measured with other settings stops the run instead of being mixed in.
- **Setups**, in this order, so each drafter runs right after its baseline:
  - `stage4_none`;
  - `stage4_distilled` (draft max 3, as in chunk 0);
  - `stage4_ngram` (`ngram-simple` n 2, m 4: the best llama.cpp setting of the chunk 2 replay on the no-loop Urdu answers);
  - `stock_none`;
  - `stock_draft`;
  - `stage4_q4_none`;
  - `stage4_q4_distilled`;
  - `stage4_none_repeat`.
  The untrained and continued-pretraining drafters are compared by teacher-forced acceptance (notebooks 19 and 21), not by speed.
- **Settings:** greedy, thinking off, one request at a time, at most 256 tokens, the 58 chat-check prompts with a reply language (39 Urdu, 19 English), 4 threads (the i5-8400H's physical cores), two warm-up chats.
- **Speedup with an interval.** Speedup = (W_s / T_s) / (W_b / T_b), words and request seconds summed over the prompts both runs answered; with identical replies it is T_b / T_s. The 95% interval is a paired bootstrap over prompts (each prompt's two runs resampled together), because prompts differ in length far more than one prompt's two runs do.
- **Drift and determinism.** `stage4_none_repeat` gives the repeat's words per second over the first run's, per language. Its replies must also be identical to the first run's.
- **Smoke run** (laptop, Q4_K_M files, one prompt per language, at most 48 tokens): every setup started and ran.
  - The n-gram server drafted 4 tokens per step, so `--spec-ngram-simple-size-m 4` took effect (the default is 48).
  - Every reply was identical to the baseline's.
  - The repeat's replies were identical to the first run's.
  - Its speeds are noise (6-word replies) and are not used.

## Stage 5, chunk 7: notebook 22 and the success checks, design (2026-12-01)

- **Notebook 22** (`notebooks/make_22_notebook.py`, pinned to `4bf6cbc`) serves the Stage 4 model on one T4 with notebook 19's drafter, notebook 21's distilled drafter (k 3, and once with k 5), n-gram (n 2 to 4, k 3, as notebook 17), and the stock pair. It records three things per setup and language:
  - tokens per target pass, from vLLM's counters;
  - the replies identical to the same target without a drafter;
  - words per second with the run's median SM clock.
  - Settings as the laptop suite: greedy, thinking off, 58 prompts, at most 256 tokens.
  - No vLLM speedup is claimed (notebook 18's power cap).
  - The untrained drafter is not served again; notebook 17 measured it (1.12 tokens per pass in Urdu).
  - A drafter saved in a dtype other than float16 gets a float16 copy first, since a T4 has no bfloat16.
  - Its `vllm_summary.json` uses the suite's row format, so `zubaan draft evaluate` reads it for the vLLM lossless share.
- **`zubaan draft evaluate`** (`draft/evaluate.py`) computes the five success checks from the saved files:
  1. Lossless: every llama.cpp reply identical; the vLLM share is reported, not judged.
  2. Vocabulary: the drafter gate plus no real GGUF parity mismatch.
  3. Distillation: untrained < continued pretraining < distilled on Urdu no-loop chat answers, intervals separated, thinking off and on.
  4. Real speedup: an Urdu speedup whose whole 95% interval is above 1.0. This is stricter than a point estimate above 1.0.
  5. The Urdu gap: Urdu over English words per second for `stock_draft` against the fastest Stage 5 setup in Urdu among the Q8_0 setups (`stage4_distilled`, `stage4_ngram`). Reported, not judged.

## Stage 5, chunk 7 result: the laptop speed suite (2026-12-02)

Laptop: i5-8400H, 4 threads, 8 GB RAM, Windows 10. llama-server b12477, greedy, thinking off, one request at a time, 58 chat-check prompts (39 Urdu, 19 English), at most 256 tokens. Results: `reports/draft_suite/` (gitignored). Claude Code stopped the suite three times when the laptop ran low on memory. Each restart kept the finished setups, and an interrupted setup was measured again from the start.

| Setup | Urdu words/s | English words/s | Urdu speedup [95% CI] | English speedup [95% CI] | Identical to no drafter |
| --- | ---: | ---: | --- | --- | ---: |
| Stage 4, no drafter | 6.05 | 6.56 | | | |
| Stage 4 + distilled drafter (k 3) | 6.15 | 6.02 | 1.017 [0.949, 1.093] | 0.919 [0.885, 0.959] | 58/58 |
| Stage 4 + n-gram (n 2, m 4) | **8.17** | 6.30 | **1.350 [1.235, 1.465]** | 0.961 [0.939, 0.997] | 58/58 |
| stock Qwen3-1.7B, no drafter | 2.27 | 5.86 | | | |
| stock + Qwen3-0.6B (k 3) | 2.19 | 5.29 | 0.965 [0.919, 1.008] | 0.903 [0.850, 0.955] | 54/58 |
| Stage 4 Q4_K_M, no drafter | 10.55 | 9.70 | | | |
| Stage 4 Q4_K_M + distilled Q4_K_M | 9.06 | 8.57 | 0.858 [0.769, 0.952] | 0.884 [0.823, 0.937] | 24/58 |

All Q8_0 unless named. The draft acceptance llama-server reports: distilled 0.605 (Urdu) and 0.604 (English); stock drafter 0.651 and 0.583.

- **Drift.** The first setup was run again at the end, about 2.5 hours later. It gave 1.080 times its first Urdu words per second and 0.992 times its English. Its replies were identical in 58 of 58, so the runs are deterministic.
  - So differences of a few percent between setups that ran far apart are not resolved.
  - Each drafter setup ran right after its baseline, which limits the drift inside a pair.
- **Loops.** The speedups split by whether the baseline reply loops or hits the limit (Urdu):

  | Setup | No loop | Loop or limit |
  | --- | --- | --- |
  | distilled | 0.917 [0.853, 0.989], n 27 | 1.083 [0.998, 1.180], n 12 |
  | n-gram | **1.151 [1.086, 1.218]**, n 27 | 1.495 [1.339, 1.655], n 12 |
  | stock pair | 0.915 [0.835, 0.979], n 10 | 0.972 [0.922, 1.024], n 29 |

  The n-gram speedup holds on ordinary replies; loops make it larger.

**Success checks** (`zubaan draft evaluate`, `reports/draft_evaluate.md`):

1. **Lossless: FAIL as defined (194 of 232 replies identical), and the cause is llama.cpp's kernels, not the drafters.**
   - The Stage 4 Q8_0 setups were identical in 116 of 116.
   - The stock Q8_0 pair differed in 4 replies, late in each, at near-tie choices such as a dash or a comma.
   - The Q4_K_M pair differed in 34 of 58, often early in the reply.
   - A diagnostic (`reports/draft_suite_q4diag/`) found the cause:
     - Without any drafter, the Q4_K_M target writes different replies with llama.cpp's weight repacking on and off (17 of 58 identical). Greedy output at Q4_K_M depends on which matrix kernel runs.
     - With repacking on, n-gram drafting changes replies too (25 of 58 identical). n-gram loads no second model; it only makes the target check several tokens in one batch.
     - With `--no-repack`, the distilled drafter's replies are identical in 57 of 58.
   - So llama.cpp's CPU kernels on this build are not batch-invariant. The repacked Q4_K path is strongly so; Q8_0 rarely, at near ties. Speculative decoding checks several tokens in one batch, which takes the other kernel path. Its rule (accept a token only if it is the target's argmax) is unchanged.
   - The plan's statement that the lossless check is exact on llama.cpp CPU is wrong for this build. Lossless here means "the target's own greedy choice for the batch it was given", not byte-identical output. The differing replies are still the Stage 4 model's greedy text, under a different rounding.
   - With `--no-repack` the Q4_K_M drafter pair is 0.760 [0.710, 0.808] times as fast as no drafter. Turning repacking off to get identical replies costs speed.
2. **Vocabulary: PASS.** The drafter gate passes: same tokenizer, 161,669 rows in both. The GGUF has 0 real parity mismatches in 2,045 texts.
3. **Distillation helps: PASS** (chunk 6): Urdu acceptance 0.142 < 0.637 < 0.751 with thinking off and 0.243 < 0.657 < 0.768 with it on, intervals separated.
4. **Real speedup: PASS, by the n-gram drafter, not the distilled one.**
   - Stage 4 + n-gram in Urdu: 1.350 [1.235, 1.465], and 1.151 [1.086, 1.218] on replies without loops. It is lossless here, 58 of 58.
   - The distilled drafter gives no measured speedup on this CPU. The target accepts about 60% of its drafted tokens, but a 0.6B draft step costs too much next to a 1.7B target step (the plan's main risk).
   - The stock pair does no better: 0.965 in Urdu, 0.903 in English.
5. **The Urdu gap (reported).** Urdu words per second divided by English words per second:

   | Setup | Urdu / English | Urdu words/s |
   | --- | ---: | ---: |
   | stock pair (today's setup) | 0.413 | 2.19 |
   | stock, no drafter | 0.387 | 2.27 |
   | Stage 4, no drafter | 0.923 | 6.05 |
   | Stage 4 + n-gram | 1.297 | 8.17 |

   - Most of the gain is the tokenizer (Stages 2 to 4): 0.387 to 0.923 without any drafter.
   - The n-gram drafter adds the rest, from 0.923 to 1.297.
   - Urdu is 3.74 times as fast as with the stock pair (8.17 against 2.19 words per second).
   - Caveat: the stock model's Urdu replies hit the 256-token limit in 27 of 39 prompts (Stage 4: 6), so the two targets did not write the same replies. Words per second is still what a user of each setup gets.

- **The Q4_K_M deployment setting.**
  - Stage 4 Q4_K_M alone writes 10.55 Urdu words per second, faster than any Q8_0 setup.
  - With the distilled drafter it is slower (0.858).
  - The diagnostic's Q4_K_M n-gram run wrote 13.81 Urdu words per second, 1.31 times the Q4_K_M baseline. That is the fastest Urdu setup measured, but its replies differ from the baseline's (repacking).
- **What runs next:** notebook 22 (vLLM tokens per pass for every drafter). Chunk 7 closes with its results.

## Stage 5, chunk 7 result: the drafters on vLLM, notebook 22 (2026-12-02)

Notebook 22 (pinned to `4bf6cbc`) served the Stage 4 model on one Kaggle T4 with vLLM 0.34.0. It ran each drafter on the same 58 prompts as the laptop suite (greedy, thinking off, at most 256 tokens, k 3 unless named). All 7 setups started; `failed.json` is empty. Both trained drafters passed the gate (161,669 rows each, same tokenizer, same chat template) and were saved in float16.

**Decision: add `words_per_pass` to `draft/speed.py`.** It measures words per target forward pass:

words per pass = words / passes, passes = generated tokens - accepted drafted tokens

Each pass, the prefill included, makes one token of its own plus the drafted tokens it accepts. Tokens per pass cannot be compared across tokenizers: the stock pair's 2.88 Urdu tokens per pass looks close to the distilled drafter's 2.96, but the stock tokenizer uses 3.5 tokens per Urdu word against 1.2.

| Setup | Urdu tokens per pass | Urdu words per pass | English words per pass | Identical to no drafter (Urdu, English) |
| --- | ---: | ---: | ---: | --- |
| Stage 4, no drafter | 1 | 0.835 | 0.806 | |
| + continued-pretraining drafter (nb 19) | 2.678 | 2.214 | 2.083 | 35/39, 18/19 |
| + distilled drafter (nb 21) | 2.958 | 2.460 | 2.232 | 35/39, 18/19 |
| + distilled drafter, k 5 | 3.691 | 3.110 | 2.701 | 35/39, 18/19 |
| + n-gram (n 2 to 4) | 1.759 | 1.457 | 0.857 | 35/39, 18/19 |
| stock Qwen3-1.7B, no drafter | 1 | 0.282 | 0.674 | |
| stock + Qwen3-0.6B | 2.882 | 0.827 | 1.821 | 32/39, 17/19 |

- **Distillation shows up on the server.** The distilled drafter makes 2.958 Urdu tokens per pass against 2.678 for the continued-pretraining drafter, 10% more. vLLM's per-token acceptance is 0.653 against 0.559.
  - Both are above what the teacher-forced acceptance of chunk 6 predicts for k 3: 1 + a + a^2 + a^3 = 2.74 for the distilled drafter (a = 0.751) and 2.30 for the other (a = 0.637).
  - The chunk 6 numbers are for Urdu answers without loops. These runs include every reply, and loops are easy to draft, so the offline measurement does not overstate acceptance.
- **The Urdu gap in target passes.**
  - Stage 4 with the distilled drafter writes 2.460 Urdu words per target pass against 0.827 for the stock pair, 2.97 times as many, and 8.7 times the stock target alone (0.282).
  - In English the two pairs are 2.232 and 1.821.
  - So with drafters on a GPU, Urdu needs fewer target passes per word than English. The stock pair needs more than twice as many for Urdu.
- **Replies changed by drafting are the same for every drafter.**
  - The four Stage 4 drafter setups (both trained drafters, k 5, and n-gram) wrote identical replies to each other in 58 of 58. They differ from the no-drafter replies in the same 5 prompts. The first difference comes 7 to 201 characters into the reply.
  - Four drafters with different proposals, including n-gram with no second model, cannot all have picked the same changes. The cause is the target's verification forward pass, which scores several positions in one batch with a different kernel.
  - This is the vLLM version of the llama.cpp finding above, and the plan expected it for vLLM (chunk 0). Over all drafter rows 90.0% of replies are identical (`zubaan draft evaluate`, reported, not judged).
  - The stock pair differs in 9 of 58. It has one drafter, so the cross-check cannot be repeated there; 27 of its 39 Urdu replies run to the token limit, which gives a near tie more chances to flip.
- **No vLLM speedup is claimed, and the clocks show why.**
  - Every run held the T4 at about 66 W with the power-cap throttle flag set.
  - The no-drafter runs had a median SM clock of 465 and 480 MHz; every drafter run had 960 to 1035 MHz.
  - The words-per-second ratios (1.5 to 2.3) therefore mix the drafter's gain with a doubled clock. Notebook 18's decision stands: llama.cpp on the laptop carries the speed claims.
- **k 5 against k 3.** k 5 gives 25% more tokens per pass than k 3 (3.691 against 2.958) but fewer words per second at the same clock (51.76 against 57.49 Urdu words/s). The extra draft steps cost more than the extra accepted tokens on this GPU, so k 3 stays the default.
- **n-gram on vLLM** gains in Urdu (1.76 tokens per pass) and almost nothing in English (1.06): Urdu replies repeat more of themselves and of the prompt.

**Chunk 7 is closed.** The success checks with both halves (`configs/draft-evaluate.yaml`, `reports/draft_evaluate.md`):
1. Lossless: FAIL as defined. llama.cpp: 194 of 232 identical; Stage 4 Q8_0: 116 of 116. vLLM, reported: 0.900. In both runtimes the cause is the kernels' batch variance, not the drafters.
2. Vocabulary: PASS.
3. Distillation helps: PASS.
4. Real speedup: PASS, by n-gram on the laptop (1.350 [1.235, 1.465] in Urdu).
5. Urdu gap: Urdu/English words per second from 0.413 (stock pair) to 1.297 (Stage 4 + n-gram) on the laptop. In target passes per word on vLLM, the gap reverses.

Chunk 8 (serving commands, usage doc, report) is next.

## Stage 5, chunk 8: export and write-up; Stage 5 closed (2026-12-02)

- **The drafter GGUF was already done** (2026-12-01 entry): Q8_0 650 MB and Q4_K_M 405 MB with an Urdu imatrix, parity 0 real mismatches in 2,045 texts. Nothing new was exported.
- **The report section goes into the tokenizer-extension report** (`report/drafting.py`, called by `zubaan report extend`), as Stages 3 and 4 did, so one report tells the story from the tokenizer to the drafter. Every number in it is read from the saved results (`draft_evaluate.json`, the laptop suite and its per-setup files, notebook 22's summary and run files, the Q4_K_M diagnostic); the recipe and the serving commands are prose. A new chart shows Urdu and English words per second per laptop setup.
- **Two functions moved from one-off scripts into the library**, because the report needs them: `draft.suite.loop_split` (the speedup on prompts whose baseline reply loops or hits the limit, and on the others; it reproduces the numbers recorded on 2026-12-02) and `draft.speed.words_per_pass` (added with notebook 22's result).
- **Serving commands, recommended by measurement:**
  - On a CPU, llama-server with n-gram (`--spec-type ngram-simple --spec-ngram-simple-size-n 2 --spec-ngram-simple-size-m 4`), the only setup with a measured Urdu speedup.
  - The distilled drafter (`-md ... --spec-type draft-simple --spec-draft-n-max 3`) is documented as the drafter to try where a draft step is cheap relative to a target step; it is not claimed to be faster anywhere it was measured.
  - `--no-repack` at Q4_K_M only when replies must match the no-drafter replies exactly, with its measured cost (0.76x).
  - vLLM `--speculative-config` with the drafter folder or n-gram, k 3.
  - Ollama: not supported (stores the drafter, never uses it).
- **Docs:** `docs/stage5-usage.md`; roadmap, README, `docs/index.md`, mkdocs navigation and the `CLAUDE.md` stage table updated.
- **Not done, by the rules:** nothing was pushed to the Hugging Face Hub. Publishing the distilled drafter (folder and GGUFs) is the author's call.
- **Stage 5 GPU time:** about 11.5 Kaggle hours against the 10 to 12 planned (ceiling 15).
- **Stage 5 is closed.** Success checks: vocabulary, distillation and real speedup pass; lossless fails as defined, for a cause found and documented (kernel batch variance in both runtimes); the Urdu gap is reported (0.413 to 1.297 on the laptop).

## Stage 6: plan and chunks 1 to 3, the benchmark code (2026-12-02)

The author approved the Stage 6 chunk list in conversation and asked for chunks 1 to 4 and the chunk 5 notebook in one go. The design is in `docs/stage6-plan.md`; the main choices and their reasons:

- **Laptop first; vLLM optional.** llama-server on the laptop CPU carries the speed claims, as in Stage 5. Notebook 23 measures vLLM with 1, 4 and 16 requests in flight; the T4's power cap means its numbers come with the GPU clock, and the two models are compared under the same conditions.
- **Setups: stock against Stage 4 at the same quantization, each alone and with n-gram.** n-gram needs no second model, so the stock model gets it too, and "Stage 4 against stock" compares the best CPU setup of each. The distilled drafter is left out (1.02x on this CPU in Stage 5).
- **A stock Q4_K_M, made here.** Qwen publishes only Q8_0 for Qwen3-1.7B. The stock model is quantized from the Hugging Face weights with the same Urdu imatrix settings as the Stage 4 model (`configs/export-base-qwen3-1.7b.yaml`), so neither model's calibration favors it. Its tokenizer parity check passed like the others.
  - **Fix found on the way:** the export's tokenizer check assumed an extended tokenizer (added tokens moved into the vocabulary) and refused the unextended base. A tokenizer identical to the base now passes (`export/gguf.py`, with a test).
- **Three workloads,** thinking off, one request at a time:
  - `chat_greedy`: the Stage 5 setting (58 prompts, 256 tokens), so the two stages can be checked against each other.
  - `chat_sampled`: 30 of them with Qwen3's non-thinking sampling and a fixed seed per request, 512 tokens.
  - `summarize`: 20 Belebele passages in Urdu and the same 20 in English (matched by source link; Belebele's rows are not in the same order across languages, which the first build caught). Each item asks for a two-to-three-sentence summary; the Urdu instruction was written by Claude. Same content in both languages, so time to first token shows the tokenizer's cost on the prompt. Prompts average 108 Urdu and 82 English words.
- **Metrics** (`bench/runner.py`): words per second with the prefill included, decode words per second, time to first token, reading speed (prompt words / TTFT), prompt tokens per word from the server's usage counts, and paired-bootstrap comparisons against the same model without a drafter and against the stock model (`references`), for words per second and for TTFT. Concurrency gives throughput = all reply words / wall seconds.
- **Quality next to speed from saved results** (`bench/quality_table.py`): bits per character and Belebele of the float models, and the quantization cost of the GGUFs. A quantized file's bits per character is estimated as bpc_float + ln(PPL_q / PPL_f16) x tokens per character / ln 2 and labelled as an estimate.
- **Code:** `zubaan bench run | prompts | quality`, `configs/bench-laptop.yaml`, notebook 23 (`notebooks/make_23_notebook.py`, pinned to `e67cc99`). The draft speed client now also keeps the prompt's token count.

## Stage 6: chunk 4 interim, 3 of 7 laptop setups (2026-12-02)

The full laptop run (`configs/bench-laptop.yaml`) was stopped by Claude Code's low-memory guard after 3 of 7 setups (`stock_q8`, `stock_q8_ngram`, `stage4_q8`, all three workloads each). The run is resumable and keeps the finished setups; it was not restarted without the author's go-ahead. Remaining: `stage4_q8_ngram`, `stock_q4`, `stage4_q4`, `stage4_q4_ngram` and the drift repeat. The numbers below are interim and are not the chunk 4 result.

- **Two setup findings, before any measurement:**
  - **llama-server b12477 keeps earlier prompts in a RAM cache** (`--cache-ram`, 8192 MiB by default), so a prompt sent again in a later workload skipped its prefill (TTFT 0.09 s instead of about 0.25 s in a smoke test). `server_args` now defaults to `--cache-ram 0`, so every request pays its own prefill.
  - **The stock GGUF converted here has an untied `output.weight`** (Q6_K, with a Q4_K `token_embd`), while Qwen's official Q8_0 and the Stage 4 files are tied. The compute per token is the same; the file is about 160 MB larger. Noted because the stock Q4_K_M is not byte-comparable to the Stage 4 one.
- **Interim results, Q8_0, laptop CPU, 4 threads, words per second with prefill included:**

  | Workload | Stock Urdu | Stage 4 Urdu | Stage 4 / stock, Urdu [95% CI] | Stage 4 / stock, English [95% CI] |
  | --- | ---: | ---: | --- | --- |
  | chat_greedy | 2.25 | 6.57 | 2.92 [2.65, 3.24] | 1.12 [1.05, 1.19] |
  | chat_sampled | 2.25 | 6.58 | 2.92 [2.68, 3.15] | 1.08 [1.01, 1.16] |
  | summarize | 1.96 | 4.81 | 2.45 [2.36, 2.54] | 1.01 [0.98, 1.04] |

  - **Prompt cost:** Urdu prompt tokens per word fall from 3.25 (stock) to 1.41 (Stage 4) on the summarization set, and the Urdu time to first token from 7.23 s to 3.02 s median (TTFT ratio 2.29). English is unchanged (1.46 tokens per word, TTFT ratio 1.02). Stage 4 reads Urdu prompts at 32 words per second, the same as English; the stock model reads Urdu at 14.
  - **n-gram on the stock model:** 1.29x Urdu greedy, 1.34x sampled, 1.17x summarize; English 0.95x, 0.76x and 1.00x. Identical replies to no drafter: 36/39 and 18/19 greedy chat.
  - **Caveat on the chat ratios:** the stock model hits the reply limit on 27 of 39 greedy Urdu chat prompts (Stage 4: 6), mostly by looping, so stock and Stage 4 are timed on different texts. Words per second is fair across tokenizers, but a loop is not a useful reply; the summarization set (stock hit the limit on 11 of 20 Urdu, Stage 4 on 0) has the same issue. The English chat ratios above 1 come from different replies too; on summarization, where the prompts dominate, English is 1.01x.
- **Quality table** (`zubaan bench quality`, `reports/bench/quality.md`): Urdu bits per character 2.339 stock, 1.718 Stage 3, 1.735 Stage 4 float, 1.744 Stage 4 Q4_K_M (estimated). Missing: the quantization cost of the stock GGUFs; its `zubaan export check` was also stopped by the memory guard.

## Stage 6: chunk 4 results, the laptop benchmark (2026-12-02)

All 7 setups and the drift repeat finished (`reports/bench/bench_summary.md`, gitignored). Supersedes the interim entry above, whose numbers it keeps. Claude Code's memory guard stopped the run twice; it was resumed each time and kept every finished setup. llama-server b12477, laptop CPU (i5-8400H, 4 threads), `--cache-ram 0`, thinking off, one request at a time.

- **Stage 4 against stock, same quantization, Urdu words per second with prefill included [95% CI]:**

  | Workload | Q8_0 | Q4_K_M | Q8_0 with n-gram on both |
  | --- | --- | --- | --- |
  | chat_greedy | 2.92 [2.65, 3.24] | 2.84 [2.58, 3.18] | 2.52 [2.22, 2.88] |
  | chat_sampled | 2.92 [2.68, 3.15] | 2.76 [2.30, 3.20] | 2.13 [1.98, 2.29] |
  | summarize | 2.45 [2.36, 2.54] | 2.61 [2.47, 2.74] | 2.31 [2.13, 2.49] |

  English: 1.01 to 1.15 without n-gram and 0.99 to 1.42 with it, all on different reply texts; on summarization, where the prompt dominates and the replies matter least, 0.99 to 1.03.
- **Fastest setups, Urdu chat_greedy words per second:** stage4_q4_ngram 12.77, stage4_q4 9.21, stage4_q8_ngram 7.35, stock_q4 3.24, stock_q8 2.25. Stage 4 Q4_K_M answers Urdu as fast as the stock model answers English (8.89 against 8.24 words per second at Q4_K_M).
- **Prompts:** Stage 4 halves Urdu prompt tokens per word on the summarization set (3.25 to 1.41; English 1.46 for both) and reads Urdu prompts as fast as English (53 against 52 words per second at Q4_K_M; stock 23 against 52). Urdu time to first token: 4.32 s to 1.85 s at Q4_K_M, 7.23 s to 3.02 s at Q8_0.
- **n-gram against the same model without it, Urdu:** stock Q8_0 1.17x to 1.34x; Stage 4 Q8_0 1.10x to 1.12x greedy, 0.98x sampled; Stage 4 Q4_K_M 1.39x greedy chat and 1.49x summarize, 0.92x sampled. English 0.76x to 1.17x. Sampling erases the n-gram gain everywhere except the stock Q8_0, whose sampled Urdu replies still loop (12 of 15 hit the limit). Recommended n-gram for greedy and low-temperature serving only.
- **Identical replies:** at Q8_0, n-gram replies match the no-drafter replies in 36/39 to 39/39 prompts; at Q4_K_M only 13/39 Urdu and 12/19 English, the repacked Q4_K kernel batch variance found in Stage 5.
- **Drift:** stock_q8 chat_greedy run again at the end (7 hours later) gave 0.90 (Urdu) and 0.88 (English) times its first words per second, 58 of 58 replies identical. The Stage 4 against stock ratios (2.1 to 2.9) are far larger. Pairs run close together: stock_q4, stage4_q4 and stage4_q4_ngram within 50 minutes; stock_q8 and stage4_q8 within 1.5 hours. **Not close together:** stage4_q8_ngram ran 3.5 hours after stage4_q8 (the first memory stop fell between them), so its 1.10x to 1.12x against stage4_q8 is about the size of the drift and is not claimed. Rerunning those two back to back takes about 40 minutes if the number is needed.
- **Loops:** the stock model hits the reply limit on 27 of 39 greedy Urdu chat prompts at Q8_0 and 30 of 39 at Q4_K_M (Stage 4: 6 and 7), mostly by repeating itself, so stock and Stage 4 are timed on different texts. Words per second stays fair across tokenizers; the report must say the stock model's Urdu words are often a loop.
- **Quality next to speed** (`reports/bench/quality.md`): the stock Q4_K_M costs an estimated 0.037 Urdu bits per character over its float model (2.339 to 2.376; mean KLD 0.0718, same top token 87.5%), the Stage 4 Q4_K_M 0.009 (1.735 to 1.744; KLD 0.0288, 87.3%). Mean KLD is per token and the two tokenizers cut Urdu differently, so the bits per character estimate is the fair comparison. With the same Urdu imatrix, Stage 4 loses less to quantization.

## Stage 6: chunk 5, the first vLLM run and notebook 23's second version (2026-12-03)

Notebook 23 ran on Kaggle (vLLM 0.34.0, one Tesla T4, float16, no drafter) on 2026-12-02: the stock and Stage 4 models, the chat and summarization sets at 1, 4 and 16 requests in flight, every workload finished. Results: `reports/bench_vllm/` (gitignored); section in `docs/reports/benchmark/`.

- **What holds: Urdu chat at one request in flight, Stage 4 / stock 2.97x [2.73, 3.22]** in words per second. Both models decoded those Urdu replies at the same token rate (62.0 and 62.7 tokens per second), and the reply tokens per word give 3.54 / 1.20 = 2.96x at equal token rate, so the laptop's 2.92x carries over to vLLM on a GPU. The stock model hit the reply limit on 26 of 39 Urdu chat prompts (laptop: 27).
- **What does not: the English ratios (1.11x to 1.31x) are GPU drift.** On summarization both models wrote the same number of English tokens (1,387 and 1,385) with the same tokenizer, yet the Stage 4 run decoded them 1.21x faster per token (57.6 against 47.5). The models ran one after the other; the stock run had about twice the tokens to write, the T4 (at its software power cap) heated from 54 to 72 C and its SM clock fell from about 1,040 to 660 MHz, and the stock model's per-request decode rate fell from 65 to 53 tokens per second while the Stage 4 model's stayed at 62 to 65. The chat set sends every Urdu prompt first, so the stock model's English requests all ran on the hottest GPU. The Urdu summarization ratio (2.54x) carries about 8% of the same drift: 2.35x at equal token rate.
- **Prefix caching was on** (vLLM's default). The prompts repeat across the three concurrencies, and the cache hit rate rose to 47% (stock) and 36% (Stage 4), so time to first token and reading speed at 4 and 16 in flight were partly cache hits. On the T4, time to first token (0.03 to 0.15 s) is mostly HTTP and scheduling time anyway, so neither is reported from vLLM; the laptop carries the prompt-cost claims.
- **The concurrencies are not comparable with each other:** the median SM clock was 735 to 975 MHz at 1 in flight and 1,080 to 1,230 MHz at 16, and the 16-in-flight runs lasted only 7 to 21 s. The two models are compared at the same concurrency only.
- **Decision: report the drift-free number.** The benchmark report shows, next to each vLLM ratio, the decode tokens per second of both models and the ratio at equal token rate (the stock model's reply tokens per word over Stage 4's), and runs a **drift check**: if the two models' English decode rates differ by more than 5%, it says so and claims only what survives. Reason: two models with the same English tokenizer and architecture must decode English at the same rate, so the English rows are a control built into every run.
- **Notebook 23, second version** (`notebooks/make_23_notebook.py`, pinned to `9c22607`; the author asked to change notebook 23 itself rather than add a new one):
  - **Both models served at once on GPU 0** (two vLLM servers, 0.45 of the memory each, ports 8000 and 8001), and every workload runs on both back to back with the order flipping each time (`bench.runner.run_order`: A B, B A, ...). If the second server does not fit, the notebook falls back to one server at a time. Reason: the drift came from the models running at different times; pairing removes the time difference and the alternation balances what remains.
  - **A 3-minute heat soak** (`bench.runner.heat_soak`, 4 requests at a time) before measuring, so no run starts on a cold GPU.
  - **`--no-enable-prefix-caching`** (`vllm_command(..., extra=...)`), checked in the server log at start.
  - **Chat prompts in interleaved language order** (`BenchWorkload.order: interleave`; the default `file` keeps the laptop results' keys unchanged, so the saved laptop runs still resume).
  - **Decode tokens per second per language** in the summary (`bench.runner.decode_token_rows`).
  - Rerunning it is optional (about 1 GPU hour): the Urdu result already stands; a rerun would add clean English and concurrency numbers.

## Stage 6: chunks 6 and 7, the reports and the release preparation (2026-12-03)

The author asked to finish Stage 6 except publishing to PyPI.

- **Benchmark report** (`zubaan report bench`, `report/benchmark.py`, `docs/reports/benchmark/`): every number read from the saved laptop, quality and vLLM results, with the drift check above deciding what the vLLM section claims. Chart: Urdu and English words per second per setup (greedy chat), the palette of the other reports.
- **Final report** (`docs/reports/final-report/`): the whole project in one page, Stage 1 to Stage 6, with what did not work and the limitations. Prose with numbers taken from the stage reports and this file.
- **Docs site:** Stage 6 usage guide (`docs/stage6-usage.md`), the new reports and the Stage 2 plan in the nav; `mkdocs build --strict` passes. A `Docs` workflow builds the site on every push; it deploys to GitHub Pages only when started by hand, because publishing the site is the author's call.
- **Package:** version 0.1.0, classifiers and project URLs; the `bench` extra drops `openai` and `httpx`, which no code imports (the bench and draft clients use only the standard library). `uv build` and `twine check` pass; the wheel installs in a clean environment and carries the chat-check prompts. **Not published:** PyPI waits for the author.
- **Hub decision: two public model repositories, nothing else,** when the author gives the go-ahead: `zubaan-qwen3-1.7b-urdu` (the Stage 4 model, safetensors) and `zubaan-qwen3-1.7b-urdu-GGUF` (Q8_0, Q4_K_M, Modelfile). Reasons: the Stage 4 model is the one that is benchmarked and answers in both thinking modes. The Stage 3 model is left out because it cannot answer with thinking on. The drafters are left out: no measured CPU speedup, and GPU speedups are not claimed. The generated chat data is left out for now, since its Urdu was read by Claude, not a native speaker. The training checkpoint repositories stay private. Model cards and upload commands: `release/`.
- **Blog post:** a draft in `release/blog-post.md`, outside the docs so the site does not publish it.
- **CI was red since at least 2026-12-01,** always at `ruff format --check`: the locked ruff (0.17) formats notebooks and Python code blocks in Markdown, and the generated notebooks and some docs were never formatted. Fix: `[tool.ruff.format] exclude` for `notebooks/*.ipynb` and `*.md`. The notebooks are written by their generators (which are formatted), and a reformatted notebook would differ from its generator; ruff still lints them.
