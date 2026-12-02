# Stage 5 usage: drafters for the Urdu model

Speculative decoding makes generation faster without changing what greedy decoding writes: a small, cheap *drafter* proposes the next few tokens, and the *target* checks them all in one forward pass, keeping each one only if it is the target's own top choice. Small drafters are weak in low-resource languages (Sandler et al. 2025), and a drafter must share the target's vocabulary exactly, so the stock Qwen3-0.6B cannot draft for the Stage 4 model with its 10,000 new Urdu tokens. Stage 5 builds drafters that can, and measures what they buy, Urdu against English.

**Read this first.** On a laptop CPU the **n-gram drafter** (prompt lookup, no model) is the one that pays: Stage 4 Urdu generation becomes 1.35 times as fast, and 1.15 times on replies that do not loop. The trained **0.6B drafter** is accepted far more often after distillation (Urdu 0.14 to 0.75 per token), and on a GPU it saves the most target passes, but on the CPU a 0.6B draft step costs too much next to a 1.7B target, so it gives no speedup there. Put together with Stages 2 to 4, Urdu on the laptop runs 3.7 times as fast as with today's stock pair. Greedy replies are not always byte-identical with a drafter: the cause is the runtimes' kernels, not the drafters (see "Are the replies unchanged?").

Status (2026-12-02): **Stage 5 is done.** Results and reasons: `docs/decisions.md`; report section: `docs/reports/tokenizer-extension/`. Nothing was published to the Hugging Face Hub.

## The verdict

| Question | Answer |
| --- | --- |
| Does a drafter with the extended vocabulary work in the runtimes? | **Yes** in llama-server (b12477) and vLLM 0.34. **No** in Ollama 0.40.16, which stores a drafter but does not use it. |
| Did training the drafter help? | **Yes.** Urdu acceptance on the target's chat answers (thinking off): 0.142 untrained, 0.637 after continued pretraining, 0.751 after distillation, all 95% intervals separated; the same order with thinking on. |
| Is there a real Urdu speedup? | **Yes, from n-gram on the CPU:** 1.350 [1.235, 1.465] in Urdu words per second. The distilled drafter: 1.017 [0.949, 1.093]. The stock pair: 0.965 [0.919, 1.008]. |
| Is the Urdu gap smaller? | **Yes.** Urdu words per second divided by English: 0.413 for the stock pair, 1.297 for Stage 4 + n-gram. Most of it is the tokenizer (0.387 to 0.923 without any drafter). |
| And on a GPU? | No speed claim: the T4's power cap halves the clock of plain decoding. In target passes, Stage 4 + distilled drafter writes 2.46 Urdu words per pass against 0.83 for the stock pair. |
| Are replies unchanged? | **At Q8_0 on llama.cpp, yes** for the Stage 4 model (116 of 116). At Q4_K_M and on vLLM, some replies change, from the kernels' rounding when several tokens are checked at once, not from the drafters. |

## What Stage 5 did, and how

**The drafter (chunk 1).** Qwen3-0.6B, extended with exactly the merges of the Stage 3 tokenizer and mean-of-pieces initialization, with the chat template carried over. The drafter gate (`zubaan draft check`) asserts that drafter and target have the same tokenizer and the same number of embedding rows (161,669). Nothing else runs without it.

**Continued pretraining (chunk 3, notebook 19).** The Stage 3 recipe on the drafter: the new rows first, then LoRA plus the new rows, on Urdu Wikipedia with English replay. A rule fixed before the run shortened it to 423 steps to fit 2.75 hours on one T4. Urdu chat acceptance went from 0.14 to 0.64.

**Distillation data (chunk 4, notebook 20).** The Stage 4 model answered the user turn of all 9,854 Stage 4 training conversations through vLLM, greedy, in each conversation's thinking mode: 3.6 million new tokens in 57 minutes on two T4s. Every reply was kept, loops included (23% of the replies), because the drafter should predict what the target really writes.

**Distillation (chunks 5 and 6, notebook 21).** The drafter trains on `cuda:0` against the frozen fp16 target on `cuda:1`; the loss compares the two next-token distributions at every reply position, computed in chunks of 256 positions so the 161,669-column logits are never held for a whole row. A 25-step smoke run compared three losses and a rule fixed beforehand picked `tvd` = 1 - sum min(p, q), one minus the acceptance probability. One epoch (196 steps, about 2.2 GPU hours with the session) raised held-out Urdu acceptance from 0.77 to 0.86 (thinking off), and repaired the English drop of continued pretraining.

**The n-gram drafter (chunk 2).** The runtimes' built-in prompt lookup: if the last few tokens occurred earlier in the prompt or the reply, propose what followed them. `zubaan draft ngram` replays it offline on the target's own replies; the replay matched vLLM's counters.

**Evaluation (chunk 7).** On the laptop, `zubaan draft suite` runs every setup through llama-server in turn on the 58 chat-check prompts that have a reply language (39 Urdu, 19 English): greedy, thinking off, at most 256 new tokens, each drafter right after its own baseline, and the first setup again at the end to measure drift. Notebook 22 runs the same prompts through vLLM on a T4. `zubaan draft evaluate` computes the five success checks from the saved results.

## The results

**On a laptop CPU** (Intel Core i5-8400H, 4 threads, 8 GB RAM, llama-server b12477, Q8_0 unless named). Speedup is words per second against the same target without a drafter, with a 95% paired bootstrap interval over prompts:

| Setup | Urdu words/s | English words/s | Urdu speedup | English speedup | Replies unchanged |
| --- | ---: | ---: | --- | --- | ---: |
| Stage 4, no drafter | 6.05 | 6.56 | | | |
| Stage 4 + distilled drafter (k 3) | 6.15 | 6.02 | 1.017 [0.949, 1.093] | 0.919 [0.885, 0.959] | 58/58 |
| Stage 4 + n-gram | **8.17** | 6.30 | **1.350 [1.235, 1.465]** | 0.961 [0.939, 0.997] | 58/58 |
| stock Qwen3-1.7B, no drafter | 2.27 | 5.86 | | | |
| stock Qwen3-1.7B + Qwen3-0.6B (k 3) | 2.19 | 5.29 | 0.965 [0.919, 1.008] | 0.903 [0.850, 0.955] | 54/58 |
| Stage 4 Q4_K_M, no drafter | 10.55 | 9.70 | | | |
| Stage 4 Q4_K_M + distilled Q4_K_M | 9.06 | 8.57 | 0.858 [0.769, 0.952] | 0.884 [0.823, 0.937] | 24/58 |

- Split by the baseline reply, n-gram is 1.151 [1.086, 1.218] on the 27 Urdu prompts that do not loop and 1.495 on the 12 that loop or hit the limit. Loops help, but the speedup holds without them.
- The repeated first setup ran 1.08 times as fast in Urdu at the end of the 2.5-hour suite, with identical replies. Differences of a few percent between setups that ran far apart are not resolved.
- The stock model's Urdu replies hit the 256-token limit on 27 of 39 prompts, against 6 for Stage 4, so the two targets did not write the same replies. Words per second is still what a user of each setup gets.
- With n-gram, the Q4_K_M file reached 13.81 Urdu words per second (1.31 times its own baseline), the fastest Urdu setup measured, but with repacking on its replies differ from the baseline's.

**On a GPU** (vLLM 0.34.0, one T4, float16, the same prompts, k 3 unless named). A target pass is one forward pass of the 1.7B model; words per pass = words / (generated tokens - accepted drafted tokens), which compares across tokenizers where tokens per pass cannot:

| Setup | Urdu tokens per pass | Urdu words per pass | English words per pass |
| --- | ---: | ---: | ---: |
| Stage 4, no drafter | 1 | 0.835 | 0.806 |
| + continued-pretraining drafter | 2.678 | 2.214 | 2.083 |
| + distilled drafter | 2.958 | 2.460 | 2.232 |
| + distilled drafter, k 5 | 3.691 | 3.110 | 2.701 |
| + n-gram | 1.759 | 1.457 | 0.857 |
| stock Qwen3-1.7B, no drafter | 1 | 0.282 | 0.674 |
| stock + Qwen3-0.6B | 2.882 | 0.827 | 1.821 |

The runs without a drafter got a median SM clock of 465 to 480 MHz and the drafter runs 960 to 1035 MHz, all at the T4's power cap, so vLLM's words-per-second ratios are not reported as speedups. k 5 saves more passes than k 3 but wrote fewer words per second at the same clock, so k 3 is the default.

## Are the replies unchanged?

With greedy decoding, speculative decoding should write exactly what the target writes alone. The plan's lossless check required this on llama.cpp, and it fails as defined: 194 of 232 drafted replies are identical. What was found:

- **The Stage 4 Q8_0 setups are identical in 116 of 116.** The stock Q8_0 pair differs in 4 of 58, late in each reply, at near-tie choices.
- **At Q4_K_M the kernels decide.** Without any drafter, the Q4_K_M target writes different replies with llama.cpp's weight repacking on and off (17 of 58 identical). With repacking on, n-gram drafting, which loads no second model, changes replies too (25 of 58). With `--no-repack`, the distilled drafter's replies are identical in 57 of 58, but the pair then runs at 0.76 times the speed of no drafter.
- **On vLLM, every drafter writes the same replies.** The four Stage 4 drafter setups (both trained drafters, k 5 and n-gram) wrote identical replies to each other, 58 of 58, differing from the no-drafter replies in the same 5 prompts (90% identical over all drafter setups).

So the target's verification pass, which scores several positions in one batch, takes a different kernel path and rounds differently. The acceptance rule is unchanged, and a changed reply is still the target's own greedy choice under that rounding. Byte-identical output needs batch-invariant kernels, which neither runtime gives on this hardware.

## The commands at a glance

| Command | What it does | Needs a GPU |
| --- | --- | --- |
| `zubaan draft build` | Extend Qwen3-0.6B with the target's merges and check it against the target | No |
| `zubaan draft check` | The drafter gate: same tokenizer, same number of embedding rows, or exit 1 | No |
| `zubaan audit acceptance` | Teacher-forced acceptance per drafted token, now also on chat replies (reply tokens only) and local model folders | A GPU for 0.6B against 1.7B |
| `zubaan draft ngram` | Replay the runtimes' n-gram drafters on text and count accepted tokens | No |
| `zubaan draft distill` / `draft merge` | Distil the target's next-token distribution into the drafter on its own replies; merge LoRA and new rows, check the logits | Yes (two T4s) / No |
| `zubaan draft speed` | Words per second against a running server, with and without a drafter | No (a server does the work) |
| `zubaan draft suite` | Several llama-server setups in turn, paired speedups, drift; resumable | No |
| `zubaan draft evaluate` | The five success checks from the saved results | No |
| `zubaan export gguf` | The drafter's GGUF with the tokenizer parity check, Q8_0 and Q4_K_M | No |

Configs: `configs/draft-qwen3-0.6b.yaml`, `configs/draft-ngram.yaml`, `configs/draft-distill.yaml`, `configs/export-drafter-distilled.yaml`, `configs/draft-suite-laptop.yaml`, `configs/draft-evaluate.yaml`. The report section: `uv run zubaan report extend`.

## Running it on Kaggle

Each notebook is generated by `notebooks/make_NN_notebook.py` and installs zubaan from a pinned commit.

| Notebook | Purpose | Machine | Time | Input |
| --- | --- | --- | --- | --- |
| 17 | Runtime trial: vLLM with a separate drafter and n-gram, extended vocabulary | 2x T4 | about 1 h | output of notebook 14 |
| 18 | vLLM no-drafter baseline with a GPU monitor (found the power cap) | T4 | about 1 h | output of notebook 14 |
| 19 | Drafter continued pretraining: smoke, then main (train, merge, acceptance) | T4 | about 3.6 h | output of notebook 14; `HF_TOKEN` secret |
| 20 | Distillation data: the Stage 4 model answers the 9,854 training prompts | 2x T4 | about 1.2 h | output of notebook 14; the dataset with `conversations.jsonl` that notebook 14 used |
| 21 | Distillation: smoke (loss choice), then main (train, merge, acceptance of all drafters) | 2x T4 | about 1.2 h + 2.2 h | outputs of notebooks 14, 15, 19, 20; `HF_TOKEN` secret |
| 22 | The drafters on vLLM: tokens and words per pass, replies unchanged, GPU clock | T4 | about 1 h | outputs of notebooks 14, 19, 21 |

The GGUF export of the drafter and the speed suite run on the laptop. In all, Stage 5 used about 11.5 Kaggle GPU hours, inside the 10 to 12 planned.

## Serving the Stage 4 model with a drafter

**llama-server with n-gram** (the fastest Urdu setup measured on CPU; no second model):

```bash
llama-server -m qwen3-1.7b-urdu-chat-Q8_0.gguf --jinja -c 4096 \
  --spec-type ngram-simple --spec-ngram-simple-size-n 2 --spec-ngram-simple-size-m 4
# thinking off for one request: "chat_template_kwargs": {"enable_thinking": false}
```

**llama-server with the distilled drafter** (`qwen3-0.6b-urdu-drafter-distilled-Q8_0.gguf`, 650 MB, or `-Q4_K_M.gguf`, 405 MB; tokenizer parity passed, 0 real mismatches in 2,045 texts):

```bash
llama-server -m qwen3-1.7b-urdu-chat-Q8_0.gguf --jinja -c 4096 \
  -md qwen3-0.6b-urdu-drafter-distilled-Q8_0.gguf --spec-type draft-simple --spec-draft-n-max 3
```

On this laptop it gave no speedup; it is the drafter to try where a draft step is cheap relative to a target step. With a Q4_K_M target, add `--no-repack` if replies must match the no-drafter replies exactly; it costs speed.

**vLLM** (float16 on a T4; `stage4` and `drafter` are notebook 14's `tuned/model/` and notebook 21's `distilled/run/model/`):

```bash
vllm serve stage4 --dtype half --max-model-len 4096 --speculative-config \
  '{"method": "draft_model", "model": "drafter", "num_speculative_tokens": 3}'
# n-gram instead:
#   '{"method": "ngram", "num_speculative_tokens": 3, "prompt_lookup_min": 2, "prompt_lookup_max": 4}'
```

**Ollama** 0.40.16 accepts a `DRAFT` line in a Modelfile but starts its server without a speculative type, so the drafter is never used. Serve the Stage 4 model alone there (`docs/stage4-usage.md`).

## How to read the results

- **Acceptance is not speed.** The distilled drafter is accepted on about 60% of drafted tokens on the laptop and gives no speedup; n-gram is accepted less often and gives the speedup, because a lookup costs almost nothing.
- **Per-token numbers do not compare across tokenizers.** An extended Urdu token covers about 2.4 times as much text. Acceptance is compared only between drafters for the same target; speed across setups only in words per second or words per pass.
- **The stock pair is today's real alternative,** not a strawman: on the same laptop it gives 0.965 in Urdu. A 0.6B drafter does not pay for a 1.7B target on this CPU whichever tokenizer it has.

## Limitations

- **One laptop CPU and one power-capped T4.** On a GPU without the power cap, or a CPU with more cores, the draft step's relative cost changes, and with it which drafter wins.
- **Short replies, greedy, one request at a time.** At most 256 new tokens, thinking off, no batching. Sampling and concurrent requests were not measured (Stage 6).
- **58 prompts.** The intervals are wide enough to separate n-gram from no drafter, not to rank small differences.
- **The drafter is as good as the target's replies.** It learned the target's loops and errors along with its answers. Its acceptance was measured on replies without loops, which is the honest figure.
- **The 0.6B drafter is a third of the target's size.** Qwen3 has no smaller model with the same tokenizer; a much smaller drafter would need its own pretraining.
- **The Urdu was not read for this stage.** The drafter cannot change greedy text by design, so replies were compared, not judged.
- **Tested on Qwen3 only.** As for Stages 2 to 4.
