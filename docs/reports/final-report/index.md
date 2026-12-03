# zubaan: the Urdu inference tax, measured and reduced

This is the whole project in one page, from the first audit to the end-to-end benchmark. Every number here comes from a stage report or from `docs/decisions.md`, which link to the saved results. The detailed reports are:

- [The Urdu language tax](../urdu-language-tax/index.md) (Stage 1)
- [Tokenizer extension](../tokenizer-extension/index.md) (Stages 2 to 5)
- [Benchmark](../benchmark/index.md) (Stage 6)

## The question

Open LLMs charge Urdu speakers more than English speakers for the same content, in two ways:

1. **The tokenizer.** English-centric tokenizers split an Urdu word into several tokens, so the same message costs more tokens, takes longer to generate and fills the context window sooner.
2. **Speculative decoding.** Small draft models guess Urdu worse than English, so the usual speedup is smaller.

zubaan measures both on Qwen3-1.7B, then removes as much of the tax as it can without hurting quality, and ships the result as files that run in llama.cpp, Ollama and vLLM.

## End to end

The stock Qwen3-1.7B against the zubaan model (Stage 4), same quantization, on a laptop CPU (Intel Core i5-8400H, 4 threads, llama-server b12477):

| | Stock Qwen3-1.7B | zubaan (Stage 4) |
| --- | ---: | ---: |
| Urdu tokens for the same text as English (FLORES) | 3.14x | 1.29x |
| Urdu chat, words per second, Q4_K_M | 3.24 | 9.21 |
| Urdu chat with n-gram drafting, words per second, Q4_K_M | | 12.77 |
| Urdu speed / English speed, chat, Q4_K_M | 0.39 | 1.04 |
| Urdu summary, time to first token, Q4_K_M (median) | 4.32 s | 1.85 s |
| Urdu bits per character, FLORES (lower is better) | 2.339 | 1.735 |
| Belebele Urdu (chance 0.25) | 0.334 | 0.351 |
| English, words per second on summarization, Q4_K_M | 6.92 | 7.11 |

The zubaan model answers Urdu 2.45x to 2.92x as fast as the stock model at the same quantization, with English speed unchanged. Before, Urdu ran at 0.39 times English speed; after, at about the same speed. Speed is in words per second, never tokens per second, because the two models cut Urdu into different tokens.

## How it got there

### Stage 1: measure the tax

On 1,012 FLORES-200 sentences in both languages, six tokenizers charge Urdu between 1.35x (BLOOM) and 4.29x (Mistral) the tokens of the same English text. Qwen3-1.7B needs 3.12 tokens per Urdu word against 1.24 for English, **3.14x the cost**. A Qwen3-0.6B draft model's guesses are accepted at alpha 0.573 in Urdu against 0.632 in English.

### Stage 2: extend the tokenizer

10,000 Urdu merges, learned from Urdu Wikipedia on top of the base tokenization and appended as real BPE merges (not added tokens), cut the cost from **3.14x to 1.29x**. Only merges containing Arabic-script bytes are allowed, so English tokenization is byte-for-byte unchanged, and every Urdu text round-trips. The GGUF export proves tokenizer parity: Hugging Face and llama.cpp give identical token ids on 2,041 of 2,045 texts, and the other 4 differ only because the text is not in NFC form.

The new embedding rows are only initialized at this point, and quality shows it: held-out Urdu bits per character rises from 2.31 to 3.57 and Belebele Urdu falls to chance.

### Stage 3: teach the model its new tokens

Continued pretraining on 16M Urdu tokens plus 10% English replay, new rows first and then LoRA, 800 steps (about 9.4 hours on one Kaggle T4). FLORES Urdu bits per character goes from **2.339 (base) to 1.718**, English from 1.208 to 1.066, and the same Urdu text takes 2.43x fewer tokens. Belebele Urdu: 0.340 against the base's 0.334, no detectable change.

It also broke the chat model. With thinking on, the Stage 3 model answered 13 of 60 prompts (base: 58), ending inside its `<think>` block, and every likelihood check had passed. That is why the project now checks chat behavior after any training of a chat model.

### Stage 4: restore chat behavior

A short supervised fine-tune on 9,854 Urdu and English conversations with thinking traces, written by Qwen3-14B-AWQ from Urdu Wikipedia passages. With thinking on the model answers **60 of 60** prompts, Urdu prompts are answered in Urdu (97%), and FLORES Urdu bits per character stays at 1.735. Its Urdu is clearly better than the base model's, but it still loops on long answers and gets facts wrong (read by Claude, not a native speaker).

### Stage 5: drafters with the extended vocabulary

A drafter must share the target's vocabulary, so the stock Qwen3-0.6B was extended with the same tokenizer, trained, then distilled on the Stage 4 model's own replies: Urdu acceptance went from 0.14 to 0.75. On the laptop CPU it still gives no speedup (1.02x): a 0.6B drafter is too large next to a 1.7B target. n-gram drafting, which needs no second model, makes Stage 4 Urdu **1.35x** as fast with greedy decoding.

### Stage 6: benchmark end to end

Seven setups (stock and Stage 4, Q8_0 and Q4_K_M, with and without n-gram), three workloads (greedy chat, sampled chat, summarization of Belebele passages), with quality next to speed. Results are in the table above and in the [benchmark report](../benchmark/index.md). The main points:

- **Urdu, Stage 4 against stock at the same quantization:** 2.45x to 2.92x the words per second, with 95% intervals well above 2 on every workload.
- **English:** 1.01x to 1.03x on summarization, where the replies are the most alike.
- **Prompts:** Urdu passages fall from 3.25 to 1.41 tokens per word, so the first word of a summary arrives 2.3x sooner, and Stage 4 reads Urdu prompts as fast as English ones.
- **Quantization:** with the same Urdu importance matrix, Q4_K_M costs the stock model an estimated 0.037 Urdu bits per character and Stage 4 0.009.
- **On a GPU (vLLM, one T4):** with one request at a time, both models decoded Urdu chat at the same token rate (62 tokens per second), and Stage 4 was 2.97x as fast in words per second, matching the laptop. That run also showed GPU drift: the stock model's longer run heated the T4, which slowed it. Notebook 23 was revised to serve both models at once in alternating order.

## What did not work, and what it taught

- **Likelihood checks missed a broken chat model** (Stage 3). Bits per character and Belebele improved while thinking mode stopped working. Fix: a chat-behavior check after every training of a chat model.
- **A distilled 0.6B drafter does not pay on a CPU** (Stage 5), despite 0.75 acceptance. On vLLM it saved the most target passes, but the T4's power cap made GPU speedups impossible to claim.
- **Benchmarks lie unless the cache is off and the hardware is watched.** llama-server's RAM prompt cache skipped repeated prefills; vLLM's prefix cache did the same; a T4 at its power cap slows as it heats. Each was found by a check built into the measurement (TTFT too low, a drift repeat, English decode rates that should match).
- **n-gram drafting only pays with greedy decoding.** With sampling it gives 0.92x to 0.98x on Stage 4.

## Limitations

- **One model family, one size.** Tested on Qwen3-1.7B (and the 0.6B drafter) only. Other tokenizers (SentencePiece), untied embedding heads and other chat formats are not supported yet.
- **The quality gain is not attributed.** Stage 3's lower Urdu bits per character could come from the new tokens or from the extra Urdu training. The compute-matched control run (base tokenizer, same recipe) that would separate the two is ready but not run (`docs/stage3-control-run.md`). The speed gain comes from the tokenizer.
- **Urdu was read by Claude, not a native speaker.** The chat-check prompts were approved by the author; the Stage 4 data sample and the reply readings were done by Claude. Stage 4 still gets facts wrong in Urdu.
- **One laptop and one GPU type.** Absolute speeds depend on the hardware; the ratios should carry over better.
- **The stock model loops in Urdu** (27 of 39 greedy chat replies hit the token limit), so the two models are timed on different texts. Words per second stays fair, but a loop is not a useful answer.

## Reproduce

Commands for every stage are in the usage guides (`docs/stage1-usage.md` to `docs/stage6-usage.md`). GPU steps run on Kaggle through the notebooks in `notebooks/`, each pinned to a commit. The reports rebuild from saved results:

```bash
uv run zubaan report tax
uv run zubaan report extend
uv run zubaan report bench
```
