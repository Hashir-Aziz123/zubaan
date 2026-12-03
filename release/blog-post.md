# Urdu pays three times more for the same answer. Here is how much of that can be removed.

*Draft, not published.*

Ask an open LLM a question in Urdu and in English, and the Urdu version costs more, arrives more slowly, and fills the context window sooner. The reason is not the model's knowledge but its tokenizer: the vocabulary was built mostly from English, so an Urdu word is cut into several tokens where an English word needs one or two.

I built [zubaan](https://github.com/Hashir-Aziz123/zubaan), an open-source tool, to measure that tax and remove as much of it as possible from a small model you can run on a laptop. This post is the short version of what happened.

## The tax

On 1,012 sentences of FLORES-200, professionally translated into Urdu and English, Qwen3-1.7B needs 3.12 tokens per Urdu word and 1.24 per English word. The same content costs **3.14 times** as many tokens in Urdu. Six popular tokenizers range from 1.35x (BLOOM) to 4.29x (Mistral).

Tokens are what you pay for and what the model generates one at a time. At the same tokens per second, Urdu text arrives at a fraction of the speed of English text. That is why every speed number in this project is in **words per second**, never tokens per second: tokens per second would hide exactly the cost being measured.

## Fixing the tokenizer

I added 10,000 Urdu tokens to Qwen3's tokenizer, learned from Urdu Wikipedia as real BPE merges on top of the existing ones. Two rules kept it safe:

- **English must not change.** Only merges containing Arabic-script bytes were allowed, and a test checks that English tokenization is byte-for-byte identical to the original.
- **Every runtime must agree.** The GGUF export tokenizes 2,045 test texts with both Hugging Face and llama.cpp and stops if any token id differs. It found 4 differences, all from text not in Unicode NFC form, and none from the tokenizer itself.

Urdu now costs 1.29 times English instead of 3.14.

## Teaching the model its new words

New tokens start with untrained embeddings, and the model got worse at Urdu: bits per character went from 2.31 to 3.57. Continued pretraining on about 16 million Urdu tokens (with English mixed in so the model would not forget it), on a free Kaggle T4, brought Urdu bits per character down to 1.72, better than the original 2.34.

Then the surprise: every quality check had passed, but the model could no longer answer with thinking mode on. It reasoned in English and stopped before giving an answer, on 47 of 60 test prompts. Plain-text training had erased the chat behavior, and nothing in the likelihood metrics showed it. A short fine-tune on about 10,000 generated Urdu and English conversations, with thinking traces from a larger Qwen3, restored it: 60 of 60 prompts answered. Since then, checking chat behavior after any training of a chat model is a rule of the project.

## Speculative decoding

Speculative decoding is the usual way to speed up generation: a small draft model guesses the next few tokens and the big model checks them all at once. Small draft models are weak in low-resource languages, and a drafter must share the target's vocabulary exactly, so I extended Qwen3-0.6B the same way and distilled it on the big model's own replies. Its Urdu guesses went from 14% accepted to 75%.

On a laptop CPU it still did not pay: a 0.6B drafter costs too much next to a 1.7B target. What did pay was n-gram drafting, which reuses phrases from the prompt and the reply so far and needs no second model: 1.35 times as fast in Urdu.

## The result

On a laptop (Intel Core i5-8400H, 4 threads, llama.cpp), same quantization:

| | Stock Qwen3-1.7B | zubaan |
| --- | ---: | ---: |
| Urdu chat, words per second | 3.24 | 9.21 |
| with n-gram drafting | | 12.77 |
| English chat, words per second | 8.24 | 8.89 |
| Urdu summary, time to first token | 4.32 s | 1.85 s |
| Urdu bits per character (lower is better) | 2.339 | 1.735 |

Urdu answers come **2.5 to 2.9 times as fast**, English is unchanged, and quality is better, not worse. Before, Urdu ran at 0.39 times English speed; now at about the same speed.

## What I would tell someone measuring this

- **Count words, not tokens,** whenever two tokenizers are compared.
- **Check the behavior, not only the metrics,** after training a chat model.
- **Distrust a benchmark that looks too good.** llama-server's prompt cache skipped repeated prefills, vLLM's prefix cache did the same, and a T4 at its power cap slowed down as it heated, so the model that ran longer looked slower. Each was caught by a check built into the measurement: a drift repeat at the end, and English decode rates that had to match between two models with the same English tokenizer.

## What is not solved

The model still gets facts wrong in Urdu and can loop on long answers; it is a 1.7B model. The quality gain is not yet attributed: it could come from the new tokens or from the extra Urdu training, and the control run that would separate the two is ready but not done. Much of the reading of Urdu replies was done by Claude, not a native speaker, and the reports say so wherever it matters.

Everything (code, notebooks, reports and every decision with its reason) is in the [repository](https://github.com/Hashir-Aziz123/zubaan).
