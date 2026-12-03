---
license: apache-2.0
language:
  - ur
  - en
base_model: hashiraziz21/zubaan-qwen3-1.7b-urdu
pipeline_tag: text-generation
tags:
  - urdu
  - gguf
  - llama.cpp
  - qwen3
---

# zubaan Qwen3-1.7B Urdu, GGUF

GGUF files of [zubaan-qwen3-1.7b-urdu](https://huggingface.co/hashiraziz21/zubaan-qwen3-1.7b-urdu): Qwen3-1.7B with 10,000 Urdu tokens, trained to use them and tuned to chat. Made with [zubaan](https://github.com/Hashir-Aziz123/zubaan) and llama.cpp b12477.

| File | Size | Urdu bits per character (FLORES, est.) | Mean KL divergence from F16, Urdu |
| --- | ---: | ---: | ---: |
| `qwen3-1.7b-urdu-chat-Q8_0.gguf` | 1.86 GB | 1.736 | 0.0015 |
| `qwen3-1.7b-urdu-chat-Q4_K_M.gguf` | 1.12 GB | 1.744 | 0.0288 |

The float model scores 1.735. Both files were quantized with an importance matrix computed on Urdu text.

**Tokenizer parity is proven, not assumed:** Hugging Face and llama.cpp give identical token ids on 2,041 of 2,045 test texts; the other 4 differ only because the text is not in Unicode NFC form (llama.cpp has no NFC normalizer). Normalize Urdu input to NFC.

## Speed

Laptop CPU (Intel Core i5-8400H, 4 threads, llama-server b12477), words per second on greedy chat:

| | Urdu | English |
| --- | ---: | ---: |
| stock Qwen3-1.7B Q4_K_M | 3.24 | 8.24 |
| this model Q4_K_M | 9.21 | 8.89 |
| this model Q4_K_M + n-gram drafting | 12.77 | 7.70 |

n-gram drafting helps with greedy or low-temperature decoding; with sampling it does not.

## Use

llama.cpp:

```bash
llama-server -m qwen3-1.7b-urdu-chat-Q4_K_M.gguf --jinja -c 4096
# Urdu, greedy decoding: add n-gram drafting
llama-server -m qwen3-1.7b-urdu-chat-Q4_K_M.gguf --jinja -c 4096 \
  --spec-type ngram-simple --spec-ngram-simple-size-n 2 --spec-ngram-simple-size-m 4
```

Ollama, with the `Modelfile` in this repository:

```bash
ollama create zubaan-urdu -f Modelfile
ollama run zubaan-urdu
```

## Limitations

The same as the [float model](https://huggingface.co/hashiraziz21/zubaan-qwen3-1.7b-urdu#limitations): Urdu answers are often wrong on facts and long answers can loop. The GGUF embeds Qwen3's chat template; thinking is turned off per request (`chat_template_kwargs: {"enable_thinking": false}` in llama-server, `think: false` in Ollama).
