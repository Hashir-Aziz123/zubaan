# ruff: noqa: E501
"""Writes notebooks/23_bench_vllm.ipynb (Stage 6, chunk 5: vLLM with several requests at once).

Run: python notebooks/make_23_notebook.py [COMMIT]   (COMMIT must be pushed to GitHub)

Serves the stock Qwen3-1.7B and the Stage 4 model in turn on one T4 (float16, no drafter) and
sends the chat-check prompts and the summarization set with 1, 4 and 16 requests in flight.
Records throughput (all reply words / wall seconds), time to first token and per-request words
per second, with the GPU clock of each run. The T4's power cap throttles plain decoding
(notebook 18), so the clocks are reported next to every number and the comparison is between
the two models under the same conditions, not a claim about the GPU's best speed.

The install, GPU check, model finder, vLLM install, server and monitor cells come from notebooks
03, 04, 16, 17 and 18, which ran on Kaggle. Everything else calls zubaan.bench.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


n3, n4, n16 = _load("make_03_notebook"), _load("make_04_notebook"), _load("make_16_notebook")
n17, n18 = _load("make_17_notebook"), _load("make_18_notebook")
md, code = n3.md, n3.code

CHECK_CODE = n3.CHECK_CODE.replace(
    "import zubaan.export.parity  # noqa: F401",
    "import zubaan.bench.runner  # noqa: F401  (Stage 6 is in this commit)",
)
assert "zubaan.bench.runner" in CHECK_CODE, "notebook 03's check cell changed"

SETTINGS = """
import json
from pathlib import Path

OUT = Path("/kaggle/working/bench_vllm")
OUT.mkdir(parents=True, exist_ok=True)
STOCK_TARGET = "Qwen/Qwen3-1.7B"
MAX_MODEL_LEN = 4096
CONCURRENCY = (1, 4, 16)  # requests in flight
ITEMS = OUT / "summarize_v1.jsonl"
# The summarization set, built exactly as on the laptop: the first 20 Belebele passages in Urdu
# and English, each with a request to summarize it.
!zubaan bench prompts --n 20 --out {ITEMS}
"""

SETUPS = """
# Two targets, no drafter: the stock model from the Hub and the Stage 4 folder (notebook 14).
# Workloads: the 58 chat-check prompts with a reply language (greedy, 256 tokens, thinking off)
# and the 40 summarization requests (greedy, 192 tokens), each at every concurrency.
from zubaan.config import BenchWorkload

SETUPS = {"stock": STOCK_TARGET, "stage4": str(MODEL_DIR)}
WORKLOADS = []
for c in CONCURRENCY:
    WORKLOADS.append(BenchWorkload(name=f"chat_c{c}", kind="chat", max_tokens=256, concurrency=c))
    WORKLOADS.append(BenchWorkload(name=f"summarize_c{c}", kind="items", items=ITEMS, max_tokens=192, concurrency=c))
print([w.name for w in WORKLOADS])
"""

RUN = """
# One server per target; every workload against it. Finished pairs are kept on a rerun. About
# 15 to 25 minutes per target.
from zubaan.bench.runner import run_workload
from zubaan.draft.speed import gpu_window, parse_gpu_log


def gpu_samples():
    path = OUT / "gpu.csv"
    return parse_gpu_log(path.read_text(), GPU_FIELDS) if path.exists() else []


results, failed = {}, {}
for label, target in SETUPS.items():
    todo = []
    for w in WORKLOADS:
        f = OUT / f"{label}__{w.name}.json"
        if f.exists():
            results[(label, w.name)] = json.loads(f.read_text(encoding="utf-8"))
        else:
            todo.append(w)
    if not todo:
        print(label, "already done")
        continue
    cmd = vllm_command(target, label, None, MAX_MODEL_LEN)
    proc, tail = start_server(cmd, label, OUT / f"vllm_{label}.log")
    if proc is None:
        failed[label] = {"log_tail": tail}
        continue
    try:
        for k, w in enumerate(todo):
            t1 = time.time()
            res = run_workload("http://127.0.0.1:8000", label, w, warmup=2 if k == 0 else 0)
            res["gpu_window"] = gpu_window(gpu_samples(), t1, time.time())
            res["vllm"] = {"version": VLLM_VERSION, "command": cmd[1:], "gpu": gpu_name}
            res["label"] = label
            (OUT / f"{label}__{w.name}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
            results[(label, w.name)] = res
            a = res["summary"]["all"]
            clock = (res["gpu_window"].get("clocks_sm") or {}).get("median")
            print(f"{label} {w.name}: {a['throughput_words_per_second']:.1f} words/s over the batch, "
                  f"TTFT median {a['ttft_median_s']:.2f} s, SM clock median {clock}")
    except Exception as e:
        failed[label] = {"error": repr(e)[:2000]}
        print(label, "failed:", repr(e)[:500])
    finally:
        stop_server(proc)
(OUT / "failed.json").write_text(json.dumps(failed, indent=1, default=str))
print("measured:", len(results), "| failed:", list(failed))
"""

SUMMARY = """
# Per language: words per second, TTFT, reading speed, and Stage 4 against the stock model on the
# same prompts. Per run: throughput at each concurrency with the GPU clock.
import shutil

from zubaan.bench.runner import (
    bench_markdown,
    summarize_results,
    throughput_markdown,
    throughput_rows,
)

with contextlib.suppress(ProcessLookupError):
    os.killpg(MONITOR_PROC.pid, signal.SIGTERM)
summary = summarize_results(results, list(SETUPS), [w.name for w in WORKLOADS], {k: None for k in SETUPS}, {"stage4": "stock"})
summary.update(vllm=VLLM_VERSION, gpu=gpu_name, concurrency=list(CONCURRENCY), failed=failed,
               throughput=throughput_rows(results))
(OUT / "bench_vllm_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str))
md_text = (bench_markdown(summary) + "\\n" + throughput_markdown(summary["throughput"])
           + "\\nThe T4 runs at its power cap; compare the two models at the same concurrency, with the SM clock in view.\\n")
(OUT / "bench_vllm_summary.md").write_text(md_text, encoding="utf-8")
print(md_text)
shutil.make_archive("/kaggle/working/bench_vllm", "zip", OUT)
print("download /kaggle/working/bench_vllm.zip from the Output tab")
"""


def build(commit: str) -> dict:
    cells = [
        md(
            """
# Stage 6, chunk 5: the stock and Stage 4 models on vLLM, several requests at once

The laptop benchmark sends one request at a time. A server usually has several in flight, and that is what vLLM is built for. This notebook serves each model on one T4 (float16, no drafter) and sends the same prompts with 1, 4 and 16 requests in flight:

| Workload | Prompts | Reply limit |
| --- | --- | --- |
| `chat_c1`, `chat_c4`, `chat_c16` | the 58 chat-check prompts with a reply language (39 Urdu, 19 English) | 256 tokens |
| `summarize_c1`, `summarize_c4`, `summarize_c16` | 20 Belebele passages in Urdu and the same 20 in English, to summarize | 192 tokens |

Greedy, thinking off. Recorded per run: **throughput** (all reply words / wall seconds), time to first token, words per second per request, and the GPU's SM clock. The T4's power cap throttles decoding (notebook 18), so every number comes with its clock, and the result is the comparison of the two models under the same conditions.

About 1 to 1.5 GPU hours. Settings before running:

- Accelerator: **GPU T4 x2** (one is used). Internet: **on** (the stock model and Belebele are downloaded). No secret.
- Input (**Add Input > Notebooks**): the output of `14_tune_sft` (main run, `tuned/model/`).
- Run with **Save Version > Save & Run All (Commit)**, then send back `bench_vllm.zip` (Output tab).

A model that does not start is recorded in `failed.json` and the run goes on.
"""
        ),
        code(n3.INSTALL.format(commit=commit)),
        code(CHECK_CODE),
        code(n17.CHECK_GPU),
        code(SETTINGS),
        md("## 1. The Stage 4 model"),
        code(n16.FIND_MODEL),
        md("## 2. vLLM (isolated environment) and the GPU monitor"),
        code(n4.INSTALL_VLLM),
        code(n17.SERVER),
        code(n18.MONITOR),
        md("## 3. Each model at each concurrency"),
        code(SETUPS),
        code(RUN),
        md("## 4. Summary"),
        code(SUMMARY),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    commit = (
        sys.argv[1]
        if len(sys.argv) > 1
        else subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    )
    out = HERE / "23_bench_vllm.ipynb"
    nb = build(commit)
    for i, cell in enumerate(nb["cells"]):
        cell["id"] = f"cell-{i}"
    out.write_text(
        json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"wrote {out} pinned to commit {commit}")


if __name__ == "__main__":
    main()
