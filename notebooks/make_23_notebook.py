# ruff: noqa: E501
"""Writes notebooks/23_bench_vllm.ipynb (Stage 6, chunk 5: vLLM with several requests at once).

Run: python notebooks/make_23_notebook.py [COMMIT]   (COMMIT must be pushed to GitHub)

Serves the stock Qwen3-1.7B and the Stage 4 model on one T4 (float16, no drafter) and sends the
chat-check prompts and the summarization set with 1, 4 and 16 requests in flight. Records
throughput (all reply words / wall seconds), time to first token, per-request words per second,
decode tokens per second per language, and the GPU clock of each run.

Second version (2026-12-03), after the first run's review (``docs/decisions.md``):

* **Both models served at once on the same T4** (two vLLM servers, 0.45 of the memory each), and
  every workload runs on both before the next one starts, in alternating order (A B, B A, ...).
  The first run served one model after the other; the stock model, with twice the tokens to
  write, heated the GPU more, and its clock fell from about 1,040 to 660 MHz, so it decoded
  English 1.22x slower per token than the Stage 4 model with the same tokenizer. If the second
  server does not fit, the notebook falls back to one server at a time.
* **A heat soak** (3 minutes of generation) before measuring, so no run starts on a cold GPU.
* **Prefix caching off** (``--no-enable-prefix-caching``): the prompts repeat across the three
  concurrencies, and vLLM's default cache served up to 47% of the later prompts' prefill.
* **Chat prompts in interleaved language order** (Urdu, English, Urdu, ...): the chat check
  lists every Urdu prompt first, so in file order every English reply ran on the hottest GPU.
* **Decode tokens per second per language** in the summary: the same English tokenizer on the
  same architecture should decode English at the same rate, so a gap there is drift.

The install, GPU check, model finder, vLLM install and monitor cells come from notebooks 03, 04,
16, 17 and 18, which ran on Kaggle. Everything else calls zubaan.bench.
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
SOAK_SECONDS = 180  # generation before measuring, so no run starts on a cold GPU
MEMORY_SHARE = 0.45  # of the T4's memory per server when both models are served at once
SERVER_ARGS = ["--no-enable-prefix-caching"]  # every request pays its own prefill
ITEMS = OUT / "summarize_v1.jsonl"
# The summarization set, built exactly as on the laptop: the first 20 Belebele passages in Urdu
# and English, each with a request to summarize it.
!zubaan bench prompts --n 20 --out {ITEMS}
"""

SERVER = """
import contextlib
import signal
import time
import urllib.request

from zubaan.draft.speed import vllm_command

ENV = dict(os.environ, PATH="/tmp/vllm-env/bin:" + os.environ["PATH"], CUDA_VISIBLE_DEVICES="0")
HELP = subprocess.run(["/tmp/vllm-env/bin/vllm", "serve", "--help=all"], capture_output=True, text=True, env=ENV).stdout
assert "no-enable-prefix-caching" in HELP, "this vLLM has no --no-enable-prefix-caching"


def gpu_used_mb():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return [int(x) for x in out.split()]


def start_server(cmd, served, port, log):
    \"\"\"Start vLLM; return the process, or None and the log tail if it does not come up.\"\"\"
    print(" ".join(cmd))
    with open(log, "w") as log_file:  # the server keeps its own copy of the handle
        proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=ENV, start_new_session=True)
    for _ in range(150):  # up to 25 minutes: download, load (slow from /kaggle/input), CUDA graphs
        time.sleep(10)
        if proc.poll() is not None:
            break
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10) as r:
                if served in r.read().decode():
                    text = log.read_text(errors="replace")
                    assert "enable_prefix_caching=False" in text, "prefix caching is still on"
                    print("server up:", served, "| GPU memory in use (MB):", gpu_used_mb())
                    return proc, None
        except AssertionError:
            raise
        except Exception:
            pass
    stop_servers([proc])
    tail = log.read_text(errors="replace")[-3000:]
    print(tail)
    return None, tail


def stop_servers(procs):
    # Whole process groups, even if a main process already exited: vLLM's engine process can
    # outlive it and keep the GPU memory.
    for proc in procs:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
    for _ in range(60):
        time.sleep(5)
        if all(p.poll() is not None for p in procs) and gpu_used_mb()[0] < 1000:
            break
    print("stopped; GPU memory in use (MB):", gpu_used_mb())
"""

SETUPS = """
# Two targets, no drafter: the stock model from the Hub and the Stage 4 folder (notebook 14).
# Workloads: the 58 chat-check prompts with a reply language (greedy, 256 tokens, thinking off),
# sent Urdu and English in turn, and the 40 summarization requests (greedy, 192 tokens; the file
# already alternates the languages), each at every concurrency.
from zubaan.config import BenchWorkload

SETUPS = {"stock": STOCK_TARGET, "stage4": str(MODEL_DIR)}
PORTS = {"stock": 8000, "stage4": 8001}
WORKLOADS = []
for c in CONCURRENCY:
    WORKLOADS.append(BenchWorkload(name=f"chat_c{c}", kind="chat", max_tokens=256, concurrency=c, order="interleave"))
    WORKLOADS.append(BenchWorkload(name=f"summarize_c{c}", kind="items", items=ITEMS, max_tokens=192, concurrency=c))
print([w.name for w in WORKLOADS])
"""

RUN = """
# Both servers on GPU 0 at once, then every workload on both models back to back, the order
# flipping each time (stock stage4, stage4 stock, ...), after a heat soak. If the two do not fit,
# one server at a time with a soak before each. Finished pairs are kept on a rerun. About 40 to
# 50 minutes, most of it loading the Stage 4 model from /kaggle/input.
from zubaan.bench.runner import heat_soak, run_order, run_workload
from zubaan.draft.speed import gpu_window, parse_gpu_log


def gpu_samples():
    path = OUT / "gpu.csv"
    return parse_gpu_log(path.read_text(), GPU_FIELDS) if path.exists() else []


def url(label):
    return f"http://127.0.0.1:{PORTS[label]}"


def measure(label, w, warmup, mode, cmd):
    t1 = time.time()
    res = run_workload(url(label), label, w, warmup=warmup)
    res["gpu_window"] = gpu_window(gpu_samples(), t1, time.time())
    res["vllm"] = {"version": VLLM_VERSION, "command": cmd[1:], "gpu": gpu_name, "mode": mode}
    res["label"] = label
    (OUT / f"{label}__{w.name}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    results[(label, w.name)] = res
    a = res["summary"]["all"]
    clock = (res["gpu_window"].get("clocks_sm") or {}).get("median")
    print(f"{label} {w.name}: {a['throughput_words_per_second']:.1f} words/s over the batch, "
          f"TTFT median {a['ttft_median_s']:.2f} s, SM clock median {clock}")


results, failed, soaks = {}, {}, []
todo = []
for label in SETUPS:
    for w in WORKLOADS:
        f = OUT / f"{label}__{w.name}.json"
        if f.exists():
            results[(label, w.name)] = json.loads(f.read_text(encoding="utf-8"))
        else:
            todo.append((label, w))

if todo:
    # Paired mode: both servers up together.
    cmds = {k: vllm_command(t, k, None, MAX_MODEL_LEN, MEMORY_SHARE, PORTS[k], SERVER_ARGS) for k, t in SETUPS.items()}
    procs = {}
    for label in SETUPS:
        proc, tail = start_server(cmds[label], label, PORTS[label], OUT / f"vllm_{label}.log")
        if proc is None:
            failed[f"{label}_paired"] = {"log_tail": tail}
            break
        procs[label] = proc
    MODE = "paired" if len(procs) == len(SETUPS) else "sequential"
    if MODE == "paired":
        try:
            soaks.append({"server": "stock", **heat_soak(url("stock"), "stock", SOAK_SECONDS)})
            warmed = set()
            for label, w in run_order(list(SETUPS), WORKLOADS, paired=True):
                if (label, w) in todo:
                    measure(label, w, 0 if label in warmed else 2, MODE, cmds[label])
                    warmed.add(label)
        except Exception as e:
            failed["paired"] = {"error": repr(e)[:2000]}
            print("paired run failed:", repr(e)[:500])
        finally:
            stop_servers(list(procs.values()))
    else:
        stop_servers(list(procs.values()))
        print("both servers did not fit at once; one at a time")
        for label, target in SETUPS.items():
            mine = [w for k, w in todo if k == label]
            cmd = vllm_command(target, label, None, MAX_MODEL_LEN, 0.85, PORTS[label], SERVER_ARGS)
            proc, tail = start_server(cmd, label, PORTS[label], OUT / f"vllm_{label}_alone.log")
            if proc is None:
                failed[label] = {"log_tail": tail}
                continue
            try:
                soaks.append({"server": label, **heat_soak(url(label), label, SOAK_SECONDS)})
                for k, w in enumerate(mine):
                    measure(label, w, 2 if k == 0 else 0, MODE, cmd)
            except Exception as e:
                failed[label] = {"error": repr(e)[:2000]}
                print(label, "failed:", repr(e)[:500])
            finally:
                stop_servers([proc])
else:
    MODE = next(iter(results.values()))["vllm"].get("mode", "sequential")
(OUT / "failed.json").write_text(json.dumps(failed, indent=1, default=str))
print("mode:", MODE, "| measured:", len(results), "| failed:", list(failed), "| soaks:", soaks)
"""

SUMMARY = """
# Per language: words per second, TTFT, reading speed, and Stage 4 against the stock model on the
# same prompts. Per run: throughput at each concurrency with the GPU clock. Per language: decode
# tokens per second, the check on the hardware (English should match between the two models).
import shutil

from zubaan.bench.runner import (
    bench_markdown,
    decode_token_markdown,
    decode_token_rows,
    summarize_results,
    throughput_markdown,
    throughput_rows,
)

with contextlib.suppress(ProcessLookupError):
    os.killpg(MONITOR_PROC.pid, signal.SIGTERM)
summary = summarize_results(results, list(SETUPS), [w.name for w in WORKLOADS], {k: None for k in SETUPS}, {"stage4": "stock"})
summary.update(vllm=VLLM_VERSION, gpu=gpu_name, concurrency=list(CONCURRENCY), failed=failed,
               mode=MODE, soaks=soaks, server_args=SERVER_ARGS,
               throughput=throughput_rows(results), decode_tokens=decode_token_rows(results))
(OUT / "bench_vllm_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str))
md_text = (bench_markdown(summary) + "\\n" + throughput_markdown(summary["throughput"])
           + "\\n" + decode_token_markdown(summary["decode_tokens"])
           + f"\\nMode: {MODE}. The T4 runs at its power cap; compare the two models at the same concurrency, "
           "with the SM clock in view. English decode tokens per second should match between the models.\\n")
(OUT / "bench_vllm_summary.md").write_text(md_text, encoding="utf-8")
print(md_text)
shutil.make_archive("/kaggle/working/bench_vllm", "zip", OUT)
print("download /kaggle/working/bench_vllm.zip from the Output tab")
"""


def build(commit: str) -> dict:
    cells = [
        md(
            """
# Stage 6, chunk 5: the stock and Stage 4 models on vLLM, several requests at once (second version)

The laptop benchmark sends one request at a time. A server usually has several in flight, and that is what vLLM is built for. This notebook serves both models on one T4 (float16, no drafter) and sends the same prompts with 1, 4 and 16 requests in flight:

| Workload | Prompts | Reply limit |
| --- | --- | --- |
| `chat_c1`, `chat_c4`, `chat_c16` | the 58 chat-check prompts with a reply language (39 Urdu, 19 English), languages interleaved | 256 tokens |
| `summarize_c1`, `summarize_c4`, `summarize_c16` | 20 Belebele passages in Urdu and the same 20 in English, to summarize | 192 tokens |

Greedy, thinking off. Recorded per run: **throughput** (all reply words / wall seconds), time to first token, words per second per request, decode tokens per second per language, and the GPU's SM clock.

What changed since the first run: both models are served at once and run each workload back to back in alternating order, after a 3-minute heat soak; prefix caching is off; the chat prompts alternate Urdu and English. The first run served the models one after the other, and the GPU's clock fell further during the longer stock run.

About 1 GPU hour. Settings before running:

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
        code(SERVER),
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
