# ruff: noqa: E501
"""Writes notebooks/20_distill_data.ipynb (Stage 5, chunk 4: the distillation data).

Run: python notebooks/make_20_notebook.py [COMMIT]   (COMMIT must be pushed to GitHub)

The Stage 4 model answers the user turn of every Stage 4 training conversation (9,854), in that
conversation's thinking mode, with greedy decoding and the chat check's token limits. One vLLM
server per T4 (the 1.7B model fits one card), the requests split between them by a hash of the
conversation id. The install, model-finding and vLLM install cells come from notebooks 03, 04 and
16, which ran on Kaggle; everything else calls zubaan.draft.replies.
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
md, code = n3.md, n3.code

CHECK_CODE = n3.CHECK_CODE.replace(
    "import zubaan.export.parity  # noqa: F401",
    "import zubaan.draft.replies  # noqa: F401  (chunk 4 is in this commit)",
)
assert "zubaan.draft.replies" in CHECK_CODE, "notebook 03's check cell changed"

CHECK_GPU = """
import os
import subprocess

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TQDM_DISABLE"] = "1"

# CHECK 2: two T4s. Each serves its own copy of the 1.7B model (about 3.4 GB in float16).
try:
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
except FileNotFoundError:
    raise SystemExit("No GPU in this session. Settings > Accelerator > GPU T4 x2, then run again.") from None
assert r.returncode == 0, "no GPU found: turn on a GPU accelerator in the notebook settings"
print(r.stdout)
gpus = [x for x in r.stdout.splitlines() if x.strip()]
assert len(gpus) == 2, f"found {len(gpus)} GPU(s); pick GPU T4 x2 in the notebook settings"
gpu_name, cap, _ = [x.strip() for x in gpus[0].split(",")]
assert float(cap) >= 7.0, f"{gpu_name} (compute capability {cap}) cannot run vLLM: pick GPU T4 x2"
print("OK: two GPUs,", gpu_name)
"""

SETTINGS = """
from pathlib import Path

OUT = Path("/kaggle/working/distill_data")
OUT.mkdir(parents=True, exist_ok=True)
LABEL = "stage4"          # the served name, and the "teacher" field of every record
MAX_MODEL_LEN = 4096      # the longest prompt (a grounded passage) plus 2,048 new tokens fits
WORKERS = 192             # requests in flight, over both servers
LIMIT = None              # a number answers only the first LIMIT conversations (a quick test)
"""

FIND_CONVERSATIONS = """
# The Stage 4 training conversations: the same dataset as notebook 14's input (conversations.jsonl
# from zubaan tune filter). Only the user turns are used; the teacher's answers are replaced.
from zubaan.tune.data import file_sha256, load_conversations

data_files = sorted(Path("/kaggle/input").rglob("conversations.jsonl"))
assert len(data_files) == 1, f"need exactly one conversations.jsonl (add the Stage 4 dataset), found {data_files}"
CONVERSATIONS = data_files[0]
CONV_SHA = file_sha256(CONVERSATIONS)
records = load_conversations(CONVERSATIONS)
print(CONVERSATIONS, len(records), "conversations, sha256", CONV_SHA[:12])
"""

JOBS = """
# One job per conversation, and the check of plan decision 7: no prompt is a near-copy of a
# chat-check prompt or shares 8 consecutive words with FLORES devtest (the measurement texts).
# The laptop ran the same check on the same file: 0 and 0, highest Jaccard 0.444.
from collections import Counter

from zubaan.draft.replies import eval_overlap, reply_jobs
from zubaan.io import read_lines
from zubaan.tune.curate import chat_check_turns

jobs = reply_jobs(records)
if LIMIT:
    jobs = jobs[:LIMIT]
print(len(jobs), "jobs:", dict(Counter(f"{j['lang']} {'think' if j['thinking'] else 'nothink'}" for j in jobs)))
overlap = eval_overlap(records, chat_check_turns(), read_lines("data/flores_urd.txt") + read_lines("data/flores_eng.txt"))
(OUT / "prompt_overlap.json").write_text(json.dumps(overlap, indent=1))
print({k: v if not isinstance(v, list) else len(v) for k, v in overlap.items()})
assert not overlap["near_chat_check"] and not overlap["near_flores"], "prompts near the measurement texts"
"""

SERVERS = """
# One vLLM server per T4: float16, no reasoning parser (replies keep their raw <think> block),
# no drafter. vLLM's default of reading generation_config.json does not matter: every request
# sets temperature 0 (greedy).
import contextlib
import signal
import time
import urllib.request

from zubaan.draft.speed import vllm_command

PORTS = (8000, 8001)


def gpu_used_mb():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return [int(x) for x in out.split()]


def server_up(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10) as r:
            return LABEL in r.read().decode()
    except Exception:
        return False


def stop_servers(procs):
    # The whole process group: vLLM's engine process can outlive the main one and keep the GPU.
    for proc in procs:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
    for _ in range(60):
        time.sleep(5)
        if all(p.poll() is not None for p in procs) and max(gpu_used_mb()) < 1000:
            break
    print("stopped; GPU memory in use (MB):", gpu_used_mb())


procs = []
for gpu, port in enumerate(PORTS):
    cmd = vllm_command(str(MODEL_DIR), LABEL, None, MAX_MODEL_LEN, 0.9, port)
    print(" ".join(cmd))
    env = dict(os.environ, PATH="/tmp/vllm-env/bin:" + os.environ["PATH"], CUDA_VISIBLE_DEVICES=str(gpu))
    with open(OUT / f"vllm_gpu{gpu}.log", "w") as log_file:  # the server keeps its own handle
        procs.append(subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env, start_new_session=True))
for _ in range(120):  # up to 20 minutes: load, CUDA graph capture
    time.sleep(10)
    if all(server_up(p) for p in PORTS) or any(p.poll() is not None for p in procs):
        break
if not all(server_up(p) for p in PORTS):
    for gpu in range(len(PORTS)):
        print(f"--- vllm_gpu{gpu}.log ---")
        print((OUT / f"vllm_gpu{gpu}.log").read_text(errors="replace")[-3000:])
    stop_servers(procs)
    raise RuntimeError("a vLLM server did not start: see the logs above")
print("both servers up; GPU memory in use (MB):", gpu_used_mb())
"""

GENERATE = """
# Every reply is written to replies.partial.jsonl as it arrives, so a stopped session still shows
# how far it got. Progress every 500 replies, with tokens per second over both servers.
import threading

from zubaan.draft.replies import generate_replies
from zubaan.tune.client import ChatClient

clients = [ChatClient(f"http://127.0.0.1:{p}", LABEL) for p in PORTS]
lock = threading.Lock()
progress = {"n": 0, "tokens": 0, "t0": time.perf_counter()}
partial = (OUT / "replies.partial.jsonl").open("w", encoding="utf-8")


def save(rec):
    with lock:
        partial.write(json.dumps(rec, ensure_ascii=False) + "\\n")
        partial.flush()
        progress["n"] += 1
        progress["tokens"] += rec["completion_tokens"] or 0
        if progress["n"] % 500 == 0:
            secs = time.perf_counter() - progress["t0"]
            left = secs / progress["n"] * (len(jobs) - progress["n"])
            print(f"{progress['n']}/{len(jobs)} replies, {progress['tokens'] / secs:.0f} tokens/s, {secs / 60:.0f} min, about {left / 60:.0f} min left")


try:
    out = generate_replies(clients, jobs, LABEL, workers=WORKERS, on_record=save)
finally:
    partial.close()
    stop_servers(procs)
gen_seconds = round(time.perf_counter() - progress["t0"], 1)
print(f"{gen_seconds / 60:.1f} minutes, {progress['tokens']} new tokens")
"""

REPORT = """
# replies.jsonl: the kept records (failed requests dropped), in the Stage 4 conversation format.
# summary.json: counts per language, format and thinking mode, the settings and the versions.
import shutil
import statistics

from zubaan.draft.replies import (
    MAX_TOKENS_NO_THINK,
    MAX_TOKENS_THINK,
    kept_replies,
    summarize_replies,
)

kept = kept_replies(out)
with (OUT / "replies.jsonl").open("w", encoding="utf-8", newline="\\n") as f:
    for r in kept:
        f.write(json.dumps(r, ensure_ascii=False) + "\\n")
(OUT / "replies.partial.jsonl").unlink()
summary = {
    "commit": COMMIT,
    "target": str(MODEL_DIR),
    "label": LABEL,
    "conversations": {"file": CONVERSATIONS.name, "sha256": CONV_SHA, "n": len(records)},
    "jobs": len(jobs),
    "kept": len(kept),
    "decoding": "greedy",
    "max_tokens_think": MAX_TOKENS_THINK,
    "max_tokens_no_think": MAX_TOKENS_NO_THINK,
    "max_model_len": MAX_MODEL_LEN,
    "workers": WORKERS,
    "servers": len(PORTS),
    "vllm": VLLM_VERSION,
    "gpu": gpu_name,
    "seconds": gen_seconds,
    "new_tokens": progress["tokens"],
    "prompt_tokens_median": statistics.median(r["prompt_tokens"] for r in kept if r.get("prompt_tokens")),
    "groups": summarize_replies(out),
}
(OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
for key, g in summary["groups"].items():
    print(key.ljust(28), {k: g[k] for k in ("n", "failed_requests", "answered", "hit_limit", "loops", "completion_tokens", "completion_tokens_median")})
print(len(kept), "replies kept of", len(jobs))
shutil.make_archive("/kaggle/working/distill_data", "zip", OUT)
print("download /kaggle/working/distill_data.zip from the Output tab; keep this version's output saved")
"""


def build(commit: str) -> dict:
    cells = [
        md(
            """
# Stage 5, chunk 4: the distillation data

The drafter learns to predict what the target writes, so its training text is the target's own output. The **Stage 4 model answers the user turn of every Stage 4 training conversation** (9,854: Urdu 4,000 without thinking and 3,854 with, English 1,000 and 1,000), in that conversation's thinking mode, with **greedy decoding** and the chat check's limits (2,048 new tokens with thinking, 768 without). Loops and replies cut at the limit are kept, because the target really writes them; failed requests are dropped and counted. Decisions: `docs/decisions.md`, "chunk 4".

About 1 hour. Settings before running:

- Accelerator: **GPU T4 x2** (one server per GPU). Internet: **on**. No secret.
- Inputs (**Add Input**): the output of `14_tune_sft` (the Stage 4 model, `tuned/model/`) and the **dataset with `conversations.jsonl`** that notebook 14 used.
- Run with **Save Version > Save & Run All (Commit)**. Send back `distill_data.zip` (Output tab) and keep this version's output saved: the distillation notebook takes it as input.
"""
        ),
        code(n3.INSTALL.format(commit=commit)),
        code(CHECK_CODE),
        code(CHECK_GPU),
        code(SETTINGS),
        md("## 1. The Stage 4 model, the conversations and the jobs"),
        code(n16.FIND_MODEL),
        code(FIND_CONVERSATIONS),
        code("!zubaan data flores --out data"),
        code(JOBS),
        md("## 2. vLLM (isolated environment), one server per T4"),
        code(n4.INSTALL_VLLM),
        code(SERVERS),
        md("## 3. The replies"),
        code(GENERATE),
        md("## 4. Counts and the zip"),
        code(REPORT),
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
    out = HERE / "20_distill_data.ipynb"
    nb = build(commit)
    for i, cell in enumerate(nb["cells"]):
        cell["id"] = f"cell-{i}"
    out.write_text(
        json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"wrote {out} pinned to commit {commit}")


if __name__ == "__main__":
    main()
