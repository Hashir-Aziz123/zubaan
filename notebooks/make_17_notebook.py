# ruff: noqa: E501
"""Writes notebooks/17_draft_runtime_trial.ipynb (Stage 5, chunk 0: runtime trial on vLLM).

Run: python notebooks/make_17_notebook.py [COMMIT]   (COMMIT must be pushed to GitHub)

Checks that vLLM runs speculative decoding with a separate draft model and with n-gram lookup on
the extended vocabulary, using the untrained extended Qwen3-0.6B as a stand-in drafter, and
measures the stock pair (Qwen3-0.6B drafting for Qwen3-1.7B) as the baseline, in words per second,
Urdu and English. The llama.cpp half of the trial runs on the laptop (no GPU needed).

The install, model-finding and vLLM install cells come from notebooks 03, 04 and 16, which ran on
Kaggle. Everything else calls zubaan.draft.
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
    "import zubaan.draft.build  # noqa: F401  (chunk 1 is in this commit)\n"
    "import zubaan.draft.speed  # noqa: F401",
)
assert "zubaan.draft.speed" in CHECK_CODE, "notebook 03's check cell changed"

CHECK_GPU = """
import os
import subprocess

# Quiet progress bars: they can overwhelm the notebook front end.
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TQDM_DISABLE"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

# CHECK 2: a T4 (vLLM needs compute capability 7.0 or more, so a P100 cannot run it). One GPU
# serves every setup, so the speeds are comparable; the second T4 stays idle.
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
gpu_name, cap, mem = [x.strip() for x in r.stdout.splitlines()[0].split(",")]
assert float(cap) >= 7.0, f"{gpu_name} (compute capability {cap}) cannot run vLLM: pick GPU T4 x2"
print("OK:", gpu_name)
"""

SETTINGS = """
from pathlib import Path

OUT = Path("/kaggle/working/draft_trial")
OUT.mkdir(parents=True, exist_ok=True)
STOCK_TARGET, STOCK_DRAFT = "Qwen/Qwen3-1.7B", "Qwen/Qwen3-0.6B"
DRAFTER = Path("/tmp/drafter/model")  # the stand-in drafter, rebuilt here (not saved as output)
MAX_MODEL_LEN = 4096
MAX_TOKENS = 256   # reply limit per prompt, thinking off
K = 3              # tokens proposed per step (llama.cpp's default draft length)
"""

BUILD = """
# Chunk 1's drafter, rebuilt against the real Stage 4 folder, so the gate also compares embedding
# rows. Saved in float16: a T4 has no bfloat16, and vLLM may load the draft in its own dtype.
import yaml

from zubaan.draft.build import check_drafter_matches_target

build = {
    "drafter_base": STOCK_DRAFT,
    "target": str(MODEL_DIR),
    "output_dir": str(DRAFTER),
    "init_method": "mean",
    "model_dtype": "float16",
    "eval_urdu": "data/flores_urd.txt",
    "eval_english": "data/flores_eng.txt",
}
Path("draft.yaml").write_text(yaml.safe_dump({"draft_build": build}, sort_keys=False))
!zubaan draft build --config draft.yaml
GATE = check_drafter_matches_target(DRAFTER, str(MODEL_DIR))  # raises if the drafter cannot draft
print(json.dumps(GATE, indent=1))
assert GATE["drafter_rows"] == GATE["target_rows"] == GATE["vocab_size"]
print("OK: the stand-in drafter shares the target's vocabulary")
"""

SERVER = """
import contextlib
import signal
import time
import urllib.request

from zubaan.draft.speed import vllm_command

ENV = dict(os.environ, PATH="/tmp/vllm-env/bin:" + os.environ["PATH"], CUDA_VISIBLE_DEVICES="0")


def gpu_used_mb():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return [int(x) for x in out.split()]


def start_server(cmd, served, log):
    \"\"\"Start vLLM; return the process, or None and the log tail if it does not come up.\"\"\"
    print(" ".join(cmd))
    with open(log, "w") as log_file:  # the server keeps its own copy of the handle
        proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=ENV, start_new_session=True)
    for _ in range(120):  # up to 20 minutes: download, load, CUDA graph capture
        time.sleep(10)
        if proc.poll() is not None:
            break
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=10) as r:
                if served in r.read().decode():
                    print("server up:", served)
                    return proc, None
        except Exception:
            pass
    stop_server(proc)
    tail = log.read_text(errors="replace")[-3000:]
    print(tail)
    return None, tail


def stop_server(proc):
    # The whole process group, even if the main process already exited: vLLM's engine process
    # can outlive it and keep the GPU memory.
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    for _ in range(60):
        time.sleep(5)
        if proc.poll() is not None and gpu_used_mb()[0] < 1000:
            break
    print("stopped; GPU memory in use (MB):", gpu_used_mb())
"""

SETUPS = """
# Each setup is a target plus a list of --speculative-config values to try in order (None = no
# drafter). The first that starts is measured; every attempt is recorded. The draft-model entry is
# tried first with an explicit method, then with vLLM choosing the method from the model.
NGRAM = {"method": "ngram", "num_speculative_tokens": K, "prompt_lookup_max": 4, "prompt_lookup_min": 2}


def draft_specs(model):
    return [
        {"method": "draft_model", "model": model, "num_speculative_tokens": K},
        {"model": model, "num_speculative_tokens": K},
    ]


SETUPS = {
    "stock": (STOCK_TARGET, [None]),
    "stock_draft": (STOCK_TARGET, draft_specs(STOCK_DRAFT)),
    "stock_ngram": (STOCK_TARGET, [NGRAM]),
    "stage4": (str(MODEL_DIR), [None]),
    "stage4_draft": (str(MODEL_DIR), draft_specs(str(DRAFTER))),
    "stage4_ngram": (str(MODEL_DIR), [NGRAM]),
}
BASELINE_OF = {label: label.split("_")[0] for label in SETUPS}
print(json.dumps({k: [t, s] for k, (t, s) in SETUPS.items()}, indent=1, default=str)[:3000])
"""

RUN = """
# The 58 chat-check prompts that have a reply language (39 Urdu, 19 English), greedy, thinking off,
# one request at a time. Finished setups are skipped on a rerun. About 5 to 8 minutes per setup.
from zubaan.config import DraftSpeedConfig
from zubaan.draft.speed import run_speed

attempts_file = OUT / "attempts.json"
attempts = json.loads(attempts_file.read_text()) if attempts_file.exists() else {}
results = {}
for label, (target, specs) in SETUPS.items():
    out_file = OUT / f"speed_{label}.json"
    if out_file.exists():
        results[label] = json.loads(out_file.read_text(encoding="utf-8"))
        print(label, "already done")
        continue
    attempts[label] = []
    for spec in specs:
        cmd = vllm_command(target, label, spec, MAX_MODEL_LEN)
        proc, tail = start_server(cmd, label, OUT / f"vllm_{label}_{len(attempts[label])}.log")
        if proc is None:
            attempts[label].append({"speculative": spec, "started": False, "log_tail": tail})
            continue
        try:
            cfg = DraftSpeedConfig(label=label, server_url="http://127.0.0.1:8000", model=label, max_tokens=MAX_TOKENS, output=out_file)
            res = run_speed(cfg, log=lambda s: None)
            res["vllm"] = {"version": VLLM_VERSION, "command": cmd[1:], "speculative": spec, "gpu": gpu_name}
            out_file.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
            results[label] = res
            attempts[label].append({"speculative": spec, "started": True, "measured": True})
        except Exception as e:
            attempts[label].append({"speculative": spec, "started": True, "measured": False, "error": repr(e)[:2000]})
            print(label, "failed:", repr(e)[:500])
        finally:
            stop_server(proc)
        break
    attempts_file.write_text(json.dumps(attempts, indent=1, default=str))
    if label in results:
        s = results[label]["summary"]
        print(f"{label}: Urdu {s['urd']['words_per_second']:.2f} words/s, English {s['eng']['words_per_second']:.2f} words/s, counters {results[label]['spec_counters']}")
    else:
        print(label, "NOT MEASURED:", attempts[label])
"""

SUMMARY = """
import shutil

from zubaan.draft.speed import rows_markdown, setup_rows, urdu_english_ratio

rows = setup_rows(results, BASELINE_OF)
ratios = urdu_english_ratio(results)
md_text = rows_markdown(rows, ratios)
runtime = {
    label: {"measured": label in results, "attempts": attempts.get(label, [])}
    for label in SETUPS
}
summary = {"vllm": VLLM_VERSION, "gpu": gpu_name, "k": K, "max_tokens": MAX_TOKENS, "gate": GATE,
           "rows": rows, "urdu_english_ratio": ratios, "runtime": runtime}
(OUT / "trial_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str))
(OUT / "trial_summary.md").write_text(md_text, encoding="utf-8")
print(md_text)
for label, r in runtime.items():
    print(f"{label:14s} {'measured' if r['measured'] else 'NOT measured'} after {len(r['attempts'])} attempt(s)")
for label in results:
    if BASELINE_OF[label] != label and BASELINE_OF[label] in results:
        drafted = any(v for v in (results[label]["spec_counters"] or {}).values())
        print(f"{label}: vLLM spec_decode counters {'present' if drafted else 'MISSING: was a drafter used?'}")
shutil.make_archive("/kaggle/working/draft_trial", "zip", OUT)
print("download /kaggle/working/draft_trial.zip from the Output tab")
"""


def build(commit: str) -> dict:
    cells = [
        md(
            """
# Stage 5, chunk 0: runtime trial (vLLM)

Before any drafter is trained, this checks that **vLLM runs speculative decoding on the extended vocabulary**, with a separate draft model and with n-gram lookup, and measures **today's stock setup** as the baseline:

| Setup | Target | Drafter |
| --- | --- | --- |
| `stock` | Qwen3-1.7B | none |
| `stock_draft` | Qwen3-1.7B | Qwen3-0.6B |
| `stock_ngram` | Qwen3-1.7B | n-gram (prompt lookup) |
| `stage4` | Stage 4 model | none |
| `stage4_draft` | Stage 4 model | the untrained extended Qwen3-0.6B (stand-in) |
| `stage4_ngram` | Stage 4 model | n-gram |

All on one T4, greedy, thinking off, one request at a time, the 58 chat-check prompts that have a reply language (39 Urdu, 19 English), at most 256 new tokens. Speed is **words per second**; speedup is against the same target without a drafter; "identical" is the lossless check (greedy output with a drafter equals output without). The stand-in drafter is untrained, so its speed says nothing about Stage 5's result: it only shows that the setup runs.

About 1 hour. Settings before running:

- Accelerator: **GPU T4 x2** (one is used). Internet: **on**. No secret.
- Input (**Add Input > Notebooks**): the output of `14_tune_sft` (the main run, with `tuned/model/`).
- Run with **Save Version > Save & Run All (Commit)**, then send back `draft_trial.zip` (Output tab).

A setup that does not start is recorded with its log and the run goes on: that is a finding, not a failure of the notebook.
"""
        ),
        code(n3.INSTALL.format(commit=commit)),
        code(CHECK_CODE),
        code(CHECK_GPU),
        code(SETTINGS),
        md("## 1. The Stage 4 model and the stand-in drafter"),
        code(n16.FIND_MODEL),
        code("!zubaan data flores --out data"),
        code(BUILD),
        md("## 2. vLLM (isolated environment)"),
        code(n4.INSTALL_VLLM),
        code(SERVER),
        md("## 3. Speed of each setup"),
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
    out = HERE / "17_draft_runtime_trial.ipynb"
    nb = build(commit)
    for i, cell in enumerate(nb["cells"]):
        cell["id"] = f"cell-{i}"
    out.write_text(
        json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"wrote {out} pinned to commit {commit}")


if __name__ == "__main__":
    main()
