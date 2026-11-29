# ruff: noqa: E501
"""Writes notebooks/18_vllm_baseline_check.ipynb (Stage 5, chunk 0: the vLLM baseline).

Run: python notebooks/make_18_notebook.py [COMMIT]   (COMMIT must be pushed to GitHub)

Notebook 17 showed vLLM 0.34 running our drafters, but its servers without a drafter decoded about
3.4x slower per token than the same target with an n-gram drafter that drafted almost nothing, and
took a different fp16 path (docs/decisions.md, "chunk 0: vLLM half"). This notebook looks for the
cause and then measures a valid baseline:

1. Diagnosis: the Stage 4 target without a drafter, served in several variants, one setting
   changed at a time, on 16 prompts each, with a GPU monitor (clocks, temperature, power, throttle
   reasons, CPU load) running throughout. The n-gram server is the fast control; the default server
   runs first and again last, to tell a setting from drift.
2. If a variant decodes at least 0.8x as fast as the control, all six setups of notebook 17 are
   measured again on the 58 prompts with that variant's settings, so the speedups are valid.

Cells for installing, finding the model, building the drafter and running vLLM come from
notebooks 03, 04, 16 and 17.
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


n3, n4, n16, n17 = (
    _load("make_03_notebook"),
    _load("make_04_notebook"),
    _load("make_16_notebook"),
    _load("make_17_notebook"),
)
md, code = n3.md, n3.code

CHECK_CODE = n17.CHECK_CODE
assert "zubaan.draft.speed" in CHECK_CODE, "notebook 17's check cell changed"

SETTINGS = """
from pathlib import Path

import zubaan.draft.speed

assert hasattr(zubaan.draft.speed, "diagnosis_markdown"), "the installed zubaan is older than this notebook"
OUT = Path("/kaggle/working/vllm_baseline")
OUT.mkdir(parents=True, exist_ok=True)
STOCK_TARGET, STOCK_DRAFT = "Qwen/Qwen3-1.7B", "Qwen/Qwen3-0.6B"
DRAFTER = Path("/tmp/drafter/model")
MAX_MODEL_LEN = 4096
MAX_TOKENS = 256      # as notebook 17
K = 3                 # as notebook 17
DIAG_PER_LANG = 8     # diagnosis: the first 8 Urdu and 8 English prompts per variant
FIXED_SHARE = 0.8     # a variant counts as fixed at >= 0.8x the n-gram control's English rate
"""

SERVER = n17.SERVER.replace(
    "def start_server(cmd, served, log):", "def start_server(cmd, served, log, extra_env=None):"
).replace("env=ENV,", "env=dict(ENV, **(extra_env or {})),")
assert "extra_env or {}" in SERVER and "log, extra_env=None" in SERVER, (
    "notebook 17's server cell changed"
)

MONITOR = """
# A GPU and CPU monitor for the whole run: every 2 seconds, GPU 0's SM clock, its maximum,
# temperature, power, utilization, the active clock-slowdown reasons (a hex mask), and the
# 1-minute CPU load. Written to gpu.csv as "epoch, values...".
GPU_QUERY = None
for reasons in ("clocks_event_reasons.active", "clocks_throttle_reasons.active"):
    q = f"clocks.sm,clocks.max.sm,temperature.gpu,power.draw,utilization.gpu,{reasons}"
    r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits", "-i", "0"], capture_output=True, text=True)
    if r.returncode == 0 and r.stdout.strip() and "Field" not in r.stdout:
        GPU_QUERY = q
        print("monitor fields:", q, "->", r.stdout.strip())
        break
assert GPU_QUERY, "nvidia-smi did not accept the monitor query"
GPU_FIELDS = ("clocks_sm", "clocks_max_sm", "temperature", "power", "utilization", "throttle", "load1")
script = (
    'while true; do echo "$(date +%s.%N), '
    f'$(nvidia-smi --query-gpu={GPU_QUERY} --format=csv,noheader,nounits -i 0), '
    '$(cut -d" " -f1 /proc/loadavg)"; sleep 2; done'
)
with open(OUT / "gpu.csv", "a") as monitor_out:
    MONITOR_PROC = subprocess.Popen(["bash", "-c", script], stdout=monitor_out, stderr=subprocess.DEVNULL, start_new_session=True)
print("CPUs:", os.cpu_count(), "|", Path("/proc/meminfo").read_text().splitlines()[0])
print(subprocess.run(["nvidia-smi", "-q", "-d", "CLOCK,PERFORMANCE,POWER,TEMPERATURE", "-i", "0"], capture_output=True, text=True).stdout[:4000])
"""

VARIANTS = """
# The Stage 4 target without a drafter, one setting changed at a time (only settings this vLLM
# has), plus the fast n-gram control, the stock target, and the default again at the end.
HELP = subprocess.run(["/tmp/vllm-env/bin/vllm", "serve", "--help=all"], capture_output=True, text=True, env=ENV).stdout
if len(HELP) < 2000:
    HELP += subprocess.run(["/tmp/vllm-env/bin/vllm", "serve", "--help"], capture_output=True, text=True, env=ENV).stdout
(OUT / "vllm_serve_help.txt").write_text(HELP)


def has(flag):
    return flag in HELP


def variant(target=None, flags=(), env=None, spec=None):
    return {"target": target or str(MODEL_DIR), "flags": list(flags), "env": env or {}, "spec": spec}


VARIANTS = {"default": variant()}
skipped = []
optional = {
    "generation_config_vllm": ("--generation-config", ["--generation-config", "vllm"]),
    "no_async_scheduling": ("--no-async-scheduling", ["--no-async-scheduling"]),
    "no_prefix_caching": ("--no-enable-prefix-caching", ["--no-enable-prefix-caching"]),
    "enforce_eager": ("--enforce-eager", ["--enforce-eager"]),
}
for name, (flag, flags) in optional.items():
    if has(flag):
        VARIANTS[name] = variant(flags=flags)
    else:
        skipped.append(name)
if has("--attention-backend"):
    VARIANTS["flex_attention"] = variant(flags=["--attention-backend", "FLEX_ATTENTION"])
else:
    VARIANTS["flex_attention"] = variant(env={"VLLM_ATTENTION_BACKEND": "FLEX_ATTENTION"})
VARIANTS["ngram_control"] = variant(spec=NGRAM)
VARIANTS["stock_default"] = variant(target=STOCK_TARGET)
VARIANTS["default_again"] = variant()
print("variants:", list(VARIANTS))
print("not in this vLLM, skipped:", skipped)
"""

DIAGNOSE = """
# About 3 to 6 minutes per variant (start, 16 prompts, stop). Finished variants are skipped on a
# rerun.
import statistics

from zubaan.config import DraftSpeedConfig
from zubaan.draft.speed import (
    diagnosis_markdown,
    gpu_window,
    parse_gpu_log,
    rate_profile,
    run_speed,
)


def gpu_samples():
    path = OUT / "gpu.csv"
    return parse_gpu_log(path.read_text(), GPU_FIELDS) if path.exists() else []


diag_file = OUT / "diagnosis.json"
diag = json.loads(diag_file.read_text()) if diag_file.exists() else {}
for name, v in VARIANTS.items():
    if name in diag:
        print(name, "already done")
        continue
    cmd = vllm_command(v["target"], name, v["spec"], MAX_MODEL_LEN) + v["flags"]
    entry = {**v, "command": cmd[1:]}
    t0 = time.time()
    proc, tail = start_server(cmd, name, OUT / f"vllm_{name}.log", v["env"])
    if proc is None:
        entry.update(started=False, measured=False, log_tail=tail)
    else:
        t1 = time.time()
        try:
            cfg = DraftSpeedConfig(label=name, server_url="http://127.0.0.1:8000", model=name, per_lang=DIAG_PER_LANG, max_tokens=MAX_TOKENS, output=OUT / f"diag_{name}.json")
            res = run_speed(cfg, log=lambda s: None)
            t2 = time.time()
            recs = res["records"]
            entry.update(
                started=True, measured=True, startup_s=round(t1 - t0, 1), start=t1, end=t2,
                profile=rate_profile(recs), profile_eng=rate_profile([r for r in recs if r["lang"] == "eng"]),
                ttft_median=statistics.median(r["ttft_s"] for r in recs),
                words_per_second={lang: res["summary"][lang]["words_per_second"] for lang in ("urd", "eng")},
                spec_counters=res["spec_counters"], gpu=gpu_window(gpu_samples(), t1, t2),
            )
        except Exception as e:
            entry.update(started=True, measured=False, error=repr(e)[:2000])
        finally:
            stop_server(proc)
    diag[name] = entry
    diag_file.write_text(json.dumps(diag, indent=1, default=str))
    print(name, json.dumps({k: entry.get(k) for k in ("measured", "profile", "profile_eng", "ttft_median")}, default=str))
print(diagnosis_markdown(diag))
"""

CHOOSE = """
# The fastest Stage 4 variant without a drafter, against the n-gram control's English rate (the
# control drafts almost nothing in English, so its rate is about one full target pass per token).
ok = {k: v for k, v in diag.items() if v.get("measured")}
control = ((ok.get("ngram_control") or {}).get("profile_eng") or {}).get("median")
candidates = {
    k: v["profile"]["median"]
    for k, v in ok.items()
    if v["spec"] is None and v["target"] == str(MODEL_DIR) and v["profile"]["median"]
}
assert candidates, "no Stage 4 variant without a drafter was measured"
best = max(candidates, key=candidates.get)
FIXED = bool(control) and candidates[best] >= FIXED_SHARE * control
CHOSEN = {"variant": best, "rate": candidates[best], "control_eng_rate": control, "fixed": FIXED,
          "flags": VARIANTS[best]["flags"], "env": VARIANTS[best]["env"], "rates": candidates}
(OUT / "chosen.json").write_text(json.dumps(CHOSEN, indent=1))
print(json.dumps(CHOSEN, indent=1))
print("FIXED: the full run uses", best if FIXED else "-", "" if FIXED else "| NOT FIXED: no variant reached the control's speed, so the full run is skipped")
"""

FULL = """
# Only if a variant fixed the baseline: the six setups of notebook 17 on all 58 prompts, every
# server with the chosen variant's settings, so the speedups compare like with like.
from zubaan.draft.speed import rows_markdown, setup_rows, urdu_english_ratio

FULL_DIR = OUT / "full"
FULL_DIR.mkdir(exist_ok=True)
results = {}
if FIXED:
    for label, (target, specs) in SETUPS.items():
        out_file = FULL_DIR / f"speed_{label}.json"
        if out_file.exists():
            results[label] = json.loads(out_file.read_text(encoding="utf-8"))
            print(label, "already done")
            continue
        cmd = vllm_command(target, label, specs[0], MAX_MODEL_LEN) + CHOSEN["flags"]
        proc, tail = start_server(cmd, label, FULL_DIR / f"vllm_{label}.log", CHOSEN["env"])
        if proc is None:
            print(label, "did not start")
            continue
        try:
            t1 = time.time()
            cfg = DraftSpeedConfig(label=label, server_url="http://127.0.0.1:8000", model=label, max_tokens=MAX_TOKENS, output=out_file)
            res = run_speed(cfg, log=lambda s: None)
            res["vllm"] = {"version": VLLM_VERSION, "command": cmd[1:], "env": CHOSEN["env"], "gpu": gpu_name}
            res["rate_profile"] = rate_profile(res["records"])
            res["gpu_window"] = gpu_window(gpu_samples(), t1, time.time())
            out_file.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
            results[label] = res
            print(label, json.dumps(res["rate_profile"]))
        except Exception as e:
            print(label, "failed:", repr(e)[:500])
        finally:
            stop_server(proc)
    if results:
        rows = setup_rows(results, BASELINE_OF)
        full_md = rows_markdown(rows, urdu_english_ratio(results))
        (FULL_DIR / "full_summary.md").write_text(full_md, encoding="utf-8")
        (FULL_DIR / "full_summary.json").write_text(json.dumps({"chosen": CHOSEN, "rows": rows}, indent=1, default=str))
        print(full_md)
"""

SUMMARY = """
import shutil

with contextlib.suppress(ProcessLookupError):
    os.killpg(MONITOR_PROC.pid, signal.SIGTERM)
(OUT / "diagnosis.md").write_text(diagnosis_markdown(diag), encoding="utf-8")
print(diagnosis_markdown(diag))
print("chosen:", json.dumps(CHOSEN))
shutil.make_archive("/kaggle/working/vllm_baseline", "zip", OUT)
print("download /kaggle/working/vllm_baseline.zip from the Output tab")
"""


def build(commit: str) -> dict:
    cells = [
        md(
            """
# Stage 5, chunk 0: why was vLLM's baseline slow?

In notebook 17, vLLM servers **without** a drafter decoded about 16 tokens per second, while the same target with an n-gram drafter that drafted almost nothing ran at about 55, and the stock server slowed from about 52 to 15 within 90 seconds. So no speedup from notebook 17 is used. This notebook:

1. **Diagnoses** the Stage 4 target without a drafter in several variants, one setting changed at a time (`--generation-config vllm`, async scheduling off, prefix caching off, eager mode, the other attention backend), with the n-gram server as the fast control, the stock target, and the default server first and again last. 16 prompts each, with a GPU monitor (clocks, temperature, power, slowdown reasons, CPU load) running throughout.
2. **Measures again**, if one variant reaches at least 0.8x the control's speed, all six setups of notebook 17 on the 58 prompts with that variant's settings.

About 1.5 to 2 hours (vLLM install about 10 minutes, the drafter about 5, diagnosis about 45, the full run about 40; the full run is skipped if nothing fixes the baseline). Settings before running:

- Accelerator: **GPU T4 x2** (one is used). Internet: **on**. No secret.
- Input (**Add Input > Notebooks**): the output of `14_tune_sft` (the main run, with `tuned/model/`).
- Run with **Save Version > Save & Run All (Commit)**, then send back `vllm_baseline.zip` (Output tab).
"""
        ),
        code(n3.INSTALL.format(commit=commit)),
        code(CHECK_CODE),
        code(n17.CHECK_GPU),
        code(SETTINGS),
        md("## 1. The Stage 4 model and the stand-in drafter"),
        code(n16.FIND_MODEL),
        code("!zubaan data flores --out data"),
        code(n17.BUILD),
        md("## 2. vLLM (isolated environment) and the GPU monitor"),
        code(n4.INSTALL_VLLM),
        code(SERVER),
        code(MONITOR),
        code(n17.SETUPS),
        md("## 3. Diagnosis: one setting at a time"),
        code(VARIANTS),
        code(DIAGNOSE),
        md("## 4. A valid baseline, if a variant fixed it"),
        code(CHOOSE),
        code(FULL),
        md("## 5. Summary"),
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
    out = HERE / "18_vllm_baseline_check.ipynb"
    nb = build(commit)
    for i, cell in enumerate(nb["cells"]):
        cell["id"] = f"cell-{i}"
    out.write_text(
        json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"wrote {out} pinned to commit {commit}")


if __name__ == "__main__":
    main()
