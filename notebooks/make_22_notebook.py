# ruff: noqa: E501
"""Writes notebooks/22_draft_vllm_eval.ipynb (Stage 5, chunk 7: the trained drafters on vLLM).

Run: python notebooks/make_22_notebook.py [COMMIT]   (COMMIT must be pushed to GitHub)

Serves the Stage 4 model on one T4 with each trained drafter (notebook 19's continued-pretraining
drafter and notebook 21's distilled one) and with n-gram lookup, plus the stock pair, and records
tokens per target pass from vLLM's counters and the share of replies identical to the same target
without a drafter. Words per second are kept with the GPU clock of each run, but no vLLM speedup is
claimed: the T4's power cap throttles plain decoding (notebook 18), so llama.cpp on the laptop
carries the speed claims.

The install, GPU check, model finder, vLLM install, server and monitor cells come from notebooks
03, 04, 16, 17 and 18, which ran on Kaggle. Everything else calls zubaan.draft.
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
    "import zubaan.draft.suite  # noqa: F401  (chunk 7 is in this commit)\n"
    "import zubaan.draft.evaluate  # noqa: F401",
)
assert "zubaan.draft.suite" in CHECK_CODE, "notebook 03's check cell changed"

SETTINGS = """
from pathlib import Path

OUT = Path("/kaggle/working/draft_vllm")
OUT.mkdir(parents=True, exist_ok=True)
STOCK_TARGET, STOCK_DRAFT = "Qwen/Qwen3-1.7B", "Qwen/Qwen3-0.6B"
MAX_MODEL_LEN = 4096
MAX_TOKENS = 256   # reply limit per prompt, thinking off (as notebook 17 and the laptop suite)
K = 3              # tokens proposed per step (as notebook 17 and the laptop suite)
K_LONG = 5         # one extra run of the distilled drafter with longer drafts
"""

FIND_DRAFTERS = """
# The two trained drafters. Notebook 19's has role "drafter" and a "stage3" entry; notebook 21's
# distilled one also has a "stage5_distill" entry. Both must pass the drafter gate against the
# Stage 4 folder. A T4 has no bfloat16, so a drafter saved in another dtype gets a float16 copy.
import shutil

from zubaan.draft.build import check_drafter_matches_target

metas = {m.parent: json.loads(m.read_text()) for m in sorted(Path("/kaggle/input").rglob("zubaan_extension.json"))}
cpt = [p for p, m in metas.items() if m.get("role") == "drafter" and "stage3" in m and "stage5_distill" not in m]
dist = [p for p, m in metas.items() if m.get("role") == "drafter" and "stage5_distill" in m]
assert len(cpt) == 1, f"need exactly one continued-pretraining drafter, found {cpt}: add notebook 19's output (main run)"
assert len(dist) == 1, f"need exactly one distilled drafter, found {dist}: add notebook 21's output (main run)"
DRAFTERS = {"cpt": cpt[0], "distilled": dist[0]}
GATES, DTYPES = {}, {}
for name, folder in list(DRAFTERS.items()):
    GATES[name] = check_drafter_matches_target(folder, str(MODEL_DIR))  # raises if it cannot draft
    assert GATES[name]["drafter_rows"] == GATES[name]["target_rows"] == GATES[name]["vocab_size"]
    config = json.loads((folder / "config.json").read_text())
    DTYPES[name] = config.get("dtype") or config.get("torch_dtype")
    if DTYPES[name] != "float16":
        import torch
        from transformers import AutoModelForCausalLM

        copy = Path(f"/tmp/drafter_{name}")
        shutil.copytree(folder, copy, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.safetensors"))
        AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float16).save_pretrained(copy)
        DRAFTERS[name] = copy
    print(f"{name}: {DRAFTERS[name]} (saved as {DTYPES[name]}), gate {json.dumps(GATES[name])}")
print("OK: both drafters share the target's vocabulary")
"""

SETUPS = """
# Label -> (target, --speculative-config or None). BASELINE_OF names the same target without a
# drafter, for the identical-reply check and words per second.
NGRAM = {"method": "ngram", "num_speculative_tokens": K, "prompt_lookup_max": 4, "prompt_lookup_min": 2}


def draft(model, k=K):
    return {"method": "draft_model", "model": str(model), "num_speculative_tokens": k}


SETUPS = {
    "stage4_none": (str(MODEL_DIR), None),
    "stage4_cpt": (str(MODEL_DIR), draft(DRAFTERS["cpt"])),
    "stage4_distilled": (str(MODEL_DIR), draft(DRAFTERS["distilled"])),
    "stage4_distilled_k5": (str(MODEL_DIR), draft(DRAFTERS["distilled"], K_LONG)),
    "stage4_ngram": (str(MODEL_DIR), NGRAM),
    "stock_none": (STOCK_TARGET, None),
    "stock_draft": (STOCK_TARGET, draft(STOCK_DRAFT)),
}
BASELINE_OF = {label: None if spec is None else label.split("_")[0] + "_none" for label, (_, spec) in SETUPS.items()}
print(json.dumps(BASELINE_OF, indent=1))
"""

RUN = """
# The 58 chat-check prompts that have a reply language (39 Urdu, 19 English), greedy, thinking off,
# one request at a time. Finished setups are skipped on a rerun. About 5 to 8 minutes per setup.
from zubaan.config import DraftSpeedConfig
from zubaan.draft.speed import gpu_window, parse_gpu_log, rate_profile, run_speed


def gpu_samples():
    path = OUT / "gpu.csv"
    return parse_gpu_log(path.read_text(), GPU_FIELDS) if path.exists() else []


results, failed = {}, {}
for label, (target, spec) in SETUPS.items():
    out_file = OUT / f"speed_{label}.json"
    if out_file.exists():
        results[label] = json.loads(out_file.read_text(encoding="utf-8"))
        print(label, "already done")
        continue
    cmd = vllm_command(target, label, spec, MAX_MODEL_LEN)
    proc, tail = start_server(cmd, label, OUT / f"vllm_{label}.log")
    if proc is None:
        failed[label] = {"speculative": spec, "log_tail": tail}
        continue
    try:
        t1 = time.time()
        cfg = DraftSpeedConfig(label=label, server_url="http://127.0.0.1:8000", model=label, max_tokens=MAX_TOKENS, output=out_file)
        res = run_speed(cfg, log=lambda s: None)
        res["vllm"] = {"version": VLLM_VERSION, "command": cmd[1:], "speculative": spec, "gpu": gpu_name}
        res["rate_profile"] = rate_profile(res["records"])
        res["gpu_window"] = gpu_window(gpu_samples(), t1, time.time())
        out_file.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        results[label] = res
        s = res["summary"]
        print(f"{label}: Urdu {s['urd']['words_per_second']:.2f} words/s, English {s['eng']['words_per_second']:.2f}, "
              f"SM clock median {(res['gpu_window'].get('clocks_sm') or {}).get('median')}, counters {res['spec_counters']}")
    except Exception as e:
        failed[label] = {"speculative": spec, "error": repr(e)[:2000]}
        print(label, "failed:", repr(e)[:500])
    finally:
        stop_server(proc)
(OUT / "failed.json").write_text(json.dumps(failed, indent=1, default=str))
print("measured:", list(results), "| failed:", list(failed))
"""

SUMMARY = """
# Rows in the laptop suite's format (zubaan draft evaluate reads them for the lossless share),
# plus tokens per target pass from vLLM's counters and each run's GPU clock.
import contextlib
import shutil

from zubaan.draft.speed import tokens_per_pass, urdu_english_ratio
from zubaan.draft.suite import suite_rows

with contextlib.suppress(ProcessLookupError):
    os.killpg(MONITOR_PROC.pid, signal.SIGTERM)
baselines = {k: v for k, v in BASELINE_OF.items() if v is None or v in results}
rows = suite_rows(results, baselines, 2000)
for r in rows:
    r["tokens_per_pass"] = tokens_per_pass(results[r["setup"]], r["lang"])
    r["clocks_sm_median"] = ((results[r["setup"]].get("gpu_window") or {}).get("clocks_sm") or {}).get("median")
summary = {"vllm": VLLM_VERSION, "gpu": gpu_name, "k": K, "k_long": K_LONG, "max_tokens": MAX_TOKENS,
           "gates": GATES, "drafter_dtypes": DTYPES, "rows": rows,
           "urdu_english_ratio": urdu_english_ratio(results), "failed": failed}
(OUT / "vllm_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str))


def f(x, d=3):
    return "" if x is None else f"{x:.{d}f}"


lines = ["| Setup | Language | Tokens per pass | Identical to no drafter | Words/s | SM clock MHz |",
         "| --- | --- | ---: | ---: | ---: | ---: |"]
for r in rows:
    lines.append(f"| {r['setup']} | {r['lang']} | {f(r['tokens_per_pass'])} | {r['identical'] or ''} "
                 f"| {f(r['words_per_second'], 2)} | {f(r['clocks_sm_median'], 0)} |")
md_text = "\\n".join(lines) + "\\n\\nWords per second on a power-capped T4 depend on the clock each run got; no vLLM speedup is claimed.\\n"
(OUT / "vllm_summary.md").write_text(md_text, encoding="utf-8")
print(md_text)
shutil.make_archive("/kaggle/working/draft_vllm", "zip", OUT)
print("download /kaggle/working/draft_vllm.zip from the Output tab")
"""


def build(commit: str) -> dict:
    cells = [
        md(
            """
# Stage 5, chunk 7: the trained drafters on vLLM

The Stage 4 model on one T4 with each drafter, and the stock pair for reference:

| Setup | Target | Drafter |
| --- | --- | --- |
| `stage4_none` | Stage 4 model | none |
| `stage4_cpt` | Stage 4 model | notebook 19's drafter (continued pretraining), k 3 |
| `stage4_distilled` | Stage 4 model | notebook 21's distilled drafter, k 3 |
| `stage4_distilled_k5` | Stage 4 model | the distilled drafter, k 5 |
| `stage4_ngram` | Stage 4 model | n-gram, n 2 to 4, k 3 |
| `stock_none` | Qwen3-1.7B | none |
| `stock_draft` | Qwen3-1.7B | Qwen3-0.6B, k 3 |

Greedy, thinking off, one request at a time, the 58 chat-check prompts that have a reply language (39 Urdu, 19 English), at most 256 new tokens. Recorded per setup and language: **tokens per target pass** (vLLM's counters), the **share of replies identical** to the same target without a drafter, and words per second with the GPU clock. The T4's power cap throttles plain decoding (notebook 18), so no vLLM speedup is claimed; the laptop's llama.cpp suite carries the speed claims.

About 1 to 1.5 GPU hours. Settings before running:

- Accelerator: **GPU T4 x2** (one is used). Internet: **on**. No secret.
- Inputs (**Add Input > Notebooks**): the outputs of `14_tune_sft` (main run, `tuned/model/`), `19_drafter_cpt` (main run, `drafter_cpt/model/`) and `21_distill` (main run, `distilled/run/model/`).
- Run with **Save Version > Save & Run All (Commit)**, then send back `draft_vllm.zip` (Output tab).

A setup that does not start is recorded in `failed.json` and the run goes on.
"""
        ),
        code(n3.INSTALL.format(commit=commit)),
        code(CHECK_CODE),
        code(n17.CHECK_GPU),
        code(SETTINGS),
        md("## 1. The Stage 4 model and the trained drafters"),
        code(n16.FIND_MODEL),
        code(FIND_DRAFTERS),
        md("## 2. vLLM (isolated environment) and the GPU monitor"),
        code(n4.INSTALL_VLLM),
        code(n17.SERVER),
        code(n18.MONITOR),
        md("## 3. Each setup"),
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
    out = HERE / "22_draft_vllm_eval.ipynb"
    nb = build(commit)
    for i, cell in enumerate(nb["cells"]):
        cell["id"] = f"cell-{i}"
    out.write_text(
        json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"wrote {out} pinned to commit {commit}")


if __name__ == "__main__":
    main()
