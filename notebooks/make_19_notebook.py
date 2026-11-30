# ruff: noqa: E501
"""Writes notebooks/19_drafter_cpt.ipynb (Stage 5, chunk 3: drafter continued pretraining).

Run: python notebooks/make_19_notebook.py [COMMIT [HUB_REPO [MICRO_BATCH GRAD_CHECKPOINT [PHASE_B]]]]
(COMMIT must be pushed to GitHub.) Giving HUB_REPO also sets MODE = "main".

The Stage 3 recipe (``zubaan adapt``: the 10,000 new rows first, then LoRA plus the new rows, Urdu
Wikipedia with 10% English) on the extended Qwen3-0.6B drafter, so it learns the new tokens. The
drafter is rebuilt in each session from Qwen3-0.6B against the Stage 4 model (``zubaan draft
build``, as notebook 17); its tokenizer.json is byte-identical to Stage 3's, so the token blocks are
the same as Stage 3's.

Two modes, one session each:

* ``smoke``: the fp16 five-step check, a speed trial of four memory settings, and the acceptance
  of the untrained drafter against the Stage 4 model (the baseline for success check 3). Send back
  ``drafter_smoke_results.zip``.
* ``main``: the full schedule with Hub checkpoints, merge, the drafter gate, and acceptance of the
  untrained and the trained drafter. Send back ``drafter_cpt_results.zip``; keep the notebook's
  output saved, because the merged drafter is the input of the distillation notebook.

Cells for installing, checking, data and training come from notebooks 05 to 07 (``adapt_cells``),
the model finder from notebook 16, the drafter build from notebook 17 and the GPU probe from
``draft_cells``.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import adapt_cells as c  # noqa: E402
import draft_cells as d  # noqa: E402


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


n16, n17 = _load("make_16_notebook"), _load("make_17_notebook")

SETTINGS = """
# What to run. "smoke" first (about 45 minutes), then "main" with the speed trial's winner below.
MODE = "smoke"
HUB_REPO = ""            # a PRIVATE Hub repo for the main run's checkpoints, e.g. "your-name/zubaan-drafter-ckpt"
MICRO_BATCH = 1          # from the smoke run's speed trial
GRAD_CHECKPOINT = False  # from the smoke run's speed trial
PHASE_A_STEPS = 100      # steps that train only the 10,000 new rows (Stage 3: 100)
PHASE_B_STEPS = 700      # steps that train LoRA plus the new rows (Stage 3: 700)
# Do not change any of the lines above between sessions of the same main run: a resumed run refuses a changed schedule.
import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # before torch starts
assert MODE in ("smoke", "main"), MODE
assert 32 % MICRO_BATCH == 0, "MICRO_BATCH must divide 32"
if MODE == "main":
    assert HUB_REPO, "set HUB_REPO: without it a crash or the 12-hour limit loses the run"
OUT_NAME = "drafter_cpt" if MODE == "main" else "drafter_smoke"
HUB = HUB_REPO if MODE == "main" else None   # the smoke run writes nothing to the Hub
STOCK_DRAFT = "Qwen/Qwen3-0.6B"
"""

VERSION_CHECK = """
import zubaan.draft.speed

assert hasattr(zubaan.draft.speed, "probe_gpu_limits"), "the installed zubaan is older than this notebook"
"""

FIND_CHAT = """
# The Stage 4 model's own chat-check replies (notebook 15's output, Add Input > Notebooks), for
# acceptance on chat text. Checked now, not after hours of training.
found = sorted(Path("/kaggle/input").rglob("chat_check_stage4.json"))
assert found, "chat_check_stage4.json not found: add the output of notebook 15 (15_tune_eval) as an input"
CHAT_FILE = found[0]
print("chat replies:", CHAT_FILE)
"""

DRAFTER_PATHS = """
import hashlib

WORK = Path("/kaggle/working")
DRAFTER = Path("/tmp/drafter/model")   # rebuilt in each session; the same weights every time
(WORK / OUT_NAME).mkdir(parents=True, exist_ok=True)
"""

DRAFTER_HASH = """
# The build is deterministic (mean initialization), so a resumed main run trains the same starting
# model. The hash is printed to make that checkable across sessions.
h = hashlib.sha256()
with open(DRAFTER / "model.safetensors", "rb") as f:
    for chunk in iter(lambda: f.read(1 << 24), b""):
        h.update(chunk)
DRAFTER_SHA = h.hexdigest()
tok_sha = hashlib.sha256((DRAFTER / "tokenizer.json").read_bytes()).hexdigest()
print("drafter weights sha256:", DRAFTER_SHA)
print("tokenizer.json sha256:", tok_sha)
# The Stage 3 extended tokenizer's hash (laptop, 2026-11-18): the same file means the same token blocks.
print("Stage 3 tokenizer.json: 0505647d8bb968337fb31d72698122f53c24ac48730f0d78bcc0e319fabd77c9")
"""

# The Stage 3 config cell, training the drafter instead of the target. The merged drafter is saved in
# float16, like notebook 17's stand-in: a T4 has no bfloat16.
CONFIG = c.CONFIG.replace('"model_path": str(MODEL_DIR)', '"model_path": str(DRAFTER)').replace(
    '"merged_dtype": "bfloat16"', '"merged_dtype": "float16"'
)
assert '"model_path": str(DRAFTER)' in CONFIG and '"merged_dtype": "float16"' in CONFIG, (
    "the shared config cell changed"
)

DATA_CHECK = c.DATA_CHECK.replace(
    "# The laptop run (2026-11-18) gave",
    "# The drafter's tokenizer.json is byte-identical to Stage 3's. The laptop run (2026-11-18) gave",
)

# The speed trial of notebook 06 (the same four settings), with its report in this run's folder.
# Smoke run of 2026-11-30: micro batch 1 without checkpointing was fastest (1,398 tokens/s, 8.7 GB);
# micro batch 2 without checkpointing ran out of memory (the logits over 161,669 tokens).
SPEED = c.SPEED.replace('print("In notebook 07 set', 'print("For the main run set').replace(
    "speed_report.json", "drafter_smoke/speed_report.json"
)
assert "For the main run set" in SPEED and "drafter_smoke/speed_report.json" in SPEED, (
    "notebook 06's speed cell changed"
)

PROJECTION = """
# Projected main run: (phase A + phase B) steps at the fastest setting that fits, plus about 25
# minutes for install, drafter build, data, merge and acceptance. The decision rule
# (docs/decisions.md, chunk 3): keep 100 + 700 steps if training fits in 2.75 hours; otherwise
# shorten phase B to fit.
speed = json.loads((WORK / "drafter_smoke/speed_report.json").read_text())
best = next(r for r in speed["results"] if r["name"] == speed["best"])
train_h = best["hours_per_100_steps"] * (PHASE_A_STEPS + PHASE_B_STEPS) / 100
fit_b = int((2.75 / best["hours_per_100_steps"]) * 100) - PHASE_A_STEPS
projection = {
    "best": best,
    "steps": PHASE_A_STEPS + PHASE_B_STEPS,
    "training_hours": round(train_h, 2),
    "session_hours": round(train_h + 25 / 60, 2),
    "phase_b_that_fits_2_75h": min(PHASE_B_STEPS, fit_b),
}
(WORK / "drafter_smoke/projection.json").write_text(json.dumps(projection, indent=1))
print(json.dumps(projection, indent=1))
"""

FREE_AFTER_TRAIN = """
# Hand the training memory back before the merge and the acceptance runs (separate processes).
import gc

import torch

for name in ("summary", "cfg"):
    globals().pop(name, None)
gc.collect()
torch.cuda.empty_cache()
print("GPU memory in use now (GB):", round(torch.cuda.memory_allocated() / 1e9, 2))
"""

MERGE_AND_GATE = """
# Fold LoRA and the trained rows into the weights (float32), save in float16 and verify the folder:
# English tokenizes as before, Urdu round-trips, the old rows are unchanged. Then the drafter gate
# against the Stage 4 model: the same tokenizer and the same embedding rows, or it cannot draft.
!zubaan adapt merge --config adapt.yaml
from zubaan.draft.build import check_drafter_matches_target

MERGED = WORK / OUT_NAME / "model"
gate = check_drafter_matches_target(MERGED, str(MODEL_DIR))
print(json.dumps(gate, indent=1))
assert gate["drafter_rows"] == gate["target_rows"] == gate["vocab_size"]
print("OK: the trained drafter shares the target's vocabulary:", MERGED)
"""

ACCEPTANCE = """
# Teacher-forced acceptance against the Stage 4 model (same tokenizer, so per-token acceptance is
# comparable between these drafters): all 1,012 FLORES devtest sentences in Urdu and English, and
# the Stage 4 model's own chat-check replies (reply tokens only). float16 on the second T4. The
# untrained drafter is measured now, before training, so a problem here costs minutes, not hours;
# the trained drafter is measured after the merge.
import subprocess

import torch

ACC = WORK / OUT_NAME / "acceptance"
ACC.mkdir(parents=True, exist_ok=True)


def measure_acceptance(label, path):
    \"\"\"FLORES and chat acceptance of one drafter against the Stage 4 model, as JSON in ACC.\"\"\"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="1" if torch.cuda.device_count() > 1 else "0")
    for kind, extra in (
        ("flores", ["-c", "data/flores_urd.txt", "-r", "data/flores_eng.txt", "--max-texts", "1012"]),
        ("chat", ["--chat", str(CHAT_FILE)]),
    ):
        out = ACC / f"{kind}_{label}.json"
        cmd = ["zubaan", "audit", "acceptance", "-d", str(path), "-t", str(MODEL_DIR), *extra,
               "--dtype", "float16", "--device", "cuda", "--out", str(out)]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        print(r.stdout[-4000:])
        assert r.returncode == 0, r.stderr[-4000:]


def acceptance_summary():
    \"\"\"One row per drafter, text and language (chat: also thinking, part, replies); saved, printed.\"\"\"
    rows = []
    for label in [x for x in ("untrained", "cpt") if (ACC / f"chat_{x}.json").exists()]:
        flores = json.loads((ACC / f"flores_{label}.json").read_text())
        for lang, x in flores["languages"].items():
            rows.append({"drafter": label, "text": "flores", "lang": lang, "thinking": None, "part": None,
                         "alpha": x["alpha"], "ci": [x["alpha_ci_low"], x["alpha_ci_high"]], "positions": x["n_positions"]})
        chat = json.loads((ACC / f"chat_{label}.json").read_text())
        for x in chat["rows"]:
            rows.append({"drafter": label, "text": "chat", "lang": x["lang"], "thinking": x["thinking"], "part": x["part"],
                         "replies": x["replies"], "alpha": x["alpha"], "ci": [x["alpha_ci_low"], x["alpha_ci_high"]],
                         "positions": x["n_positions"],
                         "best_tokens_per_pass": max(g["tokens_per_pass"] for g in x["greedy_draft"])})
    (ACC / "summary.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        think = "" if r["thinking"] is None else ("think on " if r["thinking"] else "think off")
        print(f"{r['drafter']:9} {r['text']:6} {r['lang']} {think:9} {r['part'] or '':6} {r.get('replies', ''):9} "
              f"alpha {r['alpha']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]  n={r['positions']}")
    return rows


measure_acceptance("untrained", DRAFTER)
acceptance_summary()
"""

ACCEPTANCE_AFTER = """
measure_acceptance("cpt", MERGED)
acceptance_summary()
"""

PACK = """
# Everything to send back, without model weights or token blocks.
import shutil

pack = WORK / f"{OUT_NAME}_results"
shutil.rmtree(pack, ignore_errors=True)
pack.mkdir()
src = WORK / OUT_NAME
for f in src.rglob("*"):
    if f.is_file() and f.suffix in (".json", ".jsonl", ".md", ".txt") and "checkpoints" not in f.parts and "model" not in f.parts:
        dst = pack / f.relative_to(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)
for name in ("gpu_probe.json", "adapt.yaml", "draft.yaml"):
    for f in (WORK / name, Path(name)):
        if f.exists():
            shutil.copy2(f, pack / name)
            break
(pack / "drafter.json").write_text(json.dumps({"drafter_sha256": DRAFTER_SHA, "mode": MODE, "commit": COMMIT}, indent=1))
shutil.make_archive(str(pack), "zip", pack)
print(sorted(str(p.relative_to(pack)) for p in pack.rglob("*") if p.is_file()))
print(f"download {pack.name}.zip from the Output tab")
"""


def _only(mode: str, text: str) -> str:
    """Wrap a cell so it runs only in one mode."""
    body = "\n".join("    " + ln if ln.strip() else ln for ln in text.strip().splitlines())
    return f"if MODE == {mode!r}:\n{body}"


def build(commit: str) -> dict:
    cells = [
        c.md(
            """
# Stage 5, chunk 3: teach the drafter its new Urdu tokens

The drafter is Qwen3-0.6B with the Stage 4 model's 10,000 Urdu tokens; their rows are only initialized, so it drafts almost nothing useful in Urdu (1.12 tokens per pass in notebook 17). This notebook gives it the Stage 3 training: first only the new rows, then LoRA plus the new rows, on Urdu Wikipedia with 10% English. Then it measures acceptance against the Stage 4 model, before and after.

**Two modes, one session each** (set `MODE` in the first code cell):

1. `smoke` (about 45 minutes): a five-step fp16 check, a speed trial of four memory settings, and the untrained drafter's acceptance. **Send back `drafter_smoke_results.zip`.** Claude then sets `MICRO_BATCH`, `GRAD_CHECKPOINT` and the step counts for the main run.
2. `main` (about 3 hours, depending on the speed trial): the full schedule with checkpoints on your private Hub repo (resumes if the session ends), merge, the drafter gate, and acceptance of both drafters. **Send back `drafter_cpt_results.zip`** and keep this notebook's output saved: the next notebook starts from the merged drafter.

Settings before running:

- Accelerator: **GPU T4 x2** (training uses the first, acceptance the second). Internet: **on**.
- Inputs (**Add Input > Notebooks**): the output of `14_tune_sft` (the Stage 4 model) and the output of `15_tune_eval` (its chat-check replies).
- Secret: **HF_TOKEN** (Add-ons > Secrets), needed in `main` mode. `HUB_REPO` must be private.
- Run with **Save Version > Save & Run All (Commit)**.
"""
        ),
        c.code(SETTINGS),
        c.code(c.INSTALL.format(commit=commit)),
        c.code(c.CHECK_CODE),
        c.code(VERSION_CHECK),
        c.code(c.CHECK_GPU),
        c.md(
            "## GPU probe\n\nRecords the power limits and whether this machine allows raising the power limit or locking the clock (notebook 18 found the power cap throttling vLLM). Every change is reset."
        ),
        c.code(d.GPU_PROBE),
        c.code(c.SECRET),
        c.md("## 1. The Stage 4 model, its chat replies, and the drafter"),
        c.code(n16.FIND_MODEL),
        c.code(FIND_CHAT),
        c.code(DRAFTER_PATHS),
        c.code("!zubaan data flores --out data"),
        c.code(n17.BUILD),
        c.code(DRAFTER_HASH),
        c.md("## 2. Configuration"),
        c.code(CONFIG),
        c.md(
            "## 3. Data\n\nThe Stage 3 preparation (about 10 minutes). Training lines that overlap FLORES or Belebele are dropped and counted."
        ),
        c.code(c.DATA),
        c.code(DATA_CHECK),
        c.md(
            "## 4. Acceptance of the untrained drafter\n\nThe baseline, measured before any training."
        ),
        c.code(ACCEPTANCE),
        c.md("## 5. Smoke: fp16 check and speed trial (MODE = smoke)"),
        c.code(_only("smoke", c.CHECK_TRAIN)),
        c.code(_only("smoke", c.FREE_GPU)),
        c.code(_only("smoke", SPEED)),
        c.code(_only("smoke", PROJECTION)),
        c.md(
            "## 6. Main run (MODE = main)\n\nIf the session ends, run the notebook again with the same settings: it resumes from the Hub."
        ),
        c.code(_only("main", c.HUB_PREFLIGHT)),
        c.code(_only("main", c.MAIN)),
        c.code(_only("main", FREE_AFTER_TRAIN)),
        c.code(_only("main", MERGE_AND_GATE)),
        c.code(_only("main", ACCEPTANCE_AFTER)),
        c.md("## 7. Results to send back"),
        c.code(PACK),
        c.code(c.CLEANUP),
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
    nb = build(commit)
    first = nb["cells"][1]
    if len(sys.argv) > 2:  # the user's private Hub repo
        first["source"] = [
            ln.replace('HUB_REPO = ""', f'HUB_REPO = "{sys.argv[2]}"').replace(
                'MODE = "smoke"', 'MODE = "main"'
            )
            for ln in first["source"]
        ]
    if len(sys.argv) > 4:  # the speed trial's winner
        first["source"] = [
            ln.replace("MICRO_BATCH = 1 ", f"MICRO_BATCH = {int(sys.argv[3])} ").replace(
                "GRAD_CHECKPOINT = False", f"GRAD_CHECKPOINT = {sys.argv[4] == 'True'}"
            )
            for ln in first["source"]
        ]
    if len(sys.argv) > 5:  # phase B steps from the step rule
        first["source"] = [
            ln.replace("PHASE_B_STEPS = 700 ", f"PHASE_B_STEPS = {int(sys.argv[5])} ")
            for ln in first["source"]
        ]
    for i, cell in enumerate(nb["cells"]):
        cell["id"] = f"cell-{i}"
    out = HERE / "19_drafter_cpt.ipynb"
    out.write_text(
        json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"wrote {out} pinned to commit {commit}")


if __name__ == "__main__":
    main()
