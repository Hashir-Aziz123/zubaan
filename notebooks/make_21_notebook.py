# ruff: noqa: E501
"""Writes notebooks/21_distill.ipynb (Stage 5, chunk 6: distillation, smoke and main run).

Run: python notebooks/make_21_notebook.py [COMMIT [HUB_REPO [LOSS GRAD_CHECKPOINT [EPOCHS]]]]
(COMMIT must be pushed to GitHub.) Giving HUB_REPO also sets MODE = "main".

The continued-pretraining drafter (notebook 19) learns the Stage 4 model's next-token distribution
on the Stage 4 model's own replies (notebook 20), with ``zubaan draft distill``: the drafter trains
on the first T4, the frozen target runs on the second.

Two modes, one session each:

* ``smoke``: the drafter measured on the held-out replies before any distillation; a memory trial
  (gradient checkpointing off, else on); then the three losses (fkl, tvd, ce) for the same few
  steps from the same start, compared on held-out Urdu acceptance with a rule fixed beforehand;
  and the main run's length from the measured speed. Send back ``distill_smoke_results.zip``.
* ``main``: the chosen loss for the planned length, Hub checkpoints (resumes), merge, the drafter
  gate, and acceptance of the distilled drafter on FLORES and the chat-check replies, next to
  notebook 19's untrained and continued-pretraining drafters. Send back
  ``distilled_results.zip`` and keep the output saved (chunk 7 evaluates the merged drafter).

Install and check cells come from ``adapt_cells`` (notebooks 05 to 07), the Stage 4 model finder
from notebook 16 and the chat-reply finder from notebook 19. Everything else calls zubaan.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import adapt_cells as c  # noqa: E402


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


n16, n19 = _load("make_16_notebook"), _load("make_19_notebook")
_only = n19._only

SETTINGS = """
# What to run. "smoke" first (about 1 hour), then "main" with the smoke run's choices below.
MODE = "smoke"
HUB_REPO = ""             # a PRIVATE Hub repo for the main run's checkpoints
LOSS = "fkl"              # main run: fkl | tvd | ce, from the smoke run
GRAD_CHECKPOINT = True    # main run: from the smoke run's memory trial
EPOCHS = 1.0              # main run: from the smoke run's projection (about 2 hours of training)
TRIM_LOOPS = False        # cut looping training replies (saves only about 15% of tokens: off)
SMOKE_STEPS = 25          # steps per loss in the smoke run
# Do not change any of the lines above between sessions of the same main run: a resumed run refuses a changed recipe.
import os
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # before torch starts
assert MODE in ("smoke", "main"), MODE
assert LOSS in ("fkl", "tvd", "ce"), LOSS
if MODE == "main":
    assert HUB_REPO, "set HUB_REPO: without it a crash or the 12-hour limit loses the run"
OUT_NAME = "distilled" if MODE == "main" else "distill_smoke"
WORK = Path("/kaggle/working")
(WORK / OUT_NAME).mkdir(parents=True, exist_ok=True)
"""

VERSION_CHECK = """
import zubaan.draft.distill

assert hasattr(zubaan.draft.distill, "loop_cut"), "the installed zubaan is older than this notebook"
"""

TWO_GPUS = """
gpus = [x for x in r.stdout.splitlines() if x.strip()]
assert len(gpus) == 2, f"found {len(gpus)} GPU(s): the drafter trains on one T4, the target runs on the other; pick GPU T4 x2"
print("OK: two GPUs")
"""

FIND_INPUTS = """
# The drafter of notebook 19 (drafter_cpt/model: role "drafter", trained in Stage 3's way), the
# Stage 4 model's replies of notebook 20 (replies.jsonl), and notebook 19's acceptance files
# (untrained and continued-pretraining drafters), so the final table has all three drafters.
import shutil

markers = sorted(Path("/kaggle/input").rglob("zubaan_extension.json"))
drafters = [m.parent for m in markers if (lambda meta: meta.get("role") == "drafter" and "stage3" in meta)(json.loads(m.read_text()))]
print("drafter folders:", [str(f) for f in drafters])
assert len(drafters) == 1, f"need exactly one trained drafter, found {len(drafters)}: add notebook 19's output (main run)"
DRAFTER_CPT = drafters[0]
replies = sorted(Path("/kaggle/input").rglob("replies.jsonl"))
assert len(replies) == 1, f"need exactly one replies.jsonl, found {replies}: add notebook 20's output"
REPLIES = replies[0]
print("drafter:", DRAFTER_CPT)
print("replies:", REPLIES, sum(1 for _ in REPLIES.open(encoding="utf-8")), "lines")
ACC = WORK / OUT_NAME / "acceptance"
ACC.mkdir(parents=True, exist_ok=True)
for name in ("flores_untrained.json", "chat_untrained.json", "flores_cpt.json", "chat_cpt.json"):
    found = sorted(Path("/kaggle/input").rglob(name))
    if found:
        shutil.copy2(found[0], ACC / name)
print("notebook 19 acceptance files:", sorted(p.name for p in ACC.glob("*.json")))
"""

CONFIG = """
# One YAML per run. Everything but the paths, the loss, checkpointing and the length is the
# chunk 5 recipe (configs/draft-distill.yaml): LoRA 64/128 plus the new rows at 2e-4, rows of
# 3,072 tokens, 8 rows per step, fp16, drafter on cuda:0, target on cuda:1.
import subprocess

import yaml

from zubaan.config import load_config


def write_config(name, loss, grad_checkpoint, epochs=1.0, hub=None):
    cfg = {
        "model_path": str(DRAFTER_CPT),
        "target_path": str(MODEL_DIR),
        "train_file": str(REPLIES),
        "max_len": 3072,
        "val_share": 0.02,
        "loss": loss,
        "loss_chunk": 256,
        "trim_loops": TRIM_LOOPS,
        "output_dir": str(WORK / OUT_NAME / name),
        "epochs": epochs,
        "micro_batch_size": 1,
        "grad_accum": 8,
        "lr_lora": 2.0e-4,
        "train_new_rows": True,
        "lr_new_rows": 2.0e-4,
        "precision": "fp16",
        "gradient_checkpointing": grad_checkpoint,
        "device": "cuda:0",
        "target_device": "cuda:1",
        "log_every": 5,
        "eval_every": 50,
        "checkpoint_every": 25,
        "hub_repo": hub,
        "merged_dtype": "float16",
    }
    path = WORK / OUT_NAME / f"{name}.yaml"
    path.write_text(yaml.safe_dump({"draft_distill": cfg}, sort_keys=False))
    load_config(path)  # validates
    return path


def run(args, log_name):
    \"\"\"Run a zubaan command, keep its whole output in a log file, print the tail.\"\"\"
    r = subprocess.run(["zubaan", *args], capture_output=True, text=True)
    log = WORK / OUT_NAME / f"{log_name}.log"
    log.write_text(r.stdout + "\\n--- stderr ---\\n" + r.stderr)
    print(r.stdout[-3000:])
    if r.returncode:
        print(r.stderr[-3000:])
    return r
"""

BASELINE = """
# The continued-pretraining drafter on the held-out replies, before any distillation: the start
# of the eval curve. Also checks target_agree (the target's own top token is the reply's next
# token, which should be near 1) before any GPU time goes into training.
r = run(["draft", "distill", "--config", str(write_config("baseline", "fkl", True)), "--eval-only"], "baseline")
assert r.returncode == 0, "the baseline failed: see the log above"
baseline = json.loads((WORK / OUT_NAME / "baseline" / "eval_only.json").read_text())["eval"]
for g, m in baseline.items():
    print(f"{g:12} alpha {m['alpha']:.4f} top1 {m['top1']:.4f} target_agree {m['target_agree']:.4f} n={m['positions']}")
assert baseline["all"]["target_agree"] > 0.9, "the target's forward pass disagrees with its own replies: stop and check"
"""

MEMORY = """
# Memory trial: 4 steps with gradient checkpointing off (faster); if that runs out of memory, the
# losses run with it on.
r = run(["draft", "distill", "--config", str(write_config("trial_ckpt_off", "fkl", False)), "--steps", "4"], "trial_ckpt_off")
oom = r.returncode != 0 and "out of memory" in (r.stdout + r.stderr).lower()
assert r.returncode == 0 or oom, "the trial failed for a reason other than memory: see the log above"
CKPT = oom
print("gradient checkpointing for the loss runs:", "ON (off ran out of memory)" if CKPT else "OFF (it fits)")
"""

LOSSES = """
# The three losses, each SMOKE_STEPS steps from the same drafter, data order and seed, then an
# evaluation on the held-out replies (the run's last step always evaluates).
smoke = {}
for loss in ("fkl", "tvd", "ce"):
    r = run(["draft", "distill", "--config", str(write_config(f"loss_{loss}", loss, CKPT)), "--steps", str(SMOKE_STEPS)], f"loss_{loss}")
    assert r.returncode == 0, f"the {loss} run failed: see the log above"
    summary = json.loads((WORK / OUT_NAME / f"loss_{loss}" / "distill_summary.json").read_text())
    log = [json.loads(x) for x in (WORK / OUT_NAME / f"loss_{loss}" / "train_log.jsonl").read_text().splitlines()]
    steps = [x for x in log if "step_seconds" in x]
    smoke[loss] = {"eval": summary["evals"][-1]["eval"], "total_steps": summary["total_steps"], "log": steps}
    print(loss, "done")
"""

CHOICE = """
# The rule, fixed before this run (docs/decisions.md, chunk 6): the loss with the highest held-out
# Urdu top1 (the drafter's top token is the target's: what greedy speculative decoding accepts),
# pooled over the Urdu groups by positions; within 0.005, the higher Urdu alpha; within 0.005
# again, fkl. Then the main run's length: one epoch if it fits 2.0 hours of training, otherwise
# the share of an epoch that does.
import statistics


def pooled(ev, lang, metric):
    groups = [g for g in ev if g.startswith(lang)]
    n = sum(ev[g]["positions"] for g in groups)
    return sum(ev[g][metric] * ev[g]["positions"] for g in groups) / n


rows = {"baseline": {"urd_top1": pooled(baseline, "urd", "top1"), "urd_alpha": pooled(baseline, "urd", "alpha"),
                     "eng_top1": pooled(baseline, "eng", "top1"), "eval": baseline}}
for loss, s in smoke.items():
    ev = s["eval"]
    rows[loss] = {"urd_top1": pooled(ev, "urd", "top1"), "urd_alpha": pooled(ev, "urd", "alpha"),
                  "eng_top1": pooled(ev, "eng", "top1"), "eval": ev,
                  "step_seconds": statistics.median(x["step_seconds"] for x in (s["log"][1:] or s["log"])),
                  "gpu_mem_gb": max(x.get("gpu_mem_gb", 0) for x in s["log"]),
                  "target_gpu_mem_gb": max(x.get("target_gpu_mem_gb", 0) for x in s["log"])}
for name, x in rows.items():
    print(f"{name:9} Urdu top1 {x['urd_top1']:.4f} alpha {x['urd_alpha']:.4f} | English top1 {x['eng_top1']:.4f} | "
          f"target_agree {x['eval']['all']['target_agree']:.4f} | {x.get('step_seconds', 0):.1f} s/step")

top = max(rows[k]["urd_top1"] for k in ("fkl", "tvd", "ce"))
near = [k for k in ("fkl", "tvd", "ce") if top - rows[k]["urd_top1"] <= 0.005]
top_alpha = max(rows[k]["urd_alpha"] for k in near)
near = [k for k in near if top_alpha - rows[k]["urd_alpha"] <= 0.005]
best = "fkl" if "fkl" in near else max(near, key=lambda k: rows[k]["urd_alpha"])
step_s = rows[best]["step_seconds"]
epoch_steps = smoke[best]["total_steps"]
hours_per_epoch = epoch_steps * step_s / 3600
epochs = 1.0 if hours_per_epoch <= 2.0 else int(2.0 / hours_per_epoch * 100) / 100
choice = {"loss": best, "grad_checkpoint": CKPT, "epochs": epochs, "steps_per_epoch": epoch_steps,
          "step_seconds": step_s, "hours_per_epoch": round(hours_per_epoch, 2),
          "training_hours": round(hours_per_epoch * epochs, 2), "rows": {k: {kk: v for kk, v in x.items() if kk != "eval"} for k, x in rows.items()}}
(WORK / OUT_NAME / "smoke_choice.json").write_text(json.dumps({**choice, "evals": {k: x["eval"] for k, x in rows.items()}}, indent=1))
print(json.dumps({k: v for k, v in choice.items() if k != "rows"}, indent=1))
print(f"For the main run set: LOSS = {best!r}, GRAD_CHECKPOINT = {CKPT}, EPOCHS = {epochs}")
"""

MAIN = """
# The main run. It resumes from the Hub if a checkpoint exists (same settings required).
cfg_path = write_config("run", LOSS, GRAD_CHECKPOINT, EPOCHS, HUB_REPO)
!zubaan draft distill --config {cfg_path}
summary = json.loads((WORK / OUT_NAME / "run" / "distill_summary.json").read_text())
assert summary["finished"], f"stopped at step {summary['final_step']} of {summary['total_steps']}: run the notebook again to resume"
print(json.dumps(summary["evals"][-1], indent=1))
"""

MERGE_AND_GATE = """
# Fold LoRA and the rows into the weights (logits checked, frozen rows checked, tokenizer files
# unchanged), saved in float16; then the drafter gate against the Stage 4 model.
!zubaan draft merge --config {cfg_path}
from zubaan.draft.build import check_drafter_matches_target

MERGED = WORK / OUT_NAME / "run" / "model"
gate = check_drafter_matches_target(MERGED, str(MODEL_DIR))
print(json.dumps(gate, indent=1))
assert gate["drafter_rows"] == gate["target_rows"] == gate["vocab_size"]
print("OK: the distilled drafter shares the target's vocabulary:", MERGED)
"""

ACCEPTANCE = """
# Teacher-forced acceptance against the Stage 4 model, exactly as notebook 19 measured the other
# two drafters: all 1,012 FLORES devtest sentences in Urdu and English, and the Stage 4 model's
# chat-check replies (reply tokens only), float16. One table with all three drafters.
import torch


def measure_acceptance(label, path):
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
    rows = []
    for label in [x for x in ("untrained", "cpt", "distilled") if (ACC / f"chat_{x}.json").exists()]:
        flores = json.loads((ACC / f"flores_{label}.json").read_text())
        for lang, x in flores["languages"].items():
            rows.append({"drafter": label, "text": "flores", "lang": lang, "thinking": None, "part": None, "replies": None,
                         "alpha": x["alpha"], "ci": [x["alpha_ci_low"], x["alpha_ci_high"]], "greedy_match": x["greedy_match"],
                         "positions": x["n_positions"]})
        chat = json.loads((ACC / f"chat_{label}.json").read_text())
        for x in chat["rows"]:
            best = max(x["greedy_draft"], key=lambda g: g["modelled_speedup"])
            rows.append({"drafter": label, "text": "chat", "lang": x["lang"], "thinking": x["thinking"], "part": x["part"],
                         "replies": x["replies"], "alpha": x["alpha"], "ci": [x["alpha_ci_low"], x["alpha_ci_high"]],
                         "greedy_match": x["greedy_match"], "positions": x["n_positions"],
                         "best_k": best["k"], "best_tokens_per_pass": best["tokens_per_pass"], "modelled_speedup": best["modelled_speedup"]})
    (ACC / "summary.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        if r["text"] == "chat" and r["replies"] != "no_loop":
            continue
        think = "" if r["thinking"] is None else ("think on " if r["thinking"] else "think off")
        print(f"{r['drafter']:9} {r['text']:6} {r['lang']} {think:9} {r['part'] or '':6} alpha {r['alpha']:.3f} "
              f"[{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] greedy {r['greedy_match']:.3f}  n={r['positions']}")
    return rows


measure_acceptance("distilled", MERGED)
acceptance_summary()
"""

PACK = """
# Everything to send back, without model weights or checkpoints.
import shutil

pack = WORK / f"{OUT_NAME}_results"
shutil.rmtree(pack, ignore_errors=True)
pack.mkdir()
src = WORK / OUT_NAME
for f in src.rglob("*"):
    if f.is_file() and f.suffix in (".json", ".jsonl", ".md", ".txt", ".yaml", ".log") and "checkpoints" not in f.parts and "model" not in f.parts:
        dst = pack / f.relative_to(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)
(pack / "run.json").write_text(json.dumps({"mode": MODE, "commit": COMMIT, "drafter": str(DRAFTER_CPT), "replies": str(REPLIES)}, indent=1))
shutil.make_archive(str(pack), "zip", pack)
print(sorted(str(p.relative_to(pack)) for p in pack.rglob("*") if p.is_file()))
print(f"download {pack.name}.zip from the Output tab")
"""


def build(commit: str) -> dict:
    cells = [
        c.md(
            """
# Stage 5, chunk 6: distil the Stage 4 model into the drafter

The drafter from notebook 19 learns to predict the Stage 4 model's next-token distribution on the Stage 4 model's own replies (notebook 20). The drafter trains on the first T4; the frozen target runs on the second. Design: `docs/decisions.md`, "chunk 5" and "chunk 6".

**Two modes, one session each** (set `MODE` in the first code cell):

1. `smoke` (about 1 hour): the drafter measured on held-out replies before distillation, a memory trial, and the three losses (fkl, tvd, ce) for 25 steps each from the same start, compared on held-out Urdu acceptance. **Send back `distill_smoke_results.zip`.** Claude then sets `LOSS`, `GRAD_CHECKPOINT` and `EPOCHS` for the main run.
2. `main` (about 2.5 hours): the chosen loss with checkpoints on your private Hub repo (resumes if the session ends), merge, the drafter gate, and acceptance of the distilled drafter. **Send back `distilled_results.zip`** and keep the output saved.

Settings before running:

- Accelerator: **GPU T4 x2**. Internet: **on**.
- Inputs (**Add Input > Notebooks**): the outputs of `14_tune_sft` (the Stage 4 model), `15_tune_eval` (its chat-check replies), `19_drafter_cpt` (the trained drafter, main run) and `20_distill_data` (the replies).
- Secret: **HF_TOKEN** (Add-ons > Secrets), needed in `main` mode. `HUB_REPO` must be private.
- Run with **Save Version > Save & Run All (Commit)**.
"""
        ),
        c.code(SETTINGS),
        c.code(c.INSTALL.format(commit=commit)),
        c.code(c.CHECK_CODE),
        c.code(VERSION_CHECK),
        c.code(c.CHECK_GPU + TWO_GPUS),
        c.code(c.SECRET),
        c.md("## 1. Inputs: the Stage 4 model, the drafter, the replies, the chat-check replies"),
        c.code(n16.FIND_MODEL),
        c.code(FIND_INPUTS),
        c.code(n19.FIND_CHAT),
        c.code("!zubaan data flores --out data"),
        c.code(CONFIG),
        c.md(
            "## 2. Smoke (MODE = smoke)\n\nThe baseline on held-out replies, the memory trial, the three losses, the choice and the main run's length."
        ),
        c.code(_only("smoke", BASELINE)),
        c.code(_only("smoke", MEMORY)),
        c.code(_only("smoke", LOSSES)),
        c.code(_only("smoke", CHOICE)),
        c.md(
            "## 3. Main run (MODE = main)\n\nIf the session ends, run the notebook again with the same settings: it resumes from the Hub."
        ),
        c.code(_only("main", c.HUB_PREFLIGHT)),
        c.code(_only("main", MAIN)),
        c.code(_only("main", MERGE_AND_GATE)),
        c.code(_only("main", ACCEPTANCE)),
        c.md("## 4. Results to send back"),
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
    first = next(cell for cell in nb["cells"] if cell["cell_type"] == "code")
    if len(sys.argv) > 2:  # a Hub repo means the main run
        first["source"] = [
            ln.replace('HUB_REPO = ""', f'HUB_REPO = "{sys.argv[2]}"').replace(
                'MODE = "smoke"', 'MODE = "main"'
            )
            for ln in first["source"]
        ]
    if len(sys.argv) > 4:  # loss and checkpointing from the smoke run
        first["source"] = [
            ln.replace('LOSS = "fkl" ', f'LOSS = "{sys.argv[3]}" ').replace(
                "GRAD_CHECKPOINT = True ", f"GRAD_CHECKPOINT = {sys.argv[4]} "
            )
            for ln in first["source"]
        ]
    if len(sys.argv) > 5:  # epochs from the projection
        first["source"] = [
            ln.replace("EPOCHS = 1.0 ", f"EPOCHS = {float(sys.argv[5])} ") for ln in first["source"]
        ]
    for i, cell in enumerate(nb["cells"]):
        cell["id"] = f"cell-{i}"
    out = HERE / "21_distill.ipynb"
    out.write_text(
        json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"wrote {out} pinned to commit {commit}")


if __name__ == "__main__":
    main()
