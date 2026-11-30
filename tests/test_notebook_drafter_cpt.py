"""Notebook 19 (drafter continued pretraining): structure, config, and the projection, acceptance
and packing cells against fake files and a fake ``zubaan audit acceptance``."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from zubaan.config import load_config

NB_DIR = Path(__file__).parent.parent / "notebooks"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, NB_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(NB_DIR))
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def nb19():
    return _load("make_19_notebook").build("abc1234")


@pytest.fixture(scope="module")
def nb7():
    return _load("make_07_notebook").build("abc1234")


def code_cells(nb):
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _cell(nb, marker):
    return next(c for c in code_cells(nb) if marker in c)


def _unwrap(cell):
    """The body of an ``if MODE == ...:`` cell, dedented."""
    lines = cell.splitlines()
    assert lines[0].startswith("if MODE == ")
    return "\n".join(ln[4:] for ln in lines[1:])


def test_cells_compile_pin_the_commit_and_probe_the_gpu(nb19):
    cells = code_cells(nb19)
    assert any('COMMIT = "abc1234"' in c for c in cells)
    assert any("pip uninstall -y -q torchao" in c for c in cells)
    assert any("probe_gpu_limits(gpu=g, lock_mhz=585)" in c for c in cells)
    assert any('hasattr(zubaan.draft.speed, "probe_gpu_limits")' in c for c in cells)
    for i, src in enumerate(cells):
        py = "\n".join(re.sub(r"^(\s*)!.*", r"\1pass", line) for line in src.splitlines())
        compile(py, f"cell {i}", "exec")


def test_settings_need_a_hub_repo_only_for_the_main_run(nb19):
    settings = code_cells(nb19)[0]
    env: dict = {}
    exec(settings, env)
    assert env["MODE"] == "smoke" and env["HUB"] is None and env["OUT_NAME"] == "drafter_smoke"
    with pytest.raises(AssertionError, match="HUB_REPO"):
        exec(settings.replace('MODE = "smoke"', 'MODE = "main"'), {})
    env = {}
    exec(
        settings.replace('MODE = "smoke"', 'MODE = "main"').replace(
            'HUB_REPO = ""', 'HUB_REPO = "a/b"'
        ),
        env,
    )
    assert env["HUB"] == "a/b" and env["OUT_NAME"] == "drafter_cpt"


def _config(nb, tmp_path, monkeypatch, **extra):
    cell = _cell(nb, 'Path("adapt.yaml").write_text')
    monkeypatch.chdir(tmp_path)
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    env = {
        "MODEL_DIR": Path("/kaggle/input/stage4"),
        "DRAFTER": Path("/tmp/drafter/model"),
        "MICRO_BATCH": 1,
        "GRAD_CHECKPOINT": False,
        "PHASE_A_STEPS": 100,
        "PHASE_B_STEPS": 700,
        "OUT_NAME": "drafter_cpt",
        "HUB": "me/drafter",
        **extra,
    }
    exec(compile(cell.replace('Path("/kaggle/working")', f"Path({str(work)!r})"), "c", "exec"), env)
    return load_config(tmp_path / "adapt.yaml").adapt


def test_config_is_the_stage3_recipe_on_the_drafter(nb19, nb7, tmp_path, monkeypatch):
    a = _config(nb19, tmp_path, monkeypatch)
    assert a.model_path == Path("/tmp/drafter/model")
    assert a.merged_dtype == "float16" and a.hub_repo == "me/drafter"
    assert a.micro_batch_size * a.grad_accum == 32
    assert (a.phase_a_steps, a.phase_b_steps) == (100, 700)
    stage3 = _config(nb7, tmp_path, monkeypatch, OUT_NAME="adapted", HUB="me/ckpt")
    differ = {"model_path", "merged_dtype", "output_dir", "hub_repo"}
    for k in type(a).model_fields:
        if k not in differ:
            assert getattr(a, k) == getattr(stage3, k), k


def test_projection_applies_the_step_rule(nb19, tmp_path):
    (tmp_path / "drafter_smoke").mkdir()
    speed = {
        "best": "mb2_ckpt_off",
        "results": [{"name": "mb2_ckpt_off", "ok": True, "hours_per_100_steps": 0.5}],
    }
    (tmp_path / "drafter_smoke/speed_report.json").write_text(json.dumps(speed))
    env = {"WORK": tmp_path, "json": json, "PHASE_A_STEPS": 100, "PHASE_B_STEPS": 700}
    exec(_unwrap(_cell(nb19, "phase_b_that_fits")), env)
    p = env["projection"]
    assert p["training_hours"] == 4.0 and p["steps"] == 800
    assert p["phase_b_that_fits_2_75h"] == 450  # 2.75 h / 0.5 h per 100 steps = 550 steps, less 100


def test_acceptance_cell_runs_both_texts_per_drafter_and_summarizes(nb19, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    calls = []

    def fake_run(cmd, env=None, **kwargs):
        calls.append(cmd)
        out = Path(cmd[cmd.index("--out") + 1])
        if "--chat" in cmd:
            row = {
                "lang": "urd",
                "thinking": False,
                "part": "answer",
                "replies": "all",
                "alpha": 0.4,
                "alpha_ci_low": 0.38,
                "alpha_ci_high": 0.42,
                "n_positions": 900,
                "greedy_draft": [
                    {"k": 1, "tokens_per_pass": 1.3},
                    {"k": 3, "tokens_per_pass": 1.5},
                ],
            }
            out.write_text(json.dumps({"rows": [row]}))
        else:
            lang = {"alpha": 0.5, "alpha_ci_low": 0.49, "alpha_ci_high": 0.51, "n_positions": 9}
            out.write_text(json.dumps({"languages": {"urd": lang, "eng": lang}}))
        return subprocess.CompletedProcess(cmd, 0, "table", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    import os

    env = {
        "WORK": tmp_path,
        "OUT_NAME": "drafter_cpt",
        "MODE": "main",
        "json": json,
        "os": os,
        "DRAFTER": Path("/tmp/d"),
        "MERGED": tmp_path / "m",
        "MODEL_DIR": Path("/t"),
        "CHAT_FILE": Path("/in/chat_check_stage4.json"),
    }
    exec(_cell(nb19, "Teacher-forced acceptance"), env)
    assert len(calls) == 2  # the untrained drafter, FLORES and chat, before training
    assert all(c[c.index("-d") + 1] == str(Path("/tmp/d")) for c in calls)
    exec(_unwrap(_cell(nb19, 'measure_acceptance("cpt", MERGED)')), env)
    assert len(calls) == 4  # then the trained drafter after the merge
    assert all(c[c.index("-t") + 1] == str(Path("/t")) and "float16" in c for c in calls)
    assert any("--max-texts" in c and "1012" in c for c in calls)
    rows = json.loads((tmp_path / "drafter_cpt/acceptance/summary.json").read_text())
    assert {r["drafter"] for r in rows} == {"untrained", "cpt"}
    chat = [r for r in rows if r["text"] == "chat"]
    assert chat[0]["best_tokens_per_pass"] == 1.5 and chat[0]["thinking"] is False


def test_pack_leaves_out_weights_and_checkpoints(nb19, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = tmp_path / "drafter_cpt"
    for f in (
        "train_log.jsonl",
        "acceptance/summary.json",
        "model/config.json",
        "checkpoints/ckpt-1/meta.json",
    ):
        (run / f).parent.mkdir(parents=True, exist_ok=True)
        (run / f).write_text("{}")
    (tmp_path / "gpu_probe.json").write_text("[]")
    (tmp_path / "adapt.yaml").write_text("adapt: {}")
    env = {
        "WORK": tmp_path,
        "OUT_NAME": "drafter_cpt",
        "MODE": "main",
        "json": json,
        "Path": Path,
        "DRAFTER_SHA": "abc",
        "COMMIT": "abc1234",
    }
    exec(_cell(nb19, "Everything to send back"), env)
    pack = tmp_path / "drafter_cpt_results"
    files = {str(p.relative_to(pack)).replace("\\", "/") for p in pack.rglob("*") if p.is_file()}
    assert files == {
        "train_log.jsonl",
        "acceptance/summary.json",
        "gpu_probe.json",
        "adapt.yaml",
        "drafter.json",
    }
    assert (tmp_path / "drafter_cpt_results.zip").exists()


def test_the_notebook_uses_the_fixed_speed_cell_and_measures_the_baseline_before_training(nb19):
    # The smoke run of 2026-11-30 ran notebook 06's cell, whose report went elsewhere.
    cells = code_cells(nb19)
    speed = _cell(nb19, "VARIANTS = ")
    assert "drafter_smoke/speed_report.json" in speed and "For the main run set" in speed
    order = [i for i, c in enumerate(cells) if 'measure_acceptance("untrained", DRAFTER)' in c]
    train = [i for i, c in enumerate(cells) if "run_adapt(cfg, log=print)" in c]
    assert order and train and order[0] < min(train)


def test_generator_arguments_set_the_main_run(tmp_path, monkeypatch):
    mod = _load("make_19_notebook")
    monkeypatch.setattr(mod, "HERE", tmp_path)  # never overwrite the real notebook
    monkeypatch.setattr(sys, "argv", ["make", "abc1234", "me/drafter", "1", "False", "323"])
    mod.main()
    nb = json.loads((tmp_path / "19_drafter_cpt.ipynb").read_text(encoding="utf-8"))
    env: dict = {}
    exec("".join(nb["cells"][1]["source"]), env)
    assert (env["MODE"], env["HUB"], env["MICRO_BATCH"], env["GRAD_CHECKPOINT"]) == (
        "main",
        "me/drafter",
        1,
        False,
    )
    assert (env["PHASE_A_STEPS"], env["PHASE_B_STEPS"]) == (100, 323)
