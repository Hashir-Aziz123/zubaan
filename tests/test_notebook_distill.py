"""Notebook 21 (distillation): structure, settings, the config writer, the input finder and the
smoke run's choice rule, against fake files."""

from __future__ import annotations

import importlib.util
import json
import re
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
def nb21():
    return _load("make_21_notebook").build("abc1234")


def code_cells(nb):
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _cell(nb, marker):
    return next(c for c in code_cells(nb) if marker in c)


def _unwrap(cell):
    lines = cell.splitlines()
    assert lines[0].startswith("if MODE == ")
    return "\n".join(ln[4:] for ln in lines[1:])


def test_cells_compile_and_pin_the_commit(nb21):
    cells = code_cells(nb21)
    assert any('COMMIT = "abc1234"' in c for c in cells)
    assert any('hasattr(zubaan.draft.distill, "loop_cut")' in c for c in cells)
    assert any("len(gpus) == 2" in c for c in cells)
    for i, src in enumerate(cells):
        py = "\n".join(re.sub(r"^(\s*)!.*", r"\1pass", line) for line in src.splitlines())
        compile(py, f"cell {i}", "exec")


def test_settings(nb21, tmp_path):
    settings = code_cells(nb21)[0].replace('Path("/kaggle/working")', f"Path({str(tmp_path)!r})")
    env: dict = {}
    exec(settings, env)
    assert env["MODE"] == "smoke" and env["OUT_NAME"] == "distill_smoke" and not env["TRIM_LOOPS"]
    with pytest.raises(AssertionError, match="HUB_REPO"):
        exec(settings.replace('MODE = "smoke"', 'MODE = "main"'), {})


def test_find_inputs_picks_the_trained_drafter(nb21, tmp_path):
    inp = tmp_path / "input"
    for name, meta in (
        ("nb14/tuned/model", {"stage4": {}, "stage3": {}}),
        ("nb19/drafter_cpt/model", {"role": "drafter", "stage3": {}}),
    ):
        (inp / name).mkdir(parents=True)
        (inp / name / "zubaan_extension.json").write_text(json.dumps(meta))
    (inp / "nb20/distill_data").mkdir(parents=True)
    (inp / "nb20/distill_data/replies.jsonl").write_text("{}\n{}\n", encoding="utf-8")
    (inp / "nb19/drafter_cpt/acceptance").mkdir(parents=True)
    (inp / "nb19/drafter_cpt/acceptance/chat_cpt.json").write_text("{}")
    cell = _cell(nb21, "DRAFTER_CPT = drafters[0]").replace('"/kaggle/input"', repr(str(inp)))
    env = {"Path": Path, "json": json, "WORK": tmp_path / "work", "OUT_NAME": "distill_smoke"}
    exec(cell, env)
    assert env["DRAFTER_CPT"] == inp / "nb19/drafter_cpt/model"
    assert env["REPLIES"].name == "replies.jsonl"
    assert (env["ACC"] / "chat_cpt.json").exists()


def test_config_writer_gives_a_valid_recipe(nb21, tmp_path):
    env = {
        "Path": Path,
        "WORK": tmp_path,
        "OUT_NAME": "distill_smoke",
        "DRAFTER_CPT": Path("/in/drafter"),
        "MODEL_DIR": Path("/in/stage4"),
        "REPLIES": Path("/in/replies.jsonl"),
        "TRIM_LOOPS": False,
    }
    (tmp_path / "distill_smoke").mkdir()
    exec(_cell(nb21, "def write_config("), env)
    path = env["write_config"]("loss_tvd", "tvd", False, 0.5, "me/repo")
    cfg = load_config(path).draft_distill
    assert (cfg.loss, cfg.gradient_checkpointing, cfg.epochs, cfg.hub_repo) == (
        "tvd",
        False,
        0.5,
        "me/repo",
    )
    assert (cfg.device, cfg.target_device, cfg.max_len, cfg.grad_accum) == (
        "cuda:0",
        "cuda:1",
        3072,
        8,
    )
    assert cfg.output_dir == tmp_path / "distill_smoke" / "loss_tvd" and cfg.train_new_rows


def _ev(urd_top1, urd_alpha):
    def g(top1, alpha, n):
        return {"top1": top1, "alpha": alpha, "target_agree": 0.99, "positions": n}

    return {
        "urd think": g(urd_top1, urd_alpha, 100),
        "urd nothink": g(urd_top1, urd_alpha, 50),
        "eng think": g(0.8, 0.8, 40),
        "all": g(0.7, 0.7, 190),
    }


def _choose(nb21, tmp_path, evals, step_seconds=30.0, total_steps=196):
    (tmp_path / "distill_smoke").mkdir(exist_ok=True)
    log = [{"step_seconds": 99.0}, {"step_seconds": step_seconds}, {"step_seconds": step_seconds}]
    env = {
        "json": json,
        "WORK": tmp_path,
        "OUT_NAME": "distill_smoke",
        "CKPT": True,
        "baseline": _ev(0.5, 0.55),
        "smoke": {k: {"eval": v, "total_steps": total_steps, "log": log} for k, v in evals.items()},
    }
    exec(_unwrap(_cell(nb21, "near = [k for k in")), env)
    return env["choice"]


def test_choice_rule_top1_then_alpha_then_fkl(nb21, tmp_path):
    # Clear top1 winner.
    c = _choose(
        nb21, tmp_path, {"fkl": _ev(0.70, 0.7), "tvd": _ev(0.72, 0.6), "ce": _ev(0.65, 0.6)}
    )
    assert c["loss"] == "tvd"
    # top1 within 0.005: the higher alpha wins.
    c = _choose(
        nb21, tmp_path, {"fkl": _ev(0.70, 0.60), "tvd": _ev(0.703, 0.62), "ce": _ev(0.701, 0.70)}
    )
    assert c["loss"] == "ce"
    # top1 and alpha both within 0.005: fkl.
    c = _choose(
        nb21, tmp_path, {"fkl": _ev(0.700, 0.70), "tvd": _ev(0.703, 0.702), "ce": _ev(0.6, 0.6)}
    )
    assert c["loss"] == "fkl"


def test_projection_fits_two_hours(nb21, tmp_path):
    evals = {"fkl": _ev(0.7, 0.7), "tvd": _ev(0.6, 0.6), "ce": _ev(0.6, 0.6)}
    c = _choose(nb21, tmp_path, evals, step_seconds=30.0, total_steps=196)
    assert c["epochs"] == 1.0 and c["hours_per_epoch"] == pytest.approx(1.63, abs=0.01)
    # 196 steps x 60 s = 3.27 h per epoch: 2.0 / 3.27 = 0.612, rounded down to 0.61.
    c = _choose(nb21, tmp_path, evals, step_seconds=60.0, total_steps=196)
    assert c["epochs"] == 0.61
    saved = json.loads((tmp_path / "distill_smoke/smoke_choice.json").read_text())
    assert saved["loss"] == "fkl" and "baseline" in saved["evals"]


def test_generator_arguments_set_the_main_run(tmp_path, monkeypatch):
    mod = _load("make_21_notebook")
    monkeypatch.setattr(mod, "HERE", tmp_path)
    monkeypatch.setattr(sys, "argv", ["make", "abc1234", "me/distill", "tvd", "False", "0.61"])
    mod.main()
    nb = json.loads((tmp_path / "21_distill.ipynb").read_text(encoding="utf-8"))
    env: dict = {}
    settings = "".join(nb["cells"][1]["source"]).replace(
        'Path("/kaggle/working")', f"Path({str(tmp_path)!r})"
    )
    exec(settings, env)
    assert (env["MODE"], env["HUB_REPO"], env["LOSS"], env["GRAD_CHECKPOINT"], env["EPOCHS"]) == (
        "main",
        "me/distill",
        "tvd",
        False,
        0.61,
    )
