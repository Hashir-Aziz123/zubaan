"""Notebook 22 (the trained drafters on vLLM): structure, drafter finder, setups and summary."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

NB_DIR = Path(__file__).parent.parent / "notebooks"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, NB_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(NB_DIR))
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mod():
    return _load("make_22_notebook")


@pytest.fixture(scope="module")
def nb22(mod):
    return mod.build("abc1234")


def code_cells(nb):
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_cells_compile_and_pin_the_commit(nb22):
    cells = code_cells(nb22)
    assert any('COMMIT = "abc1234"' in c for c in cells)
    assert any("import zubaan.draft.suite" in c for c in cells)
    for i, src in enumerate(cells):
        py = "\n".join(re.sub(r"^(\s*)!.*", r"\1pass", line) for line in src.splitlines())
        compile(py, f"cell {i}", "exec")


def test_find_drafters_tells_the_two_apart(mod, tmp_path, monkeypatch):
    inp = tmp_path / "input"
    for name, meta, dtype in (
        ("nb14/tuned/model", {"stage4": {}, "stage3": {}}, "bfloat16"),
        ("nb19/drafter_cpt/model", {"role": "drafter", "stage3": {}}, "float16"),
        ("nb21/distilled/run/model", {"role": "drafter", "stage3": {}, "stage5_distill": {}}, None),
    ):
        (inp / name).mkdir(parents=True)
        (inp / name / "zubaan_extension.json").write_text(json.dumps(meta))
        cfg = {"dtype": dtype} if dtype else {"torch_dtype": "float16"}
        (inp / name / "config.json").write_text(json.dumps(cfg))
    import zubaan.draft.build

    gate = {"same_tokenizer": True, "vocab_size": 9, "drafter_rows": 9, "target_rows": 9}
    monkeypatch.setattr(zubaan.draft.build, "check_drafter_matches_target", lambda d, t: gate)
    cell = mod.FIND_DRAFTERS.replace('"/kaggle/input"', repr(str(inp)))
    env = {"Path": Path, "json": json, "MODEL_DIR": inp / "nb14/tuned/model"}
    exec(cell, env)
    assert env["DRAFTERS"] == {
        "cpt": inp / "nb19/drafter_cpt/model",
        "distilled": inp / "nb21/distilled/run/model",
    }
    assert env["DTYPES"] == {"cpt": "float16", "distilled": "float16"}


def test_setups_and_baselines(mod):
    env = {"json": json, "MODEL_DIR": Path("/m"), "DRAFTERS": {"cpt": "/c", "distilled": "/d"}}
    exec(mod.SETTINGS.replace('Path("/kaggle/working/draft_vllm")', 'Path(".")'), env)
    exec(mod.SETUPS, env)
    b = env["BASELINE_OF"]
    assert b["stage4_none"] is None and b["stock_none"] is None
    assert b["stage4_distilled_k5"] == "stage4_none" and b["stock_draft"] == "stock_none"
    assert env["SETUPS"]["stage4_distilled_k5"][1]["num_speculative_tokens"] == 5
    assert env["SETUPS"]["stage4_cpt"][1] == {
        "method": "draft_model",
        "model": "/c",
        "num_speculative_tokens": 3,
    }


def _res(label, seconds, counters=None, text="same"):
    recs = [
        {"prompt_id": "u1", "lang": "urd", "words": 10, "total_s": seconds, "text": text},
        {"prompt_id": "e1", "lang": "eng", "words": 10, "total_s": seconds, "text": "same"},
    ]
    summary = {
        lang: {
            "n": 1,
            "words_per_second": 10 / seconds,
            "decode_words_per_second": None,
            "tokens_per_second": None,
        }
        for lang in ("urd", "eng")
    }
    return {
        "label": label,
        "summary": summary,
        "records": recs,
        "spec_counters": counters,
        "gpu_window": {"clocks_sm": {"median": 700}},
    }


def test_summary_writes_rows_for_draft_evaluate(mod, tmp_path, monkeypatch):
    import os
    import shutil
    import signal

    monkeypatch.setattr(os, "killpg", lambda pid, sig: None, raising=False)
    monkeypatch.setattr(shutil, "make_archive", lambda *a, **k: None)
    c = {
        "vllm:spec_decode_num_drafts_total": 10.0,
        "vllm:spec_decode_num_accepted_tokens_total": 15.0,
    }
    results = {
        "stage4_none": _res("stage4_none", 2.0),
        "stage4_distilled": _res("stage4_distilled", 1.0, {"urd": c, "eng": c}, text="other"),
    }
    import contextlib

    env = {
        "contextlib": contextlib,
        "os": os,
        "signal": signal,
        "json": json,
        "OUT": tmp_path,
        "MONITOR_PROC": type("P", (), {"pid": 1})(),
        "BASELINE_OF": {"stage4_none": None, "stage4_distilled": "stage4_none", "stock_draft": "x"},
        "results": results,
        "failed": {},
        "VLLM_VERSION": "0.34.0",
        "gpu_name": "Tesla T4",
        "K": 3,
        "K_LONG": 5,
        "MAX_TOKENS": 256,
        "GATES": {},
        "DTYPES": {},
    }
    exec(mod.SUMMARY, env)
    saved = json.loads((tmp_path / "vllm_summary.json").read_text(encoding="utf-8"))
    rows = {(r["setup"], r["lang"]): r for r in saved["rows"]}
    assert rows[("stage4_distilled", "urd")]["tokens_per_pass"] == pytest.approx(2.5)
    assert rows[("stage4_distilled", "urd")]["identical"] == "0/1"
    assert rows[("stage4_distilled", "eng")]["identical"] == "1/1"
    assert rows[("stage4_distilled", "urd")]["clocks_sm_median"] == 700

    from zubaan.draft.evaluate import check_lossless

    suite = {"rows": [{**rows[("stage4_distilled", "eng")], "different": []}]}
    assert check_lossless(suite, saved)["vllm"]["share_identical"] == pytest.approx(0.5)
