"""Notebook 23 (the two models on vLLM at several concurrencies): structure, setups, summary."""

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
    return _load("make_23_notebook")


def code_cells(nb):
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_cells_compile_and_pin_the_commit(mod):
    cells = code_cells(mod.build("abc1234"))
    assert any('COMMIT = "abc1234"' in c for c in cells)
    assert any("import zubaan.bench.runner" in c for c in cells)
    assert any("zubaan bench prompts --n 20" in c for c in cells)
    for i, src in enumerate(cells):
        py = "\n".join(re.sub(r"^(\s*)!.*", r"\1pass", line) for line in src.splitlines())
        compile(py, f"cell {i}", "exec")


def test_setups_and_workloads(mod, tmp_path):
    env = {"MODEL_DIR": Path("/m")}
    settings = mod.SETTINGS.replace('"/kaggle/working/bench_vllm"', repr(str(tmp_path)))
    exec("\n".join(re.sub(r"^!.*", "pass", line) for line in settings.splitlines()), env)
    exec(mod.SETUPS, env)
    names = [w.name for w in env["WORKLOADS"]]
    assert names == ["chat_c1", "summarize_c1", "chat_c4", "summarize_c4", "chat_c16",
                     "summarize_c16"]  # fmt: skip
    assert env["WORKLOADS"][-1].concurrency == 16 and env["SETUPS"]["stage4"] == str(Path("/m"))


def test_summary_writes_rows_and_throughput(mod, tmp_path, monkeypatch):
    import contextlib
    import os
    import shutil
    import signal

    from zubaan.bench.runner import summarize_workload

    monkeypatch.setattr(os, "killpg", lambda pid, sig: None, raising=False)
    monkeypatch.setattr(shutil, "make_archive", lambda *a, **k: None)

    def res(seconds, c):
        recs = [
            {"prompt_id": "u1", "lang": "urd", "words": 20, "total_s": seconds, "ttft_s": 0.5,
             "decode_s": seconds - 0.5, "prompt_words": 10, "text": "x", "finish_reason": "stop",
             "completion_tokens": 20, "prompt_tokens": 12, "timings": None},
            {"prompt_id": "e1", "lang": "eng", "words": 20, "total_s": seconds, "ttft_s": 0.5,
             "decode_s": seconds - 0.5, "prompt_words": 10, "text": "x", "finish_reason": "stop",
             "completion_tokens": 20, "prompt_tokens": 12, "timings": None},
        ]  # fmt: skip
        return {"workload": {"concurrency": c, "temperature": 0.0}, "records": recs,
                "summary": summarize_workload(recs, 2 * seconds / c),
                "gpu_window": {"clocks_sm": {"median": 900}}}  # fmt: skip

    results = {("stock", "chat_c1"): res(4.0, 1), ("stage4", "chat_c1"): res(2.0, 1)}
    env = {
        "contextlib": contextlib, "os": os, "signal": signal, "json": json, "OUT": tmp_path,
        "MONITOR_PROC": type("P", (), {"pid": 1})(), "results": results, "failed": {},
        "SETUPS": {"stock": "s", "stage4": "t"},
        "WORKLOADS": [type("W", (), {"name": "chat_c1"})()],
        "VLLM_VERSION": "0.34.0", "gpu_name": "Tesla T4", "CONCURRENCY": (1,),
    }  # fmt: skip
    exec(mod.SUMMARY, env)
    saved = json.loads((tmp_path / "bench_vllm_summary.json").read_text(encoding="utf-8"))
    rows = {(r["setup"], r["lang"]): r for r in saved["rows"]}
    assert rows[("stage4", "urd")]["vs_reference_speed_ratio"] == pytest.approx(2.0)
    assert {r["setup"] for r in saved["throughput"]} == {"stock", "stage4"}
    assert "| stage4 | chat_c1 | 1 |" in (tmp_path / "bench_vllm_summary.md").read_text()
