"""Notebook 18 (vLLM baseline check): structure, and the variant, diagnosis, choice, full-run and
summary cells against a fake server, a fake speed run and a fake GPU log."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import re
import signal
import sys
import time
from pathlib import Path

import pytest

import zubaan.draft.speed
from zubaan.draft.speed import vllm_command

NB_DIR = Path(__file__).parent.parent / "notebooks"


@pytest.fixture(scope="module")
def nb18():
    spec = importlib.util.spec_from_file_location(
        "make_18_notebook", NB_DIR / "make_18_notebook.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(NB_DIR))
    spec.loader.exec_module(mod)
    return mod


def test_cells_compile_and_pin_the_commit(nb18):
    nb = nb18.build("abc1234")
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert any('COMMIT = "abc1234"' in c for c in cells)
    assert any('hasattr(zubaan.draft.speed, "diagnosis_markdown")' in c for c in cells)
    assert any("extra_env=None" in c for c in cells)
    for i, src in enumerate(cells):
        py = "\n".join(re.sub(r"^(\s*)!.*", r"\1pass", line) for line in src.splitlines())
        compile(py, f"cell {i}", "exec")


class FakeRun:
    """``subprocess.run`` for the help text: every optional flag but the attention backend."""

    def __init__(self):
        self.stdout = (
            "--generation-config --async-scheduling, --no-async-scheduling "
            "--enable-prefix-caching, --no-enable-prefix-caching --enforce-eager " * 50
        )


def _records(rate_urd, rate_eng):
    recs = []
    for i in range(8):
        for lang, rate in (("urd", rate_urd), ("eng", rate_eng)):
            recs.append(
                {
                    "prompt_id": f"{lang}{i}",
                    "lang": lang,
                    "text": "x",
                    "completion_tokens": 101,
                    "ttft_s": 0.1,
                    "total_s": 0.1 + 100 / rate,
                }
            )
    return recs


def _result(label, rate_urd, rate_eng, counters=None):
    g = {"n": 8, "decode_words_per_second": None, "tokens_per_second": rate_eng}
    return {
        "label": label,
        "summary": {
            "urd": {**g, "words_per_second": rate_urd / 2},
            "eng": {**g, "words_per_second": rate_eng / 2},
        },
        "records": _records(rate_urd, rate_eng),
        "spec_counters": counters,
    }


def run_cells(nb18, tmp_path, monkeypatch, rates):
    out = tmp_path / "out"
    out.mkdir()
    (out / "gpu.csv").write_text(
        f"{time.time() - 5}, 1590, 1590, 60, 30, 90, 0x0, 1.0\n", encoding="utf-8"
    )
    ns: dict = {
        "json": json,
        "os": os,
        "time": time,
        "signal": signal,
        "contextlib": contextlib,
        "Path": Path,
        "OUT": out,
        "MODEL_DIR": tmp_path / "stage4",
        "DRAFTER": tmp_path / "drafter",
        "STOCK_TARGET": "Qwen/Qwen3-1.7B",
        "STOCK_DRAFT": "Qwen/Qwen3-0.6B",
        "K": 3,
        "MAX_MODEL_LEN": 4096,
        "MAX_TOKENS": 256,
        "DIAG_PER_LANG": 8,
        "FIXED_SHARE": 0.8,
        "VLLM_VERSION": "0.34.0",
        "gpu_name": "Tesla T4",
        "ENV": {},
        "GPU_FIELDS": (
            "clocks_sm",
            "clocks_max_sm",
            "temperature",
            "power",
            "utilization",
            "throttle",
            "load1",
        ),  # fmt: skip
        "vllm_command": vllm_command,
    }
    exec(nb18.n17.SETUPS, ns)

    import subprocess

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: FakeRun())
    ns["subprocess"] = subprocess
    exec(nb18.VARIANTS, ns)
    started = []

    def start_server(cmd, served, log, extra_env=None):
        started.append((served, cmd, extra_env))
        return object(), None

    def fake_run_speed(cfg, log=print):
        rate_u, rate_e = rates(cfg.label)
        drafted = cfg.label.endswith(("_draft", "_ngram", "_control"))
        counters = {"urd": {"vllm:spec_decode_num_drafts_total": 10.0}} if drafted else None
        return _result(cfg.label, rate_u, rate_e, counters)

    ns.update(start_server=start_server, stop_server=lambda proc: None, MONITOR_PROC=None)
    monkeypatch.setattr(zubaan.draft.speed, "run_speed", fake_run_speed)
    exec(nb18.DIAGNOSE, ns)
    exec(nb18.CHOOSE, ns)
    exec(nb18.FULL, ns)
    return ns, out, started


def test_a_fixing_variant_triggers_the_full_run(nb18, tmp_path, monkeypatch):
    def rates(label):
        if label in ("no_async_scheduling", "ngram_control") or label in (
            "stock", "stock_draft", "stock_ngram", "stage4", "stage4_draft", "stage4_ngram",
        ):  # fmt: skip
            return 60.0, 55.0
        return 16.0, 16.0

    ns, out, started = run_cells(nb18, tmp_path, monkeypatch, rates)
    names = list(ns["VARIANTS"])
    assert names[0] == "default" and names[-1] == "default_again"
    # no --attention-backend in the help text: the backend goes through the environment
    assert ns["VARIANTS"]["flex_attention"]["env"] == {"VLLM_ATTENTION_BACKEND": "FLEX_ATTENTION"}
    diag = json.loads((out / "diagnosis.json").read_text())
    assert diag["default"]["profile"]["median"] == pytest.approx(16.0)
    assert diag["default"]["gpu"]["samples"] == 0  # the fake log sample is from before the run
    assert ns["CHOSEN"]["variant"] == "no_async_scheduling" and ns["FIXED"]
    full = [(s, c) for s, c, _ in started if s in ns["SETUPS"]]
    assert len(full) == 6 and all("--no-async-scheduling" in c for _, c in full)
    assert (out / "full" / "full_summary.md").exists()

    monkeypatch.setattr("shutil.make_archive", lambda *a, **k: None)
    monkeypatch.setattr(os, "killpg", lambda *a: None, raising=False)
    ns["MONITOR_PROC"] = type("P", (), {"pid": 1})()
    exec(nb18.SUMMARY, ns)
    assert "| no_async_scheduling | yes |" in (out / "diagnosis.md").read_text(encoding="utf-8")

    # A rerun skips everything already measured.
    started.clear()
    exec(nb18.DIAGNOSE, ns)
    exec(nb18.FULL, ns)
    assert started == []


def test_no_fix_skips_the_full_run(nb18, tmp_path, monkeypatch):
    def rates(label):
        return (60.0, 55.0) if label == "ngram_control" else (16.0, 16.0)

    ns, out, started = run_cells(nb18, tmp_path, monkeypatch, rates)
    assert not ns["FIXED"]
    assert not any(s in ns["SETUPS"] for s, _, _ in started)
    assert not (out / "full" / "full_summary.md").exists()
