"""Notebook 17 (Stage 5 runtime trial): structure, and the setup, run and summary cells against a
fake server and a fake speed run."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

import zubaan.draft.speed
from zubaan.draft.speed import vllm_command

NB_DIR = Path(__file__).parent.parent / "notebooks"


@pytest.fixture(scope="module")
def nb17():
    spec = importlib.util.spec_from_file_location(
        "make_17_notebook", NB_DIR / "make_17_notebook.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(NB_DIR))
    spec.loader.exec_module(mod)
    return mod


def test_cells_compile_and_pin_the_commit(nb17):
    nb = nb17.build("abc1234")
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert any('COMMIT = "abc1234"' in c for c in cells)
    assert any("import zubaan.draft.speed" in c for c in cells)
    for i, src in enumerate(cells):
        py = "\n".join(re.sub(r"^(\s*)!.*", r"\1pass", line) for line in src.splitlines())
        compile(py, f"cell {i}", "exec")


def _fake_result(label, wps_u, wps_e, counters):
    recs = [
        {"prompt_id": "u1", "lang": "urd", "text": "x"},
        {"prompt_id": "e1", "lang": "eng", "text": "y"},
    ]
    g = {"n": 1, "decode_words_per_second": None, "tokens_per_second": 10.0}
    return {
        "label": label,
        "summary": {
            "urd": {**g, "words_per_second": wps_u},
            "eng": {**g, "words_per_second": wps_e},
        },
        "records": recs,
        "spec_counters": counters,
    }


def test_setup_run_and_summary_cells(nb17, tmp_path, monkeypatch):
    out = tmp_path / "trial"
    out.mkdir()
    ns: dict = {
        "json": json,
        "Path": Path,
        "OUT": out,
        "MODEL_DIR": tmp_path / "stage4",
        "DRAFTER": tmp_path / "drafter",
        "STOCK_TARGET": "Qwen/Qwen3-1.7B",
        "STOCK_DRAFT": "Qwen/Qwen3-0.6B",
        "K": 3,
        "MAX_MODEL_LEN": 4096,
        "MAX_TOKENS": 256,
        "VLLM_VERSION": "0.34.0",
        "gpu_name": "Tesla T4",
        "GATE": {"same_tokenizer": True},
        "vllm_command": vllm_command,
    }
    exec(nb17.SETUPS, ns)
    assert set(ns["SETUPS"]) == {
        "stock",
        "stock_draft",
        "stock_ngram",
        "stage4",
        "stage4_draft",
        "stage4_ngram",
    }
    assert ns["BASELINE_OF"]["stage4_ngram"] == "stage4"

    started = []

    def start_server(cmd, served, log):
        spec = (
            json.loads(cmd[cmd.index("--speculative-config") + 1])
            if "--speculative-config" in cmd
            else None
        )
        started.append((served, spec))
        # The first draft-model form fails for the Stage 4 target, the second starts.
        if served == "stage4_draft" and spec.get("method") == "draft_model":
            return None, "error: unsupported"
        return object(), None

    def fake_run_speed(cfg, log=print):
        drafted = cfg.label not in ("stock", "stage4")
        counters = (
            {
                lang: {
                    "vllm:spec_decode_num_draft_tokens_total": 30.0,
                    "vllm:spec_decode_num_accepted_tokens_total": 15.0,
                }
                for lang in ("urd", "eng")
            }
            if drafted
            else None
        )
        return _fake_result(cfg.label, 3.0 if drafted else 2.0, 4.0, counters)

    ns.update(start_server=start_server, stop_server=lambda proc: None)
    monkeypatch.setattr(zubaan.draft.speed, "run_speed", fake_run_speed)
    exec(nb17.RUN, ns)
    assert set(ns["results"]) == set(ns["SETUPS"])
    attempts = json.loads((out / "attempts.json").read_text())
    assert [a["started"] for a in attempts["stage4_draft"]] == [False, True]
    assert attempts["stage4_draft"][1]["speculative"] == {
        "model": str(tmp_path / "drafter"),
        "num_speculative_tokens": 3,
    }
    assert json.loads((out / "speed_stock.json").read_text())["vllm"]["version"] == "0.34.0"

    monkeypatch.setattr("shutil.make_archive", lambda *a, **k: None)
    exec(nb17.SUMMARY, ns)
    summary = json.loads((out / "trial_summary.json").read_text())
    rows = {(r["setup"], r["lang"]): r for r in summary["rows"]}
    assert rows[("stage4_draft", "urd")]["speedup"] == pytest.approx(1.5)
    assert rows[("stage4_draft", "urd")]["acceptance"] == pytest.approx(0.5)
    assert summary["runtime"]["stage4_draft"]["measured"] is True
    assert "| stage4_ngram | urd |" in (out / "trial_summary.md").read_text(encoding="utf-8")

    # A rerun skips finished setups and starts no server.
    started.clear()
    exec(nb17.RUN, ns)
    assert started == []
