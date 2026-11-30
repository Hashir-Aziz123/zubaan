"""Notebook 20 (distillation data): structure, and the jobs, generation and report cells run
against fake conversations and a fake ``generate_replies``."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

import zubaan.draft.replies as replies

NB_DIR = Path(__file__).parent.parent / "notebooks"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, NB_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(NB_DIR))
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def nb20():
    return _load("make_20_notebook").build("abc1234")


def code_cells(nb):
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _cell(nb, marker):
    return next(c for c in code_cells(nb) if marker in c)


def test_cells_compile_and_pin_the_commit(nb20):
    cells = code_cells(nb20)
    assert any('COMMIT = "abc1234"' in c for c in cells)
    assert any("import zubaan.draft.replies" in c for c in cells)
    assert any("len(gpus) == 2" in c for c in cells)
    for i, src in enumerate(cells):
        py = "\n".join(re.sub(r"^(\s*)!.*", r"\1pass", line) for line in src.splitlines())
        compile(py, f"cell {i}", "exec")


def test_flores_comes_before_the_overlap_check(nb20):
    cells = code_cells(nb20)
    flores = cells.index("!zubaan data flores --out data")
    jobs = cells.index(_cell(nb20, "eval_overlap("))
    servers = cells.index(_cell(nb20, "PORTS = (8000, 8001)"))
    assert flores < jobs < servers


def _conv(i, lang, thinking, question):
    return {
        "id": f"c{i}",
        "lang": lang,
        "format": "standalone",
        "kind": "factual",
        "thinking": thinking,
        "teacher": "qwen3-14b-awq",
        "messages": [
            {"role": "user", "content": question},
            {
                "role": "assistant",
                "content": ("<think>\nt\n</think>\n\n" if thinking else "") + "teacher",
            },
        ],
    }


def test_jobs_generate_and_report(nb20, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data/flores_urd.txt").write_text("ایک دو تین\n", encoding="utf-8")
    (tmp_path / "data/flores_eng.txt").write_text("one two three\n", encoding="utf-8")
    inp = tmp_path / "input"
    inp.mkdir()
    convs = [
        _conv(0, "urd", False, "دریا کہاں ہے"),
        _conv(1, "eng", True, "Where is the river"),
    ]
    (inp / "conversations.jsonl").write_text(
        "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in convs), encoding="utf-8"
    )
    out = tmp_path / "out"
    out.mkdir()

    def fake_generate(clients, jobs, label, workers, on_record):
        recs = []
        for j in jobs:
            rec = {k: v for k, v in j.items() if k != "prompt"}
            rec.update(
                teacher=label,
                messages=j["prompt"] + [{"role": "assistant", "content": "جواب"}],
                finish_reason="stop",
                prompt_tokens=4,
                completion_tokens=3,
                error=None,
            )
            on_record(rec)
            recs.append(rec)
        recs[-1] = {**recs[-1], "error": "boom", "messages": recs[-1]["messages"][:1]}
        return recs

    monkeypatch.setattr(replies, "generate_replies", fake_generate)
    import time

    env = {
        "Path": Path,
        "json": json,
        "time": time,
        "OUT": out,
        "LABEL": "stage4",
        "LIMIT": None,
        "WORKERS": 4,
        "MAX_MODEL_LEN": 4096,
        "PORTS": (8000, 8001),
        "COMMIT": "abc1234",
        "MODEL_DIR": Path("/m"),
        "VLLM_VERSION": "0.34.0",
        "gpu_name": "Tesla T4",
        "stop_servers": lambda procs: None,
        "procs": [],
    }
    find = _cell(nb20, "conversations.jsonl").replace('"/kaggle/input"', repr(str(inp)))
    exec(find, env)
    assert len(env["records"]) == 2
    exec(_cell(nb20, "eval_overlap("), env)
    assert len(env["jobs"]) == 2 and (out / "prompt_overlap.json").exists()
    exec(_cell(nb20, "generate_replies(clients"), env)
    report = _cell(nb20, "kept_replies(out)")
    exec(
        report.replace('"/kaggle/working/distill_data"', repr(str(tmp_path / "distill_data"))), env
    )
    kept = [json.loads(x) for x in (out / "replies.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in kept] == ["c0"] and kept[0]["messages"][-1]["content"] == "جواب"
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["kept"] == 1 and summary["jobs"] == 2 and summary["decoding"] == "greedy"
    assert summary["groups"]["all"]["failed_requests"] == 1
    assert not (out / "replies.partial.jsonl").exists()
    assert (tmp_path / "distill_data.zip").exists()


def test_main_writes_the_notebook(tmp_path, monkeypatch):
    mod = _load("make_20_notebook")
    monkeypatch.setattr(mod, "HERE", tmp_path)
    monkeypatch.setattr(sys, "argv", ["make", "abc1234"])
    mod.main()
    nb = json.loads((tmp_path / "20_distill_data.ipynb").read_text(encoding="utf-8"))
    assert nb["cells"][0]["cell_type"] == "markdown"
    assert all(c["id"] == f"cell-{i}" for i, c in enumerate(nb["cells"]))
