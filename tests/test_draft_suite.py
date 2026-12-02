"""The speed suite: paired speedup with its worked example, drift, resuming, config checks."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from zubaan.config import DraftSuiteConfig, load_config
from zubaan.draft.suite import (
    drift,
    loop_split,
    paired_speedup,
    run_suite,
    setup_config,
    suite_markdown,
)


def rec(pid, lang, words, seconds, text=None):
    return {
        "prompt_id": pid,
        "lang": lang,
        "words": words,
        "total_s": seconds,
        "text": text or f"reply {pid}",
    }


def test_paired_speedup_worked_example():
    # Docstring example: 30 words in 6 s (5.0 words/s) against the same 30 words in 4 s (7.5).
    base = [rec("a", "urd", 10, 2.0), rec("b", "urd", 20, 4.0)]
    fast = [rec("a", "urd", 10, 1.0), rec("b", "urd", 20, 3.0)]
    sp = paired_speedup(base, fast, "urd", n_boot=500)
    assert sp["speedup"] == pytest.approx(1.5) and sp["n"] == 2
    assert sp["ci_low"] <= 1.5 <= sp["ci_high"]
    # The interval spans the two prompts' own speedups (2.0 and 4/3).
    assert sp["ci_low"] == pytest.approx(4 / 3) and sp["ci_high"] == pytest.approx(2.0)
    with pytest.raises(ValueError, match="no prompts in common for eng"):
        paired_speedup(base, fast, "eng")


def test_loop_split_separates_looping_baseline_replies():
    loop = " ".join(["a b c d e f g h"] * 3)
    base = [
        rec("a", "urd", 10, 2.0),
        {**rec("b", "urd", 20, 4.0), "finish_reason": "length"},
        rec("c", "urd", 24, 4.0, text=loop),
    ]
    fast = [rec("a", "urd", 10, 1.0), rec("b", "urd", 20, 2.0), rec("c", "urd", 24, 1.0)]
    split = loop_split(base, fast, "urd", n_boot=200)
    assert split["no_loop"]["n"] == 1 and split["no_loop"]["speedup"] == pytest.approx(2.0)
    # 44 words in 8 s (5.5 words/s) against 44 in 3 s
    assert split["loop_or_limit"]["n"] == 2
    assert split["loop_or_limit"]["speedup"] == pytest.approx((44 / 3) / 5.5)
    assert loop_split(base, fast, "eng") == {"no_loop": None, "loop_or_limit": None}


def test_drift_and_determinism():
    first = {"summary": {"urd": {"words_per_second": 5.0}}, "records": [rec("a", "urd", 1, 1)]}
    again = {
        "summary": {"urd": {"words_per_second": 4.5}},
        "records": [rec("a", "urd", 1, 1, text="other")],
    }
    d = drift(first, again)
    assert d["urd"] == pytest.approx(0.9) and d["eng"] is None
    assert d["same_replies"]["identical"] == 0 and d["same_replies"]["different"] == ["a"]


def _suite(tmp_path, **kw):
    return DraftSuiteConfig(
        setups=[
            {"label": "t_none", "gguf": "t.gguf"},
            {
                "label": "t_draft",
                "gguf": "t.gguf",
                "draft_gguf": "d.gguf",
                "draft_max": 3,
                "baseline": "t_none",
            },
            {
                "label": "t_ngram",
                "gguf": "t.gguf",
                "spec_type": "ngram-simple",
                "extra_args": ["--spec-ngram-simple-size-n", "2"],
                "baseline": "t_none",
            },
        ],
        output_dir=tmp_path,
        threads=4,
        n_boot=200,
        **kw,
    )


def fake_runner(calls, seconds):
    def run_one(cfg, log=print):
        calls.append(cfg.label)
        recs = [
            rec("u1", "urd", 10, seconds[cfg.label]),
            rec("u2", "urd", 20, 2 * seconds[cfg.label]),
            rec("e1", "eng", 10, 1.0),
        ]
        summary = {}
        for lang in ("urd", "eng"):
            rs = [r for r in recs if r["lang"] == lang]
            w, t = sum(r["words"] for r in rs), sum(r["total_s"] for r in rs)
            summary[lang] = {
                "n": len(rs),
                "words_per_second": w / t,
                "decode_words_per_second": None,
                "tokens_per_second": None,
                "hit_limit": 0,
            }
        return {"label": cfg.label, "summary": summary, "records": recs}

    return run_one


def test_run_suite_measures_resumes_and_summarizes(tmp_path):
    cfg = _suite(tmp_path)
    calls: list[str] = []
    seconds = {"t_none": 2.0, "t_draft": 1.0, "t_ngram": 1.6, "t_none_repeat": 2.2}
    summary = run_suite(cfg, log=lambda s: None, run_one=fake_runner(calls, seconds))
    assert calls == ["t_none", "t_draft", "t_ngram", "t_none_repeat"]
    rows = {(r["setup"], r["lang"]): r for r in summary["rows"]}
    assert rows[("t_draft", "urd")]["speedup"] == pytest.approx(2.0)
    assert rows[("t_draft", "urd")]["identical"] == "2/2"
    assert rows[("t_ngram", "urd")]["speedup"] == pytest.approx(1.25)
    assert rows[("t_none", "urd")]["speedup"] is None
    assert summary["drift"]["urd"] == pytest.approx(2.0 / 2.2)
    assert "t_none_repeat" not in summary["setups"]
    assert (tmp_path / "suite_summary.md").read_text(encoding="utf-8").count(
        "| t_draft | urd |"
    ) == 1

    # A second run keeps every finished setup.
    again: list[str] = []
    run_suite(cfg, log=lambda s: None, run_one=fake_runner(again, seconds))
    assert again == []

    # Changed shared settings make a saved result unusable.
    with pytest.raises(ValueError, match="other settings"):
        run_suite(_suite(tmp_path, max_tokens=64), log=lambda s: None, run_one=fake_runner([], {}))


def test_setup_config_carries_shared_and_own_settings(tmp_path):
    cfg = _suite(tmp_path, max_tokens=128)
    s = setup_config(cfg, cfg.setups[2])
    assert s.label == "t_ngram" and s.spec_type == "ngram-simple" and s.threads == 4
    assert s.extra_args == ["--spec-ngram-simple-size-n", "2"] and s.max_tokens == 128
    assert s.output == tmp_path / "t_ngram.json"
    assert setup_config(cfg, cfg.setups[0], "t_none_repeat").output.name == "t_none_repeat.json"


def test_suite_config_checks_labels(tmp_path):
    base = {"label": "a", "gguf": "t.gguf"}
    with pytest.raises(ValidationError, match="unique"):
        DraftSuiteConfig(setups=[base, base])
    with pytest.raises(ValidationError, match="not a setup"):
        DraftSuiteConfig(setups=[base, {"label": "b", "gguf": "t.gguf", "baseline": "x"}])
    with pytest.raises(ValidationError, match="reserved"):
        DraftSuiteConfig(setups=[base, {"label": "a_repeat", "gguf": "t.gguf"}])
    with pytest.raises(ValidationError):
        DraftSuiteConfig(setups=[{"label": "a b", "gguf": "t.gguf"}])


def test_markdown_lists_ratios_and_drift(tmp_path):
    summary = run_suite(
        _suite(tmp_path),
        log=lambda s: None,
        run_one=fake_runner(
            [], {"t_none": 2.0, "t_draft": 1.0, "t_ngram": 1.6, "t_none_repeat": 2.0}
        ),
    )
    md = suite_markdown(summary)
    assert "Urdu / English words per second" in md and "Drift:" in md
    assert "3 of 3 replies identical" in md
    json.dumps(summary)  # the summary is plain data


def test_example_config_loads():
    cfg = load_config("configs/draft-suite-laptop.yaml").draft_suite
    labels = [s.label for s in cfg.setups]
    assert labels[0] == "stage4_none" and cfg.repeat_first
    assert all(s.baseline in labels for s in cfg.setups if s.baseline)
