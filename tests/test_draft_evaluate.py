"""Stage 5 success checks on small hand-made results."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from zubaan.draft.evaluate import (
    check_distillation,
    check_lossless,
    check_speedup,
    check_vocabulary,
    evaluate,
    evaluate_markdown,
    urdu_gap,
)


def row(setup, lang, wps, speedup=None, ci=None, identical=None, different=None):
    return {
        "setup": setup,
        "lang": lang,
        "words_per_second": wps,
        "speedup": speedup,
        "speedup_ci": ci,
        "identical": identical,
        "different": different,
    }


def suite():
    return {
        "rows": [
            row("stock_none", "urd", 2.0),
            row("stock_none", "eng", 4.0),
            row("stock_draft", "urd", 2.2, 1.10, [0.95, 1.25], "39/39", []),
            row("stock_draft", "eng", 5.0, 1.25, [1.10, 1.40], "19/19", []),
            row("stage4_none", "urd", 5.0),
            row("stage4_none", "eng", 4.0),
            row("stage4_distilled", "urd", 6.0, 1.20, [1.05, 1.35], "39/39", []),
            row("stage4_distilled", "eng", 5.0, 1.25, [1.10, 1.40], "18/19", ["e3"]),
            row("stage4_ngram", "urd", 5.5, 1.10, [0.98, 1.20], "39/39", []),
            row("stage4_ngram", "eng", 4.1, 1.02, [0.97, 1.08], "19/19", []),
        ],
        "urdu_english_ratio": {
            "stock_none": 0.5,
            "stock_draft": 0.44,
            "stage4_none": 1.25,
            "stage4_distilled": 1.2,
            "stage4_ngram": 5.5 / 4.1,
        },
    }


def acc(drafter, thinking, alpha, lo, hi):
    return {
        "drafter": drafter,
        "text": "chat",
        "lang": "urd",
        "thinking": thinking,
        "part": "answer",
        "replies": "no_loop",
        "alpha": alpha,
        "ci": [lo, hi],
    }


ACCEPTANCE = [
    acc("untrained", False, 0.142, 0.073, 0.227),
    acc("cpt", False, 0.637, 0.594, 0.683),
    acc("distilled", False, 0.751, 0.710, 0.794),
    acc("untrained", True, 0.243, 0.160, 0.315),
    acc("cpt", True, 0.657, 0.616, 0.687),
    acc("distilled", True, 0.768, 0.736, 0.795),
    {**acc("distilled", False, 0.5, 0.4, 0.6), "replies": "all"},  # other rows are ignored
]
GATE = {"same_tokenizer": True, "drafter_rows": 161669, "target_rows": 161669}
EXPORT = {"gguf": {"parity": {"n_texts": 2045, "n_mismatch": 4, "n_nfc_only": 4,
                              "n_real_mismatch": 0}}}  # fmt: skip


def test_lossless_fails_on_one_different_reply():
    res = check_lossless(suite())
    assert not res["passed"] and res["different"] == {"stage4_distilled": ["e3"]}
    s = suite()
    s["rows"][7].update(identical="19/19", different=[])
    vllm = {"rows": [row("v", "urd", 1, identical="9/10"), row("v", "eng", 1, identical="5/10")]}
    res = check_lossless(s, vllm)
    assert res["passed"] and res["vllm"]["share_identical"] == pytest.approx(0.7)


def test_vocabulary():
    assert check_vocabulary(GATE, EXPORT)["passed"]
    bad = {"gguf": {"parity": {**EXPORT["gguf"]["parity"], "n_real_mismatch": 1}}}
    assert not check_vocabulary(GATE, bad)["passed"]
    assert not check_vocabulary({**GATE, "drafter_rows": 151669}, EXPORT)["passed"]


def test_distillation_needs_separated_intervals():
    assert check_distillation(ACCEPTANCE)["passed"]
    overlap = [dict(r) for r in ACCEPTANCE]
    overlap[1]["ci"] = [0.594, 0.72]  # cpt, thinking off, reaches into distilled's interval
    res = check_distillation(overlap)
    assert not res["passed"] and res["thinking"]["on"]["passed"]
    with pytest.raises(ValueError, match="expected one"):
        check_distillation(ACCEPTANCE[:2])


def test_speedup_needs_the_interval_above_one():
    res = check_speedup(suite())
    assert res["passed"] and res["above_one"] == ["stage4_distilled"]
    assert res["best"] == "stage4_distilled"
    s = suite()
    s["rows"][6]["speedup_ci"] = [0.99, 1.35]
    assert not check_speedup(s)["passed"]


def test_urdu_gap_picks_the_fastest_stage5_urdu_setup():
    g = urdu_gap(suite(), "stock_draft", ["stage4_distilled", "stage4_ngram"], "stock_none")
    assert g["best_stage5"]["setup"] == "stage4_distilled"
    assert g["ratio_change"] == pytest.approx(1.2 / 0.44)
    assert g["urdu_speed_vs_stock"] == pytest.approx(6.0 / 2.2)
    assert g["stock_no_drafter"]["ratio"] == 0.5
    with pytest.raises(ValueError, match="no Urdu/English ratio"):
        urdu_gap(suite(), "stock_draft", ["missing"], None)


def test_markdown_and_cli(tmp_path):
    res = evaluate(GATE, EXPORT, ACCEPTANCE, suite(), "stock_draft", ["stage4_distilled"])
    md = evaluate_markdown(res)
    assert "| 1. Lossless (llama.cpp) | FAIL | 173 of 174" in md
    assert "0.142 < 0.637 < 0.751" in md and "stage4_distilled 1.200" in md

    files = {
        "d.json": {"gate": GATE},
        "e.json": EXPORT,
        "a.json": ACCEPTANCE,
        "s.json": suite(),
    }
    for name, data in files.items():
        (tmp_path / name).write_text(json.dumps(data), encoding="utf-8")
    p = lambda n: (tmp_path / n).as_posix()  # noqa: E731
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        "draft_evaluate:\n"
        f"  distill_summary: {p('d.json')}\n  drafter_export: {p('e.json')}\n"
        f"  acceptance: {p('a.json')}\n  suite: {p('s.json')}\n  output: {p('out.json')}\n",
        encoding="utf-8",
    )
    from zubaan.cli import app

    out = CliRunner().invoke(app, ["draft", "evaluate", "--config", str(cfg)])
    assert out.exit_code == 0, out.output
    saved = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert saved["vocabulary"]["passed"] and (tmp_path / "out.md").exists()
