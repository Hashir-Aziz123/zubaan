"""Stage 5 report section on small hand-made results."""

from __future__ import annotations

import json

import pytest

from zubaan.draft.evaluate import evaluate
from zubaan.draft.speed import ACCEPTED_TOKENS, DRAFTS, tokens_per_pass
from zubaan.draft.suite import suite_rows, summarize_suite
from zubaan.report.drafting import (
    drafting_section,
    drafting_summary,
    load_draft_results,
    loop_rows,
    same_across_drafters,
    vllm_rows,
)

LOOP = " ".join(["a b c d e f g h"] * 3)


def rec(pid, lang, words, seconds, text="same", tokens=None, finish="stop"):
    return {
        "prompt_id": pid,
        "lang": lang,
        "words": words,
        "total_s": seconds,
        "text": text,
        "finish_reason": finish,
        "completion_tokens": tokens or words,
    }


def run(records, counters=None, clock=None):
    summary = {}
    for lang in ("urd", "eng"):
        rs = [r for r in records if r["lang"] == lang]
        summary[lang] = {
            "n": len(rs),
            "words_per_second": sum(r["words"] for r in rs) / sum(r["total_s"] for r in rs),
            "decode_words_per_second": None,
            "tokens_per_second": None,
        }
    out = {"summary": summary, "records": records, "spec_counters": counters}
    if clock:
        out["gpu_window"] = {"clocks_sm": {"median": clock}}
    return out


def laptop():
    """Urdu u1 ordinary, u2 hits the limit; English e1. The drafted setups are faster."""

    def recs(s, stock=False, text="same"):
        k = 0.5 if stock else 1.0
        return [
            rec("u1", "urd", int(20 * k), 4.0 * s, text),
            rec("u2", "urd", int(40 * k), 8.0 * s, LOOP, finish="length"),
            rec("e1", "eng", 10, 2.0 * s),
        ]

    results = {
        "stage4_none": run(recs(1.0)),
        "stage4_ngram": run(recs(0.8)),
        "stock_none": run(recs(1.0, stock=True)),
        "stock_draft": run(recs(1.1, stock=True, text="other")),
        "stage4_none_repeat": run(recs(1.0)),
    }
    base = {"stage4_ngram": "stage4_none", "stock_draft": "stock_none"}
    return results, summarize_suite(results, base, n_boot=200)


def gpu():
    def recs(text="same"):
        return [rec("u1", "urd", 20, 1.0, text, tokens=24), rec("e1", "eng", 10, 1.0, tokens=12)]

    def c(drafts, accepted):
        return {
            "urd": {DRAFTS: drafts, ACCEPTED_TOKENS: accepted},
            "eng": {DRAFTS: drafts / 2, ACCEPTED_TOKENS: accepted / 4},
        }

    runs = {
        "stage4_none": run(recs(), clock=465),
        "stage4_distilled": run(recs("x"), c(6.0, 12.0), clock=1020),
        "stage4_ngram": run(recs("x"), c(12.0, 6.0), clock=960),
        "stock_none": run(recs(), clock=480),
        "stock_draft": run(recs(), c(8.0, 10.0), clock=1035),
    }
    base = {k: None if k.endswith("_none") else k.split("_")[0] + "_none" for k in runs}
    rows = suite_rows(runs, base, 200)
    for r in rows:
        r["tokens_per_pass"] = tokens_per_pass(runs[r["setup"]], r["lang"])
        r["clocks_sm_median"] = runs[r["setup"]]["gpu_window"]["clocks_sm"]["median"]
    return runs, {"vllm": "0.34.0", "gpu": "Tesla T4", "k": 3, "rows": rows}


GATE = {"same_tokenizer": True, "drafter_rows": 161669, "target_rows": 161669}
EXPORT = {"gguf": {"parity": {"n_texts": 2045, "n_mismatch": 4, "n_nfc_only": 4,
                              "n_real_mismatch": 0}}}  # fmt: skip


def acc(drafter, thinking, alpha):
    return {"drafter": drafter, "text": "chat", "lang": "urd", "thinking": thinking,
            "part": "answer", "replies": "no_loop", "alpha": alpha,
            "ci": [alpha - 0.04, alpha + 0.04]}  # fmt: skip


ACCEPTANCE = [
    acc(d, t, a + (0.1 if t else 0))
    for t in (False, True)
    for d, a in (("untrained", 0.14), ("cpt", 0.64), ("distilled", 0.75))
]


@pytest.fixture(scope="module")
def data():
    results, suite = laptop()
    runs, vl = gpu()
    ev = evaluate(GATE, EXPORT, ACCEPTANCE, suite, "stock_draft", ["stage4_ngram"], "stock_none",
                  vl)  # fmt: skip
    return {
        "evaluate": ev,
        "suite": suite,
        "suite_records": {k: v["records"] for k, v in results.items()},
        "vllm": vl,
        "vllm_runs": runs,
    }


def test_loop_rows_split_by_the_baseline_reply(data):
    rows = {r["setup"]: r for r in loop_rows(data["suite"], data["suite_records"])}
    ng = rows["stage4_ngram"]
    assert ng["no_loop"]["n"] == 1 and ng["no_loop"]["speedup"] == pytest.approx(1 / 0.8)
    assert ng["loop_or_limit"]["n"] == 1


def test_vllm_rows_use_words_per_target_pass(data):
    rows = {r["setup"]: r for r in vllm_rows(data["vllm"], data["vllm_runs"])}
    # 24 tokens, 12 accepted: 12 passes for 20 words
    assert rows["stage4_distilled"]["words_per_pass"]["urd"] == pytest.approx(20 / 12)
    assert rows["stage4_none"]["words_per_pass"]["urd"] == pytest.approx(20 / 24)
    assert rows["stage4_none"]["tokens_per_pass"] is None
    assert rows["stage4_distilled"]["identical"] == (1, 2)
    sa = same_across_drafters(data["vllm"], data["vllm_runs"])
    assert sa == {"setups": ["stage4_distilled", "stage4_ngram"], "same": True, "n": 2}


def test_section_and_summary(data):
    md = drafting_section(data)
    assert "## Stage 5: drafters for the Urdu model" in md
    assert "| Stage 4 + n-gram | 6.25 |" in md  # 60 words in 0.8 x 12 s
    assert "| Stage 4 + distilled drafter | 2.958 |" not in md  # no hand-written numbers
    assert "| Stage 4 + distilled drafter | 3.000 | 1.667 |" in md  # 1 + 12/6, 20/12 words
    assert "The 2 drafter setups of the Stage 4 model wrote the same 2 replies" in md
    assert "median SM clock of 465 to 480 MHz and the drafter runs 960 to 1035" in md
    assert "1. **Lossless** (fail)" in md and "3. **Distillation helps** (pass)" in md
    s = drafting_summary(data["evaluate"])
    assert s.startswith("- Stage 5 built drafters") and "Stage 4 + n-gram" in s


def test_section_without_vllm_and_bad_input(data):
    md = drafting_section({k: data[k] for k in ("evaluate", "suite", "suite_records")})
    assert "On a GPU" not in md and "No vLLM speedup" not in md
    with pytest.raises(ValueError, match="no \\['speedup'\\]"):
        drafting_section({**data, "evaluate": {k: v for k, v in data["evaluate"].items()
                                               if k != "speedup"}})  # fmt: skip


def test_load_from_files_and_chart(data, tmp_path):
    suite_dir, vllm_dir = tmp_path / "suite", tmp_path / "vllm"
    suite_dir.mkdir()
    vllm_dir.mkdir()
    (tmp_path / "ev.json").write_text(json.dumps(data["evaluate"]), encoding="utf-8")
    (suite_dir / "suite_summary.json").write_text(json.dumps(data["suite"]), encoding="utf-8")
    for k, r in data["suite_records"].items():
        (suite_dir / f"{k}.json").write_text(json.dumps({"records": r}), encoding="utf-8")
    (vllm_dir / "vllm_summary.json").write_text(json.dumps(data["vllm"]), encoding="utf-8")
    for k, r in data["vllm_runs"].items():
        (vllm_dir / f"speed_{k}.json").write_text(json.dumps(r), encoding="utf-8")
    got = load_draft_results(
        tmp_path / "ev.json",
        suite_dir / "suite_summary.json",
        vllm_dir / "vllm_summary.json",
        tmp_path / "missing.json",
    )
    assert set(got["suite_records"]) == set(data["suite"]["setups"])
    assert set(got["vllm_runs"]) == set(data["vllm_runs"]) and "q4" not in got
    assert drafting_section(got) == drafting_section(data)
    assert load_draft_results(tmp_path / "missing.json", suite_dir / "suite_summary.json") is None

    pytest.importorskip("matplotlib")
    from zubaan.report.charts import drafting_speed_chart
    from zubaan.report.drafting import NAMES

    png = drafting_speed_chart(data["suite"]["rows"], data["suite"]["setups"], NAMES,
                               tmp_path / "speed.png")  # fmt: skip
    assert png.stat().st_size > 5000
    with pytest.raises(ValueError, match="no setup"):
        drafting_speed_chart([], ["x"], NAMES, tmp_path / "none.png")


def test_extension_report_takes_the_section(data):
    from test_report_extension import QUALITY, SWEEP

    from zubaan.report.extension import build_extension_markdown

    md = build_extension_markdown(SWEEP, QUALITY, draft=data)
    assert "## Stage 5: drafters for the Urdu model" in md
    assert "- Stage 5 built drafters" in md and "Stage 5's speeds are one laptop CPU" in md
