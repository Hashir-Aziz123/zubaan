"""The Stage 6 benchmark report, from small synthetic results (no server, no model)."""

from __future__ import annotations

import json

import pytest

from zubaan.report.benchmark import (
    build_benchmark_markdown,
    english_rate_gap,
    laptop_summary,
    load_benchmark,
    reply_tokens_per_word,
    vllm_rows,
    vllm_section,
)


def row(setup, workload, lang, wps, **kw):
    return {"setup": setup, "workload": workload, "lang": lang, "n": 10, "words_per_second": wps,
            "decode_words_per_second": wps, "ttft_median_s": kw.pop("ttft", 1.0),
            "reading_words_per_second": 20.0, "prompt_tokens_per_word": kw.pop("ptw", 1.5),
            "hit_limit": kw.pop("hit", 0), "draft_accept_share": None, **kw}  # fmt: skip


def laptop():
    ref = {"vs_reference_speed_ratio_ci": [2.5, 3.1]}
    return {
        "setups": ["stock_q4", "stage4_q4", "stage4_q4_ngram"],
        "workloads": ["chat_greedy", "summarize"],
        "baseline_of": {"stock_q4": None, "stage4_q4": None, "stage4_q4_ngram": "stage4_q4"},
        "references": {"stage4_q4": "stock_q4"},
        "rows": [
            row("stock_q4", "chat_greedy", "urd", 3.0, hit=30),
            row("stock_q4", "chat_greedy", "eng", 8.0),
            row("stage4_q4", "chat_greedy", "urd", 9.0, hit=7, vs_reference_speed_ratio=2.8, **ref),
            row("stage4_q4", "chat_greedy", "eng", 8.5, vs_reference_speed_ratio=1.06,
                vs_reference_speed_ratio_ci=[0.99, 1.1]),
            row("stock_q4", "summarize", "urd", 2.7, ptw=3.25, ttft=4.32),
            row("stock_q4", "summarize", "eng", 6.9),
            row("stage4_q4", "summarize", "urd", 7.0, ptw=1.41, ttft=1.85,
                vs_reference_speed_ratio=2.6, **ref),
            row("stage4_q4", "summarize", "eng", 7.1, vs_reference_speed_ratio=1.03,
                vs_reference_speed_ratio_ci=[0.99, 1.07]),
            row("stage4_q4_ngram", "chat_greedy", "urd", 12.8, vs_baseline_speed_ratio=1.39,
                vs_baseline_speed_ratio_ci=[1.2, 1.6], identical="13/39"),
            row("stage4_q4_ngram", "chat_greedy", "eng", 7.7, vs_baseline_speed_ratio=0.87,
                vs_baseline_speed_ratio_ci=[0.7, 1.0], identical="12/19"),
        ],
        "drift": {"workload": "chat_greedy", "same_replies": {"n": 58, "identical": 58},
                  "urd": 0.9, "eng": 0.88},
    }  # fmt: skip


def rec(pid, lang, words, tokens, decode_s):
    return {"prompt_id": pid, "lang": lang, "words": words, "completion_tokens": tokens,
            "decode_s": decode_s, "total_s": decode_s + 0.1, "ttft_s": 0.1}  # fmt: skip


def vllm(eng_stock_s=1.0, mode=None):
    """stock: Urdu 30 tokens for 10 words, English 11 tokens for 10 words; Stage 4: Urdu 12."""
    runs = {}
    for setup, urd_tokens in (("stock", 31), ("stage4", 13)):
        eng_s = eng_stock_s if setup == "stock" else 1.0
        runs[(setup, "chat_c1")] = {
            "workload": {"concurrency": 1},
            "records": [rec("u", "urd", 10, urd_tokens, (urd_tokens - 1) / 30),
                        rec("e", "eng", 10, 11, eng_s)],
        }  # fmt: skip
    rows = [
        row("stage4", "chat_c1", "urd", 3.0, vs_reference_speed_ratio=2.5,
            vs_reference_speed_ratio_ci=[2.4, 2.6]),
        row("stage4", "chat_c1", "eng", 1.0, vs_reference_speed_ratio=1.0,
            vs_reference_speed_ratio_ci=[0.9, 1.1]),
    ]  # fmt: skip
    summary = {"setups": ["stock", "stage4"], "workloads": ["chat_c1"], "rows": rows,
               "references": {"stage4": "stock"}, "vllm": "0.34.0", "gpu": "Tesla T4",
               "concurrency": [1], "throughput": [], "mode": mode}  # fmt: skip
    if mode == "paired":
        summary["server_args"] = ["--no-enable-prefix-caching"]
    return {"summary": summary, "runs": runs}


def test_reply_tokens_per_word_and_equal_rate_ratio():
    # stock Urdu: 31 tokens / 10 words = 3.1; Stage 4: 13 / 10 = 1.3; at equal token rate the
    # Stage 4 model is 3.1 / 1.3 = 2.38x as fast in words per second.
    v = vllm()
    assert reply_tokens_per_word(v["runs"][("stock", "chat_c1")]["records"], "urd") == 3.1
    assert reply_tokens_per_word([], "urd") is None
    urd = next(r for r in vllm_rows(v) if r["lang"] == "urd")
    assert urd["equal_rate_ratio"] == pytest.approx(3.1 / 1.3)
    assert urd["rate_reference"] == pytest.approx(30.0) and urd["rate_setup"] == pytest.approx(30)


def test_english_rate_gap_flags_drift():
    # English: 10 decode tokens in 1.0 s (Stage 4) and 1.25 s (stock): 10 / 8 - 1 = 25% gap.
    drifted = vllm(eng_stock_s=1.25)
    assert english_rate_gap(vllm_rows(drifted)) == pytest.approx(0.25)
    text = vllm_section(drifted)
    assert "Drift check failed" in text and "25%" in text and "Prefix caching was on" in text
    clean = vllm_section(vllm(mode="paired"))
    assert "Drift check passed" in clean and "Prefix caching was off" in clean
    assert "alternating order" in clean


def test_laptop_summary_reads_the_numbers():
    text = "\n".join(laptop_summary(laptop()))
    assert "Urdu 2.60x to 2.80x as fast" in text
    assert "1.03x on summarization" in text
    assert "3.25 tokens per word" in text and "1.85 s instead of 4.32 s" in text
    assert "Stage 4 Q4_K_M + n-gram, 12.80 words per second" in text


def test_markdown_and_loading(tmp_path):
    bench = tmp_path / "bench"
    bench.mkdir()
    with pytest.raises(ValueError, match="bench run"):
        load_benchmark(bench)
    (bench / "bench_summary.json").write_text(json.dumps(laptop()), encoding="utf-8")
    data = load_benchmark(bench, tmp_path / "missing.json", tmp_path / "no_vllm")
    assert data["quality"] is None and data["vllm"] is None
    md = build_benchmark_markdown(data, chart=None)
    assert "| Stage 4 Q4_K_M | stock Q4_K_M | chat_greedy | **2.80x [2.50, 3.10]** |" in md
    assert "| Stage 4 Q4_K_M + n-gram | chat_greedy | 1.39x [1.20, 1.60]" in md
    assert "stock Q4_K_M 30 of 10" in md and "vLLM" not in md and "—" not in md
    data["vllm"] = vllm()
    assert "## Several requests at once" in build_benchmark_markdown(data, chart=None)


def test_cli_report_bench(tmp_path):
    from typer.testing import CliRunner

    from zubaan.cli import app

    bench = tmp_path / "bench"
    bench.mkdir()
    (bench / "bench_summary.json").write_text(json.dumps(laptop()), encoding="utf-8")
    pytest.importorskip("matplotlib")
    out = tmp_path / "report"
    args = ["report", "bench", "--bench-dir", str(bench), "--vllm-dir", str(tmp_path / "x")]
    result = CliRunner().invoke(app, [*args, "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert (out / "index.md").exists() and (out / "speed.png").exists()
