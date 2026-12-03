"""zubaan bench: prompt sets, timed requests, summaries, the resumable run (no server)."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import pytest

from zubaan.bench.runner import (
    BenchItem,
    bench_markdown,
    load_items,
    paired_ttft_ratio,
    request_seed,
    run_bench,
    run_requests,
    summarize_items,
    summarize_workload,
    write_items,
)
from zubaan.config import BenchConfig, BenchWorkload, load_config


def sse(text, prompt_tokens=10, completion_tokens=5):
    def stream(url, body, timeout):
        yield ("data: " + json.dumps({"choices": [{"delta": {"content": text}}]}) + "\n").encode()
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}
        last = {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": usage}
        yield ("data: " + json.dumps(last) + "\n").encode()
        yield b"data: [DONE]\n"

    return stream


def rec(pid, lang, words, total, ttft, prompt_words=10, text="same"):
    return {"prompt_id": pid, "lang": lang, "words": words, "total_s": total, "ttft_s": ttft,
            "decode_s": total - ttft, "prompt_words": prompt_words, "text": text,
            "finish_reason": "stop", "completion_tokens": words, "prompt_tokens": 2 * prompt_words,
            "timings": None}  # fmt: skip


def belebele(link, passage, q=1):
    return {"link": link, "question_number": q, "flores_passage": passage}


def test_summarize_items_match_passages_by_link():
    urd = [belebele("a", "متن اول", 1), belebele("a", "متن اول", 2), belebele("b", "متن دوم")]
    eng = [belebele("b", "second text"), belebele("a", "first text", 1)]
    eng.append(belebele("a", "first text", 2))
    items = summarize_items(urd, eng, 2)
    assert [i.id for i in items] == ["sum-01-urd", "sum-01-eng", "sum-02-urd", "sum-02-eng"]
    assert items[1].messages[0]["content"].endswith("first text")
    assert items[0].messages[0]["content"].startswith("درج ذیل")
    assert items[1].prompt_words == 9 + 2  # 9 instruction words + 2 passage words
    with pytest.raises(ValueError, match="only 2 distinct"):
        summarize_items(urd, eng, 3)
    with pytest.raises(ValueError, match="no English passage"):
        summarize_items([belebele("z", "x")], eng, 1)


def test_items_round_trip(tmp_path):
    items = [BenchItem("x-1", "eng", ({"role": "user", "content": "one two"},))]
    write_items(items, tmp_path / "s.jsonl", {"dataset": "t"})
    back, meta = load_items(tmp_path / "s.jsonl")
    assert back == items and meta["n"] == 1 and len(meta["sha256"]) == 64
    (tmp_path / "bad.jsonl").write_text('{"id": 1}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="no header"):
        load_items(tmp_path / "bad.jsonl")


def test_run_requests_seeds_sampled_requests_and_times_them():
    seen = []

    def stream(url, body, timeout):
        seen.append(body)
        yield from sse("a b c")(url, body, timeout)

    items = [BenchItem(f"p{i}", "eng", ({"role": "user", "content": "hi there"},)) for i in (1, 2)]
    w = BenchWorkload(name="s", kind="chat", temperature=0.7, top_p=0.8, top_k=20, seed=3)
    recs, wall = run_requests("http://x", "m", items, w, stream=stream)
    assert [r["prompt_id"] for r in recs] == ["p1", "p2"] and wall > 0
    assert seen[0]["seed"] == request_seed(3, "p1") != seen[1]["seed"]
    assert recs[0]["words"] == 3 and recs[0]["prompt_words"] == 2 and recs[0]["prompt_tokens"] == 10
    greedy = BenchWorkload(name="g", kind="chat")
    recs, _ = run_requests("http://x", "m", items, greedy.model_copy(update={"concurrency": 2}),
                           stream=sse("x"))  # fmt: skip
    assert [r["prompt_id"] for r in recs] == ["p1", "p2"] and recs[0]["seed"] is None


def test_summary_reading_speed_worked_example():
    # Two Urdu requests: 100 and 300 prompt words, TTFT 1 s and 2 s: 400 / 3 = 133.3 words/s.
    recs = [rec("a", "urd", 20, 5.0, 1.0, 100), rec("b", "urd", 40, 7.0, 2.0, 300)]
    s = summarize_workload(recs, wall_s=12.0)
    assert s["urd"]["reading_words_per_second"] == pytest.approx(400 / 3)
    assert s["urd"]["words_per_second"] == pytest.approx(60 / 12)
    assert s["urd"]["ttft_median_s"] == pytest.approx(1.5)
    assert s["urd"]["prompt_tokens_per_word"] == pytest.approx(2.0)
    assert s["all"]["throughput_words_per_second"] == pytest.approx(5.0)


def test_paired_ttft_ratio():
    base = [rec("a", "urd", 1, 3, 2.0), rec("b", "urd", 1, 3, 4.0)]
    fast = [rec("a", "urd", 1, 3, 1.0), rec("b", "urd", 1, 3, 2.0)]
    assert paired_ttft_ratio(base, fast, "urd") == pytest.approx(2.0)
    assert paired_ttft_ratio(base, fast, "eng") is None


def _cfg(tmp_path, items_file):
    return BenchConfig(
        setups=[
            {"label": "stock", "gguf": "s.gguf"},
            {"label": "s4", "gguf": "t.gguf"},
            {"label": "s4_ngram", "gguf": "t.gguf", "spec_type": "ngram-simple", "baseline": "s4"},
        ],
        workloads=[
            {"name": "chat", "kind": "chat", "per_lang": 1},
            {"name": "sum", "kind": "items", "items": str(items_file)},
        ],
        references={"s4": "stock"},
        output_dir=tmp_path / "out",
        n_boot=200,
    )


def test_run_bench_resumes_and_compares(tmp_path):
    items = [BenchItem(f"x-{lang}", lang, ({"role": "user", "content": "a b c d"},))
             for lang in ("urd", "eng")]  # fmt: skip
    write_items(items, tmp_path / "sum.jsonl", {"dataset": "t"})
    cfg = _cfg(tmp_path, tmp_path / "sum.jsonl")
    started = []

    @contextmanager
    def serve(cfg, setup, label, log):
        started.append(label)
        yield {"url": cfg.server_url, "runtime": "fake"}

    summary = run_bench(cfg, log=lambda s: None, serve=serve, stream=sse("one two"))
    assert started == ["stock", "s4", "s4_ngram", "stock_repeat"]
    rows = {(r["setup"], r["workload"], r["lang"]): r for r in summary["rows"]}
    ng = rows[("s4_ngram", "chat", "urd")]
    assert ng["identical"] == "1/1" and ng["vs_baseline_speed_ratio"] is not None
    assert rows[("s4", "sum", "eng")]["vs_reference_ttft_ratio"] is not None
    assert summary["drift"]["same_replies"]["identical"] == 2
    assert (cfg.output_dir / "s4__sum.json").exists()
    assert "### sum" in bench_markdown(summary)

    started.clear()
    run_bench(cfg, log=lambda s: None, serve=serve, stream=sse("one two"))
    assert started == []  # everything kept
    other = cfg.model_copy(update={"threads": 2})
    with pytest.raises(ValueError, match="other settings"):
        run_bench(other, log=lambda s: None, serve=serve, stream=sse("x"))


def test_config_checks():
    base = {
        "setups": [{"label": "a", "gguf": "a.gguf"}],
        "workloads": [{"name": "w", "kind": "chat"}],
    }
    assert BenchConfig(**base).server_args == ["--cache-ram", "0"]  # no prompt cache
    for bad, msg in (
        ({"workloads": [{"name": "w", "kind": "items"}]}, "needs an items file"),
        ({"workloads": [{"name": "w", "kind": "x"}]}, "chat or items"),
        ({"setups": [{"label": "a__b", "gguf": "a"}]}, "separates"),
        ({"references": {"a": "z"}}, "two different setups"),
    ):
        with pytest.raises(ValueError, match=msg):
            BenchConfig(**{**base, **bad})


def test_example_config_loads():
    cfg = load_config(Path(__file__).parent.parent / "configs" / "bench-laptop.yaml").bench
    assert cfg is not None and cfg.references
    assert {w.name for w in cfg.workloads} >= {"chat_greedy", "summarize"}


def test_throughput_rows():
    from zubaan.bench.runner import throughput_markdown, throughput_rows

    recs = [rec("a", "urd", 30, 3.0, 1.0), rec("b", "eng", 30, 3.0, 2.0)]
    res = {"workload": {"concurrency": 4}, "summary": summarize_workload(recs, wall_s=4.0),
           "gpu_window": {"clocks_sm": {"median": 990}}}  # fmt: skip
    rows = throughput_rows({("stage4", "chat_c4"): res})
    assert rows[0]["throughput_words_per_second"] == pytest.approx(15.0)
    assert rows[0]["concurrency"] == 4 and rows[0]["clocks_sm_median"] == 990
    assert "| stage4 | chat_c4 | 4 | 2 | 4.0 | 15.0 |" in throughput_markdown(rows)


def test_interleave_langs_alternates_and_keeps_each_order():
    from zubaan.bench.runner import interleave_langs, workload_items

    msg = ({"role": "user", "content": "x"},)
    items = [BenchItem(i, i[0] == "u" and "urd" or "eng", msg) for i in ("u1", "u2", "u3", "e1")]
    assert [i.id for i in interleave_langs(items)] == ["u1", "e1", "u2", "u3"]
    assert interleave_langs([]) == []
    w = BenchWorkload(name="c", kind="chat", order="interleave")
    sent, _ = workload_items(w)
    assert [i.lang for i in sent[:4]] == ["urd", "eng", "urd", "eng"]
    assert sorted(i.id for i in sent) == sorted(i.id for i in workload_items(
        BenchWorkload(name="c", kind="chat"))[0])  # fmt: skip
    with pytest.raises(ValueError, match="file or interleave"):
        BenchWorkload(name="c", kind="chat", order="shuffle")


def test_bench_key_leaves_out_the_default_order(tmp_path):
    from zubaan.bench.runner import bench_key

    cfg = _cfg(tmp_path, tmp_path / "sum.jsonl")
    w = cfg.workloads[0]
    assert "order" not in bench_key(cfg, cfg.setups[0], w)["workload"]  # old results still match
    w2 = w.model_copy(update={"order": "interleave"})
    assert bench_key(cfg, cfg.setups[0], w2)["workload"]["order"] == "interleave"


def test_run_order_alternates_setups_per_workload():
    from zubaan.bench.runner import run_order

    assert run_order(["a", "b"], ["w1", "w2", "w3"]) == [
        ("a", "w1"), ("b", "w1"), ("b", "w2"), ("a", "w2"), ("a", "w3"), ("b", "w3")]  # fmt: skip
    assert run_order(["a", "b"], ["w1", "w2"], paired=False) == [
        ("a", "w1"), ("a", "w2"), ("b", "w1"), ("b", "w2")]  # fmt: skip


def test_heat_soak_generates_until_the_time_is_up():
    from zubaan.bench.runner import heat_soak

    t = [0.0]
    bodies = []

    def clock():
        return t[0]

    def stream(url, body, timeout):
        bodies.append(body)
        t[0] += 1.0
        yield from sse("a b")(url, body, timeout)

    out = heat_soak("http://x", "m", 5.0, concurrency=1, stream=stream, clock=clock)
    assert out["requests"] == 5 and out["concurrency"] == 1
    assert bodies[0]["temperature"] == 0.0 and bodies[0]["max_tokens"] == 512
    with pytest.raises(ValueError, match="positive"):
        heat_soak("http://x", "m", 0)


def test_decode_token_rows_worked_example():
    from zubaan.bench.runner import decode_token_markdown, decode_token_rows

    # (completion tokens - 1) summed over decode seconds summed: (21 - 1 + 41 - 1) / (1 + 2) = 20
    a = dict(rec("a", "eng", 21, 1.5, 0.5), completion_tokens=21)
    b = dict(rec("b", "eng", 41, 2.5, 0.5), completion_tokens=41)
    rows = decode_token_rows({("stage4", "w"): {"records": [a, b]}})
    assert len(rows) == 1 and rows[0]["decode_tokens_per_second"] == pytest.approx(20.0)
    assert "| stage4 | w | eng | 2 | 62 | 20.0 |" in decode_token_markdown(rows)
