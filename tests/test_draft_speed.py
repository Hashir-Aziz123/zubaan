"""Speed measurement with fake streams and a fake clock (no server)."""

import json

import pytest

from zubaan.draft.speed import (
    answer_words,
    compare_outputs,
    counter_delta,
    llama_server_spec_command,
    measure,
    parse_prometheus,
    parse_sse,
    spec_counters,
    speedup,
    stream_chat,
    summarize_speed,
    vllm_command,
)
from zubaan.tune.chat_check import ChatPrompt


def _event(content=None, finish=None, **extra):
    choice = {"delta": {"content": content} if content is not None else {}, "finish_reason": finish}
    return ("data: " + json.dumps({"choices": [choice], **extra}) + "\n").encode()


def fake_stream(pieces, usage=7, timings=None, seen=None):
    def stream(url, body, timeout):
        if seen is not None:
            seen.append((url, body))
        yield b": keep-alive\n"
        for p in pieces:
            yield _event(p)
        yield _event(finish="stop")
        last = {"choices": [], "usage": {"completion_tokens": usage}}
        if timings:
            last["timings"] = timings
        yield ("data: " + json.dumps(last) + "\n").encode()
        yield b"data: [DONE]\n"

    return stream


def ticking(step=0.5):
    t = [0.0]

    def clock():
        t[0] += step
        return t[0]

    return clock


def test_parse_sse_stops_at_done():
    lines = [b'data: {"a": 1}\n', b"\n", "data: [DONE]", b'data: {"b": 2}']
    assert list(parse_sse(lines)) == [{"a": 1}]


def test_stream_chat_times_and_joins_the_reply():
    seen = []
    t = stream_chat(
        "http://x/",
        {"model": "m"},
        stream=fake_stream(["Hel", "lo"], timings={"draft_n": 4, "draft_n_accepted": 3}, seen=seen),
        clock=ticking(),
    )
    url, body = seen[0]
    assert url == "http://x/v1/chat/completions" and body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert t.text == "Hello" and t.finish_reason == "stop" and t.completion_tokens == 7
    # clock: start 0.5, first text 1.0, end 1.5
    assert t.ttft_s == pytest.approx(0.5) and t.total_s == pytest.approx(1.0)
    assert t.decode_s == pytest.approx(0.5)
    assert t.timings == {"draft_n": 4, "draft_n_accepted": 3}


def test_answer_words_drops_the_think_block_and_counts_urdu():
    assert answer_words("<think>\n\n</think>\n\nThe cat sat.") == 3
    assert answer_words("پاکستان کا دارالحکومت اسلام آباد ہے۔") == 6


def test_measure_and_summarize():
    prompts = [
        ChatPrompt("u1", "urd", "factual", ("سوال",), "urd"),
        ChatPrompt("e1", "eng", "factual", ("Question?",), "eng"),
    ]
    stream = fake_stream(
        ["one two ", "three four"], usage=8, timings={"draft_n": 10, "draft_n_accepted": 6}
    )
    recs = measure(
        "http://x", "m", prompts, max_tokens=16, warmup=1, stream=stream, clock=ticking()
    )
    assert [r["prompt_id"] for r in recs] == ["u1", "e1"]
    assert recs[0]["words"] == 4 and recs[0]["lang"] == "urd"
    s = summarize_speed(recs)
    assert s["all"]["n"] == 2 and s["urd"]["n"] == 1
    # each request: 1.0 s total, 0.5 s after the first text
    assert s["all"]["words_per_second"] == pytest.approx(4.0)
    assert s["all"]["decode_words_per_second"] == pytest.approx(8.0)
    assert s["all"]["tokens_per_second"] == pytest.approx(8.0)
    assert s["all"]["draft_accept_share"] == pytest.approx(0.6)
    with pytest.raises(ValueError):
        measure("http://x", "m", prompts, max_tokens=0, stream=stream)


def test_speedup_and_lossless_check():
    base = {"urd": {"words_per_second": 2.0}, "eng": {"words_per_second": 4.0}}
    fast = {"urd": {"words_per_second": 3.0}, "eng": {"words_per_second": None}}
    assert speedup(fast, base) == {"urd": 1.5}
    a = [{"prompt_id": "p1", "text": "x"}, {"prompt_id": "p2", "text": "y"}]
    b = [
        {"prompt_id": "p1", "text": "x"},
        {"prompt_id": "p2", "text": "z"},
        {"prompt_id": "p3", "text": "q"},
    ]
    out = compare_outputs(a, b)
    assert out == {"n": 2, "identical": 1, "share_identical": 0.5, "different": ["p2"]}


def test_prometheus_counters():
    page = """# HELP vllm:spec_decode_num_draft_tokens_total x
vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="m"} 120.0
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="m"} 80.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="0"} 50.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="1"} 30.0
vllm:num_requests_running{engine="0"} 0.0
"""
    m = parse_prometheus(page)
    assert m["vllm:spec_decode_num_accepted_tokens_per_pos_total"] == 80.0
    c = spec_counters(page)
    assert set(c) == {
        "vllm:spec_decode_num_draft_tokens_total",
        "vllm:spec_decode_num_accepted_tokens_total",
        "vllm:spec_decode_num_accepted_tokens_per_pos_total",
    }
    assert (
        counter_delta({"vllm:spec_decode_num_draft_tokens_total": 20.0}, c)[
            "vllm:spec_decode_num_draft_tokens_total"
        ]
        == 100.0
    )


def test_server_commands():
    cmd = vllm_command("m", "s", {"method": "ngram", "num_speculative_tokens": 3})
    assert cmd[:3] == ["vllm", "serve", "m"]
    assert cmd[cmd.index("--tensor-parallel-size") + 1] == "1"
    assert json.loads(cmd[cmd.index("--speculative-config") + 1])["method"] == "ngram"
    assert "--speculative-config" not in vllm_command("m", "s")
    tail = vllm_command("m", "s", None, 4096, 0.45, 8001, ["--no-enable-prefix-caching"])
    assert tail[-1] == "--no-enable-prefix-caching" and tail[tail.index("--port") + 1] == "8001"

    c = llama_server_spec_command("srv", "t.gguf", "a", draft_gguf="d.gguf", draft_max=4)
    assert c[c.index("-md") + 1] == "d.gguf" and c[c.index("--spec-type") + 1] == "draft-simple"
    assert c[c.index("--spec-draft-n-max") + 1] == "4" and "--jinja" in c
    n = llama_server_spec_command("srv", "t.gguf", "a", spec_type="ngram-simple")
    assert "-md" not in n and n[n.index("--spec-type") + 1] == "ngram-simple"
    with pytest.raises(ValueError, match="needs a draft model"):
        llama_server_spec_command("srv", "t.gguf", "a", spec_type="draft-simple")


def test_select_prompts_takes_the_first_n_per_language():
    from zubaan.draft.speed import select_prompts
    from zubaan.tune.chat_check import load_prompts

    prompts, _ = load_prompts()
    chosen = select_prompts(prompts, 3)
    langs = [p.reply_lang for p in chosen]
    assert langs.count("urd") == 3 and langs.count("eng") == 3
    assert select_prompts(prompts, None) == [p for p in prompts if p.reply_lang]
    with pytest.raises(ValueError):
        select_prompts(prompts, 0)


def test_run_speed_against_a_running_server(tmp_path, monkeypatch):
    from zubaan.config import DraftSpeedConfig
    from zubaan.draft import speed

    pages = iter(f"vllm:spec_decode_num_draft_tokens_total {v}\n" for v in (10, 70, 70, 100))
    monkeypatch.setattr(speed, "fetch_metrics", lambda url: next(pages))
    cfg = DraftSpeedConfig(label="t", per_lang=2, output=tmp_path / "s.json")
    result = speed.run_speed(cfg, log=lambda s: None, stream=fake_stream(["a b c"]))
    assert result["prompts"]["used"] == 4 and result["server"]["runtime"] == "external"
    assert result["spec_counters"] == {
        "urd": {"vllm:spec_decode_num_draft_tokens_total": 60.0},
        "eng": {"vllm:spec_decode_num_draft_tokens_total": 30.0},
    }
    assert result["summary"]["urd"]["n"] == 2 and result["summary"]["eng"]["words"] == 6
    saved = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))
    assert saved["settings"]["enable_thinking"] is False and len(saved["records"]) == 4


def _result(wps_u, wps_e, texts, counters=None):
    recs = [
        {"prompt_id": pid, "lang": lang, "text": t}
        for (pid, lang), t in zip([("u1", "urd"), ("e1", "eng")], texts, strict=True)
    ]
    summary = {
        "urd": {
            "n": 1,
            "words_per_second": wps_u,
            "decode_words_per_second": None,
            "tokens_per_second": 9.0,
        },
        "eng": {
            "n": 1,
            "words_per_second": wps_e,
            "decode_words_per_second": None,
            "tokens_per_second": 9.0,
        },
    }
    return {"summary": summary, "records": recs, "spec_counters": counters}


def test_setup_rows_and_ratios():
    from zubaan.draft.speed import rows_markdown, setup_rows, urdu_english_ratio

    counters = {
        "urd": {
            "vllm:spec_decode_num_draft_tokens_total": 30.0,
            "vllm:spec_decode_num_accepted_tokens_total": 12.0,
            "vllm:spec_decode_num_drafts_total": 10.0,
        }
    }
    results = {
        "stage4": _result(2.0, 4.0, ["a", "b"]),
        "stage4_draft": _result(3.0, 4.0, ["a", "c"], counters),
    }
    rows = setup_rows(results, {"stage4_draft": "stage4", "stage4": "stage4"})
    by = {(r["setup"], r["lang"]): r for r in rows}
    assert by[("stage4", "urd")]["speedup"] is None
    assert by[("stage4_draft", "urd")]["speedup"] == pytest.approx(1.5)
    assert by[("stage4_draft", "urd")]["share_identical"] == 1.0
    assert by[("stage4_draft", "eng")]["share_identical"] == 0.0
    assert by[("stage4_draft", "urd")]["acceptance"] == pytest.approx(0.4)
    assert by[("stage4_draft", "eng")]["acceptance"] is None
    # 10 drafting steps produced 10 own tokens plus 12 accepted ones
    assert by[("stage4_draft", "urd")]["tokens_per_pass"] == pytest.approx(2.2)
    assert by[("stage4", "urd")]["tokens_per_pass"] is None
    ratios = urdu_english_ratio(results)
    assert ratios == {"stage4": 0.5, "stage4_draft": 0.75}
    md = rows_markdown(rows, ratios)
    assert "| stage4_draft | urd | 1 | 3.00 |" in md and "| stage4_draft | 0.750 |" in md


def test_words_per_pass_counts_target_passes():
    from zubaan.draft.speed import ACCEPTED_TOKENS, words_per_pass

    recs = [
        {"lang": "urd", "words": 12, "completion_tokens": 20},
        {"lang": "urd", "words": 6, "completion_tokens": 10},
        {"lang": "eng", "words": 5, "completion_tokens": 4},
    ]
    # 30 tokens, 18 of them accepted drafts: 12 passes for 18 words
    res = {"records": recs, "spec_counters": {"urd": {ACCEPTED_TOKENS: 18.0}}}
    assert words_per_pass(res, "urd") == pytest.approx(1.5)
    assert words_per_pass(res, "eng") == pytest.approx(5 / 4)  # no counters: one pass per token
    assert words_per_pass({"records": recs}, "urd") == pytest.approx(18 / 30)
    with pytest.raises(ValueError, match="no hin records"):
        words_per_pass(res, "hin")
    with pytest.raises(ValueError, match="no target pass"):
        words_per_pass({**res, "spec_counters": {"urd": {ACCEPTED_TOKENS: 30.0}}}, "urd")


def test_decode_rates_and_profile():
    from zubaan.draft.speed import decode_rates, rate_profile

    recs = [
        {"completion_tokens": 101, "total_s": 2.5, "ttft_s": 0.5},  # 50 tokens/s
        {"completion_tokens": 5, "total_s": 1.0, "ttft_s": 0.1},  # too short
        {"completion_tokens": 41, "total_s": 2.1, "ttft_s": 0.1},  # 20 tokens/s
        {"completion_tokens": 21, "total_s": 1.1, "ttft_s": 0.1},  # 20 tokens/s
        {"completion_tokens": 21, "total_s": 1.1, "ttft_s": 0.1},  # 20 tokens/s
    ]
    assert decode_rates(recs) == pytest.approx([50.0, 20.0, 20.0, 20.0])
    p = rate_profile(recs)
    assert p["n"] == 4 and p["median"] == pytest.approx(20.0)
    assert p["first_quarter"] == pytest.approx(50.0) and p["last_quarter"] == pytest.approx(20.0)
    assert rate_profile([])["median"] is None


def test_gpu_log_and_window():
    from zubaan.draft.speed import gpu_window, parse_gpu_log

    fields = ("clocks_sm", "temperature", "throttle")
    text = "100.0, 1590, 60, 0x0000\n101.0, 585, 85, 0x0020\nbad line\n102.0, [N/A], 86, 0x0020\n"
    samples = parse_gpu_log(text, fields)
    assert len(samples) == 3 and samples[1]["clocks_sm"] == 585.0
    assert samples[2]["clocks_sm"] == "[N/A]"
    w = gpu_window(samples, 100.5, 102.0)
    assert w["samples"] == 2 and w["clocks_sm"]["median"] == 585.0
    assert w["temperature"]["max"] == 86.0 and w["throttle"] == ["0x0020"]
    assert gpu_window(samples, 200, 300) == {"samples": 0}


def test_diagnosis_markdown():
    from zubaan.draft.speed import diagnosis_markdown

    diag = {
        "default": {
            "measured": True,
            "profile": {"median": 16.2, "first_quarter": 40.0, "last_quarter": 15.9},
            "profile_eng": {"median": 16.0},
            "ttft_median": 0.104,
            "gpu": {
                "clocks_sm": {"median": 585.0, "min": 585.0},
                "temperature": {"max": 86.0},
                "throttle": ["0x0020"],
            },
        },
        "broken": {"measured": False},
    }
    md = diagnosis_markdown(diag)
    assert "| default | yes | 16.2 | 40.0 | 15.9 | 16.0 | 0.104 | 585, 585 | 86 | 0x0020 |" in md
    assert "| broken | no |" in md


def test_clock_reasons():
    from zubaan.draft.speed import clock_reasons

    assert clock_reasons("0x0000000000000004") == ["sw_power_cap"]
    assert clock_reasons("0x0000000000000000") == []
    assert clock_reasons("0x0000000000000041") == ["gpu_idle", "hw_thermal_slowdown"]
    assert clock_reasons("0x1000") == ["unknown_0x1000"]
    with pytest.raises(ValueError, match="hex clock reason"):
        clock_reasons("[N/A]")


class _FakeSmi:
    """Stands in for subprocess.run on nvidia-smi: answers queries, refuses or accepts changes."""

    def __init__(self, enforced: str, allow: bool):
        self.enforced, self.allow, self.calls = enforced, allow, []

    def __call__(self, cmd, **kwargs):
        import subprocess

        args = cmd[1:]
        self.calls.append(args)
        if args[0].startswith("--query-gpu"):
            out = f"{self.enforced}, {self.enforced}, 70.00, 70.00, 300, 1590, 79\n"
            return subprocess.CompletedProcess(cmd, 0, out, "")
        if not self.allow:
            return subprocess.CompletedProcess(cmd, 4, "", "Insufficient Permissions")
        if "-pl" in args:
            self.enforced = args[args.index("-pl") + 1]
        return subprocess.CompletedProcess(cmd, 0, "ok", "")


def test_probe_gpu_limits_refused():
    from zubaan.draft.speed import probe_gpu_limits

    smi = _FakeSmi("60.00", allow=False)
    p = probe_gpu_limits(gpu=0, lock_mhz=585, run=smi)
    assert p["before"]["enforced.power.limit"] == 60.0 and p["before"]["clocks.max.sm"] == 1590.0
    assert p["allowed"] == {"power_limit": False, "clock_lock": False}
    assert p["power_limit"]["reset"] is None
    assert "Insufficient Permissions" in p["clock_lock"]["lock"]["output"]


def test_probe_gpu_limits_allowed_and_reset():
    from zubaan.draft.speed import probe_gpu_limits

    smi = _FakeSmi("60.00", allow=True)
    p = probe_gpu_limits(gpu=1, lock_mhz=585, run=smi)
    assert p["allowed"] == {"power_limit": True, "clock_lock": True}
    assert p["power_limit"]["after"]["enforced.power.limit"] == 70.0
    assert ["-i", "1", "-pl", "60"] in smi.calls  # the old limit is restored
    assert ["-i", "1", "-lgc", "585,585"] in smi.calls and ["-i", "1", "-rgc"] in smi.calls


def test_probe_gpu_limits_at_max_and_bad_lock():
    from zubaan.draft.speed import probe_gpu_limits

    p = probe_gpu_limits(run=_FakeSmi("70.00", allow=True))
    assert "skipped" in p["power_limit"] and p["allowed"] == {
        "power_limit": None,
        "clock_lock": None,
    }
    with pytest.raises(ValueError, match="lock_mhz"):
        probe_gpu_limits(lock_mhz=0, run=_FakeSmi("70.00", allow=True))
