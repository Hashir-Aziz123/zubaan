"""draft/replies.py: the target's replies for distillation, against a fake chat server."""

from __future__ import annotations

import threading

import pytest

from zubaan.draft.replies import (
    MAX_TOKENS_NO_THINK,
    MAX_TOKENS_THINK,
    eval_overlap,
    generate_replies,
    kept_replies,
    prompt_messages,
    reply_jobs,
    server_of,
    summarize_replies,
)
from zubaan.tune.client import ChatClient


def conv(rid, lang="urd", thinking=False, question="سوال کیا ہے", fmt="standalone"):
    return {
        "id": rid,
        "question_id": rid + "-q",
        "passage_id": "p1",
        "lang": lang,
        "format": fmt,
        "kind": "factual",
        "thinking": thinking,
        "teacher": "qwen3-14b-awq",
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": "the teacher's answer"},
        ],
    }


class FakeServer:
    """Records request bodies; replies with a think block when thinking is on."""

    def __init__(self, name, fail_on=None, finish="stop"):
        self.name, self.fail_on, self.finish = name, fail_on, finish
        self.bodies = []
        self.lock = threading.Lock()

    def __call__(self, url, body, timeout):
        with self.lock:
            self.bodies.append(body)
        text = body["messages"][-1]["content"]
        if self.fail_on and self.fail_on in text:
            raise ConnectionError("server down")
        think = body["chat_template_kwargs"]["enable_thinking"]
        content = ("<think>\nsoch\n</think>\n\n" if think else "") + f"{self.name}: {text}"
        return {
            "choices": [{"message": {"content": content}, "finish_reason": self.finish}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 7},
        }


def test_prompt_drops_only_the_final_assistant_turn():
    assert prompt_messages(conv("a")) == [{"role": "user", "content": "سوال کیا ہے"}]
    bare = {"messages": [{"role": "user", "content": "q"}]}
    assert prompt_messages(bare) == bare["messages"]
    with pytest.raises(ValueError, match="last message"):
        prompt_messages({"messages": [{"role": "assistant", "content": "x"}] * 2})


def test_jobs_keep_the_fields_and_refuse_bad_records():
    job = reply_jobs([conv("a", thinking=True)])[0]
    assert job["id"] == "a" and job["thinking"] is True and job["format"] == "standalone"
    assert "teacher" not in job and job["prompt"][-1]["role"] == "user"
    with pytest.raises(ValueError, match="duplicate"):
        reply_jobs([conv("a"), conv("a")])
    bad = conv("b")
    bad["thinking"] = "yes"
    with pytest.raises(ValueError, match="boolean thinking"):
        reply_jobs([bad])


def test_server_of_is_stable_and_spreads_jobs():
    ids = [f"urd-{i}-s0-think" for i in range(400)]
    first = [server_of(i, 2) for i in ids]
    assert first == [server_of(i, 2) for i in ids]
    assert 150 < sum(first) < 250
    assert server_of("x", 1) == 0
    with pytest.raises(ValueError):
        server_of("x", 0)


def test_generate_replies_greedy_with_the_chat_check_limits():
    servers = [FakeServer("s0"), FakeServer("s1")]
    clients = [ChatClient("http://x", "stage4", post=s) for s in servers]
    records = [conv(f"c{i}", thinking=i % 2 == 0, question=f"q{i}") for i in range(20)]
    seen = []
    out = generate_replies(
        clients, reply_jobs(records), "stage4", workers=4, on_record=seen.append, log=lambda s: 0
    )
    assert [r["id"] for r in out] == [r["id"] for r in records] and len(seen) == 20
    bodies = servers[0].bodies + servers[1].bodies
    assert all(b["temperature"] == 0.0 for b in bodies) and servers[0].bodies and servers[1].bodies
    for b in bodies:
        think = b["chat_template_kwargs"]["enable_thinking"]
        assert b["max_tokens"] == (MAX_TOKENS_THINK if think else MAX_TOKENS_NO_THINK)
        assert [m["role"] for m in b["messages"]] == ["user"]  # never the teacher's answer
    r0 = out[0]
    assert r0["teacher"] == "stage4" and r0["error"] is None and r0["completion_tokens"] == 7
    assert r0["messages"][-1]["content"].startswith("<think>\nsoch\n</think>")
    assert out[1]["messages"][-1]["content"].endswith(": q1")
    name = f"s{server_of('c1', 2)}"
    assert out[1]["messages"][-1]["content"] == f"{name}: q1"


def test_failed_requests_are_recorded_and_dropped():
    clients = [ChatClient("http://x", "t", post=FakeServer("s", fail_on="bad"))]
    records = [conv("a", question="good"), conv("b", question="bad one")]
    out = generate_replies(clients, reply_jobs(records), "stage4", log=lambda s: 0)
    assert out[1]["error"].startswith("ConnectionError") and len(out[1]["messages"]) == 1
    kept = kept_replies(out)
    assert [r["id"] for r in kept] == ["a"] and "error" not in kept[0]


def test_summary_counts_loops_limits_and_failures():
    loop = " ".join(["ایک دو تین چار پانچ چھ سات آٹھ"] * 4)
    clients = [ChatClient("http://x", "t", post=FakeServer("s", fail_on="bad", finish="length"))]
    records = [
        conv("a", question=loop),
        conv("b", question="bad"),
        conv("c", lang="eng", thinking=True, question="fine"),
    ]
    out = generate_replies(clients, reply_jobs(records), "stage4", log=lambda s: 0)
    s = summarize_replies(out)
    assert s["urd standalone nothink"] == {
        "n": 2,
        "failed_requests": 1,
        "answered": 1,
        "think_closed": 0,
        "hit_limit": 1,
        "loops": 1,
        "completion_tokens": 7,
        "completion_tokens_median": 7,
        "completion_tokens_max": 7,
    }
    assert s["eng standalone think"]["think_closed"] == 1 and s["all"]["n"] == 3


def test_eval_overlap_finds_near_copies():
    flores = ["یہ ایک بہت لمبا جملہ ہے جس میں آٹھ سے زیادہ الفاظ موجود ہیں"]
    records = [
        conv("a", question="What is the capital city of France?"),
        conv("b", question="میں نے سنا کہ یہ ایک بہت لمبا جملہ ہے جس میں آٹھ سے زیادہ"),
        conv("c", question="Tell me about rivers in Asia"),
    ]
    chat = [("eng-fact-1", "What is the capital of France?")]
    r = eval_overlap(records, chat, flores)
    assert [x["id"] for x in r["near_chat_check"]] == ["a"] and r["near_flores"] == ["b"]
    assert r["prompts"] == 3 and r["highest_jaccard"] >= 0.6
    assert eval_overlap(records[2:], chat, flores)["near_chat_check"] == []
