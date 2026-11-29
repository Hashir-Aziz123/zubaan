"""Acceptance on chat replies: reply tokens, think and answer parts, tiny local models (CPU)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_tune_data import make_chat_tokenizer  # noqa: E402

from zubaan.audit.chat_text import (  # noqa: E402
    chat_text,
    chat_texts,
    find_sublist,
    groups,
    reply_text,
)
from zubaan.tune.chat_check import load_prompts  # noqa: E402
from zubaan.tune.data import hf_renderer  # noqa: E402

URDU = "پاکستان کا دارالحکومت اسلام آباد ہے۔"


def _record(pid, lang, thinking, reply, finish="stop", error=None):
    return {
        "prompt_id": pid,
        "reply_lang": lang,
        "thinking": thinking,
        "reply": reply,
        "finish_reason": finish,
        "error": error,
    }


def chat_result(with_sha=True) -> dict:
    _, meta = load_prompts()
    records = [
        _record("ur-fact-01", "urd", False, URDU),
        _record("ur-fact-01", "urd", True, f"<think>\nThe capital.\n</think>\n\n{URDU}"),
        _record("en-fact-01", "eng", False, "The answer is Paris. The answer is Paris."),
        _record("en-fact-01", "eng", True, "<think>\nHmm, thinking and thinking", "length"),
        _record("ur-translate-01", None, False, "x"),
        _record("ur-fact-02", "urd", False, "", error="timeout"),
        _record("ur-fact-03", "urd", False, "  "),
    ]
    out = {"label": "tiny", "records": records}
    if with_sha:
        out["prompts"] = {"sha256": meta["sha256"]}
    return out


@pytest.fixture
def chat_tok(tiny_base_json):
    return make_chat_tokenizer(tiny_base_json)


def test_find_sublist_and_reply_text():
    assert find_sublist([1, 2, 3, 2, 3], [2, 3]) == 1
    assert find_sublist([1, 2, 3, 2, 3], [2, 3], start=2) == 3
    assert find_sublist([1, 2], [3]) == -1
    # llama-server echoes the pre-filled empty think block with thinking off
    assert reply_text("<think>\n\n</think>\n\nAnswer", False) == "Answer"
    assert reply_text("<think>\nx\n</think>\n\nAnswer", True).startswith("<think>")


def test_chat_text_marks_the_reply_and_its_parts(chat_tok):
    render, encode = hf_renderer(chat_tok)
    (prompt,) = [p for p in load_prompts()[0] if p.id == "ur-fact-01"]
    rec = _record("ur-fact-01", "urd", True, f"<think>\nThe capital.\n</think>\n\n{URDU}")
    t = chat_text(rec, prompt.messages(), render, encode, chat_tok.eos_token)
    prompt_ids = encode(render(prompt.messages(), True, True))
    assert list(t.ids[: t.reply_start]) == prompt_ids
    close = encode("</think>")
    assert list(t.ids[t.answer_start - len(close) : t.answer_start]) == close
    assert t.ids[-1] == chat_tok.convert_tokens_to_ids("<|im_end|>") and t.finished
    assert chat_tok.decode(list(t.ids[t.answer_start : -1])).strip() == URDU
    assert t.words == 6 and not t.loop

    off = chat_text(
        _record("ur-fact-01", "urd", False, URDU, finish="length"),
        prompt.messages(),
        render,
        encode,
        chat_tok.eos_token,
    )
    assert off.answer_start == off.reply_start and not off.finished
    assert chat_tok.decode(list(off.ids[off.reply_start :])) == URDU  # no end-of-turn token


def test_chat_texts_skips_and_counts(chat_tok):
    render, encode = hf_renderer(chat_tok)
    texts, counts = chat_texts(chat_result(), render, encode, chat_tok.eos_token)
    assert counts["used"] == 4 and counts["unfinished"] == 1
    assert counts["skipped"] == {"no_reply_language": 1, "error": 1, "empty": 1}
    unclosed = [t for t in texts if t.lang == "eng" and t.thinking][0]
    assert unclosed.answer_start == len(unclosed.ids)  # all think, no answer
    got = {(lang, th, part, sub) for lang, th, part, sub, _ in groups(texts)}
    assert ("eng", True, "answer", "all") not in got  # its answer is empty
    assert ("eng", True, "think", "no_loop") in got
    assert ("urd", True, "answer", "all") in got

    bad = chat_result()
    bad["prompts"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="sha256"):
        chat_texts(bad, render, encode, chat_tok.eos_token)


# Models ------------------------------------------------------------------------------------
torch = pytest.importorskip("torch")


@pytest.fixture
def model_dir(tmp_path, chat_tok, tiny_qwen3):
    path = tmp_path / "tiny"
    tiny_qwen3(len(chat_tok), seed=3).save_pretrained(path)
    chat_tok.save_pretrained(path)
    return path


def test_next_token_probs_from_a_start_position(tiny_qwen3):
    from zubaan.audit.acceptance_lm import next_token_probs

    model = tiny_qwen3(50, seed=1)
    ids = [3, 9, 4, 17, 22, 8, 1]
    full = next_token_probs(model, ids)
    part = next_token_probs(model, ids, first=4)
    assert full.shape[0] == 6 and part.shape[0] == 3
    assert torch.allclose(full[3:], part, atol=1e-6)
    with pytest.raises(ValueError):
        next_token_probs(model, ids, first=7)


@pytest.mark.parametrize("mode", ["joint", "sequential"])
def test_score_texts_against_itself(model_dir, mode):
    from zubaan.audit.acceptance_lm import score_texts

    ids = [[5, 9, 13, 2, 7], [2, 6, 4]]
    scores, info = score_texts(
        str(model_dir), str(model_dir), ids, [2, 1], dtype="float32", mode=mode, chunk_size=1
    )
    assert [len(s["alpha"]) for s in scores] == [3, 2]
    assert all(x == pytest.approx(1.0, abs=2e-3) for s in scores for x in s["alpha"])
    assert scores[0]["draft_hit"] == scores[0]["target_hit"]
    assert info["draft_params"] == info["target_params"]
    with pytest.raises(ValueError, match="no token to score"):
        score_texts(str(model_dir), str(model_dir), [[1, 2]], [2], dtype="float32")


def test_chat_acceptance_report_against_itself(model_dir):
    from zubaan.audit.acceptance_lm import chat_acceptance_report

    out = chat_acceptance_report(
        str(model_dir), str(model_dir), chat_result(), dtype="float32", gammas=(1, 3)
    )
    assert out["texts"]["used"] == 4 and out["draft_cost"] == pytest.approx(1.0)
    rows = {(r["lang"], r["thinking"], r["part"], r["replies"]): r for r in out["rows"]}
    r = rows[("urd", True, "answer", "all")]
    assert r["alpha"] == pytest.approx(1.0, abs=1e-4) and r["greedy_match"] == 1.0
    assert r["draft_hit"] == r["target_hit"]
    assert [g["k"] for g in r["greedy_draft"]] == [1, 3]
    # A drafter that is the target costs as much as the target: speedup = tokens per pass / 4
    g3 = r["greedy_draft"][1]
    assert g3["modelled_speedup"] == pytest.approx(g3["tokens_per_pass"] / 4)
    assert "words_per_pass" in g3
    assert "words_per_pass" not in rows[("urd", True, "think", "all")]["greedy_draft"][0]


def test_cli_audit_acceptance_on_chat(model_dir, tmp_path):
    from typer.testing import CliRunner

    from zubaan.cli import app

    chat = tmp_path / "chat.json"
    chat.write_text(json.dumps(chat_result(), ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "acc.json"
    args = ["audit", "acceptance", "-d", str(model_dir), "-t", str(model_dir)]
    res = CliRunner().invoke(
        app, [*args, "--chat", str(chat), "--dtype", "float32", "--out", str(out)]
    )
    assert res.exit_code == 0, res.output
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["chat"] == str(chat) and saved["rows"]

    both = CliRunner().invoke(app, [*args, "--chat", str(chat), "-c", str(chat)])
    assert both.exit_code != 0 and "exactly one" in both.output


def test_cli_draft_ngram(model_dir, tmp_path):
    from typer.testing import CliRunner

    from zubaan.cli import app

    chat = tmp_path / "chat.json"
    chat.write_text(json.dumps(chat_result(), ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "ngram" / "n.json"
    res = CliRunner().invoke(
        app,
        ["draft", "ngram", "--chat", str(chat), "--tokenizer", str(model_dir), "--out", str(out)],
    )
    assert res.exit_code == 0, res.output
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert {r["drafter"] for r in saved["rows"]} == {"none", "vllm_n2-4_k3", "llama_simple_n12_m48"}
    assert out.with_suffix(".md").exists()
    assert CliRunner().invoke(app, ["draft", "ngram", "--chat", str(chat)]).exit_code != 0
