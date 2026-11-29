"""N-gram drafters (draft/ngram.py) against brute-force references, and the report rows."""

import random

import pytest

from zubaan.audit.chat_text import ChatText
from zubaan.draft.ngram import (
    DEFAULT_DRAFTERS,
    LlamaSimpleLookup,
    NgramDrafter,
    VllmLookup,
    ngram_rows,
    rows_markdown,
)
from zubaan.draft.simulate import simulate_passes


def vllm_reference(ctx, n_min, n_max, k):
    """Longest suffix n-gram with an earlier occurrence; its earliest occurrence; k tokens."""
    t = len(ctx)
    for n in range(min(n_max, t - 1), n_min - 1, -1):
        suffix = ctx[t - n :]
        for e in range(n, t):
            if ctx[e - n : e] == suffix:
                return ctx[e : min(e + k, t)]
    return []


def llama_simple_reference(ctx, n, m):
    """A line-by-line port of common_ngram_simple_draft (llama.cpp b12477, ngram-map.cpp)."""
    tokens, sampled = ctx[:-1], ctx[-1]
    cur_len = len(tokens)
    if cur_len <= n + m + 1:
        return []
    pattern = tokens[cur_len - n + 1 : cur_len] + [sampled]
    match_pos = 0
    for j in range(cur_len - n - 1, 0, -1):
        if tokens[j : j + n] == pattern:
            match_pos = j
            break
    if match_pos == 0:
        return []
    copy_max = min(m, cur_len - (match_pos + n))
    if copy_max < n:
        return []
    return tokens[match_pos + n : match_pos + n + copy_max]


def _random_texts(seed, count=30, length=120, vocab=4):
    rng = random.Random(seed)
    return [[rng.randrange(vocab) for _ in range(length)] for _ in range(count)]


@pytest.mark.parametrize("n_min,n_max,k", [(2, 4, 3), (1, 1, 5), (3, 3, 2)])
def test_vllm_lookup_matches_the_reference(n_min, n_max, k):
    for ids in _random_texts(n_min + 10 * n_max):
        look = VllmLookup(n_min, n_max, k)
        for t in range(1, len(ids)):
            assert look(ids[:t], len(ids)) == vllm_reference(ids[:t], n_min, n_max, k), t


@pytest.mark.parametrize("n,m", [(2, 3), (3, 5), (12, 48)])
def test_llama_simple_lookup_matches_the_ported_source(n, m):
    for ids in _random_texts(n * m, length=200, vocab=3):
        look = LlamaSimpleLookup(n, m)
        for t in range(1, len(ids)):
            assert look(ids[:t], len(ids)) == llama_simple_reference(ids[:t], n, m), t


def test_vllm_lookup_prefers_the_longest_then_the_earliest_match():
    #       0  1  2  3  4  5  6  7  8  9
    ctx = [7, 1, 2, 8, 1, 2, 9, 5, 1, 2]
    # suffix [1, 2] ends at 3 (earliest) and 6 (latest); [5, 1, 2] never occurs earlier
    assert VllmLookup(2, 3, 2)(ctx, 99) == [8, 1]
    #       0  1  2  3  4  5  6  7  8  9  10
    ctx = [9, 1, 2, 8, 5, 1, 2, 6, 5, 1, 2]
    # the 3-gram [5, 1, 2] ends at 7, so it wins over [1, 2], which ends earlier at 3
    assert VllmLookup(2, 3, 2)(ctx, 99) == [6, 5]
    assert VllmLookup(2, 3, 2)([1, 2, 3], 99) == []


def test_drafter_settings_are_checked():
    with pytest.raises(ValueError, match="kind"):
        NgramDrafter("x", "eagle", 1, 2, 3)
    with pytest.raises(ValueError, match="n_min"):
        NgramDrafter("x", "vllm", 3, 2, 3)
    with pytest.raises(ValueError, match="one n-gram size"):
        NgramDrafter("x", "llama_simple", 2, 3, 3)


def _text(pid, lang, thinking, ids, reply_start, answer_start, loop=False):
    return ChatText(
        id=f"{pid}/{thinking}",
        prompt_id=pid,
        lang=lang,
        thinking=thinking,
        ids=tuple(ids),
        reply_start=reply_start,
        answer_start=answer_start,
        finished=True,
        words=4,
        loop=loop,
    )


def test_a_repeated_prompt_is_drafted():
    # The reply copies the prompt: after two tokens the vLLM lookup drafts the rest.
    prompt = [50, 51, 52, 53, 54, 55, 56]
    text = _text("p", "urd", False, prompt + prompt[1:], 7, 7)
    passes = simulate_passes(text.ids, 7, len(text.ids), DEFAULT_DRAFTERS[0].proposer())
    assert sum(p.produced for p in passes) == 6
    assert len(passes) < 6


def test_ngram_rows_by_group_and_loop_subset():
    texts = [
        _text("u1", "urd", False, [1, 2, 3, 1, 2, 3, 1, 2], 3, 3),
        _text("u2", "urd", False, [1, 2, 3, 4, 4, 4, 4, 4, 4, 4], 3, 3, loop=True),
        _text("e1", "eng", True, [1, 2, 9, 8, 7, 6, 5], 2, 5),
    ]
    rows = ngram_rows(texts)
    keys = {(r["lang"], r["thinking"], r["part"], r["replies"], r["drafter"]) for r in rows}
    assert ("urd", False, "answer", "all", "none") in keys
    assert ("urd", False, "answer", "no_loop", "vllm_n2-4_k3") in keys
    assert ("eng", True, "think", "all", "llama_simple_n12_m48") in keys
    by = {(r["lang"], r["part"], r["replies"], r["drafter"]): r for r in rows}
    assert by[("urd", "answer", "all", "none")]["n_texts"] == 2
    assert by[("urd", "answer", "no_loop", "none")]["n_texts"] == 1
    assert by[("urd", "answer", "all", "none")]["words_per_pass"] == pytest.approx(8 / 12)
    assert "words_per_pass" not in by[("eng", "think", "all", "none")]
    assert by[("urd", "answer", "all", "vllm_n2-4_k3")]["tokens_per_pass"] > 1.0
    md = rows_markdown(rows)
    assert md.count("\n") == len(rows) + 2 and "| urd | off | answer | no_loop |" in md
