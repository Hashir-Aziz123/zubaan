"""Greedy speculative decoding replayed on text (draft/simulate.py): worked examples."""

import pytest

from zubaan.draft.simulate import (
    Pass,
    accepted_prefix,
    greedy_draft_passes,
    modelled_speedup,
    no_draft_passes,
    simulate_passes,
    summarize_passes,
)


def test_accepted_prefix():
    assert accepted_prefix([5, 6, 7], [5, 6, 9, 1]) == 2
    assert accepted_prefix([5, 6], [5]) == 1
    assert accepted_prefix([], [1, 2]) == 0


def test_simulate_passes_worked_example():
    # Text after a 2-token prompt: 10 11 12 13 14 (start 2, end 7).
    ids = [1, 2, 10, 11, 12, 13, 14]
    proposals = {2: [10, 11, 99], 5: [13, 14, 15]}

    def propose(ctx, end):
        return proposals.get(len(ctx), [])

    passes = simulate_passes(ids, 2, 7, propose)
    # t=2: 2 of 3 accepted, + the target's own token -> 3 tokens, t=5
    # t=5: both remaining tokens accepted (the third is past the end) -> 2 produced, t=7
    assert passes == [Pass(3, 2, 3), Pass(3, 2, 2)]
    assert sum(p.produced for p in passes) == 5


def test_simulate_passes_without_drafts_is_one_token_per_pass():
    passes = simulate_passes([1, 2, 3, 4], 1, 4, lambda ctx, end: [])
    assert passes == no_draft_passes(3)
    with pytest.raises(ValueError):
        simulate_passes([1, 2], 0, 2, lambda ctx, end: [])


def test_greedy_draft_passes_worked_example():
    hits = [True, True, False, True, True, True, True]
    passes = greedy_draft_passes(hits, k=3)
    # t=0: hits 0,1 then a miss -> 2 accepted, 3 produced (t=3)
    # t=3: hits 3,4,5 -> 3 accepted (k), 4 produced (t=7, end)
    assert passes == [Pass(3, 2, 3), Pass(3, 3, 4)]
    # k=1 can never produce more than 2 tokens per pass
    assert max(p.produced for p in greedy_draft_passes(hits, 1)) == 2
    with pytest.raises(ValueError):
        greedy_draft_passes(hits, 0)


def test_summarize_passes():
    runs = [[Pass(3, 2, 3), Pass(3, 2, 2)], [Pass(0, 0, 1), Pass(3, 0, 1)]]
    s = summarize_passes(runs, words=[4, 1])
    # 7 tokens in 4 passes; 4 of 9 drafted tokens accepted; 3 of 4 passes drafted
    assert s["tokens"] == 7 and s["passes"] == 4
    assert s["tokens_per_pass"] == pytest.approx(7 / 4)
    assert s["acceptance"] == pytest.approx(4 / 9)
    assert s["draft_share"] == pytest.approx(0.75)
    assert s["words_per_pass"] == pytest.approx(5 / 4)
    assert s["tokens_per_pass_ci_low"] <= s["tokens_per_pass"] <= s["tokens_per_pass_ci_high"]
    assert summarize_passes([no_draft_passes(3)])["acceptance"] is None
    with pytest.raises(ValueError):
        summarize_passes([])
    with pytest.raises(ValueError):
        summarize_passes(runs, words=[1])


def test_modelled_speedup():
    # 2.4 tokens per pass, 3 drafted tokens at a third of a target step: 2.4 / 2 = 1.2
    assert modelled_speedup(2.4, 3, 1 / 3) == pytest.approx(1.2)
    assert modelled_speedup(1.3, 3, 0.0) == pytest.approx(1.3)
    with pytest.raises(ValueError):
        modelled_speedup(1.0, -1, 0.1)
