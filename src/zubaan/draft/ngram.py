"""The n-gram drafter, simulated offline on the target's own replies.

An n-gram drafter (prompt lookup) needs no model. It takes the last few tokens of the text so far,
looks for the same tokens earlier in the text (prompt included), and proposes the tokens that
followed them there. It costs almost nothing per step, so it can pay off even with low
acceptance, and it is strongest where a reply repeats its prompt or itself (translation, lists,
code, loops).

Stage 5 uses the runtimes' built-in n-gram methods rather than new serving code. This module
replays them on token sequences (``draft.simulate``), so their acceptance and tokens per pass can
be measured on the same chat replies as the model drafter, and their settings chosen before any
GPU time is spent. Two lookups are modelled:

* ``vllm``: vLLM's ``ngram`` method. The longest suffix of the text, between ``n_min`` and
  ``n_max`` tokens, that occurs earlier; of its occurrences, the earliest; propose up to ``k``
  tokens that follow it. Settings ``prompt_lookup_min``, ``prompt_lookup_max``,
  ``num_speculative_tokens``.
* ``llama_simple``: llama.cpp's ``--spec-type ngram-simple`` (``common_ngram_simple_draft`` in
  release b12477). A suffix of exactly ``n`` tokens (``--spec-ngram-size-n``, default 12), its most
  recent earlier occurrence, and up to ``m`` following tokens (``--spec-ngram-size-m``, default
  48, here ``k``). It drafts nothing until the text is longer than ``n + m + 1`` tokens, and
  nothing when fewer than ``n`` tokens follow the match.

The llama.cpp rule is copied from its source. The vLLM rule follows vLLM's documented behavior
(longest match, earliest position); the measured runtime counters in chunk 7 check both.
Nothing here imports torch.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from zubaan.audit.chat_text import ChatText, groups
from zubaan.draft.simulate import (
    Pass,
    no_draft_passes,
    simulate_passes,
    summarize_passes,
)

if TYPE_CHECKING:
    from zubaan.config import DraftNgramConfig

KINDS = ("vllm", "llama_simple")


@dataclass(frozen=True)
class NgramDrafter:
    """One n-gram drafter setting. For ``llama_simple``, ``n_min == n_max`` is the n-gram size."""

    name: str
    kind: str
    n_min: int
    n_max: int
    k: int

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if not 1 <= self.n_min <= self.n_max:
            raise ValueError(f"{self.name}: need 1 <= n_min <= n_max")
        if self.k < 1:
            raise ValueError(f"{self.name}: k must be at least 1")
        if self.kind == "llama_simple" and self.n_min != self.n_max:
            raise ValueError(f"{self.name}: llama_simple uses one n-gram size (n_min == n_max)")

    def proposer(self):
        """A fresh proposer for one text (it keeps an index of the text seen so far)."""
        if self.kind == "vllm":
            return VllmLookup(self.n_min, self.n_max, self.k)
        return LlamaSimpleLookup(self.n_min, self.k)


# The settings each runtime uses by default, and the ones notebook 17 runs on vLLM.
DEFAULT_DRAFTERS = (
    NgramDrafter("vllm_n2-4_k3", "vllm", 2, 4, 3),
    NgramDrafter("llama_simple_n12_m48", "llama_simple", 12, 12, 48),
)


class VllmLookup:
    """Longest suffix match of ``n_min`` to ``n_max`` tokens, earliest occurrence, ``k`` tokens.

    For every n it keeps the first end position of each n-gram seen, filled in as the text grows,
    so a step costs O(n_max) instead of a scan of the whole text.
    """

    def __init__(self, n_min: int, n_max: int, k: int) -> None:
        self.n_min, self.n_max, self.k = n_min, n_max, k
        self.first_end: dict[int, dict[tuple[int, ...], int]] = {
            n: {} for n in range(n_min, n_max + 1)
        }
        self.indexed = 0  # n-grams ending at positions <= indexed are in the index

    def __call__(self, ctx: Sequence[int], end: int) -> list[int]:
        t = len(ctx)
        # Occurrences must end before t: the suffix itself ends at t.
        for e in range(self.indexed + 1, t):
            for n, index in self.first_end.items():
                if e >= n:
                    index.setdefault(tuple(ctx[e - n : e]), e)
        self.indexed = max(self.indexed, t - 1)
        for n in range(min(self.n_max, t - 1), self.n_min - 1, -1):
            e = self.first_end[n].get(tuple(ctx[t - n : t]))
            if e is not None:
                return list(ctx[e : min(e + self.k, t)])
        return []


class LlamaSimpleLookup:
    """llama.cpp ngram-simple: the last ``n`` tokens, most recent earlier match, up to ``m``.

    In llama.cpp the history is ``tokens`` (everything but the last sampled token) and the
    pattern is the last ``n - 1`` of them plus the sampled token, so here ``tokens = ctx[:-1]``.
    A match starts at ``j`` with ``1 <= j <= len(tokens) - n - 1``; position 0 counts as none.
    """

    def __init__(self, n: int, m: int) -> None:
        self.n, self.m = n, m
        self.last_start: dict[tuple[int, ...], int] = {}
        self.indexed = -1  # n-grams starting at positions <= indexed are in the index

    def __call__(self, ctx: Sequence[int], end: int) -> list[int]:
        n, m = self.n, self.m
        cur = len(ctx) - 1  # len(tokens)
        if cur <= n + m + 1:
            return []
        limit = cur - n - 1
        for j in range(self.indexed + 1, limit + 1):
            self.last_start[tuple(ctx[j : j + n])] = j
        self.indexed = max(self.indexed, limit)
        j = self.last_start.get(tuple(ctx[len(ctx) - n :]), 0)
        if j == 0:
            return []
        copy = min(m, cur - (j + n))
        if copy < n:
            return []
        return list(ctx[j + n : j + n + copy])


def ngram_passes(text: ChatText, part: str, drafter: NgramDrafter) -> list[Pass]:
    """The replayed passes of ``drafter`` over one part of a reply."""
    start, end = text.span(part)
    return simulate_passes(text.ids, start, end, drafter.proposer())


def ngram_rows(
    texts: Sequence[ChatText], drafters: Sequence[NgramDrafter] = DEFAULT_DRAFTERS
) -> list[dict]:
    """One row per language, thinking setting, part and drafter, plus a no-drafter row.

    Words per pass is filled in for answers only: the word count of a thinking trace is not
    measured.
    """
    rows = []
    for lang, thinking, part, subset, chosen in groups(texts):
        words = [t.words for t in chosen] if part == "answer" else None
        base = {"lang": lang, "thinking": thinking, "part": part, "replies": subset}
        none = summarize_passes(
            [no_draft_passes(t.span(part)[1] - t.span(part)[0]) for t in chosen], words
        )
        rows.append({**base, "drafter": "none", **none})
        for d in drafters:
            s = summarize_passes([ngram_passes(t, part, d) for t in chosen], words)
            rows.append({**base, "drafter": d.name, "settings": asdict(d), **s})
    return rows


def rows_markdown(rows: Sequence[dict]) -> str:
    """The rows as a Markdown table."""
    lines = [
        "| Language | Thinking | Part | Replies | Drafter | Texts | Tokens | Tokens per pass "
        "| 95% CI | Acceptance | Drafted on | Words per pass |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for r in rows:
        acc = "" if r["acceptance"] is None else f"{r['acceptance']:.3f}"
        wpp = f"{r['words_per_pass']:.3f}" if "words_per_pass" in r else ""
        lines.append(
            f"| {r['lang']} | {'on' if r['thinking'] else 'off'} | {r['part']} | {r['replies']} "
            f"| {r['drafter']} "
            f"| {r['n_texts']} | {r['tokens']} | {r['tokens_per_pass']:.3f} "
            f"| [{r['tokens_per_pass_ci_low']:.3f}, {r['tokens_per_pass_ci_high']:.3f}] "
            f"| {acc} | {r['draft_share']:.3f} | {wpp} |"
        )
    return "\n".join(lines) + "\n"


def run_ngram(cfg: DraftNgramConfig, log: Callable[[str], None] = print) -> dict:
    """Replay every drafter of ``cfg`` on the chat replies, save JSON and Markdown, return them."""
    from transformers import AutoTokenizer

    from zubaan.audit.chat_text import chat_texts, load_chat_result
    from zubaan.provenance import run_metadata, write_json
    from zubaan.tune.data import hf_renderer

    drafters = [NgramDrafter(**d.model_dump()) for d in cfg.drafters]
    tok = AutoTokenizer.from_pretrained(cfg.tokenizer)
    render, encode = hf_renderer(tok)
    texts, counts = chat_texts(
        load_chat_result(cfg.chat), render, encode, tok.eos_token, cfg.prompts
    )
    log(f"{counts['used']} replies from {cfg.chat}; replaying {len(drafters)} drafters ...")
    rows = ngram_rows(texts, drafters)
    result = {
        "chat": str(cfg.chat),
        "tokenizer": cfg.tokenizer,
        "texts": counts,
        "drafters": [asdict(d) for d in drafters],
        "note": "Offline replay of greedy decoding on the target's own replies; tokens per pass "
        "is an upper bound on the speedup in tokens (drafting and checking taken as free).",
        "rows": rows,
        "provenance": run_metadata([cfg.tokenizer]),
    }
    write_json(result, cfg.output)
    cfg.output.with_suffix(".md").write_text(rows_markdown(rows), encoding="utf-8", newline="\n")
    log(f"Saved {cfg.output} and {cfg.output.with_suffix('.md')}")
    return result
