"""Acceptance rates from real draft and target models (torch and transformers, lazy).

Both models read the same real sentence (teacher forcing). At every position each model
gives a distribution over the next token, and the acceptance rate is their overlap,
sum(min(p_target, p_draft)), exactly as ``acceptance.acceptance_rate`` defines it.

Memory: ``joint`` keeps both models loaded. ``sequential`` holds one model at a time: it
runs the draft over a chunk of texts, keeps those distributions in float16, unloads it,
then loads the target to compare. That trades reload time for a lower memory peak.
"""

from __future__ import annotations

import gc
import time
from collections.abc import Callable, Iterator, Sequence
from functools import partial

from zubaan.audit.acceptance import speedup_table, summarize_acceptance
from zubaan.text.normalize import normalize_urdu

DTYPES = ("float32", "bfloat16", "float16")
SCORE_KEYS = ("alpha", "greedy", "draft_hit", "target_hit")
MODES = ("joint", "sequential")


def overlap_batched(p, q):
    """sum(min(p, q)) over the last axis: one acceptance rate per position."""
    import torch

    return torch.minimum(p, q).sum(dim=-1)


def load_causal_lm(name: str, dtype: str = "bfloat16", device: str = "cpu"):
    """Load a causal language model for inference only."""
    import torch
    from transformers import AutoModelForCausalLM

    if dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {DTYPES}")
    model = AutoModelForCausalLM.from_pretrained(name, dtype=getattr(torch, dtype))
    return model.to(device).eval()


def next_token_probs(model, ids: Sequence[int], device: str = "cpu", first: int = 1):
    """Distributions for the tokens ``ids[first:]``, as float32 on the CPU.

    Position i of the result predicts ``ids[first + i]``. With ``first`` above 1 only the logits
    needed are computed (``logits_to_keep``), which matters for a chat reply after a long prompt
    with a 161,669-token vocabulary. The forward pass runs in the model's dtype; softmax runs in
    float32 so the probabilities stay accurate even for a bfloat16 model.
    """
    import torch

    n = len(ids)
    if not 1 <= first < n:
        raise ValueError(f"first must be in [1, {n - 1}] for a text of {n} tokens")
    with torch.inference_mode():
        x = torch.tensor([list(ids)], device=device)
        if first == 1:
            logits = model(input_ids=x).logits[0, :-1]
        else:
            logits = model(input_ids=x, logits_to_keep=n - first + 1).logits[0, :-1]
        return torch.softmax(logits.float(), dim=-1).cpu()


def _compare(pt, pd) -> tuple[list[float], list[bool]]:
    if pt.shape != pd.shape:
        raise ValueError(f"target and draft outputs differ in shape: {pt.shape} vs {pd.shape}")
    # sum(min(p, q)) <= 1 mathematically; float32 rounding can overshoot to 1.0000001.
    alphas = overlap_batched(pt, pd.float()).clamp(max=1.0).tolist()
    greedy = (pt.argmax(dim=-1) == pd.argmax(dim=-1)).tolist()
    return alphas, greedy


def _score(pt, pd, next_ids: Sequence[int]) -> dict[str, list]:
    """Per position: acceptance, top tokens agree, and each model's top token equals the text.

    ``draft_hit`` drives the greedy replay (``draft.simulate``); ``target_hit`` says whether the
    text is the target's own greedy output there.
    """
    import torch

    alphas, greedy = _compare(pt, pd)
    actual = torch.tensor(list(next_ids))
    if actual.shape[0] != pt.shape[0]:
        raise ValueError("one next token is needed per position")
    return {
        "alpha": alphas,
        "greedy": greedy,
        "draft_hit": (pd.argmax(dim=-1) == actual).tolist(),
        "target_hit": (pt.argmax(dim=-1) == actual).tolist(),
    }


def check_same_vocabulary(draft_tok, target_tok) -> None:
    """Speculative decoding needs one shared vocabulary: same tokens, same ids."""
    if draft_tok.get_vocab() != target_tok.get_vocab():
        raise ValueError("draft and target tokenizers differ; they must share one vocabulary")


def _chunks(items: list, size: int) -> Iterator[list]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def score_texts(
    draft: str,
    target: str,
    token_ids: list[list[int]],
    firsts: list[int] | None = None,
    dtype: str = "bfloat16",
    device: str = "cpu",
    mode: str = "joint",
    chunk_size: int = 16,
    on_text: Callable[[int], None] | None = None,
) -> tuple[list[dict[str, list]], dict]:
    """Per-position scores (``_score``) of the tokens ``ids[first:]`` of every text, plus run info.

    ``firsts`` gives the first scored token of each text (default 1: every predicted token); for
    a chat reply it is where the reply starts. Run info holds parameter counts (for the draft cost
    estimate) and timings.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    firsts = [1] * len(token_ids) if firsts is None else list(firsts)
    if len(firsts) != len(token_ids):
        raise ValueError("firsts must give one start per text")
    for ids, first in zip(token_ids, firsts, strict=True):
        if not 1 <= first < len(ids):
            raise ValueError(f"a text of {len(ids)} tokens has no token to score from {first}")
    info: dict = {"dtype": dtype, "device": device, "mode": mode}
    start = time.perf_counter()
    scores: list[dict[str, list]] = []
    items = list(zip(token_ids, firsts, strict=True))

    def done(score: dict[str, list]) -> None:
        scores.append(score)
        if on_text is not None:
            on_text(len(scores))

    if mode == "joint":
        d_model = load_causal_lm(draft, dtype, device)
        t_model = d_model if draft == target else load_causal_lm(target, dtype, device)
        info["draft_params"] = d_model.num_parameters()
        info["target_params"] = t_model.num_parameters()
        for ids, first in items:
            pt = next_token_probs(t_model, ids, device, first)
            pd = next_token_probs(d_model, ids, device, first)
            done(_score(pt, pd, ids[first:]))
    else:
        for chunk in _chunks(items, chunk_size):
            d_model = load_causal_lm(draft, dtype, device)
            info["draft_params"] = d_model.num_parameters()
            cached = [next_token_probs(d_model, ids, device, first).half() for ids, first in chunk]
            del d_model
            gc.collect()
            t_model = load_causal_lm(target, dtype, device)
            info["target_params"] = t_model.num_parameters()
            for (ids, first), pd in zip(chunk, cached, strict=True):
                done(_score(next_token_probs(t_model, ids, device, first), pd, ids[first:]))
            del t_model, cached
            gc.collect()
    info["seconds"] = round(time.perf_counter() - start, 1)
    return scores, info


def acceptance_from_models(
    draft: str,
    target: str,
    token_ids: list[list[int]],
    dtype: str = "bfloat16",
    device: str = "cpu",
    mode: str = "joint",
    chunk_size: int = 16,
    on_text: Callable[[int], None] | None = None,
) -> tuple[list[list[float]], list[list[bool]], dict]:
    """Per-position acceptance and greedy agreement for every text, plus run info.

    Texts with fewer than two tokens have no predicted position and are skipped.
    """
    usable = [ids for ids in token_ids if len(ids) >= 2]
    scores, info = score_texts(
        draft, target, usable, None, dtype, device, mode, chunk_size, on_text=on_text
    )
    return [s["alpha"] for s in scores], [s["greedy"] for s in scores], info


def acceptance_report(
    draft: str,
    target: str,
    texts_by_lang: dict[str, list[str]],
    normalize_lang: str | None = None,
    dtype: str = "bfloat16",
    device: str = "cpu",
    mode: str = "joint",
    chunk_size: int = 16,
    draft_cost: float | None = None,
    gammas: Sequence[int] = range(1, 7),
    on_text: Callable[[str, int, int], None] | None = None,
) -> dict:
    """Acceptance per language for one draft/target pair, with modelled speedups.

    ``normalize_lang`` names the language whose texts go through ``normalize_urdu``.
    If ``draft_cost`` is None it is estimated as draft parameters / target parameters:
    generating one token mostly means reading every weight once, so time scales with size.
    """
    from transformers import AutoTokenizer

    target_tok = AutoTokenizer.from_pretrained(target)
    if draft != target:
        check_same_vocabulary(AutoTokenizer.from_pretrained(draft), target_tok)

    out: dict = {"draft": draft, "target": target, "languages": {}}
    for lang, texts in texts_by_lang.items():
        if lang == normalize_lang:
            texts = [normalize_urdu(t) for t in texts]
        ids = [target_tok.encode(t, add_special_tokens=False) for t in texts]
        progress = partial(on_text, lang, total=len(ids)) if on_text else None
        alphas, greedy, info = acceptance_from_models(
            draft, target, ids, dtype, device, mode, chunk_size, on_text=progress
        )
        cost = draft_cost
        if cost is None:
            cost = info["draft_params"] / info["target_params"]
        summary = summarize_acceptance(alphas, greedy)
        out["languages"][lang] = {
            **summary.to_dict(),
            "draft_cost": cost,
            "draft_cost_source": "given" if draft_cost is not None else "parameter ratio",
            "speedup": speedup_table(summary.alpha, cost, gammas),
            "per_text_alpha": [sum(a) / len(a) for a in alphas],
            "run": info,
        }
    return out


def _pooled(groups: Sequence[Sequence[bool]]) -> float:
    n = sum(len(g) for g in groups)
    return sum(sum(g) for g in groups) / n


def chat_acceptance_report(
    draft: str,
    target: str,
    result: dict,
    prompts_path=None,
    dtype: str = "bfloat16",
    device: str = "cpu",
    mode: str = "joint",
    chunk_size: int = 16,
    draft_cost: float | None = None,
    gammas: Sequence[int] = range(1, 7),
    on_text: Callable[[int, int], None] | None = None,
) -> dict:
    """Acceptance on the target's own chat replies, reply tokens only, one row per group.

    ``result`` is a chat check result (``audit.chat_text.load_chat_result``) of the target with
    greedy decoding. Rows are per reply language, thinking setting and part (``chat_text.PARTS``).
    Each row has the Stage 1 summary (alpha with its interval, greedy agreement), ``draft_hit``
    and ``target_hit`` (top token equals the text), and for each drafted length k the replayed
    greedy run (``draft.simulate.greedy_draft_passes``): tokens and words per target pass, and the
    modelled speedup with the draft cost. ``draft_cost`` defaults to draft / target parameters.
    """
    from transformers import AutoTokenizer

    from zubaan.audit.chat_text import chat_texts, groups
    from zubaan.draft.simulate import greedy_draft_passes, modelled_speedup, summarize_passes
    from zubaan.tune.data import hf_renderer

    target_tok = AutoTokenizer.from_pretrained(target)
    if draft != target:
        check_same_vocabulary(AutoTokenizer.from_pretrained(draft), target_tok)
    render, encode = hf_renderer(target_tok)
    texts, counts = chat_texts(result, render, encode, target_tok.eos_token, prompts_path)
    progress = partial(on_text, total=len(texts)) if on_text else None
    scores, info = score_texts(
        draft,
        target,
        [list(t.ids) for t in texts],
        [t.reply_start for t in texts],
        dtype,
        device,
        mode,
        chunk_size,
        on_text=progress,
    )
    by_id = {t.id: s for t, s in zip(texts, scores, strict=True)}
    cost = draft_cost if draft_cost is not None else info["draft_params"] / info["target_params"]

    def part_of(text, score: dict[str, list], key: str, part: str) -> list:
        # Score positions start at the reply's first token.
        a, b = text.span(part)
        return score[key][a - text.reply_start : b - text.reply_start]

    rows = []
    for lang, thinking, part, subset, chosen in groups(texts):
        sel = {key: [part_of(t, by_id[t.id], key, part) for t in chosen] for key in SCORE_KEYS}
        summary = summarize_acceptance(sel["alpha"], sel["greedy"])
        words = [t.words for t in chosen] if part == "answer" else None
        greedy_runs = []
        for k in gammas:
            run = summarize_passes([greedy_draft_passes(h, k) for h in sel["draft_hit"]], words)
            run["k"] = k
            run["modelled_speedup"] = modelled_speedup(run["tokens_per_pass"], k, cost)
            greedy_runs.append(run)
        rows.append(
            {
                "lang": lang,
                "thinking": thinking,
                "part": part,
                "replies": subset,
                **summary.to_dict(),
                "draft_hit": _pooled(sel["draft_hit"]),
                "target_hit": _pooled(sel["target_hit"]),
                "greedy_draft": greedy_runs,
            }
        )
    return {
        "draft": draft,
        "target": target,
        "texts": counts,
        "draft_cost": cost,
        "draft_cost_source": "given" if draft_cost is not None else "parameter ratio",
        "rows": rows,
        "run": info,
    }
