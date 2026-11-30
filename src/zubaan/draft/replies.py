"""The target's own replies to the Stage 4 prompts: the distillation data (Stage 5, chunk 4).

The drafter learns to predict what the target writes, so the training text is the target's
own output. The Stage 4 model answers the user turn of every Stage 4 training conversation, in
that conversation's thinking mode, and its raw reply (with the ``<think>`` block when thinking
is on) becomes the assistant turn. The records keep the Stage 4 conversation format, so the
Stage 4 rendering and the reply checks read them unchanged.

* **Greedy decoding, the chat check's limits** (2,048 new tokens with thinking, 768 without).
  The drafter is evaluated and served with greedy decoding, so the target's greedy text is the
  text it will see; the measurement texts (the target's chat-check replies) were written the
  same way. Thinking mode loops more under greedy decoding (Stage 4 chat check: 22 of 40 Urdu
  replies); loops are kept, because the target really writes them, and counted.
* **Failed requests are dropped; everything else is kept as written,** including replies cut
  at the token limit. Nothing is retried, so the counts are honest.
* **The prompts are checked for near-copies of the measurement texts** (``eval_overlap``): the
  chat-check prompts by word-set Jaccard, as Stage 4's curation did, and FLORES devtest by the
  8-word shingle test.

Standard library only (plus ``zubaan`` helpers); the server is any OpenAI-compatible endpoint.
"""

from __future__ import annotations

import statistics
import zlib
from collections.abc import Callable, Sequence

from zubaan.data.urdu import flores_shingles, overlaps_flores
from zubaan.tune.client import ChatClient, Sampling, check_messages, parallel_map
from zubaan.tune.curate import nearest_prompt, user_turn, word_set
from zubaan.tune.generate import reply_flags

# The Stage 4 chat check's limits (tune/chat_check.py), so training and measurement texts match.
MAX_TOKENS_THINK = 2048
MAX_TOKENS_NO_THINK = 768

# Fields copied from the Stage 4 conversation to the reply record.
KEEP = ("lang", "format", "kind", "thinking", "question_id", "passage_id")


def prompt_messages(record: dict) -> list[dict]:
    """The conversation without its final assistant turn: what the target is asked."""
    messages = list(record.get("messages") or [])
    if messages and messages[-1].get("role") == "assistant":
        messages = messages[:-1]
    check_messages(messages)
    return messages


def reply_jobs(records: Sequence[dict]) -> list[dict]:
    """One job per conversation: its id, prompt, thinking mode and descriptive fields.

    Raises on a duplicate id or a record without ``lang`` and a boolean ``thinking``, because
    the data mix and the counts are read from them.
    """
    jobs, seen = [], set()
    for r in records:
        rid = r.get("id")
        if not rid:
            raise ValueError(f"record without an id: {str(r)[:200]}")
        if rid in seen:
            raise ValueError(f"duplicate record id {rid}")
        seen.add(rid)
        if not r.get("lang") or not isinstance(r.get("thinking"), bool):
            raise ValueError(f"{rid}: needs lang and a boolean thinking")
        jobs.append({"id": rid, "prompt": prompt_messages(r), **{k: r[k] for k in KEEP if k in r}})
    return jobs


def server_of(job_id: str, n_servers: int) -> int:
    """Which of ``n_servers`` servers answers a job: a stable hash of its id."""
    if n_servers < 1:
        raise ValueError("need at least one server")
    return zlib.crc32(job_id.encode("utf-8")) % n_servers


def generate_replies(
    clients: Sequence[ChatClient],
    jobs: Sequence[dict],
    label: str,
    max_tokens_think: int = MAX_TOKENS_THINK,
    max_tokens_no_think: int = MAX_TOKENS_NO_THINK,
    workers: int = 128,
    on_record: Callable[[dict], None] | None = None,
    log: Callable[[str], None] = print,
) -> list[dict]:
    """The target's greedy reply to every job, one record per job, in input order.

    Jobs are spread over ``clients`` (one per server) by ``server_of``. A record has the Stage 4
    conversation fields, ``teacher`` = ``label``, ``messages`` = prompt plus the raw reply as the
    assistant turn, and ``finish_reason``, token counts and ``error``. A failed request gives a
    record with ``error`` set and no assistant turn. ``on_record`` receives each record as it
    arrives (from worker threads), so the caller can save progress.
    """
    if not clients:
        raise ValueError("need at least one client")
    sampling = {
        True: Sampling(temperature=0.0, max_tokens=max_tokens_think),
        False: Sampling(temperature=0.0, max_tokens=max_tokens_no_think),
    }

    def answer(job: dict) -> dict:
        rec = {k: v for k, v in job.items() if k != "prompt"}
        rec.update(
            teacher=label,
            messages=list(job["prompt"]),
            finish_reason=None,
            prompt_tokens=None,
            completion_tokens=None,
            error=None,
        )
        client = clients[server_of(job["id"], len(clients))]
        try:
            reply = client.chat(job["prompt"], sampling[job["thinking"]], job["thinking"])
        except Exception as e:  # counted in the summary, never retried
            rec["error"] = f"{type(e).__name__}: {e}"[:300]
        else:
            rec["messages"].append({"role": "assistant", "content": reply.text})
            rec.update(
                finish_reason=reply.finish_reason,
                prompt_tokens=reply.prompt_tokens,
                completion_tokens=reply.completion_tokens,
            )
        if on_record is not None:
            on_record(rec)
        return rec

    records = parallel_map(answer, list(jobs), workers)
    errors = sum(r["error"] is not None for r in records)
    log(f"replies from {label}: {len(records)} records, {errors} failed requests")
    return records


def kept_replies(records: Sequence[dict]) -> list[dict]:
    """The records with a reply (failed requests dropped), without the bookkeeping fields."""
    return [
        {k: v for k, v in r.items() if k != "error"}
        for r in records
        if r.get("error") is None and r["messages"][-1]["role"] == "assistant"
    ]


def _group(r: dict) -> str:
    return f"{r['lang']} {r.get('format', '-')} {'think' if r['thinking'] else 'nothink'}"


def summarize_replies(records: Sequence[dict]) -> dict:
    """Counts per language, format and thinking mode, and in total.

    ``loops`` uses the Stage 4 test (an 8-word run more than twice, in the answer or the
    thinking); ``hit_limit`` counts replies cut at ``max_tokens``.
    """
    groups: dict[str, list[dict]] = {}
    for r in records:
        groups.setdefault(_group(r), []).append(r)
    groups["all"] = list(records)
    out = {}
    for key, recs in sorted(groups.items()):
        flags = [reply_flags(r) for r in recs]
        ok = [f for f in flags if f["replied"]]
        tokens = [r["completion_tokens"] for r in recs if r.get("completion_tokens")]
        out[key] = {
            "n": len(recs),
            "failed_requests": len(recs) - len(ok),
            "answered": sum(f["answered"] for f in ok),
            "think_closed": sum(f["think_closed"] for f in ok if f["has_think"]),
            "hit_limit": sum(f["hit_limit"] for f in ok),
            "loops": sum(f["loop"] for f in ok),
            "completion_tokens": sum(tokens),
            "completion_tokens_median": statistics.median(tokens) if tokens else None,
            "completion_tokens_max": max(tokens) if tokens else None,
        }
    return out


def eval_overlap(
    records: Sequence[dict],
    chat_prompts: Sequence[tuple[str, str]],
    flores_texts: Sequence[str],
    near_threshold: float = 0.6,
) -> dict:
    """Prompts that come near the measurement texts (plan decision 7).

    A prompt (the last user turn) is near a chat-check prompt when their word sets have a
    Jaccard of at least ``near_threshold`` (Stage 4's curation rule), and near FLORES when it
    shares 8 consecutive words with a FLORES sentence (the Stage 3 guard).
    """
    prompt_sets = [(pid, word_set(text)) for pid, text in chat_prompts]
    shingles = flores_shingles(flores_texts)
    near_chat, near_flores, best = [], [], 0.0
    for r in records:
        turn = user_turn(r)
        pid, score = nearest_prompt(turn, prompt_sets) if prompt_sets else (None, 0.0)
        best = max(best, score)
        if pid is not None and score >= near_threshold:
            near_chat.append({"id": r["id"], "prompt": pid, "jaccard": round(score, 3)})
        if overlaps_flores(turn, shingles):
            near_flores.append(r["id"])
    return {
        "prompts": len(records),
        "near_threshold": near_threshold,
        "near_chat_check": near_chat,
        "highest_jaccard": round(best, 3),
        "near_flores": near_flores,
    }
