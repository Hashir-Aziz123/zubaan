"""Chat replies as token sequences for acceptance: the target's own replies, reply tokens marked.

Stage 1 measured acceptance on FLORES sentences: plain text with no chat template. A drafter in a
chat server drafts something else: the target's replies, after a chat-formatted prompt, often with
an English thinking trace before an Urdu answer. This module turns the replies of a chat check
(``zubaan tune check``, greedy decoding, the 60 hand-written prompts of ``chat_check_v1.yaml``)
back into the token sequences the target saw and wrote:

* **prompt** = the model's chat template on the conversation, with the generation prompt and the
  same ``enable_thinking`` switch the server used (with thinking off, Qwen3's template pre-fills an
  empty ``<think></think>`` block here);
* **reply** = the reply text as the server returned it, tokenized on its own (the model generated
  it token by token after the prompt, so it is not merged with the prompt's last token), then the
  end-of-turn token if the reply stopped on its own.

The reply is split into its **think** part (up to and including ``</think>``) and its **answer**
part. Acceptance is counted on reply tokens only, and reported per part, because the thinking
traces are mostly English even when the answer is Urdu: pooling them would hide the Urdu answer.

Records without a reply language (the code-switching prompts), with an error, or with an empty
reply are skipped and counted. Nothing here imports torch or transformers; the caller passes the
renderer and encoder (``tune.data.hf_renderer``).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from zubaan.draft.speed import answer_words
from zubaan.tune.chat_check import load_prompts
from zubaan.tune.data import Encode, Render
from zubaan.tune.filters import has_loop

THINK_CLOSE = "</think>"
EMPTY_THINK = re.compile(r"^\s*<think>\s*</think>\s*")
# (thinking on, part) in report order. With thinking off the whole reply is the answer.
PARTS = ((False, "answer"), (True, "answer"), (True, "think"))
LANGS = ("urd", "eng")
# Every reply, and only the replies without a loop (``tune.filters.has_loop``). Loops are what the
# target really does, and an n-gram drafter speeds them up a lot, so both are reported.
SUBSETS = ("all", "no_loop")


@dataclass(frozen=True)
class ChatText:
    """One reply in tokens: ``ids[:reply_start]`` is the prompt, the rest is the reply.

    ``ids[reply_start:answer_start]`` is the think part, ``ids[answer_start:]`` the answer.
    """

    id: str
    prompt_id: str
    lang: str
    thinking: bool
    ids: tuple[int, ...]
    reply_start: int
    answer_start: int
    finished: bool
    words: int
    loop: bool

    def span(self, part: str) -> tuple[int, int]:
        """Start and end of ``part`` ("think", "answer" or "reply") in ``ids``."""
        if part == "think":
            return self.reply_start, self.answer_start
        if part == "answer":
            return self.answer_start, len(self.ids)
        if part == "reply":
            return self.reply_start, len(self.ids)
        raise ValueError(f"unknown part {part!r}")


def find_sublist(ids: Sequence[int], pattern: Sequence[int], start: int = 0) -> int:
    """Index of the first occurrence of ``pattern`` in ``ids`` at or after ``start``, or -1."""
    n = len(pattern)
    if n == 0:
        raise ValueError("empty pattern")
    first = pattern[0]
    for i in range(start, len(ids) - n + 1):
        if ids[i] == first and list(ids[i : i + n]) == list(pattern):
            return i
    return -1


def reply_text(reply: str, thinking: bool) -> str:
    """The reply as the model generated it after the prompt.

    With thinking off the prompt already ends with an empty think block; llama-server echoes it
    into the reply (vLLM does not), so a leading empty block is removed.
    """
    return EMPTY_THINK.sub("", reply, count=1) if not thinking else reply


def chat_text(
    record: dict,
    messages: list[dict],
    render: Render,
    encode: Encode,
    eos: str,
) -> ChatText:
    """One chat check record as a ``ChatText`` (see the module docstring)."""
    thinking = bool(record["thinking"])
    prompt_ids = encode(render(messages, True, thinking))
    text = reply_text(record["reply"], thinking)
    finished = record.get("finish_reason") == "stop"
    reply_ids = encode(text) + (encode(eos) if finished else [])
    if not prompt_ids or not reply_ids:
        raise ValueError(f"record {record.get('prompt_id')}: empty prompt or reply")
    ids = tuple(prompt_ids + reply_ids)
    start = len(prompt_ids)
    if thinking:
        close = encode(THINK_CLOSE)
        at = find_sublist(ids, close, start)
        answer_start = len(ids) if at < 0 else at + len(close)
    else:
        answer_start = start
    return ChatText(
        id=f"{record['prompt_id']}/{'think' if thinking else 'nothink'}",
        prompt_id=record["prompt_id"],
        lang=record["reply_lang"],
        thinking=thinking,
        ids=ids,
        reply_start=start,
        answer_start=answer_start,
        finished=finished,
        words=answer_words(text),
        loop=has_loop(text),
    )


def load_chat_result(path: Path) -> dict:
    """A chat check result (``zubaan tune check`` JSON) with its records."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data.get("records"):
        raise ValueError(f"{path} is not a chat check result with records")
    return data


def chat_texts(
    result: dict,
    render: Render,
    encode: Encode,
    eos: str,
    prompts_path: Path | None = None,
) -> tuple[list[ChatText], dict]:
    """Every usable reply of a chat check result as a ``ChatText``, plus counts.

    The prompts come from ``prompts_path`` (default: the packaged ``chat_check_v1.yaml``); if the
    result records the prompt file's sha256, it must match, so replies are never paired with
    edited prompts.
    """
    prompts, meta = load_prompts(prompts_path)
    want = (result.get("prompts") or {}).get("sha256")
    if want and want != meta["sha256"]:
        raise ValueError(
            f"the chat check used a prompt file with sha256 {want[:12]}, but "
            f"{meta['file']} has {meta['sha256'][:12]}; pass the prompt file it used"
        )
    by_id = {p.id: p for p in prompts}
    texts: list[ChatText] = []
    skipped = {"no_reply_language": 0, "error": 0, "empty": 0}
    for rec in result["records"]:
        if rec.get("error"):
            skipped["error"] += 1
            continue
        if rec.get("reply_lang") not in LANGS:
            skipped["no_reply_language"] += 1
            continue
        if not (rec.get("reply") or "").strip():
            skipped["empty"] += 1
            continue
        if rec["prompt_id"] not in by_id:
            raise ValueError(f"prompt {rec['prompt_id']} is not in {meta['file']}")
        texts.append(chat_text(rec, by_id[rec["prompt_id"]].messages(), render, encode, eos))
    if not texts:
        raise ValueError("the chat check result has no usable replies")
    counts = {
        "label": result.get("label"),
        "records": len(result["records"]),
        "used": len(texts),
        "skipped": skipped,
        "unfinished": sum(not t.finished for t in texts),
        "prompts": meta,
    }
    return texts, counts


def groups(
    texts: Sequence[ChatText],
) -> Iterator[tuple[str, bool, str, str, list[ChatText]]]:
    """(language, thinking, part, subset, texts with a non-empty span of that part), in order."""
    for lang in LANGS:
        for thinking, part in PARTS:
            for subset in SUBSETS:
                chosen = [
                    t
                    for t in texts
                    if t.lang == lang
                    and t.thinking == thinking
                    and t.span(part)[1] > t.span(part)[0]
                    and (subset == "all" or not t.loop)
                ]
                if chosen:
                    yield lang, thinking, part, subset, chosen
