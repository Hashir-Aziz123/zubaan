"""Generation speed in words per second, with and without a drafter, against a running server.

Speculative decoding changes speed and nothing else: with greedy decoding the target writes the
same text with or without a drafter. So one setup is measured by sending the same prompts, one at
a time, and timing each streamed reply. A single request in flight is the case speculative
decoding is for (latency at batch size 1); batching is Stage 6.

Metrics, per reply language:

* ``words_per_second`` = total answer words / total request seconds. This is what a user waits
  for and the only speed compared across tokenizers (``CLAUDE.md``: never tokens per second).
  It includes prompt processing, which is small for these short prompts.
* ``decode_words_per_second`` = total answer words / total seconds after the first token, the
  generation speed alone.
* ``tokens_per_second`` is reported for setups that share one tokenizer only.

Words are counted on the answer (any ``<think>`` block removed) after Urdu normalization, with
the same splitter as every other word count in zubaan. Totals are ratios of sums, so a long reply
weighs more than a short one, as it does for the user.

The server's own draft counters are kept when it reports them (llama-server's ``timings``
``draft_n`` and ``draft_n_accepted``; vLLM's ``spec_decode`` Prometheus counters, read before and
after a run). ``compare_outputs`` is the lossless check: the share of replies that are identical
with and without a drafter.

Standard library only, so it runs in the core install and next to a server in another
environment.
"""

from __future__ import annotations

import json
import statistics
import time
import urllib.request
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass

from zubaan.text.normalize import normalize_urdu, split_words
from zubaan.tune.chat_check import ChatPrompt
from zubaan.tune.client import Sampling, chat_body
from zubaan.tune.filters import split_reply

# Short warm-up chats outside the measured set, so the first measured request does not pay for
# lazy initialization and does not hit a prefix cache filled by its own warm-up.
WARMUP = (
    [{"role": "user", "content": "Say hello in one short sentence."}],
    [{"role": "user", "content": "ایک مختصر جملے میں سلام کہیں۔"}],
)

Stream = Callable[[str, dict, float], Iterable[bytes]]


def http_stream(url: str, body: dict, timeout: float) -> Iterator[bytes]:
    """POST JSON and yield the response body line by line (server-sent events)."""
    req = urllib.request.Request(
        url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        yield from r


def parse_sse(lines: Iterable[bytes | str]) -> Iterator[dict]:
    """The JSON events of an OpenAI-style stream, stopping at ``data: [DONE]``."""
    for raw in lines:
        line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[len("data:") :].strip()
        if data == "[DONE]":
            return
        if data:
            yield json.loads(data)


@dataclass(frozen=True)
class Timed:
    """One streamed reply and its timing."""

    text: str
    finish_reason: str | None
    ttft_s: float | None
    total_s: float
    completion_tokens: int | None
    timings: dict | None
    prompt_tokens: int | None = None

    @property
    def decode_s(self) -> float | None:
        return None if self.ttft_s is None else self.total_s - self.ttft_s


def stream_chat(
    base_url: str,
    body: dict,
    timeout: float = 900.0,
    stream: Stream = http_stream,
    clock: Callable[[], float] = time.perf_counter,
) -> Timed:
    """Send one chat request as a stream and time it.

    ``ttft_s`` is the time to the first event that carries text. The usage block (sent last
    when ``stream_options.include_usage`` is set) gives the token count; llama-server also sends
    its ``timings`` with the last event.
    """
    body = {**body, "stream": True, "stream_options": {"include_usage": True}}
    url = base_url.rstrip("/") + "/v1/chat/completions"
    start = clock()
    first = None
    parts: list[str] = []
    finish = tokens = prompt_tokens = timings = None
    for event in parse_sse(stream(url, body, timeout)):
        for choice in event.get("choices") or []:
            delta = choice.get("delta") or {}
            piece = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
            if piece:
                if first is None:
                    first = clock()
                parts.append(piece)
            finish = choice.get("finish_reason") or finish
        usage = event.get("usage")
        if usage:
            tokens = usage.get("completion_tokens", tokens)
            prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
        timings = event.get("timings") or timings
    end = clock()
    return Timed(
        text="".join(parts),
        finish_reason=finish,
        ttft_s=None if first is None else first - start,
        total_s=end - start,
        completion_tokens=tokens,
        timings=timings,
        prompt_tokens=prompt_tokens,
    )


def answer_words(text: str) -> int:
    """Words in the answer of a reply (any ``<think>`` block removed), Urdu-normalized."""
    return len(split_words(normalize_urdu(split_reply(text).answer)))


def measure(
    base_url: str,
    model: str,
    prompts: Sequence[ChatPrompt],
    max_tokens: int = 256,
    enable_thinking: bool = False,
    warmup: int = 2,
    log: Callable[[str], None] = lambda s: None,
    stream: Stream = http_stream,
    clock: Callable[[], float] = time.perf_counter,
) -> list[dict]:
    """Greedy replies to every prompt, one request at a time, each timed. One record per prompt."""
    if max_tokens < 1:
        raise ValueError("max_tokens must be at least 1")
    sampling = Sampling(temperature=0.0, max_tokens=max_tokens)
    for chat in WARMUP[: max(0, warmup)]:
        stream_chat(base_url, chat_body(model, chat, sampling, enable_thinking), stream=stream)
    records = []
    for i, p in enumerate(prompts, 1):
        body = chat_body(model, p.messages(), sampling, enable_thinking)
        t = stream_chat(base_url, body, stream=stream, clock=clock)
        rec = {
            "prompt_id": p.id,
            "lang": p.reply_lang,
            "words": answer_words(t.text),
            **asdict(t),
            "decode_s": t.decode_s,
        }
        records.append(rec)
        log(f"{i}/{len(prompts)} {p.id}: {rec['words']} words in {t.total_s:.1f} s")
    return records


def _ratio(a: float, b: float) -> float | None:
    return a / b if b > 0 else None


def summarize_speed(records: Sequence[dict]) -> dict:
    """Totals and speeds per reply language (``urd``, ``eng``) and over all replies."""
    groups: dict[str, list[dict]] = {"all": list(records)}
    for r in records:
        if r.get("lang"):
            groups.setdefault(r["lang"], []).append(r)
    out = {}
    for name, rs in groups.items():
        words = sum(r["words"] for r in rs)
        seconds = sum(r["total_s"] for r in rs)
        decoded = [r for r in rs if r.get("decode_s")]
        tokens = [r["completion_tokens"] for r in rs if r.get("completion_tokens") is not None]
        drafted = [r["timings"] for r in rs if (r.get("timings") or {}).get("draft_n") is not None]
        g = {
            "n": len(rs),
            "words": words,
            "seconds": round(seconds, 3),
            "words_per_second": _ratio(words, seconds),
            "decode_words_per_second": _ratio(
                sum(r["words"] for r in decoded), sum(r["decode_s"] for r in decoded)
            ),
            "median_words_per_second": (
                statistics.median(r["words"] / r["total_s"] for r in rs if r["total_s"] > 0)
                if rs
                else None
            ),
            "tokens_per_second": _ratio(sum(tokens), seconds) if len(tokens) == len(rs) else None,
            "hit_limit": sum(r.get("finish_reason") == "length" for r in rs),
        }
        if drafted:
            n_draft = sum(t["draft_n"] for t in drafted)
            n_acc = sum(t.get("draft_n_accepted", 0) for t in drafted)
            g.update(
                draft_n=n_draft, draft_n_accepted=n_acc, draft_accept_share=_ratio(n_acc, n_draft)
            )
        out[name] = g
    return out


def speedup(summary: dict, baseline: dict, key: str = "words_per_second") -> dict:
    """``summary[group][key] / baseline[group][key]`` for every group both have."""
    out = {}
    for name, g in summary.items():
        b = baseline.get(name)
        if b and g.get(key) and b.get(key):
            out[name] = g[key] / b[key]
    return out


def compare_outputs(reference: Sequence[dict], other: Sequence[dict]) -> dict:
    """The lossless check: which replies are identical with and without a drafter.

    Records are matched by ``prompt_id``; prompts missing from either side are not counted.
    """
    ref = {r["prompt_id"]: r["text"] for r in reference}
    pairs = [
        (r["prompt_id"], ref[r["prompt_id"]], r["text"]) for r in other if r["prompt_id"] in ref
    ]
    differ = [pid for pid, a, b in pairs if a != b]
    return {
        "n": len(pairs),
        "identical": len(pairs) - len(differ),
        "share_identical": _ratio(len(pairs) - len(differ), len(pairs)),
        "different": differ,
    }


def parse_prometheus(text: str) -> dict[str, float]:
    """Metric name to value, summed over label sets. Comment lines are skipped."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name_part, _, value = line.rpartition(" ")
        name = name_part.split("{", 1)[0].strip()
        try:
            out[name] = out.get(name, 0.0) + float(value)
        except ValueError:
            continue
    return out


def spec_counters(metrics_text: str) -> dict[str, float]:
    """The speculative decoding counters in a Prometheus page (names containing ``spec_decode``)."""
    return {k: v for k, v in parse_prometheus(metrics_text).items() if "spec_decode" in k}


def counter_delta(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    """``after - before`` for every counter in ``after`` (a counter missing before counts as 0)."""
    return {k: v - before.get(k, 0.0) for k, v in after.items()}


def fetch_metrics(base_url: str, timeout: float = 30.0) -> str:
    """The server's ``/metrics`` page (vLLM), or an empty string if it has none."""
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/metrics", timeout=timeout) as r:
            return r.read().decode("utf-8", errors="replace")
    except Exception:
        return ""


# server commands ---------------------------------------------------------------------------------


def vllm_command(
    model: str,
    served_name: str,
    speculative: dict | None = None,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.85,
    port: int = 8000,
    extra: Sequence[str] = (),
) -> list[str]:
    """``vllm serve`` on one T4 (float16, no reasoning parser), optionally with a drafter.

    ``speculative`` is vLLM's ``--speculative-config``, for example
    ``{"method": "draft_model", "model": path, "num_speculative_tokens": 3}`` or
    ``{"method": "ngram", "num_speculative_tokens": 3, "prompt_lookup_max": 4}``. ``extra`` is
    appended as is, for example ``["--no-enable-prefix-caching"]``.
    """
    from zubaan.tune.generate import teacher_serve_command

    cmd = teacher_serve_command(model, served_name, 1, max_model_len, gpu_memory_utilization, port)
    if speculative:
        cmd += ["--speculative-config", json.dumps(speculative)]
    return cmd + list(extra)


def llama_server_spec_command(
    server: str,
    gguf: str,
    alias: str,
    port: int = 8080,
    ctx_size: int = 4096,
    threads: int | None = None,
    spec_type: str | None = None,
    draft_gguf: str | None = None,
    draft_max: int | None = None,
    extra: Sequence[str] = (),
) -> list[str]:
    """llama-server as in the chat check (one slot, ``--jinja``, raw ``<think>``), plus a drafter.

    ``spec_type`` is llama.cpp's ``--spec-type`` (``draft-simple`` with ``draft_gguf``, or an
    n-gram type such as ``ngram-simple``); ``draft_max`` is ``--spec-draft-n-max``.
    """
    from pathlib import Path

    from zubaan.tune.chat_check import llama_server_command

    if draft_gguf and not spec_type:
        spec_type = "draft-simple"
    if spec_type and spec_type.startswith("draft") and not draft_gguf:
        raise ValueError(f"--spec-type {spec_type} needs a draft model")
    cmd = llama_server_command(Path(server), Path(gguf), alias, port, ctx_size, threads)
    if draft_gguf:
        cmd += ["-md", str(draft_gguf)]
    if spec_type:
        cmd += ["--spec-type", spec_type]
    if draft_max is not None:
        cmd += ["--spec-draft-n-max", str(draft_max)]
    return cmd + list(extra)


# running from a config ---------------------------------------------------------------------------


def select_prompts(prompts: Sequence[ChatPrompt], per_lang: int | None) -> list[ChatPrompt]:
    """Prompts whose reply language is set, the first ``per_lang`` of each language in file order.

    Prompts without a reply language (``reply_lang: null``) are left out: speed is reported per
    language, and words of an unknown language mean nothing next to either group.
    """
    if per_lang is not None and per_lang < 1:
        raise ValueError("per_lang must be at least 1")
    seen: dict[str, int] = {}
    out = []
    for p in prompts:
        if p.reply_lang is None:
            continue
        if per_lang is None or seen.get(p.reply_lang, 0) < per_lang:
            seen[p.reply_lang] = seen.get(p.reply_lang, 0) + 1
            out.append(p)
    return out


def run_speed(cfg, log: Callable[[str], None] = print, stream: Stream = http_stream) -> dict:
    """Measure one setup from a ``DraftSpeedConfig`` and write the result JSON to ``cfg.output``.

    With ``cfg.gguf`` set, llama-server is started for the run (with the drafter or n-gram
    settings of the config) and stopped after it; otherwise the server at ``cfg.server_url`` is
    measured as it runs, and its ``spec_decode`` counters are read before and after each
    language's pass (vLLM's counters cover the whole server, not single requests).
    """
    from zubaan.provenance import run_metadata, write_json
    from zubaan.tune.chat_check import load_prompts

    all_prompts, prompt_meta = load_prompts(cfg.prompts)
    prompts = select_prompts(all_prompts, cfg.per_lang)

    def run(model: str, read_counters: bool) -> tuple[list[dict], dict | None]:
        """One pass per reply language, so server-wide counters can be split by language."""
        records: list[dict] = []
        counters: dict = {}
        for i, lang in enumerate(dict.fromkeys(p.reply_lang for p in prompts)):
            group = [p for p in prompts if p.reply_lang == lang]
            before = spec_counters(fetch_metrics(cfg.server_url)) if read_counters else {}
            records += measure(
                cfg.server_url,
                model,
                group,
                cfg.max_tokens,
                cfg.enable_thinking,
                cfg.warmup if i == 0 else 0,
                log,
                stream=stream,
            )
            if read_counters:
                after = spec_counters(fetch_metrics(cfg.server_url))
                if after:
                    counters[lang] = counter_delta(before, after)
        return records, (counters or None)

    started = time.perf_counter()
    server: dict = {"url": cfg.server_url}
    if cfg.gguf is not None:
        from zubaan.export.gguf import find_llama_cpp
        from zubaan.tune.chat_check import running_server

        for f in (cfg.gguf, cfg.draft_gguf):
            if f is not None and not f.exists():
                raise FileNotFoundError(f"{f} not found")
        tools = find_llama_cpp(cfg.llama_cpp_dir, cfg.llama_cpp_bin)
        port = int(cfg.server_url.rstrip("/").rsplit(":", 1)[-1])
        cmd = llama_server_spec_command(
            str(tools.tool("llama-server")),
            str(cfg.gguf),
            cfg.label,
            port,
            cfg.ctx_size,
            cfg.threads,
            cfg.spec_type,
            None if cfg.draft_gguf is None else str(cfg.draft_gguf),
            cfg.draft_max,
            cfg.extra_args,
        )
        log_path = cfg.output.with_suffix(".server.log")
        log(f"starting: {' '.join(cmd[1:])} (log: {log_path})")
        server.update(runtime="llama-server", command=cmd[1:])
        with running_server(cmd, cfg.server_url, log_path):
            records, counters = run(cfg.label, read_counters=False)
    else:
        server["runtime"] = "external"
        records, counters = run(cfg.model, read_counters=True)
    result = {
        "label": cfg.label,
        "server": server,
        "settings": {
            "decoding": "greedy",
            "enable_thinking": cfg.enable_thinking,
            "max_tokens": cfg.max_tokens,
            "requests_in_flight": 1,
            "warmup": cfg.warmup,
        },
        "prompts": {**prompt_meta, "used": len(prompts), "per_lang": cfg.per_lang},
        "seconds": round(time.perf_counter() - started, 1),
        "run": run_metadata(),
        "summary": summarize_speed(records),
        "spec_counters": counters,
        "records": records,
    }
    write_json(result, cfg.output)
    return result


# comparing setups --------------------------------------------------------------------------------

DRAFT_TOKENS = "vllm:spec_decode_num_draft_tokens_total"
ACCEPTED_TOKENS = "vllm:spec_decode_num_accepted_tokens_total"
DRAFTS = "vllm:spec_decode_num_drafts_total"


def acceptance_share(result: dict, lang: str) -> float | None:
    """Accepted / drafted tokens for one language: llama-server timings, else vLLM counters.

    vLLM counts k draft tokens on every drafting step, also when the n-gram lookup found nothing,
    so for n-gram this share is low even when every real proposal is accepted. Compare setups by
    ``tokens_per_pass`` instead.
    """
    g = result["summary"].get(lang) or {}
    if g.get("draft_accept_share") is not None:
        return g["draft_accept_share"]
    c = (result.get("spec_counters") or {}).get(lang) or {}
    if c.get(DRAFT_TOKENS):
        return c.get(ACCEPTED_TOKENS, 0.0) / c[DRAFT_TOKENS]
    return None


def tokens_per_pass(result: dict, lang: str) -> float | None:
    """Tokens per target pass from vLLM's counters: 1 + accepted tokens / drafting steps.

    Every decoding step of a speculative vLLM server is one drafting step, so this is the number
    of tokens one target forward pass produced (the ``draft.simulate`` replay predicts it).
    """
    c = (result.get("spec_counters") or {}).get(lang) or {}
    if not c.get(DRAFTS):
        return None
    return 1.0 + c.get(ACCEPTED_TOKENS, 0.0) / c[DRAFTS]


def words_per_pass(result: dict, lang: str) -> float:
    """Words per target forward pass, the tokenizer-fair form of ``tokens_per_pass``.

    words per pass = words / passes, passes = generated tokens - accepted drafted tokens

    Each target pass (the prefill included) makes one token of its own plus the drafted tokens it
    accepts, so without a drafter passes = generated tokens. Tokens per pass cannot be compared
    across tokenizers; words per pass can.
    """
    recs = [r for r in result["records"] if r["lang"] == lang]
    if not recs:
        raise ValueError(f"no {lang} records")
    tokens = sum(r["completion_tokens"] for r in recs)
    accepted = ((result.get("spec_counters") or {}).get(lang) or {}).get(ACCEPTED_TOKENS, 0.0)
    passes = tokens - accepted
    if passes <= 0:
        raise ValueError(f"{lang}: {tokens} tokens and {accepted} accepted leave no target pass")
    return sum(r["words"] for r in recs) / passes


def setup_rows(results: dict[str, dict], baseline_of: dict[str, str]) -> list[dict]:
    """One row per setup and reply language, with speedup and identical share vs its baseline.

    ``baseline_of`` maps a setup label to the label of the same target without a drafter; a
    setup that is its own baseline (or has none) gets no speedup.
    """
    rows = []
    for label, res in results.items():
        base_label = baseline_of.get(label)
        base = results.get(base_label) if base_label and base_label != label else None
        same = compare_outputs(base["records"], res["records"]) if base else None
        for lang in ("urd", "eng"):
            g = res["summary"].get(lang)
            if not g:
                continue
            lang_ids = {r["prompt_id"] for r in res["records"] if r.get("lang") == lang}
            ident = None
            if base:
                diff = [pid for pid in same["different"] if pid in lang_ids]
                n = sum(1 for r in base["records"] if r["prompt_id"] in lang_ids)
                ident = (n - len(diff)) / n if n else None
            rows.append(
                {
                    "setup": label,
                    "lang": lang,
                    "n": g["n"],
                    "words_per_second": g["words_per_second"],
                    "decode_words_per_second": g["decode_words_per_second"],
                    "tokens_per_second": g["tokens_per_second"],
                    "speedup": (
                        speedup(res["summary"], base["summary"]).get(lang) if base else None
                    ),
                    "share_identical": ident,
                    "acceptance": acceptance_share(res, lang),
                    "tokens_per_pass": tokens_per_pass(res, lang),
                }
            )
    return rows


def urdu_english_ratio(results: dict[str, dict]) -> dict[str, float]:
    """Urdu words per second divided by English words per second, per setup."""
    out = {}
    for label, res in results.items():
        u, e = res["summary"].get("urd"), res["summary"].get("eng")
        if u and e and u.get("words_per_second") and e.get("words_per_second"):
            out[label] = u["words_per_second"] / e["words_per_second"]
    return out


def rows_markdown(rows: Sequence[dict], ratios: dict[str, float] | None = None) -> str:
    """A Markdown table of ``setup_rows`` (and the Urdu-to-English ratios, if given)."""

    def f(x, d=2):
        return "" if x is None else f"{x:.{d}f}"

    lines = [
        "| Setup | Language | n | Words/s | Decode words/s | Tokens/s | Speedup | Identical "
        "| Accepted | Tokens per pass |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['setup']} | {r['lang']} | {r['n']} | {f(r['words_per_second'])} "
            f"| {f(r['decode_words_per_second'])} | {f(r['tokens_per_second'])} "
            f"| {f(r['speedup'])} | {f(r['share_identical'])} | {f(r['acceptance'], 3)} "
            f"| {f(r.get('tokens_per_pass'), 3)} |"
        )
    out = "\n".join(lines) + "\n"
    if ratios:
        out += "\n| Setup | Urdu / English words per second |\n| --- | ---: |\n"
        out += "".join(f"| {k} | {v:.3f} |\n" for k, v in ratios.items())
    out += (
        "\nSpeedup is words per second against the same target without a drafter. Tokens per "
        "second compares setups with the same tokenizer only.\n"
    )
    return out


# Diagnosing a slow server (notebook 18) ----------------------------------------------------


def decode_rates(records: Sequence[dict], min_tokens: int = 16) -> list[float]:
    """Tokens per second after the first token, per request, in the order the requests ran.

    (completion tokens - 1) / (total seconds - seconds to first token). Requests shorter than
    ``min_tokens`` are left out: their rate is mostly timing noise.
    """
    rates = []
    for r in records:
        n, total, ttft = r.get("completion_tokens"), r.get("total_s"), r.get("ttft_s")
        if n is None or total is None or ttft is None or n < min_tokens or total <= ttft:
            continue
        rates.append((n - 1) / (total - ttft))
    return rates


def rate_profile(records: Sequence[dict], min_tokens: int = 16) -> dict:
    """Median decode rate over a run, and over its first and last quarter (to see drift)."""
    rates = decode_rates(records, min_tokens)
    if not rates:
        return {"n": 0, "median": None, "first_quarter": None, "last_quarter": None}
    q = max(1, len(rates) // 4)
    return {
        "n": len(rates),
        "median": statistics.median(rates),
        "first_quarter": statistics.median(rates[:q]),
        "last_quarter": statistics.median(rates[-q:]),
    }


def gpu_window(samples: Sequence[dict], start: float, end: float) -> dict:
    """Summary of GPU monitor samples taken between ``start`` and ``end`` (epoch seconds).

    Each sample is a dict with ``time`` and numeric fields such as ``clocks_sm``,
    ``temperature``, ``power`` and ``utilization``, plus ``throttle`` (the active clock event
    reasons as a hex mask string). Gives the median and minimum of each numeric field and every
    throttle mask seen, so a run slowed by clocks shows up next to its speed.
    """
    inside = [s for s in samples if start <= s["time"] <= end]
    out: dict = {"samples": len(inside)}
    if not inside:
        return out
    for key in sorted({k for s in inside for k in s} - {"time", "throttle"}):
        vals = [s[key] for s in inside if isinstance(s.get(key), (int, float))]
        if vals:
            out[key] = {"median": statistics.median(vals), "min": min(vals), "max": max(vals)}
    out["throttle"] = sorted({s["throttle"] for s in inside if s.get("throttle")})
    return out


def parse_gpu_log(text: str, fields: Sequence[str]) -> list[dict]:
    """Rows ``epoch,<fields...>`` written by the notebook's GPU monitor, as sample dicts.

    Values that are not numbers (``[N/A]``, a hex throttle mask) are kept as strings.
    """
    samples = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != len(fields) + 1:
            continue
        try:
            sample: dict = {"time": float(parts[0])}
        except ValueError:
            continue
        for name, value in zip(fields, parts[1:], strict=True):
            try:
                sample[name] = float(value) if name != "throttle" else value
            except ValueError:
                sample[name] = value
        samples.append(sample)
    return samples


# NVML's clock event ("throttle") reason bits, as nvidia-smi prints them in
# ``clocks_event_reasons.active`` (older drivers: ``clocks_throttle_reasons.active``).
CLOCK_EVENT_REASONS: dict[int, str] = {
    0x1: "gpu_idle",
    0x2: "applications_clocks_setting",
    0x4: "sw_power_cap",
    0x8: "hw_slowdown",
    0x10: "sync_boost",
    0x20: "sw_thermal_slowdown",
    0x40: "hw_thermal_slowdown",
    0x80: "hw_power_brake_slowdown",
    0x100: "display_clock_setting",
}


def clock_reasons(mask: str) -> list[str]:
    """Names of the active clock event reasons in a hex mask such as ``0x0000000000000004``.

    Bits zubaan does not know are kept as ``unknown_0x...``. An empty list means no reason was
    active (the GPU was free to run at its maximum clock).
    """
    try:
        value = int(mask.strip(), 16)
    except ValueError as exc:
        raise ValueError(f"not a hex clock reason mask: {mask!r}") from exc
    names = [name for bit, name in CLOCK_EVENT_REASONS.items() if value & bit]
    unknown = value & ~sum(CLOCK_EVENT_REASONS)
    if unknown:
        names.append(f"unknown_{unknown:#x}")
    return names


GPU_LIMIT_FIELDS = (
    "power.limit",
    "enforced.power.limit",
    "power.default_limit",
    "power.max_limit",
    "clocks.sm",
    "clocks.max.sm",
    "temperature.gpu",
)


def _run_nvidia_smi(args: list[str], run: Callable | None = None) -> dict:
    """Run ``nvidia-smi`` with ``args``; return the return code and its output (never raises)."""
    import subprocess

    run = run or subprocess.run
    try:
        r = run(["nvidia-smi", *args], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"args": args, "returncode": None, "output": str(exc)}
    return {"args": args, "returncode": r.returncode, "output": (r.stdout + r.stderr).strip()}


def _query_gpu(gpu: int, run: Callable | None) -> dict:
    """The fields of ``GPU_LIMIT_FIELDS`` for one GPU, as numbers where they parse."""
    q = _run_nvidia_smi(
        [
            f"--query-gpu={','.join(GPU_LIMIT_FIELDS)}",
            "--format=csv,noheader,nounits",
            "-i",
            str(gpu),
        ],
        run,
    )
    if q["returncode"] != 0:
        return {"error": q["output"]}
    parts = [p.strip() for p in q["output"].splitlines()[0].split(",")]
    out: dict = {}
    for name, value in zip(GPU_LIMIT_FIELDS, parts, strict=False):
        try:
            out[name] = float(value)
        except ValueError:
            out[name] = value
    return out


def probe_gpu_limits(
    gpu: int = 0, lock_mhz: int | None = None, run: Callable | None = None
) -> dict:
    """Record a GPU's power limits and whether this machine may change its power limit or clocks.

    Notebook 18 found Kaggle's T4 held at 300 to 400 MHz by its software power cap during plain
    vLLM decoding, while runs with a drafter kept higher clocks, so a measured speedup mixes
    speculative decoding with power management. This probe answers, in seconds and without a
    model, whether that can be controlled on the machine:

    * ``before``: power limit, enforced limit, default and maximum limit, clocks, temperature;
    * ``power_limit``: if the enforced limit is below the maximum, the result of setting it to
      the maximum (``nvidia-smi -pl``), the limits read back, and the reset to the old value;
    * ``clock_lock``: with ``lock_mhz``, the result of locking the SM clock (``-lgc``) and of
      resetting it (``-rgc``).

    Every change is reset before returning, so the probe leaves the GPU as it found it. A lock
    that is allowed still cannot raise a clock above what the power cap permits; that needs a
    load test, which this probe does not run.
    """
    out: dict = {"gpu": gpu, "before": _query_gpu(gpu, run)}
    before = out["before"]
    enforced, maximum = before.get("enforced.power.limit"), before.get("power.max_limit")
    if isinstance(enforced, float) and isinstance(maximum, float) and enforced < maximum:
        set_max = _run_nvidia_smi(["-i", str(gpu), "-pl", f"{maximum:g}"], run)
        after = _query_gpu(gpu, run)
        reset = (
            _run_nvidia_smi(["-i", str(gpu), "-pl", f"{enforced:g}"], run)
            if set_max["returncode"] == 0
            else None
        )
        out["power_limit"] = {"set_max": set_max, "after": after, "reset": reset}
    else:
        out["power_limit"] = {"skipped": "enforced limit already at the maximum, or unknown"}
    if lock_mhz is not None:
        if lock_mhz <= 0:
            raise ValueError(f"lock_mhz must be positive, got {lock_mhz}")
        lock = _run_nvidia_smi(["-i", str(gpu), "-lgc", f"{lock_mhz},{lock_mhz}"], run)
        reset = _run_nvidia_smi(["-i", str(gpu), "-rgc"], run)
        out["clock_lock"] = {"mhz": lock_mhz, "lock": lock, "reset": reset}
    pl = out["power_limit"]
    out["allowed"] = {
        "power_limit": pl["set_max"]["returncode"] == 0 if "set_max" in pl else None,
        "clock_lock": out["clock_lock"]["lock"]["returncode"] == 0 if lock_mhz else None,
    }
    return out


def diagnosis_markdown(diag: dict[str, dict]) -> str:
    """A Markdown table of notebook 18's server variants: speed, drift, clocks, throttling."""

    def f(x, d=1):
        return "" if x is None else f"{x:.{d}f}"

    lines = [
        "| Variant | Measured | Decode tokens/s (median) | First quarter | Last quarter "
        "| English median | Time to first token (s) | SM clock MHz (median, min) "
        "| Max temp C | Throttle masks |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |",
    ]
    for name, e in diag.items():
        p, pe, g = e.get("profile") or {}, e.get("profile_eng") or {}, e.get("gpu") or {}
        clock, temp = g.get("clocks_sm") or {}, g.get("temperature") or {}
        lines.append(
            f"| {name} | {'yes' if e.get('measured') else 'no'} | {f(p.get('median'))} "
            f"| {f(p.get('first_quarter'))} | {f(p.get('last_quarter'))} | {f(pe.get('median'))} "
            f"| {f(e.get('ttft_median'), 3)} "
            f"| {f(clock.get('median'), 0)}, {f(clock.get('min'), 0)} | {f(temp.get('max'), 0)} "
            f"| {' '.join(g.get('throttle') or [])} |"
        )
    return "\n".join(lines) + "\n"
