"""End-to-end benchmarks against a running server (zubaan bench run).

Each request is streamed and timed by the client. Per request:

* **time to first token** (TTFT): from sending the request to the first piece of reply text. It
  is mostly the prompt's prefill, so it grows with the prompt's length in tokens.
* **reading speed** = prompt words / TTFT, in words per second. The same passage in Urdu costs
  the stock tokenizer about 2.5 times as many tokens as the extended one, so this is where the
  tokenizer shows up before any reply is written.
* **words per second** = reply words / request seconds (prefill included), the speed a user sees.
  Words, not tokens, because the tokenizers differ (``metrics.py``).

Per group (a reply language, or all): sums, not means of ratios, so a long reply weighs more than
a short one. Example: two Urdu requests with 100 and 300 prompt words and TTFTs of 1 s and 2 s read
400 / 3 = 133 words per second.

With ``concurrency`` above 1 the requests overlap, and **throughput** = all reply words / wall
seconds of the whole batch. TTFT then includes waiting for a free slot.

Comparisons between two setups (a drafter against the same model alone, or the Stage 4 model
against the stock model) pair the prompts and use ``draft.suite.paired_speedup``.
"""

from __future__ import annotations

import hashlib
import json
import statistics
import time
import zlib
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from zubaan.draft.speed import (
    WARMUP,
    Stream,
    answer_words,
    compare_outputs,
    http_stream,
    stream_chat,
    summarize_speed,
)
from zubaan.draft.suite import paired_speedup
from zubaan.text.normalize import normalize_urdu, split_words
from zubaan.tune.client import Sampling, chat_body

LANGS = ("urd", "eng")
# The summarization request, one per language. The Urdu was written by Claude (not a native
# speaker): "Write a summary of the following passage in two or three sentences."
SUMMARIZE_INSTRUCTION = {
    "urd": "درج ذیل اقتباس کا دو یا تین جملوں میں خلاصہ لکھیں۔",
    "eng": "Summarize the following passage in two or three sentences.",
}


@dataclass(frozen=True)
class BenchItem:
    """One request: an id shared by its translations' pairs, the reply language, the chat."""

    id: str
    lang: str
    messages: tuple[dict, ...]

    @property
    def prompt_words(self) -> int:
        """Words in the user turns, Urdu-normalized."""
        text = "\n".join(m["content"] for m in self.messages if m["role"] == "user")
        return len(split_words(normalize_urdu(text)))


# prompt sets -------------------------------------------------------------------------------------


def chat_items(path: Path | None = None, per_lang: int | None = None) -> tuple[list, dict]:
    """The chat-check prompts that have a reply language, as items, and the set's description."""
    from zubaan.draft.speed import select_prompts
    from zubaan.tune.chat_check import load_prompts

    prompts, meta = load_prompts(path)
    chosen = select_prompts(prompts, per_lang)
    items = [BenchItem(p.id, p.reply_lang, tuple(p.messages())) for p in chosen]
    return items, {**meta, "used": len(items), "per_lang": per_lang}


def summarize_items(urd_rows: Sequence[dict], eng_rows: Sequence[dict], n: int) -> list[BenchItem]:
    """The first ``n`` distinct Belebele passages (in the Urdu file's order), Urdu and English,
    each with a request to summarize it. Belebele is parallel, but its rows are not in the same
    order in every language, so a passage is matched to its translation by its source ``link``;
    the two share an id (``sum-07`` gives ``sum-07-urd`` and ``sum-07-eng``). Urdu passages are
    NFC-normalized as a GGUF model needs (Stage 2).
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    english = {}
    for e in eng_rows:
        if english.setdefault(e["link"], e["flores_passage"]) != e["flores_passage"]:
            raise ValueError(f"{e['link']}: two different English passages")
    pairs: list[tuple[dict, str]] = []
    links: set[str] = set()
    for u in urd_rows:
        if u["link"] in links:
            continue
        if u["link"] not in english:
            raise ValueError(f"{u['link']}: no English passage")
        links.add(u["link"])
        pairs.append((u, english[u["link"]]))
        if len(pairs) == n:
            break
    if len(pairs) < n:
        raise ValueError(f"only {len(pairs)} distinct passages, not {n}")
    items = []
    for k, (u, eng_passage) in enumerate(pairs, 1):
        for lang, passage in (("urd", u["flores_passage"]), ("eng", eng_passage)):
            passage = passage.strip()
            if lang == "urd":
                passage = normalize_urdu(passage)
            text = f"{SUMMARIZE_INSTRUCTION[lang]}\n\n{passage}"
            msg = ({"role": "user", "content": text},)
            items.append(BenchItem(f"sum-{k:02d}-{lang}", lang, msg))
    return items


def write_items(items: Sequence[BenchItem], path: Path, source: dict) -> dict:
    """Write items as JSONL (first line: the description) and return the description."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {"source": source, "n": len(items)}
    lines = [json.dumps({"header": header}, ensure_ascii=False)]
    lines += [json.dumps(asdict(i), ensure_ascii=False) for i in items]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return header


def load_items(path: Path) -> tuple[list[BenchItem], dict]:
    """Items from a file of ``write_items``, and its description with the file's sha256."""
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if not rows or "header" not in rows[0]:
        raise ValueError(f"{path} has no header line; write it with zubaan bench prompts")
    items = [BenchItem(r["id"], r["lang"], tuple(r["messages"])) for r in rows[1:]]
    if not items:
        raise ValueError(f"{path} has no items")
    ids = [i.id for i in items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path} has duplicate ids")
    meta = {**rows[0]["header"], "file": path.name, "sha256": hashlib.sha256(raw).hexdigest()}
    return items, meta


def interleave_langs(items: Sequence[BenchItem]) -> list[BenchItem]:
    """The items with their reply languages alternated, each language in its own order: with
    Urdu u1 u2 u3 and English e1, gives u1 e1 u2 u3. Languages take turns in the order they
    first appear."""
    by_lang: dict[str, list[BenchItem]] = {}
    for i in items:
        by_lang.setdefault(i.lang, []).append(i)
    queues = list(by_lang.values())
    out: list[BenchItem] = []
    for k in range(max((len(q) for q in queues), default=0)):
        out += [q[k] for q in queues if k < len(q)]
    return out


def workload_items(w) -> tuple[list[BenchItem], dict]:
    """The items of a ``BenchWorkload`` in the order they are sent, and their description."""
    items, meta = _workload_items(w)
    if getattr(w, "order", "file") == "interleave":
        items = interleave_langs(items)
    return items, meta


def _workload_items(w) -> tuple[list[BenchItem], dict]:
    if w.kind == "chat":
        return chat_items(w.prompts, w.per_lang)
    items, meta = load_items(w.items)
    if w.per_lang:
        seen: dict[str, int] = {}
        kept = []
        for i in items:
            if seen.get(i.lang, 0) < w.per_lang:
                seen[i.lang] = seen.get(i.lang, 0) + 1
                kept.append(i)
        items = kept
    return items, {**meta, "used": len(items), "per_lang": w.per_lang}


# requests ----------------------------------------------------------------------------------------


def request_seed(seed: int, item_id: str) -> int:
    """A fixed seed per request: the workload's seed plus a number derived from the id."""
    return (seed + zlib.crc32(item_id.encode("utf-8"))) % (2**31)


def sampling_of(w) -> Sampling:
    return Sampling(
        temperature=w.temperature, top_p=w.top_p, top_k=w.top_k, min_p=w.min_p,
        max_tokens=w.max_tokens,
    )  # fmt: skip


def run_requests(
    base_url: str,
    model: str,
    items: Sequence[BenchItem],
    w,
    warmup: int = 0,
    log: Callable[[str], None] = lambda s: None,
    stream: Stream = http_stream,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[list[dict], float]:
    """Send every item (``w.concurrency`` at a time) and time each; return records in item
    order and the wall seconds of the whole batch."""
    sampling = sampling_of(w)
    for chat in WARMUP[: max(0, warmup)]:
        stream_chat(base_url, chat_body(model, chat, sampling, w.enable_thinking), stream=stream)
    t0 = clock()

    def one(item: BenchItem) -> dict:
        seed = request_seed(w.seed, item.id) if w.temperature > 0 else None
        body = chat_body(model, item.messages, sampling, w.enable_thinking, seed)
        start = clock()
        t = stream_chat(base_url, body, stream=stream, clock=clock)
        return {
            "prompt_id": item.id,
            "lang": item.lang,
            "prompt_words": item.prompt_words,
            "words": answer_words(t.text),
            **asdict(t),
            "decode_s": t.decode_s,
            "seed": seed,
            "start_s": start - t0,
        }

    records: list[dict] = []
    if w.concurrency == 1:
        for k, item in enumerate(items, 1):
            records.append(one(item))
            r = records[-1]
            log(f"{k}/{len(items)} {item.id}: TTFT {r['ttft_s'] or 0:.2f} s, "
                f"{r['words']} words in {r['total_s']:.1f} s")  # fmt: skip
    else:
        with ThreadPoolExecutor(max_workers=w.concurrency) as pool:
            records = list(pool.map(one, items))
        log(f"{len(items)} requests, {w.concurrency} at a time")
    return records, clock() - t0


def _sum_ratio(a: float, b: float) -> float | None:
    return a / b if b > 0 else None


def summarize_workload(records: Sequence[dict], wall_s: float) -> dict:
    """``draft.speed.summarize_speed`` per group, plus TTFT, reading speed and throughput."""
    out = summarize_speed(records)
    for name, g in out.items():
        rs = list(records) if name == "all" else [r for r in records if r.get("lang") == name]
        timed = [r for r in rs if r.get("ttft_s") is not None]
        g["ttft_median_s"] = statistics.median(r["ttft_s"] for r in timed) if timed else None
        g["ttft_sum_s"] = sum(r["ttft_s"] for r in timed)
        g["prompt_words"] = sum(r["prompt_words"] for r in rs)
        g["reading_words_per_second"] = _sum_ratio(
            sum(r["prompt_words"] for r in timed), g["ttft_sum_s"]
        )
        tok = [r["prompt_tokens"] for r in rs if r.get("prompt_tokens") is not None]
        g["prompt_tokens_per_word"] = (
            _sum_ratio(sum(tok), g["prompt_words"]) if len(tok) == len(rs) else None
        )
    out["all"]["wall_s"] = round(wall_s, 3)
    out["all"]["throughput_words_per_second"] = _sum_ratio(out["all"]["words"], wall_s)
    return out


def run_workload(
    base_url: str,
    model: str,
    w,
    warmup: int = 0,
    log: Callable[[str], None] = lambda s: None,
    stream: Stream = http_stream,
) -> dict:
    """One workload against a running server: records, summary and the items' description."""
    from zubaan.provenance import run_metadata

    items, meta = workload_items(w)
    started = time.perf_counter()
    records, wall = run_requests(base_url, model, items, w, warmup, log, stream)
    return {
        "workload": w.model_dump(mode="json"),
        "items": meta,
        "seconds": round(time.perf_counter() - started, 1),
        "run": run_metadata(),
        "summary": summarize_workload(records, wall),
        "records": records,
    }


def run_order(labels: Sequence[str], workloads: Sequence, paired: bool = True) -> list[tuple]:
    """The (setup label, workload) pairs in the order to run them.

    ``paired``: every setup runs each workload before the next workload starts, and the setup
    order flips from one workload to the next (A B, B A, A B, ...), so a GPU or CPU that drifts
    as it warms up treats no setup better on average. Needs all setups served at once.
    Otherwise each setup runs all its workloads in turn (one server at a time).
    """
    if not paired:
        return [(label, w) for label in labels for w in workloads]
    out = []
    for k, w in enumerate(workloads):
        out += [(label, w) for label in (labels if k % 2 == 0 else list(reversed(labels)))]
    return out


SOAK_PROMPT = (
    {"role": "user", "content": "Write a long, detailed essay about the history of the city of "
     "Lahore, from its founding to the present day."},
)  # fmt: skip


def heat_soak(
    base_url: str,
    model: str,
    seconds: float,
    concurrency: int = 4,
    max_tokens: int = 512,
    stream: Stream = http_stream,
    clock: Callable[[], float] = time.monotonic,
) -> dict:
    """Keep the server generating for about ``seconds`` before a measurement, so it starts at
    the clock and temperature it settles at under load and not cold (a T4 at its power cap
    slowed from about 1,040 to 660 MHz within three minutes in notebook 23's first run).
    ``concurrency`` requests at a time, greedy, thinking off; nothing is recorded but counts.
    """
    if seconds <= 0:
        raise ValueError("seconds must be positive")
    sampling = Sampling(temperature=0.0, top_p=1.0, max_tokens=max_tokens)
    body = chat_body(model, SOAK_PROMPT, sampling, False)
    end = clock() + seconds

    def loop(_: int) -> int:
        n = 0
        while clock() < end:
            stream_chat(base_url, body, stream=stream)
            n += 1
        return n

    t0 = clock()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        n = sum(pool.map(loop, range(concurrency)))
    return {"requests": n, "seconds": round(clock() - t0, 1), "concurrency": concurrency}


def decode_token_rows(results: dict[tuple[str, str], dict]) -> list[dict]:
    """Decode tokens per second per setup, workload and reply language: (completion tokens - 1)
    summed / decode seconds summed. Tokens, not words, on purpose: it is the check on the
    hardware, not a result. Two models with the same architecture and the same English
    tokenizer should decode English at the same rate; a gap there is drift, not a speedup."""
    rows = []
    for (label, wname), res in results.items():
        for lang in LANGS:
            rs = [r for r in res["records"] if r["lang"] == lang and r.get("decode_s")
                  and r.get("completion_tokens")]  # fmt: skip
            if not rs:
                continue
            toks = sum(r["completion_tokens"] - 1 for r in rs)
            rows.append({
                "setup": label, "workload": wname, "lang": lang, "n": len(rs),
                "completion_tokens": sum(r["completion_tokens"] for r in rs),
                "decode_tokens_per_second": _sum_ratio(toks, sum(r["decode_s"] for r in rs)),
            })  # fmt: skip
    return rows


def decode_token_markdown(rows: Sequence[dict]) -> str:
    """``decode_token_rows`` as a Markdown table."""
    lines = [
        "| Setup | Workload | Language | n | Reply tokens | Decode tokens/s |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for r in rows:
        v = r["decode_tokens_per_second"]
        lines.append(
            f"| {r['setup']} | {r['workload']} | {r['lang']} | {r['n']} "
            f"| {r['completion_tokens']} | {'' if v is None else f'{v:.1f}'} |"
        )
    return "\n".join(lines) + "\n"


# the whole benchmark -----------------------------------------------------------------------------


def result_path(output_dir: Path, label: str, workload: str) -> Path:
    return output_dir / f"{label}__{workload}.json"


def bench_key(cfg, setup, w) -> dict:
    """What must match for a saved result to be reused."""
    s = setup.model_dump(mode="json")
    s.pop("label")
    s.pop("baseline")
    wd = w.model_dump(mode="json")
    if wd.get("order") == "file":
        wd.pop("order")  # the default, absent from results saved before the option existed
    shared = {k: getattr(cfg, k) for k in ("threads", "ctx_size", "warmup", "server_args")}
    return {"setup": s, "workload": wd, **shared,
            "llama_cpp_dir": str(cfg.llama_cpp_dir)}  # fmt: skip


def _saved(path: Path, key: dict, items_sha: str | None) -> dict | None:
    if not path.exists():
        return None
    res = json.loads(path.read_text(encoding="utf-8"))
    if res.get("bench_key") != key or (items_sha and res["items"].get("sha256") != items_sha):
        raise ValueError(f"{path} was measured with other settings or items; move it away")
    return res


@contextmanager
def llama_server(cfg, setup, label: str, log: Callable[[str], None]) -> Iterator[dict]:
    """llama-server for one setup, started for its workloads and stopped after them."""
    from zubaan.draft.speed import llama_server_spec_command
    from zubaan.export.gguf import find_llama_cpp
    from zubaan.tune.chat_check import running_server

    for f in (setup.gguf, setup.draft_gguf):
        if f is not None and not Path(f).exists():
            raise FileNotFoundError(f"{f} not found")
    tools = find_llama_cpp(cfg.llama_cpp_dir, cfg.llama_cpp_bin)
    port = int(cfg.server_url.rstrip("/").rsplit(":", 1)[-1])
    cmd = llama_server_spec_command(
        str(tools.tool("llama-server")), str(setup.gguf), label, port, cfg.ctx_size,
        cfg.threads, setup.spec_type,
        None if setup.draft_gguf is None else str(setup.draft_gguf), setup.draft_max,
        [*setup.extra_args, *cfg.server_args],
    )  # fmt: skip
    log_path = cfg.output_dir / f"{label}.server.log"
    log(f"starting: {' '.join(cmd[1:])}")
    with running_server(cmd, cfg.server_url, log_path):
        yield {"url": cfg.server_url, "runtime": "llama-server", "command": cmd[1:]}


def run_bench(
    cfg,
    log: Callable[[str], None] = print,
    serve: Callable = llama_server,
    stream: Stream = http_stream,
) -> dict:
    """Every setup on every workload (finished pairs kept), then the drift repeat; writes each
    result, ``bench_summary.json`` and ``bench_summary.md`` into ``cfg.output_dir``."""
    from zubaan.provenance import write_json

    shas = {}
    for w in cfg.workloads:
        if w.kind == "items":
            shas[w.name] = load_items(w.items)[1]["sha256"]
    plan = [(s, s.label, list(cfg.workloads)) for s in cfg.setups]
    if cfg.repeat_first:
        plan.append((cfg.setups[0], f"{cfg.setups[0].label}_repeat", cfg.workloads[:1]))
    results: dict[tuple[str, str], dict] = {}
    for i, (setup, label, workloads) in enumerate(plan, 1):
        todo = []
        for w in workloads:
            path = result_path(cfg.output_dir, label, w.name)
            res = _saved(path, bench_key(cfg, setup, w), shas.get(w.name))
            if res is None:
                todo.append(w)
            else:
                results[(label, w.name)] = res
        log(f"[{i}/{len(plan)}] {label}: {len(workloads) - len(todo)} kept, {len(todo)} to run")
        if not todo:
            continue
        with serve(cfg, setup, label, log) as server:
            for k, w in enumerate(todo):
                log(f"{label} / {w.name}")
                res = run_workload(cfg.server_url, label, w, cfg.warmup if k == 0 else 0, log,
                                   stream)  # fmt: skip
                res.update(label=label, server=server, bench_key=bench_key(cfg, setup, w))
                write_json(res, result_path(cfg.output_dir, label, w.name))
                results[(label, w.name)] = res
    summary = summarize_bench(results, cfg)
    write_json(summary, cfg.output_dir / "bench_summary.json")
    (cfg.output_dir / "bench_summary.md").write_text(
        bench_markdown(summary), encoding="utf-8", newline="\n"
    )
    return summary


# comparing ---------------------------------------------------------------------------------------


def paired_ttft_ratio(base: Sequence[dict], other: Sequence[dict], lang: str) -> float | None:
    """Sum of the baseline's TTFTs over the sum of the other's, on the prompts both answered:
    above 1 means the other setup starts replying sooner."""
    b = {r["prompt_id"]: r for r in base if r["lang"] == lang and r.get("ttft_s")}
    pairs = [(b[r["prompt_id"]], r) for r in other if r["prompt_id"] in b and r.get("ttft_s")]
    if not pairs:
        return None
    return sum(p[0]["ttft_s"] for p in pairs) / sum(p[1]["ttft_s"] for p in pairs)


def _compare(base: dict, other: dict, lang: str, n_boot: int) -> dict:
    try:
        sp = paired_speedup(base["records"], other["records"], lang, n_boot)
    except ValueError:
        return {}
    return {
        "speed_ratio": sp["speedup"],
        "speed_ratio_ci": [sp["ci_low"], sp["ci_high"]],
        "ttft_ratio": paired_ttft_ratio(base["records"], other["records"], lang),
    }


def summarize_bench(results: dict[tuple[str, str], dict], cfg) -> dict:
    """``summarize_results`` with the setups, workloads and comparisons of a ``BenchConfig``."""
    return summarize_results(
        results,
        [s.label for s in cfg.setups],
        [w.name for w in cfg.workloads],
        {s.label: s.baseline for s in cfg.setups},
        dict(cfg.references),
        cfg.n_boot,
    )


def summarize_results(
    results: dict[tuple[str, str], dict],
    setups: Sequence[str],
    workloads: Sequence[str],
    baseline_of: dict[str, str | None],
    references: dict[str, str],
    n_boot: int = 2000,
) -> dict:
    """Rows per setup, workload and language, with comparisons to the setup's baseline (the
    same model without a drafter) and to its reference (another model), and the drift of the
    first setup's first workload if ``<first>_repeat`` was run."""
    rows = []
    for (label, wname), res in results.items():
        if label.endswith("_repeat"):
            continue
        greedy = res["workload"]["temperature"] == 0
        for lang in LANGS:
            g = res["summary"].get(lang)
            if not g:
                continue
            row = {
                "setup": label,
                "workload": wname,
                "lang": lang,
                **{
                    k: g.get(k)
                    for k in (
                        "n",
                        "words_per_second",
                        "decode_words_per_second",
                        "ttft_median_s",
                        "reading_words_per_second",
                        "prompt_tokens_per_word",
                        "hit_limit",
                        "draft_accept_share",
                    )
                },  # fmt: skip
                "throughput_words_per_second": res["summary"]["all"].get(
                    "throughput_words_per_second"
                ),
            }
            base = results.get((baseline_of.get(label) or "", wname))
            if base:
                c = _compare(base, res, lang, n_boot)
                row.update({f"vs_baseline_{k}": v for k, v in c.items()})
                if greedy:
                    same = compare_outputs(
                        [r for r in base["records"] if r["lang"] == lang],
                        [r for r in res["records"] if r["lang"] == lang],
                    )
                    row["identical"] = f"{same['identical']}/{same['n']}"
            ref = results.get((references.get(label, ""), wname))
            if ref:
                c = _compare(ref, res, lang, n_boot)
                row.update({f"vs_reference_{k}": v for k, v in c.items()})
            rows.append(row)
    drift = None
    first = setups[0]
    for w in workloads[:1]:
        a, b = results.get((first, w)), results.get((f"{first}_repeat", w))
        if a and b:
            same = compare_outputs(a["records"], b["records"])
            drift = {"workload": w, "same_replies": same}
            for lang in LANGS:
                x = (a["summary"].get(lang) or {}).get("words_per_second")
                y = (b["summary"].get(lang) or {}).get("words_per_second")
                drift[lang] = y / x if x and y else None
    return {
        "setups": list(setups),
        "workloads": list(workloads),
        "baseline_of": dict(baseline_of),
        "references": dict(references),
        "rows": rows,
        "drift": drift,
    }


def bench_markdown(summary: dict) -> str:
    """The benchmark summary as one Markdown table per workload."""

    def f(x, d=2):
        return "" if x is None else f"{x:.{d}f}"

    def ci(r, prefix):
        v = r.get(f"{prefix}_speed_ratio")
        if v is None:
            return ""
        lo, hi = r[f"{prefix}_speed_ratio_ci"]
        return f"{v:.3f} [{lo:.3f}, {hi:.3f}]"

    out = []
    for w in summary["workloads"]:
        out += [
            f"### {w}",
            "",
            "| Setup | Language | n | Words/s | Decode words/s | TTFT median s | Reading words/s "
            "| Prompt tokens/word | vs baseline [95% CI] | vs reference [95% CI] "
            "| TTFT ratio vs reference | Identical | Hit limit |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- "
            "| ---: | ---: | ---: |",
        ]
        for r in summary["rows"]:
            if r["workload"] != w:
                continue
            out.append(
                f"| {r['setup']} | {r['lang']} | {r['n']} | {f(r['words_per_second'])} "
                f"| {f(r['decode_words_per_second'])} | {f(r['ttft_median_s'])} "
                f"| {f(r['reading_words_per_second'], 1)} | {f(r['prompt_tokens_per_word'])} "
                f"| {ci(r, 'vs_baseline')} | {ci(r, 'vs_reference')} "
                f"| {f(r.get('vs_reference_ttft_ratio'))} | {r.get('identical') or ''} "
                f"| {r['hit_limit'] or 0} |"
            )
        out.append("")
    d = summary.get("drift")
    if d:
        s = d["same_replies"]
        out.append(
            f"Drift ({d['workload']}): the first setup run again at the end gave {f(d['urd'], 3)} "
            f"(Urdu) and {f(d['eng'], 3)} (English) times its first words per second; "
            f"{s['identical']} of {s['n']} replies identical.\n"
        )
    out.append(
        "Words per second include the prompt's prefill. vs baseline: the same model without a "
        "drafter; vs reference: another model (see the config), on the same prompts. A TTFT "
        "ratio above 1 means the setup starts replying sooner than its reference.\n"
    )
    return "\n".join(out)


def throughput_rows(results: dict[tuple[str, str], dict]) -> list[dict]:
    """One row per setup and workload over all languages: requests in flight, wall seconds,
    throughput (all reply words / wall seconds), median TTFT, and the median GPU SM clock of
    the run if a ``gpu_window`` was recorded."""
    rows = []
    for (label, wname), res in results.items():
        a = res["summary"]["all"]
        clock = ((res.get("gpu_window") or {}).get("clocks_sm") or {}).get("median")
        rows.append(
            {
                "setup": label,
                "workload": wname,
                "concurrency": res["workload"]["concurrency"],
                "n": a["n"],
                "wall_s": a.get("wall_s"),
                "throughput_words_per_second": a.get("throughput_words_per_second"),
                "words_per_second": a.get("words_per_second"),
                "ttft_median_s": a.get("ttft_median_s"),
                "clocks_sm_median": clock,
            }
        )
    return rows


def throughput_markdown(rows: Sequence[dict]) -> str:
    """``throughput_rows`` as a Markdown table."""

    def f(x, d=2):
        return "" if x is None else f"{x:.{d}f}"

    lines = [
        "| Setup | Workload | In flight | Requests | Wall s | Throughput words/s "
        "| Per-request words/s | TTFT median s | SM clock MHz |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['setup']} | {r['workload']} | {r['concurrency']} | {r['n']} "
            f"| {f(r['wall_s'], 1)} | {f(r['throughput_words_per_second'], 1)} "
            f"| {f(r['words_per_second'])} | {f(r['ttft_median_s'])} "
            f"| {f(r['clocks_sm_median'], 0)} |"
        )
    return "\n".join(lines) + "\n"
