"""Report: the Stage 6 benchmark, the stock Qwen3-1.7B against the Stage 4 model, end to end.

Every measured number is read from saved results: ``zubaan bench run``'s ``bench_summary.json``
and per-run files (laptop CPU, llama-server), ``zubaan bench quality``'s ``quality.json``, and
notebook 23's ``bench_vllm_summary.json`` with its ``<setup>__<workload>.json`` files (vLLM on a
T4). The setup descriptions and the reading are prose; the numbers in them are computed here.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from zubaan.bench.runner import LANGS, decode_token_rows

LANG_NAMES = {"urd": "Urdu", "eng": "English"}
NAMES = {
    "stock_q8": "stock Q8_0",
    "stock_q8_ngram": "stock Q8_0 + n-gram",
    "stage4_q8": "Stage 4 Q8_0",
    "stage4_q8_ngram": "Stage 4 Q8_0 + n-gram",
    "stock_q4": "stock Q4_K_M",
    "stage4_q4": "Stage 4 Q4_K_M",
    "stage4_q4_ngram": "Stage 4 Q4_K_M + n-gram",
    "stock": "stock (float16)",
    "stage4": "Stage 4 (float16)",
}
WORKLOAD_TEXT = {
    "chat_greedy": "58 chat-check prompts (39 Urdu, 19 English), greedy, at most 256 tokens",
    "chat_sampled": "15 Urdu and 15 English chat prompts, Qwen3's non-thinking sampling "
    "(temperature 0.7, top-p 0.8, top-k 20) with a fixed seed per request, at most 512 tokens",
    "summarize": "20 Belebele passages in Urdu and the same 20 in English, each with a request to "
    "summarize it in two or three sentences, greedy, at most 192 tokens",
}
# A gap above this between two runs of the same tokenizer and architecture is called drift.
DRIFT_TOLERANCE = 0.05


def name(label: str) -> str:
    """The reader's name of a setup label (the label itself if it has none)."""
    return NAMES.get(label, label)


def _f(x: float | None, d: int = 2) -> str:
    return "" if x is None else f"{x:.{d}f}"


def _ci(r: dict, prefix: str) -> str:
    v = r.get(f"{prefix}_speed_ratio")
    if v is None:
        return ""
    lo, hi = r[f"{prefix}_speed_ratio_ci"]
    return f"{v:.2f}x [{lo:.2f}, {hi:.2f}]"


def _rows(summary: dict) -> dict[tuple[str, str, str], dict]:
    return {(r["setup"], r["workload"], r["lang"]): r for r in summary["rows"]}


def _load_runs(folder: Path, setups: Sequence[str], workloads: Sequence[str]) -> dict:
    runs = {}
    for s in setups:
        for w in workloads:
            p = folder / f"{s}__{w}.json"
            if p.exists():
                runs[(s, w)] = json.loads(p.read_text(encoding="utf-8"))
    return runs


def load_benchmark(
    bench_dir: Path, quality: Path | None = None, vllm_dir: Path | None = None
) -> dict:
    """The laptop summary and runs, and, if present, the quality table and the vLLM results."""
    path = bench_dir / "bench_summary.json"
    if not path.exists():
        raise ValueError(f"{path} not found: run zubaan bench run first")
    laptop = json.loads(path.read_text(encoding="utf-8"))
    data = {
        "laptop": laptop,
        "laptop_runs": _load_runs(bench_dir, laptop["setups"], laptop["workloads"]),
        "quality": None,
        "vllm": None,
    }
    if quality is not None and quality.exists():
        data["quality"] = json.loads(quality.read_text(encoding="utf-8"))
    if vllm_dir is not None and (vllm_dir / "bench_vllm_summary.json").exists():
        v = json.loads((vllm_dir / "bench_vllm_summary.json").read_text(encoding="utf-8"))
        data["vllm"] = {"summary": v, "runs": _load_runs(vllm_dir, v["setups"], v["workloads"])}
    return data


def reply_tokens_per_word(records: Sequence[dict], lang: str) -> float | None:
    """Reply tokens over reply words for one language: completion tokens summed / words summed.
    The ratio of two models' values is the speedup they would show at the same token rate."""
    rs = [r for r in records if r["lang"] == lang and r.get("completion_tokens") is not None]
    words = sum(r["words"] for r in rs)
    return sum(r["completion_tokens"] for r in rs) / words if words else None


def reference_pairs(summary: dict) -> list[tuple[str, str]]:
    """(Stage 4 setup, its stock reference) in the summary's setup order."""
    refs = summary.get("references") or {}
    return [(s, refs[s]) for s in summary["setups"] if s in refs]


# laptop ------------------------------------------------------------------------------------------


def _speed_table(summary: dict) -> str:
    rows = _rows(summary)
    head = "| Setup | " + " | ".join(
        f"{w} {LANG_NAMES[lang]}" for w in summary["workloads"] for lang in LANGS
    )
    lines = [head + " |", "| --- |" + " ---: |" * (2 * len(summary["workloads"]))]
    for s in summary["setups"]:
        cells = [_f((rows.get((s, w, lang)) or {}).get("words_per_second"))
                 for w in summary["workloads"] for lang in LANGS]  # fmt: skip
        lines.append(f"| {name(s)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _reference_table(summary: dict) -> str:
    rows = _rows(summary)
    lines = [
        "| Stage 4 setup | against | Workload | Urdu [95% CI] | English [95% CI] |",
        "| --- | --- | --- | --- | --- |",
    ]
    for s, ref in reference_pairs(summary):
        for w in summary["workloads"]:
            u, e = rows.get((s, w, "urd")), rows.get((s, w, "eng"))
            if u and e:
                lines.append(f"| {name(s)} | {name(ref)} | {w} | **{_ci(u, 'vs_reference')}** "
                             f"| {_ci(e, 'vs_reference')} |")  # fmt: skip
    return "\n".join(lines)


def _prompt_table(summary: dict, workload: str = "summarize") -> str:
    rows = _rows(summary)
    lines = [
        "| Setup | Language | Prompt tokens per word | Time to first token, median s "
        "| Reading speed, prompt words/s |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for s in summary["setups"]:
        if s.endswith("_ngram"):
            continue
        for lang in LANGS:
            r = rows.get((s, workload, lang))
            if r:
                lines.append(
                    f"| {name(s)} | {LANG_NAMES[lang]} | {_f(r['prompt_tokens_per_word'])} "
                    f"| {_f(r['ttft_median_s'])} | {_f(r['reading_words_per_second'], 1)} |"
                )
    return "\n".join(lines)


def _ngram_table(summary: dict) -> str:
    rows = _rows(summary)
    lines = [
        "| Setup | Workload | Urdu vs no drafter [95% CI] | English vs no drafter [95% CI] "
        "| Identical replies |",
        "| --- | --- | --- | --- | ---: |",
    ]
    for s in summary["setups"]:
        if not summary["baseline_of"].get(s):
            continue
        for w in summary["workloads"]:
            u, e = rows.get((s, w, "urd")), rows.get((s, w, "eng"))
            if u and e:
                same = " + ".join(x for x in (u.get("identical"), e.get("identical")) if x)
                lines.append(f"| {name(s)} | {w} | {_ci(u, 'vs_baseline')} "
                             f"| {_ci(e, 'vs_baseline')} | {same} |")  # fmt: skip
    return "\n".join(lines)


def _range(values: Sequence[float]) -> str:
    lo, hi = min(values), max(values)
    return f"{lo:.2f}x" if abs(hi - lo) < 0.005 else f"{lo:.2f}x to {hi:.2f}x"


def laptop_summary(summary: dict) -> list[str]:
    """Headline bullets from the laptop run."""
    rows = _rows(summary)
    pairs = reference_pairs(summary)
    plain = [(s, r) for s, r in pairs if not s.endswith("_ngram")]
    out = []
    urd = [rows[(s, w, "urd")]["vs_reference_speed_ratio"] for s, _ in plain
           for w in summary["workloads"] if (s, w, "urd") in rows]  # fmt: skip
    eng_sum = [rows[(s, "summarize", "eng")]["vs_reference_speed_ratio"] for s, _ in plain
               if (s, "summarize", "eng") in rows]  # fmt: skip
    if urd:
        out.append(
            f"- **The Stage 4 model writes Urdu {_range(urd)} as fast as the stock Qwen3-1.7B** "
            "at the same quantization (words per second, prompt included, laptop CPU), over "
            "every workload."
        )
    if eng_sum:
        out.append(
            f"- **English is unchanged:** {_range(eng_sum)} on summarization, where both models "
            "write about the same replies. The chat ratios for English (in the table) compare "
            "different reply texts."
        )
    s4 = rows.get(("stage4_q4", "summarize", "urd"))
    st = rows.get(("stock_q4", "summarize", "urd"))
    if s4 and st:
        out.append(
            f"- **Prompts cost less:** an Urdu passage takes {st['prompt_tokens_per_word']:.2f} "
            f"tokens per word on the stock tokenizer and {s4['prompt_tokens_per_word']:.2f} on "
            f"the extended one, so the first word of a summary comes after "
            f"{s4['ttft_median_s']:.2f} s instead of {st['ttft_median_s']:.2f} s (Q4_K_M, median)."
        )
    fast = max(
        ((s, r["words_per_second"]) for (s, w, lang), r in rows.items()
         if w == "chat_greedy" and lang == "urd"), key=lambda x: x[1], default=None,
    )  # fmt: skip
    stock_eng = rows.get(("stock_q4", "chat_greedy", "eng"))
    s4_urd = rows.get(("stage4_q4", "chat_greedy", "urd"))
    if fast and stock_eng and s4_urd:
        out.append(
            f"- **Fastest Urdu setup:** {name(fast[0])}, {fast[1]:.2f} words per second on greedy "
            "chat. Without a drafter, Stage 4 Q4_K_M answers Urdu at "
            f"{s4_urd['words_per_second']:.2f} words per second, about the speed the stock "
            f"model answers English ({stock_eng['words_per_second']:.2f})."
        )
    return out


def loop_note(summary: dict) -> str:
    """How often the stock and Stage 4 models hit the reply limit in Urdu (mostly loops)."""
    rows = _rows(summary)
    parts = []
    for s, ref in reference_pairs(summary):
        if s.endswith("_ngram"):
            continue
        a, b = rows.get((ref, "chat_greedy", "urd")), rows.get((s, "chat_greedy", "urd"))
        if a and b:
            parts.append(f"{name(ref)} {a['hit_limit']} of {a['n']}, {name(s)} {b['hit_limit']} "
                         f"of {b['n']}")  # fmt: skip
    if not parts:
        return ""
    return (
        "- **The stock model loops in Urdu.** Urdu greedy chat replies stopped at the token limit: "
        + "; ".join(parts)
        + ". Most of those are the same phrase repeated, so the two models are timed on different"
        " texts. Words per second stays fair across tokenizers, but a loop is not a useful reply."
    )


def drift_note(summary: dict) -> str:
    d = summary.get("drift")
    if not d:
        return ""
    s = d["same_replies"]
    return (
        f"- **Drift:** the first setup's first workload ({d['workload']}), run again at the end, "
        f"gave {d['urd']:.2f} (Urdu) and {d['eng']:.2f} (English) times its first words per "
        f"second, with {s['identical']} of {s['n']} replies identical. Pairs that are compared "
        "ran close together where possible; the Stage 4 against stock ratios are far larger than "
        "this drift."
    )


def _machine(runs: dict, cpu: str) -> str:
    """The CPU (named by the caller: the saved results only carry the CPU family), the operating
    system, the threads and the runtime, from the first saved run."""
    for res in runs.values():
        run, server = res.get("run") or {}, res.get("server") or {}
        cmd = server.get("command") or []
        threads = cmd[cmd.index("-t") + 1] if "-t" in cmd else "?"
        system = str(run.get("platform", "?")).split("-")[0]
        return f"{cpu}, {system}, {threads} threads, {server.get('runtime', '?')}"
    return cpu


# vLLM --------------------------------------------------------------------------------------------


def vllm_rows(vllm: dict) -> list[dict]:
    """Per workload and language: Stage 4 against stock in words per second (with its interval),
    decode tokens per second of each model, and the ratio at equal token rate (the stock
    model's reply tokens per word over Stage 4's)."""
    summary, runs = vllm["summary"], vllm["runs"]
    rows = _rows(summary)
    rates = {(r["setup"], r["workload"], r["lang"]): r["decode_tokens_per_second"]
             for r in decode_token_rows(runs)}  # fmt: skip
    out = []
    for s, ref in reference_pairs(summary):
        for w in summary["workloads"]:
            for lang in LANGS:
                row = rows.get((s, w, lang))
                a, b = runs.get((ref, w)), runs.get((s, w))
                if not row or not a or not b:
                    continue
                ta = reply_tokens_per_word(a["records"], lang)
                tb = reply_tokens_per_word(b["records"], lang)
                out.append({
                    "workload": w, "lang": lang, "setup": s, "reference": ref,
                    "concurrency": b["workload"].get("concurrency"),
                    "speed_ratio": row.get("vs_reference_speed_ratio"),
                    "speed_ratio_ci": row.get("vs_reference_speed_ratio_ci"),
                    "rate_reference": rates.get((ref, w, lang)),
                    "rate_setup": rates.get((s, w, lang)),
                    "equal_rate_ratio": ta / tb if ta and tb else None,
                })  # fmt: skip
    return out


def english_rate_gap(rows: Sequence[dict]) -> float | None:
    """The largest relative gap between the two models' English decode tokens per second. The
    same tokenizer and architecture should decode English at the same rate."""
    gaps = [abs(r["rate_setup"] / r["rate_reference"] - 1) for r in rows
            if r["lang"] == "eng" and r["rate_setup"] and r["rate_reference"]]  # fmt: skip
    return max(gaps) if gaps else None


def _vllm_table(rows: Sequence[dict]) -> str:
    lines = [
        "| Workload | In flight | Language | Stage 4 / stock, words/s [95% CI] "
        "| Decode tokens/s, stock | Decode tokens/s, Stage 4 | At equal token rate |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: |",
    ]
    for r in rows:
        ci = ""
        if r["speed_ratio"] is not None:
            lo, hi = r["speed_ratio_ci"]
            ci = f"{r['speed_ratio']:.2f}x [{lo:.2f}, {hi:.2f}]"
        eq = "" if r["equal_rate_ratio"] is None else f"{r['equal_rate_ratio']:.2f}x"
        lines.append(
            f"| {r['workload']} | {r['concurrency']} | {LANG_NAMES[r['lang']]} | {ci} "
            f"| {_f(r['rate_reference'], 1)} | {_f(r['rate_setup'], 1)} | {eq} |"
        )
    return "\n".join(lines)


def _throughput_table(summary: dict) -> str:
    lines = [
        "| Setup | Workload | In flight | Throughput, words/s | SM clock, MHz (median) |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for r in summary.get("throughput") or []:
        lines.append(f"| {name(r['setup'])} | {r['workload']} | {r['concurrency']} "
                     f"| {_f(r['throughput_words_per_second'], 1)} "
                     f"| {_f(r['clocks_sm_median'], 0)} |")  # fmt: skip
    return "\n".join(lines)


def vllm_section(vllm: dict) -> str:
    """The vLLM section, with the drift check deciding what is claimed."""
    summary = vllm["summary"]
    rows = vllm_rows(vllm)
    gap = english_rate_gap(rows)
    paired = summary.get("mode") == "paired"
    cache_off = "--no-enable-prefix-caching" in (summary.get("server_args") or [])
    urd_c1 = [r for r in rows if r["lang"] == "urd" and r["concurrency"] == 1]
    in_flight = ", ".join(map(str, summary.get("concurrency", [])))
    out = [
        "## Several requests at once: vLLM on a T4",
        "",
        f"vLLM {summary.get('vllm', '?')} on one {summary.get('gpu', 'GPU')} (Kaggle), float16, "
        f"no drafter, the chat and summarization prompts at {in_flight}"
        " requests in flight, greedy, thinking off. "
        + (
            "Both models were served at once and ran each workload back to back, in alternating "
            "order, after a heat soak."
            if paired
            else "The two models were served one after the other."
        )
        + (
            " Prefix caching was off."
            if cache_off
            else " Prefix caching was on (vLLM's default), so later runs reused earlier prompts' "
            "prefill; time to first token from this run is not reported."
        ),
        "",
        _vllm_table(rows),
        "",
        "*At equal token rate:* the stock model's reply tokens per word over the Stage 4 "
        "model's, the speedup the two would show if both decoded tokens equally fast. It does "
        "not depend on the GPU's clock.",
        "",
    ]
    if gap is not None and gap > DRIFT_TOLERANCE:
        out.append(
            f"**Drift check failed.** The two models share the English tokenizer and the "
            f"architecture, yet their English decode rates differ by up to {100 * gap:.0f}%. The "
            "T4 runs at its power cap and slows as it heats, and the run that wrote more tokens "
            "ran hotter. The words-per-second ratios above include that drift, so the English "
            "ratios are not a speedup, and the Urdu ratio is claimed only where both models "
            "decoded at the same rate"
            + (
                f" (Urdu chat at one request in flight: {urd_c1[0]['rate_reference']:.1f} and "
                f"{urd_c1[0]['rate_setup']:.1f} tokens per second, "
                f"{urd_c1[0]['speed_ratio']:.2f}x against {urd_c1[0]['equal_rate_ratio']:.2f}x at "
                "equal token rate)."
                if urd_c1 and urd_c1[0]["workload"].startswith("chat")
                else "."
            )
            + " The column at equal token rate is the drift-free number."
        )
    elif gap is not None:
        out.append(
            f"**Drift check passed:** the English decode rates of the two models differ by at "
            f"most {100 * gap:.0f}%, so the ratios compare the models, not the GPU's state."
        )
    out += ["", "Throughput over each batch (all reply words / wall seconds), both languages:",
            "", _throughput_table(summary), "",
            "The clock differs between concurrencies, so compare the two models at the same "
            "concurrency and do not read scaling from one concurrency to the next."]  # fmt: skip
    return "\n".join(out)


# the report --------------------------------------------------------------------------------------


def build_benchmark_markdown(
    data: dict, chart: str | None = "speed.png", cpu: str = "Intel Core i5-8400H laptop"
) -> str:
    summary = data["laptop"]
    runs = data["laptop_runs"]
    out = [
        "# Benchmark: the stock Qwen3-1.7B against the Stage 4 model",
        "",
        "Stage 6 of zubaan puts the stock Qwen3-1.7B and the Stage 4 model (Urdu tokens, "
        "continued pretraining, chat repair) side by side, on the same hardware and the same "
        "prompts, with quality next to speed. Built by `zubaan report bench` from saved results.",
        "",
        "## Summary",
        "",
        *laptop_summary(summary),
    ]
    if data["quality"]:
        q = {(r["model"], r["precision"]): r for r in data["quality"]["rows"]}
        a, b = q.get(("stock Qwen3-1.7B", "float")), q.get(("Stage 4", "float"))
        if a and b:
            out.append(
                f"- **Quality next to speed:** Urdu bits per character on FLORES falls from "
                f"{a['bpc_urdu_flores']:.3f} (stock) to {b['bpc_urdu_flores']:.3f} (Stage 4; lower"
                f" is better). Belebele Urdu is {a['belebele_urd']:.3f} and "
                f"{b['belebele_urd']:.3f}, with overlapping intervals: no detectable change in "
                "reading comprehension."
            )
    out += [
        "",
        "## How it was measured",
        "",
        f"- **Machine:** {_machine(runs, cpu)} (llama.cpp b12477), one request at a time, thinking "
        "off, `--cache-ram 0` so every request pays its own prefill.",
        "- **Models:** the stock model at Q8_0 (Qwen's file) and Q4_K_M (quantized here with "
        "the same Urdu importance matrix as the Stage 4 model, since Qwen publishes no Q4_K_M), "
        "and the Stage 4 model at both, each alone and with n-gram drafting.",
        "- **Workloads:**",
        *[f"  - `{w}`: {WORKLOAD_TEXT.get(w, w)}." for w in summary["workloads"]],
        "- **Words per second** = reply words / request seconds, prompt included; words and not "
        "tokens, because the two tokenizers cut Urdu differently. Comparisons pair the prompts "
        "and give a 95% bootstrap interval.",
        "",
        "## Speed on a laptop CPU",
        "",
    ]
    if chart:
        out += [f"![Urdu and English words per second by setup]({chart})", ""]
    out += [
        "Words per second, prompt included:",
        "",
        _speed_table(summary),
        "",
        "### Stage 4 against stock, same quantization",
        "",
        _reference_table(summary),
        "",
        "### The prompt: summarization",
        "",
        "The same passages in both languages, so the time to first token shows what each "
        "tokenizer costs on the prompt.",
        "",
        _prompt_table(summary),
        "",
        "### n-gram drafting",
        "",
        "Against the same model without a drafter. Identical replies: with greedy decoding the "
        "drafter should not change the text.",
        "",
        _ngram_table(summary),
        "",
        "n-gram drafting pays with greedy decoding; with sampling it gives about nothing. At "
        "Q4_K_M the replies change from llama.cpp's kernel batch variance (found in Stage 5), "
        "not from the drafter.",
        "",
    ]
    if data["quality"]:
        from zubaan.bench.quality_table import quality_markdown

        out += ["## Quality next to speed", "", quality_markdown(data["quality"]).rstrip(), ""]
    if data["vllm"]:
        out += [vllm_section(data["vllm"]), ""]
    out += ["## Limitations", ""]
    out += [x for x in (loop_note(summary), drift_note(summary)) if x]
    out += [
        "- **One laptop, one GPU type.** The CPU numbers are from one Intel i5-8400H; the GPU "
        "numbers from one Kaggle T4 at its power cap. Other hardware will give other speeds; the "
        "ratios should carry over better than the absolute numbers.",
        "- **The Urdu summarization instruction was written by Claude,** not a native speaker, "
        "and the replies were read by Claude, not by an Urdu speaker.",
        "- **Speed is not correctness.** Stage 4's Urdu replies are better than the stock "
        "model's but often wrong on facts (Stage 4 report).",
        "",
    ]
    return "\n".join(out)


def build_benchmark_report(
    bench_dir: Path, out_dir: Path, quality: Path | None = None, vllm_dir: Path | None = None
) -> Path:
    """Write ``index.md`` and the speed chart into ``out_dir``."""
    from zubaan.report.charts import drafting_speed_chart

    data = load_benchmark(bench_dir, quality, vllm_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [r for r in data["laptop"]["rows"] if r["workload"] == "chat_greedy"]
    chart = None
    if rows:
        drafting_speed_chart(
            rows, data["laptop"]["setups"], NAMES, out_dir / "speed.png",
            title="Greedy chat on a laptop CPU, by setup",
        )  # fmt: skip
        chart = "speed.png"
    path = out_dir / "index.md"
    path.write_text(build_benchmark_markdown(data, chart), encoding="utf-8", newline="\n")
    return path
