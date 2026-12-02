"""Report section: stage 5, drafters for the Urdu model (speculative decoding).

Every measured number comes from saved results: ``zubaan draft evaluate``'s
``draft_evaluate.json`` (the five success checks, with notebook 21's acceptance chain), the laptop
suite (``suite_summary.json`` and each setup's result file, for the loop split and the lossless
diagnostic), notebook 22's ``vllm_summary.json`` with its ``speed_<setup>.json`` files (for words
per target pass), and the optional Q4_K_M diagnostic suite. The training recipe and the serving
commands are prose.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from zubaan.draft.speed import compare_outputs, words_per_pass
from zubaan.draft.suite import loop_split

CHECKS = ("lossless", "vocabulary", "distillation", "speedup", "urdu_gap")
LANGS = (("urd", "Urdu"), ("eng", "English"))
NAMES = {
    "stage4_none": "Stage 4, no drafter",
    "stage4_cpt": "Stage 4 + continued-pretraining drafter",
    "stage4_distilled": "Stage 4 + distilled drafter",
    "stage4_distilled_k5": "Stage 4 + distilled drafter, k 5",
    "stage4_ngram": "Stage 4 + n-gram",
    "stock_none": "stock Qwen3-1.7B, no drafter",
    "stock_draft": "stock Qwen3-1.7B + Qwen3-0.6B",
    "stage4_q4_none": "Stage 4 Q4_K_M, no drafter",
    "stage4_q4_distilled": "Stage 4 Q4_K_M + distilled Q4_K_M",
    "q4_norepack_none": "Stage 4 Q4_K_M, no drafter, `--no-repack`",
    "q4_norepack_distilled": "Stage 4 Q4_K_M + distilled Q4_K_M, `--no-repack`",
    "q4_ngram": "Stage 4 Q4_K_M + n-gram",
}


def setup_name(label: str) -> str:
    """The reader's name of a setup label (the label itself if it has none)."""
    return NAMES.get(label, label)


def _f(x: float | None, d: int = 2) -> str:
    return "" if x is None else f"{x:.{d}f}"


def _ci(point: float, lo: float, hi: float) -> str:
    return f"{point:.3f} [{lo:.3f}, {hi:.3f}]"


def _rows(summary: dict) -> dict[tuple[str, str], dict]:
    return {(r["setup"], r["lang"]): r for r in summary["rows"]}


def _identical(rows: dict, label: str) -> tuple[int, int] | None:
    parts = [rows.get((label, lang), {}).get("identical") for lang, _ in LANGS]
    if any(p is None for p in parts):
        return None
    pairs = [tuple(int(x) for x in str(p).split("/")) for p in parts]
    return sum(p[0] for p in pairs), sum(p[1] for p in pairs)


def check_draft_results(evaluate: dict, suite: dict) -> None:
    """Raise if the results lack what the section reports."""
    missing = [k for k in CHECKS if k not in evaluate]
    if missing:
        raise ValueError(f"the draft evaluate results have no {missing}")
    if not suite.get("rows") or not suite.get("setups"):
        raise ValueError("the draft suite summary has no setups or rows")


def load_draft_results(
    evaluate: Path, suite: Path, vllm: Path | None = None, q4: Path | None = None
) -> dict | None:
    """The stage 5 results for the report, or None if the checks or the suite are missing.

    Each summary's per-setup result files are read from the summary's own folder: the suite's
    ``<setup>.json`` and notebook 22's ``speed_<setup>.json``.
    """

    def load(p: Path | None):
        return json.loads(p.read_text(encoding="utf-8")) if p and p.exists() else None

    ev, su = load(evaluate), load(suite)
    if ev is None or su is None:
        return None
    out = {"evaluate": ev, "suite": su, "suite_records": {}}
    for label in su["setups"]:
        res = load(suite.parent / f"{label}.json")
        if res:
            out["suite_records"][label] = res["records"]
    vl = load(vllm)
    if vl:
        out["vllm"] = vl
        labels = sorted({r["setup"] for r in vl["rows"]})
        runs = {k: load(vllm.parent / f"speed_{k}.json") for k in labels}
        out["vllm_runs"] = {k: v for k, v in runs.items() if v}
    qd = load(q4)
    if qd:
        out["q4"] = qd
        out["q4_records"] = {}
        for label in qd["setups"]:
            res = load(q4.parent / f"{label}.json")
            if res:
                out["q4_records"][label] = res["records"]
    return out


def drafting_summary(evaluate: dict) -> str:
    """One summary bullet: the best CPU speedup, the Urdu gap, and the distilled drafter."""
    sp, gap = evaluate["speedup"], evaluate["urdu_gap"]
    best = sp["speedups"][sp["best"]]
    st, b5 = gap["stock"], gap["best_stage5"]
    dist = sp["speedups"].get("stage4_distilled")
    alpha = evaluate["distillation"]["thinking"]["off"]
    text = (
        f"- Stage 5 built drafters that share the extended vocabulary. On a laptop CPU the "
        f"fastest, {setup_name(sp['best'])}, makes Urdu {_ci(*best)} times as fast as the same "
        f"model alone. Urdu runs at {b5['urd']:.2f} words per second against {st['urd']:.2f} for "
        f"the stock pair ({gap['urdu_speed_vs_stock']:.1f}x), and Urdu words per second divided "
        f"by English goes from {st['ratio']:.2f} to {b5['ratio']:.2f}."
    )
    if dist:
        text += (
            f" Distillation raised the 0.6B drafter's Urdu acceptance from "
            f"{alpha['untrained']['alpha']:.2f} (untrained) to {alpha['distilled']['alpha']:.2f}, "
            f"but on the CPU it gives {_ci(*dist)}: the drafter is too large next to a 1.7B target."
        )
    return text


def _acceptance_table(evaluate: dict) -> str:
    lines = [
        "| Drafter | Thinking off | Thinking on |",
        "| --- | --- | --- |",
    ]
    modes = evaluate["distillation"]["thinking"]
    names = {
        "untrained": "Qwen3-0.6B extended, untrained",
        "cpt": "after continued pretraining",
        "distilled": "after distillation",
    }
    for key, name in names.items():
        cells = [_ci(modes[m][key]["alpha"], *modes[m][key]["ci"]) for m in ("off", "on")]
        lines.append(f"| {name} | {cells[0]} | {cells[1]} |")
    return "\n".join(lines)


def _laptop_table(suite: dict) -> str:
    rows = _rows(suite)
    lines = [
        "| Setup | Urdu words/s | English words/s | Urdu speedup [95% CI] "
        "| English speedup [95% CI] | Replies unchanged |",
        "| --- | ---: | ---: | --- | --- | ---: |",
    ]
    for label in suite["setups"]:
        u, e = rows.get((label, "urd")), rows.get((label, "eng"))
        if not u or not e:
            continue
        sp = [
            _ci(r["speedup"], *r["speedup_ci"]) if r.get("speedup") is not None else ""
            for r in (u, e)
        ]
        same = _identical(rows, label)
        lines.append(
            f"| {setup_name(label)} | {u['words_per_second']:.2f} | {e['words_per_second']:.2f} "
            f"| {sp[0]} | {sp[1]} | {'' if same is None else f'{same[0]}/{same[1]}'} |"
        )
    return "\n".join(lines)


def loop_rows(suite: dict, records: dict[str, list], lang: str = "urd") -> list[dict]:
    """The Urdu speedup of every drafter setup, split by whether the baseline reply loops."""
    out = []
    for label, base in suite["baseline_of"].items():
        if not base or label not in records or base not in records:
            continue
        split = loop_split(records[base], records[label], lang)
        out.append({"setup": label, **split})
    return out


def _loop_table(rows: Sequence[dict]) -> str:
    lines = ["| Setup | No loop | Loop or limit |", "| --- | --- | --- |"]
    for r in rows:
        cells = [
            ""
            if r[p] is None
            else f"{_ci(r[p]['speedup'], r[p]['ci_low'], r[p]['ci_high'])}, n {r[p]['n']}"
            for p in ("no_loop", "loop_or_limit")
        ]
        lines.append(f"| {setup_name(r['setup'])} | {cells[0]} | {cells[1]} |")
    return "\n".join(lines)


def vllm_rows(vllm: dict, runs: dict[str, dict]) -> list[dict]:
    """Per setup: tokens per pass, words per target pass, replies unchanged, SM clock."""
    rows = _rows(vllm)
    out = []
    for label in dict.fromkeys(r["setup"] for r in vllm["rows"]):
        if label not in runs:
            continue
        u = rows[(label, "urd")]
        out.append(
            {
                "setup": label,
                "tokens_per_pass": u.get("tokens_per_pass"),
                "words_per_pass": {lang: words_per_pass(runs[label], lang) for lang, _ in LANGS},
                "identical": _identical(rows, label),
                "clock": u.get("clocks_sm_median"),
            }
        )
    return out


def _vllm_table(rows: Sequence[dict]) -> str:
    lines = [
        "| Setup | Urdu tokens per pass | Urdu words per pass | English words per pass "
        "| Replies unchanged | SM clock (MHz) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        same = r["identical"]
        lines.append(
            f"| {setup_name(r['setup'])} | {_f(r['tokens_per_pass'], 3) or '1'} "
            f"| {r['words_per_pass']['urd']:.3f} | {r['words_per_pass']['eng']:.3f} "
            f"| {'' if same is None else f'{same[0]}/{same[1]}'} | {_f(r['clock'], 0)} |"
        )
    return "\n".join(lines)


def same_across_drafters(vllm: dict, runs: dict[str, dict]) -> dict | None:
    """Whether every drafter setup of the first target wrote the same replies as the others.

    If they all agree with each other and differ from the no-drafter run, the differences come
    from the target's verification pass, not from what any drafter proposed.
    """
    by_base: dict[str, list[str]] = {}
    for r in vllm["rows"]:
        base = r.get("baseline")
        if base and r["setup"] in runs and r["setup"] not in by_base.get(base, []):
            by_base.setdefault(base, []).append(r["setup"])
    groups = [v for v in by_base.values() if len(v) > 1]
    if not groups:
        return None
    labels = groups[0]
    first = runs[labels[0]]["records"]
    cmp = [compare_outputs(first, runs[k]["records"]) for k in labels[1:]]
    return {
        "setups": labels,
        "same": all(c["identical"] == c["n"] for c in cmp),
        "n": cmp[0]["n"],
    }


def _lossless_text(data: dict) -> str:
    ev, suite = data["evaluate"], data["suite"]
    rows = _rows(suite)
    ll = ev["lossless"]["llama_cpp"]
    same, n = sum(r["identical"] for r in ll), sum(r["n"] for r in ll)
    parts = [
        f"On llama.cpp {same} of {n} drafted replies are identical to the same target's replies "
        "without a drafter, so success check 1 fails as the plan defined it. By setup:"
    ]
    items = []
    for label in suite["setups"]:
        s = _identical(rows, label)
        if s:
            items.append(f"{setup_name(label)} {s[0]}/{s[1]}")
    parts.append(", ".join(items) + ".")
    text = " ".join(parts)
    q4, rec, q4rec = data.get("q4"), data.get("suite_records", {}), data.get("q4_records", {})
    if q4 and "stage4_q4_none" in rec and q4rec:
        base = rec["stage4_q4_none"]
        notes = []
        if "q4_norepack_none" in q4rec:
            c = compare_outputs(base, q4rec["q4_norepack_none"])
            notes.append(
                f"without any drafter, the Q4_K_M target's replies with llama.cpp's weight "
                f"repacking on and off are identical in only {c['identical']} of {c['n']}"
            )
        if "q4_ngram" in q4rec:
            c = compare_outputs(base, q4rec["q4_ngram"])
            notes.append(
                f"n-gram drafting, which loads no second model, changes replies too "
                f"({c['identical']} of {c['n']} identical)"
            )
        qrows = _rows(q4)
        s = _identical(qrows, "q4_norepack_distilled")
        if s:
            notes.append(
                f"with `--no-repack` the distilled drafter's replies are identical in "
                f"{s[0]} of {s[1]}"
            )
        if notes:
            text += (
                "\n\nA diagnostic run on the Q4_K_M file found the cause: "
                + "; ".join(notes)
                + ". llama.cpp's CPU kernels on this build are not batch-invariant: checking "
                "several drafted tokens in one batch takes another kernel path, which rounds "
                "differently, strongly so in the repacked Q4_K path and rarely at Q8_0. The "
                "acceptance rule (keep a token only if it is the target's top token) is "
                "unchanged, so a changed reply is still the target's own greedy text, under "
                "different rounding."
            )
    vl, runs = data.get("vllm"), data.get("vllm_runs") or {}
    if vl and ev["lossless"].get("vllm"):
        share = ev["lossless"]["vllm"]["share_identical"]
        text += f"\n\nOn vLLM {share:.1%} of drafted replies are identical (reported, not judged)."
        sa = same_across_drafters(vl, runs)
        if sa and sa["same"]:
            text += (
                f" The {len(sa['setups'])} drafter setups of the Stage 4 model wrote the same "
                f"{sa['n']} replies as each other, n-gram included, so the differences come "
                "from the target's verification pass, not from the drafters."
            )
    return text


def _check_lines(ev: dict) -> str:
    lo, vo, di, sp, gap = (ev[k] for k in CHECKS)
    ll = lo["llama_cpp"]
    best = sp["speedups"][sp["best"]]
    alphas = {
        m: " < ".join(f"{v[k]['alpha']:.3f}" for k in ("untrained", "cpt", "distilled"))
        for m, v in di["thinking"].items()
    }
    ok = {True: "pass", False: "fail"}
    return "\n".join(
        [
            f"1. **Lossless** ({ok[lo['passed']]}): {sum(r['identical'] for r in ll)} of "
            f"{sum(r['n'] for r in ll)} replies identical on llama.cpp (see above).",
            f"2. **Vocabulary** ({ok[vo['passed']]}): same tokenizer, {vo['rows'][0]:,} embedding "
            f"rows in drafter and target, {vo['parity']['n_real_mismatch']} real GGUF parity "
            f"mismatches in {vo['parity']['n_texts']:,} texts.",
            f"3. **Distillation helps** ({ok[di['passed']]}): Urdu acceptance {alphas['off']} "
            f"(thinking off) and {alphas['on']} (on), intervals separated.",
            f"4. **Real speedup** ({ok[sp['passed']]}): {setup_name(sp['best'])} "
            f"{_ci(*best)} in Urdu on the laptop CPU.",
            f"5. **The Urdu gap** (reported): Urdu/English words per second "
            f"{gap['stock']['ratio']:.3f} for the stock pair, {gap['best_stage5']['ratio']:.3f} "
            f"for {setup_name(gap['best_stage5']['setup'])}.",
        ]
    )


def _reading(data: dict, loops: Sequence[dict], vrows: Sequence[dict]) -> str:
    ev, suite = data["evaluate"], data["suite"]
    sp, gap = ev["speedup"], ev["urdu_gap"]
    parts = []
    ng = next((r for r in loops if r["setup"] == "stage4_ngram"), None)
    if ng and ng["no_loop"]:
        p = ng["no_loop"]
        ci = _ci(p["speedup"], p["ci_low"], p["ci_high"])
        parts.append(
            "- **The n-gram drafter carries the CPU speedup, and not only through loops.** On "
            f"Urdu prompts whose reply does not loop it is {ci}. It costs almost nothing per "
            "step, and Urdu replies repeat more of themselves and of the prompt than English "
            "ones do."
        )
    if "stage4_distilled" in sp["speedups"]:
        stock = sp["speedups"].get("stock_draft")
        parts.append(
            "- **The distilled drafter is accepted often but does not pay on a CPU** "
            f"({_ci(*sp['speedups']['stage4_distilled'])}). A 0.6B draft step costs about a "
            "third of a 1.7B target step, which the plan named as its main risk."
            + (f" The stock pair does no better ({_ci(*stock)})." if stock else "")
        )
    nd = gap.get("stock_no_drafter")
    s4 = next(
        (r for r in suite["rows"] if r["setup"] == "stage4_none" and r["lang"] == "urd"), None
    )
    if nd and s4:
        r4 = suite["urdu_english_ratio"].get("stage4_none")
        parts.append(
            f"- **Most of the Urdu gain is the tokenizer.** Without any drafter, Urdu/English "
            f"words per second goes from {nd['ratio']:.3f} (stock) to {r4:.3f} (Stage 4); "
            f"{setup_name(gap['best_stage5']['setup'])} takes it to "
            f"{gap['best_stage5']['ratio']:.3f}."
        )
    d = suite.get("drift")
    if d and d.get("urd"):
        parts.append(
            f"- **Drift.** The first setup, run again at the end of the suite, ran "
            f"{d['urd']:.3f} times as fast in Urdu and {d['eng']:.3f} in English, with "
            f"{d['same_replies']['identical']} of {d['same_replies']['n']} replies identical. "
            "Differences of a few percent between setups far apart in the run are not resolved; "
            "each drafter ran right after its own baseline."
        )
    by = {r["setup"]: r for r in vrows}
    if "stage4_distilled" in by and "stock_draft" in by:
        a, b = by["stage4_distilled"]["words_per_pass"], by["stock_draft"]["words_per_pass"]
        parts.append(
            f"- **On a GPU, Urdu now needs fewer target passes per word than English.** With the "
            f"distilled drafter the Stage 4 model writes {a['urd']:.2f} Urdu words per target "
            f"pass ({a['eng']:.2f} English); the stock pair writes {b['urd']:.2f} ({b['eng']:.2f} "
            "English). Tokens per pass cannot be compared across tokenizers; words per pass can."
        )
    timed = [r for r in vrows if r["clock"] is not None]
    base = [r["clock"] for r in timed if r["tokens_per_pass"] is None]
    drafted = [r["clock"] for r in timed if r["tokens_per_pass"] is not None]
    if base and drafted:
        parts.append(
            f"- **No vLLM speedup is claimed.** The T4 ran at its power cap throughout; the runs "
            f"without a drafter got a median SM clock of {min(base):.0f} to {max(base):.0f} MHz "
            f"and the drafter runs {min(drafted):.0f} to {max(drafted):.0f}, so their "
            "words-per-second ratios mix the drafter's gain with the clock (notebook 18)."
        )
    return "\n".join(parts)


SERVING = """### Serving the Stage 4 model with a drafter

The drafter GGUFs (Q8_0 and Q4_K_M) passed the same tokenizer parity check as the target. With
llama.cpp's `llama-server` (b12477), n-gram drafting, the fastest Urdu setup measured on CPU:

```bash
llama-server -m qwen3-1.7b-urdu-chat-Q8_0.gguf --jinja -c 4096 \\
  --spec-type ngram-simple --spec-ngram-simple-size-n 2 --spec-ngram-simple-size-m 4
```

With the distilled drafter (no speedup on the laptop CPU; on vLLM it made the most words per pass
at k 3):

```bash
llama-server -m qwen3-1.7b-urdu-chat-Q8_0.gguf --jinja -c 4096 \\
  -md qwen3-0.6b-urdu-drafter-distilled-Q8_0.gguf --spec-type draft-simple --spec-draft-n-max 3
```

At Q4_K_M, add `--no-repack` if replies must match the no-drafter replies exactly; it costs
speed. With vLLM (float16 on a T4), the drafter folder or n-gram goes in `--speculative-config`:

```bash
vllm serve stage4 --dtype half --max-model-len 4096 --speculative-config \\
  '{"method": "draft_model", "model": "drafter", "num_speculative_tokens": 3}'
```

Here `stage4` and `drafter` are the two model folders (notebook 14's `tuned/model/` and notebook
21's `distilled/run/model/`). For n-gram the config is
`{"method": "ngram", "num_speculative_tokens": 3, "prompt_lookup_min": 2, "prompt_lookup_max": 4}`.

Ollama 0.40.16 stores a `DRAFT` model but does not use it, so it serves the target alone."""


def drafting_section(data: dict) -> str:
    """The stage 5 section as Markdown, from ``load_draft_results``."""
    ev, suite = data["evaluate"], data["suite"]
    check_draft_results(ev, suite)
    loops = loop_rows(suite, data.get("suite_records") or {})
    vrows = (
        vllm_rows(data["vllm"], data.get("vllm_runs") or {})
        if data.get("vllm") and data.get("vllm_runs")
        else []
    )
    loop_part = (
        "\n\nThe Urdu speedups split by whether the baseline reply loops (an 8-word run repeated "
        "more than twice) or runs to the token limit. Loops are easy to draft:\n\n"
        + _loop_table(loops)
        if loops
        else ""
    )
    vllm_part = ""
    if vrows:
        v = data["vllm"]
        vllm_part = f"""

**On a GPU** (vLLM {v.get("vllm", "?")} on one {v.get("gpu", "?")}, float16, the same prompts and
settings, k {v.get("k", "?")} unless named). A target pass is one forward pass of the 1.7B model;
words per pass = words / (generated tokens - accepted drafted tokens).

{_vllm_table(vrows)}"""
    return f"""
## Stage 5: drafters for the Urdu model

In speculative decoding a small *drafter* proposes the next few tokens and the *target* checks
them all in one forward pass; with greedy decoding the target keeps a drafted token only if it is
its own top choice. A drafter must share the target's vocabulary exactly, so the stock Qwen3-0.6B
cannot draft for the Stage 4 model. Stage 5 built two kinds of drafter:

- **A model drafter:** Qwen3-0.6B extended with the same 10,000 Urdu merges, then trained in two
  phases on Kaggle T4s: continued pretraining with the Stage 3 recipe (Urdu Wikipedia with English
  replay, 423 steps), then distillation on 9,854 replies the Stage 4 model wrote itself to the
  Stage 4 training prompts (loss 1 - sum min(p, q), one epoch, the target frozen on the second
  T4).
- **An n-gram drafter:** the runtimes' built-in prompt lookup, which copies a continuation of an
  earlier match of the last few tokens. It needs no model.

Design and reasons: `docs/stage5-plan.md` and `docs/decisions.md`.

**Acceptance** (teacher-forced, per drafted token, against the Stage 4 model) on its Urdu chat
answers without loops, with 95% intervals:

{_acceptance_table(ev)}

**Speed on a laptop CPU** (llama-server b12477, 4 threads of an Intel Core i5-8400H, Q8_0 unless
named). 58 hand-written chat prompts (39 Urdu, 19 English), greedy, thinking off, at most 256 new
tokens, one request at a time, each setup right after its baseline. Speedup is words per second
against the same target without a drafter, with a paired bootstrap interval over prompts; words
per second, not tokens per second, because the tokenizers differ.

![Words per second per setup on the laptop CPU](drafting_speed.png)

{_laptop_table(suite)}{loop_part}{vllm_part}

**Are the replies unchanged?** {_lossless_text(data)}

Success checks set before training (`docs/stage5-plan.md`):

{_check_lines(ev)}

### How to read it

{_reading(data, loops, vrows)}

{SERVING}
"""
