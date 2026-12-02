"""Several llama-server speed setups measured one after another (zubaan draft suite).

Each setup is one ``speed.run_speed`` run with its own llama-server, started and stopped for it,
so only one model pair is in memory at a time. A setup whose result file already exists with the
same settings is kept, so a long suite can be stopped and continued later.

**Drift.** A laptop can slow down when it gets hot. The first setup runs again at the end
(``<label>_repeat``); its words per second against the first run show how much the machine
drifted over the suite, and that number is reported next to the speedups. Its replies must also be
identical to the first run's, which checks that greedy decoding on this runtime is deterministic.

**Speedup** of a setup against its baseline (the same target without a drafter), per language:

    speedup = (W_s / T_s) / (W_b / T_b)

with W the answer words and T the request seconds, summed over the prompts both runs answered.
When the replies are identical (the lossless check) W_s = W_b, and the speedup is T_b / T_s.
Example: the baseline answers two prompts with 10 and 20 words in 2 s and 4 s, so 30 / 6 = 5.0
words per second; the setup writes the same replies in 1 s and 3 s, so 30 / 4 = 7.5. Speedup
= 7.5 / 5.0 = 1.5.

The 95% interval resamples prompts with replacement and keeps each prompt's two runs together (a
paired bootstrap): prompts differ in length far more than the two runs of one prompt do.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Sequence
from pathlib import Path

from zubaan.draft.speed import (
    acceptance_share,
    compare_outputs,
    run_speed,
    urdu_english_ratio,
)

LANGS = ("urd", "eng")
SHARED_FIELDS = (
    "server_url",
    "llama_cpp_dir",
    "llama_cpp_bin",
    "threads",
    "ctx_size",
    "prompts",
    "per_lang",
    "max_tokens",
    "enable_thinking",
    "warmup",
)


def _totals(records: Sequence[dict]) -> tuple[int, float]:
    return sum(r["words"] for r in records), sum(r["total_s"] for r in records)


def paired_speedup(
    base: Sequence[dict],
    setup: Sequence[dict],
    lang: str | None = None,
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> dict:
    """Words-per-second speedup of ``setup`` over ``base`` on the prompts both answered, with a
    paired bootstrap interval over prompts. ``lang`` limits it to one reply language."""
    b = {r["prompt_id"]: r for r in base if lang is None or r.get("lang") == lang}
    pairs = [(b[r["prompt_id"]], r) for r in setup if r["prompt_id"] in b]
    if not pairs:
        raise ValueError(f"no prompts in common{'' if lang is None else ' for ' + lang}")

    def ratio(ps: Sequence[tuple[dict, dict]]) -> float | None:
        wb, tb = _totals([p[0] for p in ps])
        ws, ts = _totals([p[1] for p in ps])
        if tb <= 0 or ts <= 0 or wb <= 0:
            return None
        return (ws / ts) / (wb / tb)

    point = ratio(pairs)
    if point is None:
        raise ValueError("the baseline has no words or no time on these prompts")
    rng = random.Random(seed)
    k = len(pairs)
    boots = sorted(
        v
        for v in (ratio([pairs[rng.randrange(k)] for _ in range(k)]) for _ in range(n_boot))
        if v is not None
    )
    lo = boots[int((1 - level) / 2 * (len(boots) - 1))]
    hi = boots[int((1 + level) / 2 * (len(boots) - 1))]
    return {"n": k, "speedup": point, "ci_low": lo, "ci_high": hi}


def loop_split(base: Sequence[dict], setup: Sequence[dict], lang: str, n_boot: int = 2000) -> dict:
    """``paired_speedup`` separately on prompts whose baseline reply loops or hits the token limit
    and on the others. A loop is ``tune.filters.has_loop`` (an 8-word run repeated more than twice).

    Loops are easy to draft, so a speedup carried only by them would not hold on ordinary replies.
    A part with no prompts in that language is None.
    """
    from zubaan.tune.filters import has_loop

    looped = {
        r["prompt_id"] for r in base if r.get("finish_reason") == "length" or has_loop(r["text"])
    }
    out: dict = {}
    for part, keep in (("no_loop", False), ("loop_or_limit", True)):
        b = [r for r in base if (r["prompt_id"] in looped) is keep]
        try:
            out[part] = paired_speedup(b, setup, lang, n_boot)
        except ValueError:
            out[part] = None
    return out


def drift(first: dict, repeat: dict) -> dict:
    """Words per second of the repeated first setup divided by the first run's, per language,
    and whether the two runs wrote the same replies (greedy decoding should be deterministic)."""
    out: dict = {"same_replies": compare_outputs(first["records"], repeat["records"])}
    for lang in LANGS:
        a = (first["summary"].get(lang) or {}).get("words_per_second")
        b = (repeat["summary"].get(lang) or {}).get("words_per_second")
        out[lang] = b / a if a and b else None
    return out


def suite_rows(results: dict[str, dict], baseline_of: dict[str, str | None], n_boot: int) -> list:
    """One row per setup and language: speed, speedup with its interval, lossless check."""
    rows = []
    for label, res in results.items():
        base = results.get(baseline_of.get(label) or "")
        for lang in LANGS:
            g = res["summary"].get(lang)
            if not g:
                continue
            row = {
                "setup": label,
                "baseline": baseline_of.get(label),
                "lang": lang,
                "n": g["n"],
                "words_per_second": g["words_per_second"],
                "decode_words_per_second": g["decode_words_per_second"],
                "tokens_per_second": g["tokens_per_second"],
                "hit_limit": g.get("hit_limit"),
                "acceptance": acceptance_share(res, lang),
                "speedup": None,
                "speedup_ci": None,
                "identical": None,
                "different": None,
            }
            if base is not None:
                sp = paired_speedup(base["records"], res["records"], lang, n_boot)
                same = compare_outputs(
                    [r for r in base["records"] if r.get("lang") == lang],
                    [r for r in res["records"] if r.get("lang") == lang],
                )
                row.update(
                    speedup=sp["speedup"],
                    speedup_ci=[sp["ci_low"], sp["ci_high"]],
                    identical=f"{same['identical']}/{same['n']}",
                    different=same["different"],
                )
            rows.append(row)
    return rows


def suite_markdown(summary: dict) -> str:
    """The suite summary as Markdown tables."""

    def f(x, d=2):
        return "" if x is None else f"{x:.{d}f}"

    lines = [
        "| Setup | Language | n | Words/s | Decode words/s | Tokens/s | Speedup [95% CI] "
        "| Identical to baseline | Draft accepted | Hit limit |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for r in summary["rows"]:
        sp = ""
        if r["speedup"] is not None:
            lo, hi = r["speedup_ci"]
            sp = f"{r['speedup']:.3f} [{lo:.3f}, {hi:.3f}]"
        lines.append(
            f"| {r['setup']} | {r['lang']} | {r['n']} | {f(r['words_per_second'])} "
            f"| {f(r['decode_words_per_second'])} | {f(r['tokens_per_second'])} | {sp} "
            f"| {r['identical'] or ''} | {f(r['acceptance'], 3)} | {r['hit_limit'] or 0} |"
        )
    out = "\n".join(lines) + "\n"
    out += "\n| Setup | Urdu / English words per second |\n| --- | ---: |\n"
    out += "".join(f"| {k} | {v:.3f} |\n" for k, v in summary["urdu_english_ratio"].items())
    d = summary.get("drift")
    if d:
        same = d["same_replies"]
        out += (
            f"\nDrift: the first setup run again at the end gave {f(d['urd'], 3)} (Urdu) and "
            f"{f(d['eng'], 3)} (English) times its first words per second; "
            f"{same['identical']} of {same['n']} replies identical.\n"
        )
    out += (
        "\nSpeedup is words per second against the same target without a drafter, on the same "
        "prompts. Tokens per second compares setups with the same tokenizer only.\n"
    )
    return out


def summarize_suite(results: dict[str, dict], baseline_of: dict, n_boot: int = 2000) -> dict:
    """Rows, Urdu-to-English ratios and drift for finished results (label -> run_speed result)."""
    first = next(iter(results))
    repeat = results.get(f"{first}_repeat")
    main = {k: v for k, v in results.items() if k != f"{first}_repeat"}
    return {
        "setups": list(main),
        "baseline_of": {k: baseline_of.get(k) for k in main},
        "rows": suite_rows(main, baseline_of, n_boot),
        "urdu_english_ratio": urdu_english_ratio(main),
        "drift": drift(results[first], repeat) if repeat else None,
    }


def setup_config(cfg, setup, label: str | None = None):
    """The ``DraftSpeedConfig`` of one setup: the suite's shared settings plus the setup's own."""
    from zubaan.config import DraftSpeedConfig

    label = label or setup.label
    return DraftSpeedConfig(
        label=label,
        gguf=setup.gguf,
        draft_gguf=setup.draft_gguf,
        spec_type=setup.spec_type,
        draft_max=setup.draft_max,
        extra_args=list(setup.extra_args),
        output=cfg.output_dir / f"{label}.json",
        **{k: getattr(cfg, k) for k in SHARED_FIELDS},
    )


def _key(speed_cfg) -> dict:
    """What must match for a saved result to be reused."""
    d = speed_cfg.model_dump(mode="json")
    d.pop("output")
    return d


def _saved(path: Path, key: dict) -> dict | None:
    if not path.exists():
        return None
    res = json.loads(path.read_text(encoding="utf-8"))
    if res.get("suite_key") != key:
        raise ValueError(
            f"{path} was measured with other settings; move it away to measure this setup again"
        )
    return res


def run_suite(cfg, log: Callable[[str], None] = print, run_one: Callable = run_speed) -> dict:
    """Run every setup of a ``DraftSuiteConfig`` (keeping finished ones), then the drift repeat,
    and write ``suite_summary.json`` and ``suite_summary.md`` to ``cfg.output_dir``."""
    from zubaan.provenance import write_json

    plan = [(s, s.label) for s in cfg.setups]
    if cfg.repeat_first:
        plan.append((cfg.setups[0], f"{cfg.setups[0].label}_repeat"))
    results: dict[str, dict] = {}
    for i, (setup, label) in enumerate(plan, 1):
        scfg = setup_config(cfg, setup, label)
        key = _key(scfg)
        key.pop("label")
        res = _saved(scfg.output, key)
        if res is not None:
            log(f"[{i}/{len(plan)}] {label}: kept {scfg.output}")
        else:
            log(f"[{i}/{len(plan)}] {label}: measuring")
            res = run_one(scfg, log=log)
            res["suite_key"] = key
            write_json(res, scfg.output)
        results[label] = res
    summary = summarize_suite(results, {s.label: s.baseline for s in cfg.setups}, cfg.n_boot)
    write_json(summary, cfg.output_dir / "suite_summary.json")
    md = cfg.output_dir / "suite_summary.md"
    md.write_text(suite_markdown(summary), encoding="utf-8", newline="\n")
    return summary
