"""Stage 5 success checks, from the results the earlier chunks saved (zubaan draft evaluate).

1. **Lossless.** With greedy decoding every reply with a drafter is identical to the reply of the
   same target without one, on llama.cpp (CPU). vLLM's share of identical replies, if given, is
   reported and not judged: fp16 kernels for several positions round differently (chunk 0).
2. **Vocabulary.** The drafter gate passed (same tokenizer, same number of embedding rows) and the
   drafter's GGUF has no real parity mismatch.
3. **Distillation helps.** On the target's Urdu chat answers (no loops), with thinking off and on:
   untrained < continued pretraining < distilled, with separated 95% intervals.
4. **Real speedup.** Some drafter's Urdu words-per-second speedup is above 1.0 with the whole 95%
   interval above 1.0.
5. **The Urdu gap.** Urdu words per second / English words per second for the stock setup and the
   best Stage 5 setup, reported with numbers, not judged.

Pure functions over loaded JSON, so every check is testable without models.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

ORDER = ("untrained", "cpt", "distilled")


def check_lossless(suite: dict, vllm: dict | None = None) -> dict:
    """Check 1 from the suite rows (llama.cpp); vLLM rows, if given, are only reported."""

    def compared(rows: Sequence[dict]) -> list[dict]:
        out = []
        for r in rows:
            if r.get("identical") is None:
                continue
            same, n = (int(x) for x in str(r["identical"]).split("/"))
            out.append({"setup": r["setup"], "lang": r["lang"], "identical": same, "n": n})
        return out

    llama = compared(suite["rows"])
    if not llama:
        raise ValueError("the suite has no setup with a baseline, so nothing was compared")
    result = {
        "passed": all(r["identical"] == r["n"] for r in llama),
        "llama_cpp": llama,
        "different": {r["setup"]: r["different"] for r in suite["rows"] if r.get("different")},
    }
    if vllm is not None:
        rows = compared(vllm["rows"])
        same, n = sum(r["identical"] for r in rows), sum(r["n"] for r in rows)
        result["vllm"] = {"rows": rows, "share_identical": same / n if n else None}
    return result


def check_vocabulary(gate: dict, export_summary: dict) -> dict:
    """Check 2: the drafter gate and the drafter GGUF's tokenizer parity."""
    parity = (export_summary.get("gguf") or export_summary)["parity"]
    ok_gate = bool(gate.get("same_tokenizer")) and gate.get("drafter_rows") == gate.get(
        "target_rows"
    )
    return {
        "passed": ok_gate and parity["n_real_mismatch"] == 0,
        "same_tokenizer": gate.get("same_tokenizer"),
        "rows": [gate.get("drafter_rows"), gate.get("target_rows")],
        "parity": {
            k: parity[k] for k in ("n_texts", "n_mismatch", "n_nfc_only", "n_real_mismatch")
        },
    }


def _acceptance_row(rows: Sequence[dict], drafter: str, thinking: bool) -> dict:
    found = [
        r
        for r in rows
        if r["drafter"] == drafter
        and r["text"] == "chat"
        and r["lang"] == "urd"
        and r.get("thinking") is thinking
        and r.get("part") == "answer"
        and r.get("replies") == "no_loop"
    ]
    if len(found) != 1:
        raise ValueError(f"expected one Urdu no-loop answer row for {drafter}, thinking {thinking}")
    return found[0]


def check_distillation(acceptance: Sequence[dict]) -> dict:
    """Check 3: alpha rises untrained -> cpt -> distilled, each interval above the previous one."""
    modes = {}
    for thinking in (False, True):
        chain = [_acceptance_row(acceptance, d, thinking) for d in ORDER]
        separated = all(chain[i]["ci"][1] < chain[i + 1]["ci"][0] for i in range(len(chain) - 1))
        modes["on" if thinking else "off"] = {
            "passed": separated,
            **{d: {"alpha": r["alpha"], "ci": r["ci"]} for d, r in zip(ORDER, chain, strict=True)},
        }
    return {"passed": all(m["passed"] for m in modes.values()), "thinking": modes}


def check_speedup(suite: dict, lang: str = "urd") -> dict:
    """Check 4: the drafter setups whose Urdu speedup interval lies wholly above 1.0."""
    rows = [r for r in suite["rows"] if r["lang"] == lang and r.get("speedup") is not None]
    if not rows:
        raise ValueError("the suite has no speedups")
    above = [r["setup"] for r in rows if r["speedup_ci"][0] > 1.0]
    best = max(rows, key=lambda r: r["speedup"])
    return {
        "passed": bool(above),
        "above_one": above,
        "speedups": {r["setup"]: [r["speedup"], *r["speedup_ci"]] for r in rows},
        "best": best["setup"],
    }


def urdu_gap(suite: dict, stock: str, stage5: Sequence[str], stock_baseline: str | None) -> dict:
    """Check 5: Urdu / English words per second, stock setup against the best Stage 5 setup.

    The best Stage 5 setup is the one of ``stage5`` with the highest Urdu words per second. The
    ratio rises when Urdu gets faster relative to English, so a higher ratio is a smaller gap.
    """
    ratios = suite["urdu_english_ratio"]
    wps = {(r["setup"], r["lang"]): r["words_per_second"] for r in suite["rows"]}
    missing = [s for s in (stock, *stage5) if s not in ratios]
    if missing:
        raise ValueError(f"no Urdu/English ratio for {missing}")
    best = max(stage5, key=lambda s: wps[(s, "urd")])

    def entry(s: str) -> dict:
        return {"setup": s, "urd": wps[(s, "urd")], "eng": wps[(s, "eng")], "ratio": ratios[s]}

    out = {
        "stock": entry(stock),
        "best_stage5": entry(best),
        "ratio_change": ratios[best] / ratios[stock],
        "urdu_speed_vs_stock": wps[(best, "urd")] / wps[(stock, "urd")],
    }
    if stock_baseline:
        out["stock_no_drafter"] = entry(stock_baseline)
    return out


def evaluate(
    gate: dict,
    export_summary: dict,
    acceptance: Sequence[dict],
    suite: dict,
    stock: str,
    stage5: Sequence[str],
    stock_baseline: str | None = None,
    vllm: dict | None = None,
) -> dict:
    """All five checks."""
    return {
        "lossless": check_lossless(suite, vllm),
        "vocabulary": check_vocabulary(gate, export_summary),
        "distillation": check_distillation(acceptance),
        "speedup": check_speedup(suite),
        "urdu_gap": urdu_gap(suite, stock, stage5, stock_baseline),
    }


def evaluate_markdown(res: dict) -> str:
    """The five checks as a short Markdown report."""

    def ok(p: bool) -> str:
        return "PASS" if p else "FAIL"

    lo, vo, di, sp, gap = (
        res[k] for k in ("lossless", "vocabulary", "distillation", "speedup", "urdu_gap")
    )
    ll = lo["llama_cpp"]
    lines = [
        "| Check | Result | Detail |",
        "| --- | --- | --- |",
        f"| 1. Lossless (llama.cpp) | {ok(lo['passed'])} | "
        f"{sum(r['identical'] for r in ll)} of {sum(r['n'] for r in ll)} replies identical |",
        f"| 2. Vocabulary | {ok(vo['passed'])} | same tokenizer {vo['same_tokenizer']}, rows "
        f"{vo['rows'][0]} and {vo['rows'][1]}, GGUF real mismatches "
        f"{vo['parity']['n_real_mismatch']} of {vo['parity']['n_texts']} |",
    ]
    d = []
    for mode, m in di["thinking"].items():
        d.append(f"thinking {mode}: " + " < ".join(f"{m[k]['alpha']:.3f}" for k in ORDER))
    lines.append(f"| 3. Distillation helps | {ok(di['passed'])} | {'; '.join(d)} |")
    s = sp["speedups"][sp["best"]]
    lines.append(
        f"| 4. Real speedup (Urdu) | {ok(sp['passed'])} | best {sp['best']} "
        f"{s[0]:.3f} [{s[1]:.3f}, {s[2]:.3f}] |"
    )
    st, b5 = gap["stock"], gap["best_stage5"]
    lines.append(
        f"| 5. Urdu gap | reported | Urdu/English words per second: {st['setup']} "
        f"{st['ratio']:.3f}, {b5['setup']} {b5['ratio']:.3f} |"
    )
    out = "\n".join(lines) + "\n"
    if "vllm" in lo and lo["vllm"]["share_identical"] is not None:
        out += f"\nvLLM replies identical to no drafter: {lo['vllm']['share_identical']:.3f}.\n"
    out += (
        f"\nBest Stage 5 setup in Urdu: {b5['urd']:.2f} words/s against {st['urd']:.2f} for "
        f"{st['setup']} ({gap['urdu_speed_vs_stock']:.2f}x).\n"
    )
    return out


def _load(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_evaluate(cfg) -> dict:
    """``evaluate`` from the files named in a ``DraftEvaluateConfig``; writes JSON and Markdown."""
    from zubaan.provenance import write_json

    res = evaluate(
        _load(cfg.distill_summary)["gate"],
        _load(cfg.drafter_export),
        _load(cfg.acceptance),
        _load(cfg.suite),
        cfg.stock_setup,
        cfg.stage5_setups,
        cfg.stock_baseline,
        _load(cfg.vllm) if cfg.vllm else None,
    )
    write_json(res, cfg.output)
    cfg.output.with_suffix(".md").write_text(evaluate_markdown(res), encoding="utf-8", newline="\n")
    return res
