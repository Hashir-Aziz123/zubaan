"""Quality next to speed: the saved quality results of the earlier stages in one table
(zubaan bench quality).

Nothing is measured here. Float models: bits per character and Belebele (``acc_char``) from
``zubaan adapt eval`` (Stage 3, the base model) and notebook 15 (Stage 3 and Stage 4, the same
protocol). Quantized GGUFs: ``zubaan export check``'s mean KL divergence from the f16 GGUF and the
share of positions with the same top token, on FLORES, plus an estimate of their bits per
character:

    bpc_quant = bpc_float + ln(PPL_quant / PPL_f16) x (tokens per character) / ln 2

``ln(PPL_quant / PPL_f16)`` is the extra cross-entropy per token, in nats, that llama.cpp's
perplexity tool measures on the same FLORES text; times tokens per character it is per character,
and dividing by ln 2 turns nats into bits. Example: a model at 1.735 bits per character with 0.40
tokens per character and a ln-ratio of 0.0227 is at 1.735 + 0.0227 x 0.40 / 0.693 = 1.748.

It is an estimate: the perplexity tool scores the second half of 512-token windows, the bits per
character run scores whole sentences. It is labelled as such wherever it is shown.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

SETS = (("urdu_flores", "urdu"), ("english_flores", "english"))
BELEBELE = (("urd_Arab", "urd"), ("eng_Latn", "eng"))


def quantized_bpc(bpc_float: float, tokens_per_char: float, ln_ppl_ratio: float) -> float:
    """Bits per character of a quantized model, estimated from the float model's (see above)."""
    if bpc_float <= 0 or tokens_per_char <= 0:
        raise ValueError("bits per character and tokens per character must be positive")
    return bpc_float + ln_ppl_ratio * tokens_per_char / math.log(2)


def float_row(model: str, variant: dict) -> dict:
    """One float model's row: bits per character per text set and Belebele per language."""
    row: dict = {"model": model, "precision": "float", "estimated": False}
    for key, _ in (*SETS, ("urdu_heldout", "")):
        b = variant["bpc"].get(key)
        row[f"bpc_{key}"] = None if b is None else b["bits_per_character"]
    for key, short in BELEBELE:
        b = variant.get("belebele", {}).get(key)
        row[f"belebele_{short}"] = None if b is None else b["acc_char"]
        row[f"belebele_{short}_ci"] = None if b is None else b["acc_char_ci"]
    return row


def quant_rows(model: str, variant: dict, check: dict) -> list[dict]:
    """One row per quantization in an export check, with KL divergence, same top token and the
    estimated bits per character on FLORES."""
    rows = []
    quants = sorted({q for lang in check["quant_cost"].values() for q in lang["quants"]})
    for q in quants:
        row: dict = {"model": model, "precision": q, "estimated": True}
        for key, lang in SETS:
            cost = check["quant_cost"].get(lang, {}).get("quants", {}).get(q)
            b = variant["bpc"].get(key)
            if cost is None:
                continue
            row[f"kld_{lang}"] = cost["mean_kld"]["value"]
            row[f"same_top_{lang}"] = cost["same_top_p_percent"]["value"] / 100
            if b is not None and b.get("tokens_per_char"):
                row[f"bpc_{key}"] = quantized_bpc(
                    b["bits_per_character"], b["tokens_per_char"], cost["ln_ppl_ratio"]["value"]
                )
        rows.append(row)
    return rows


def quality_table(
    base_quality: dict | None,
    tune_quality: dict | None,
    stage4_check: dict | None = None,
    base_check: dict | None = None,
) -> dict:
    """Rows for the stock model, Stage 3 and Stage 4, float and quantized, from whatever results
    are given; ``missing`` names what was not."""
    rows, missing = [], []
    base = (base_quality or {}).get("variants", {}).get("base")
    tuned = (tune_quality or {}).get("variants", {})
    if base:
        rows.append(float_row("stock Qwen3-1.7B", base))
        if base_check:
            rows += quant_rows("stock Qwen3-1.7B", base, base_check)
        else:
            missing.append("quantization cost of the stock GGUFs")
    else:
        missing.append("the stock model's quality (adapt eval)")
    for key, name in (("stage3", "Stage 3"), ("stage4", "Stage 4")):
        if key in tuned:
            rows.append(float_row(name, tuned[key]))
        else:
            missing.append(f"{name} quality (notebook 15)")
    if "stage4" in tuned and stage4_check:
        rows += quant_rows("Stage 4", tuned["stage4"], stage4_check)
    elif "stage4" in tuned:
        missing.append("quantization cost of the Stage 4 GGUFs (notebook 16)")
    if not rows:
        raise ValueError("no quality results were found")
    return {"rows": rows, "missing": missing}


def quality_markdown(table: dict) -> str:
    """The table as Markdown: bits per character, Belebele, and the quantization cost."""

    def f(x, d=3):
        return "" if x is None else f"{x:.{d}f}"

    def bel(r, short):
        v, ci = r.get(f"belebele_{short}"), r.get(f"belebele_{short}_ci")
        return "" if v is None else f"{v:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"

    lines = [
        "| Model | Precision | Urdu FLORES bits/char | English FLORES bits/char "
        "| Belebele Urdu | Belebele English | Mean KLD from f16 (Urdu) | Same top token (Urdu) |",
        "| --- | --- | ---: | ---: | --- | --- | ---: | ---: |",
    ]
    for r in table["rows"]:
        star = " (est.)" if r["estimated"] else ""
        u, e = r.get("bpc_urdu_flores"), r.get("bpc_english_flores")
        same = r.get("same_top_urdu")
        lines.append(
            f"| {r['model']} | {r['precision']} | {f(u)}{star if u is not None else ''} "
            f"| {f(e)}{star if e is not None else ''} | {bel(r, 'urd')} | {bel(r, 'eng')} "
            f"| {f(r.get('kld_urdu'), 4)} | {'' if same is None else f'{same:.1%}'} |"
        )
    out = "\n".join(lines) + "\n"
    out += (
        "\nBits per character: lower is better, and it compares across tokenizers. Belebele: "
        "accuracy scored per answer character, with a 95% interval; chance is 0.25. Quantized "
        "rows: bits per character estimated from the float value and llama.cpp's perplexity "
        "ratio on the same FLORES text (`bench/quality_table.py`).\n"
    )
    if table["missing"]:
        out += "\nNot available: " + "; ".join(table["missing"]) + ".\n"
    return out


def run_quality(cfg) -> dict:
    """``quality_table`` from the files of a ``BenchQualityConfig``; writes JSON and Markdown."""
    from zubaan.provenance import write_json

    def load(p: Path | None):
        return json.loads(p.read_text(encoding="utf-8")) if p and p.exists() else None

    table = quality_table(
        load(cfg.base_quality),
        load(cfg.tune_quality),
        load(cfg.export_check),
        load(cfg.base_export_check),
    )
    write_json(table, cfg.output)
    cfg.output.with_suffix(".md").write_text(
        quality_markdown(table), encoding="utf-8", newline="\n"
    )
    return table
