"""Quality next to speed: one table from the saved quality results."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from zubaan.bench.quality_table import quality_markdown, quality_table, quantized_bpc


def variant(u, e, tpc=0.4):
    def b(x):
        return {"bits_per_character": x, "tokens_per_char": tpc}

    return {
        "bpc": {"urdu_flores": b(u), "english_flores": b(e), "urdu_heldout": b(u - 0.2)},
        "belebele": {
            "urd_Arab": {"acc_char": 0.35, "acc_char_ci": [0.32, 0.38]},
            "eng_Latn": {"acc_char": 0.50, "acc_char_ci": [0.47, 0.53]},
        },
    }


def check(ln_q4, kld=0.03):
    def q(ln, k, same):
        return {"ln_ppl_ratio": {"value": ln}, "mean_kld": {"value": k},
                "same_top_p_percent": {"value": same}}  # fmt: skip

    lang = {"quants": {"Q4_K_M": q(ln_q4, kld, 87.3), "Q8_0": q(0.003, 0.0015, 97.1)}}
    return {"quant_cost": {"urdu": lang, "english": lang}}


def test_quantized_bpc_worked_example():
    # docstring: 1.735 + 0.0227 x 0.40 / ln 2 = 1.748
    assert quantized_bpc(1.735, 0.40, 0.0227) == pytest.approx(1.7481, abs=1e-4)
    with pytest.raises(ValueError):
        quantized_bpc(0, 0.4, 0.01)


def test_table_rows_and_missing():
    base = {"variants": {"base": variant(2.339, 1.208, tpc=0.75)}}
    tune = {"variants": {"stage3": variant(1.718, 1.066), "stage4": variant(1.735, 1.074)}}
    t = quality_table(base, tune, check(0.0227))
    rows = {(r["model"], r["precision"]): r for r in t["rows"]}
    assert rows[("stock Qwen3-1.7B", "float")]["bpc_urdu_flores"] == 2.339
    q4 = rows[("Stage 4", "Q4_K_M")]
    assert q4["estimated"] and q4["bpc_urdu_flores"] == pytest.approx(1.7481, abs=1e-4)
    assert q4["same_top_urdu"] == pytest.approx(0.873)
    assert t["missing"] == ["quantization cost of the stock GGUFs"]
    md = quality_markdown(t)
    assert "| Stage 4 | Q4_K_M | 1.748 (est.) |" in md and "Not available" in md
    full = quality_table(base, tune, check(0.0227), check(0.05))
    assert not full["missing"] and ("stock Qwen3-1.7B", "Q4_K_M") in {
        (r["model"], r["precision"]) for r in full["rows"]
    }
    with pytest.raises(ValueError, match="no quality results"):
        quality_table(None, None)


def test_cli(tmp_path):
    from zubaan.cli import app

    (tmp_path / "b.json").write_text(json.dumps({"variants": {"base": variant(2.3, 1.2)}}))
    cfg = tmp_path / "c.yaml"
    p = lambda n: (tmp_path / n).as_posix()  # noqa: E731
    cfg.write_text(
        f"bench_quality:\n  base_quality: {p('b.json')}\n  tune_quality: {p('none.json')}\n"
        f"  export_check: {p('none.json')}\n  base_export_check: {p('none.json')}\n"
        f"  output: {p('q.json')}\n",
        encoding="utf-8",
    )
    out = CliRunner().invoke(app, ["bench", "quality", "--config", str(cfg)])
    assert out.exit_code == 0, out.output
    saved = json.loads((tmp_path / "q.json").read_text(encoding="utf-8"))
    assert len(saved["rows"]) == 1 and (tmp_path / "q.md").exists()
