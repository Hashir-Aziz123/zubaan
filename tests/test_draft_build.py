"""``zubaan draft build`` and the drafter gate on tiny fixtures (CPU, seconds)."""

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

torch = pytest.importorskip("torch")

from zubaan import cli  # noqa: E402
from zubaan.config import DraftBuildConfig  # noqa: E402
from zubaan.draft import build as draft_build  # noqa: E402
from zubaan.draft.build import (  # noqa: E402
    _parse_merge,
    added_merges,
    build_drafter,
    check_drafter_matches_target,
)
from zubaan.extend.build import METADATA_FILE, build_extended_model  # noqa: E402
from zubaan.extend.merge import extend_tokenizer_json, save_extended  # noqa: E402
from zubaan.extend.sweep import learn_urdu_merges  # noqa: E402
from zubaan.extend.tokenizer_info import (  # noqa: E402
    inspect_tokenizer_json,
    load_tokenizer_json,
    same_tokenizer,
)

runner = CliRunner()
TEMPLATE = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
N_NEW = 40


def _write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


@pytest.fixture
def world(tmp_path, tiny_base_json, urdu_lines, english_lines, tiny_qwen3):
    """A drafter base folder, a target folder extended with N_NEW merges, and eval files."""
    merges = learn_urdu_merges(urdu_lines, tiny_base_json, N_NEW, min_count=2)[:N_NEW]
    assert len(merges) == N_NEW
    drafter_base = tmp_path / "drafter_base"
    drafter_base.mkdir()
    _write(drafter_base / "tokenizer.json", tiny_base_json)
    _write(drafter_base / "tokenizer_config.json", {})
    target = tmp_path / "target"
    ext = extend_tokenizer_json(tiny_base_json, merges)
    save_extended(ext, drafter_base, target)
    _write(target / "tokenizer_config.json", {"chat_template": TEMPLATE})
    total = inspect_tokenizer_json(ext).total_vocab_size
    _write(target / "config.json", {"vocab_size": total})
    data = tmp_path / "data"
    data.mkdir()
    (data / "urd.txt").write_text("\n".join(urdu_lines) + "\n", encoding="utf-8")
    (data / "eng.txt").write_text("\n".join(english_lines) + "\n", encoding="utf-8")
    cfg = DraftBuildConfig(
        drafter_base=str(drafter_base),
        target=str(target),
        output_dir=tmp_path / "drafter",
        eval_urdu=data / "urd.txt",
        eval_english=data / "eng.txt",
    )
    rows = inspect_tokenizer_json(tiny_base_json).total_vocab_size + 8  # padded like Qwen3
    return {
        "cfg": cfg,
        "factory": lambda: tiny_qwen3(rows, seed=4),
        "merges": merges,
        "total": total,
        "tmp": tmp_path,
    }


def test_build_drafter_shares_the_target_tokenizer(world):
    summary = build_drafter(world["cfg"], log=lambda s: None, model_factory=world["factory"])
    out = world["cfg"].output_dir
    assert summary["model_dir"] == str(out)
    assert same_tokenizer(load_tokenizer_json(str(out)), load_tokenizer_json(world["cfg"].target))
    gate = summary["gate"]
    assert gate["same_tokenizer"] and gate["vocab_size"] == world["total"]
    assert gate["drafter_rows"] == gate["target_rows"] == world["total"]
    assert gate["chat_template_matches"] is True
    assert summary["verified"]["embedding_rows"] == world["total"]
    meta = json.loads((out / METADATA_FILE).read_text(encoding="utf-8"))
    assert meta["role"] == "drafter" and meta["n_new_tokens"] == N_NEW
    assert meta["trained"] is False and meta["init_method"] == "mean"
    assert "tokenizer_config.json" in meta["files_from_target"]


def test_added_merges_recovers_the_target_merges(world, tiny_base_json):
    target = load_tokenizer_json(world["cfg"].target)
    got = added_merges(tiny_base_json, target)
    assert [(m.left, m.right) for m in got] == [(m.left, m.right) for m in world["merges"]]


def test_added_merges_rejects_a_different_base(world, tiny_base_json):
    target = load_tokenizer_json(world["cfg"].target)
    other = json.loads(json.dumps(tiny_base_json))
    other["pre_tokenizer"] = {"type": "Whitespace"}
    with pytest.raises(ValueError, match="not the drafter base's tokenizer"):
        added_merges(other, target)
    with pytest.raises(ValueError, match="adds no merges"):
        added_merges(tiny_base_json, tiny_base_json)


def test_parse_merge_handles_both_formats():
    assert _parse_merge("ab cd") == _parse_merge(["ab", "cd"])
    with pytest.raises(ValueError, match="cannot parse"):
        _parse_merge("abcd")


def test_gate_fails_for_a_drafter_with_fewer_merges(world, tiny_base_json):
    cfg = world["cfg"]
    short = world["tmp"] / "short"
    build_extended_model(
        world["factory"],
        tiny_base_json,
        Path(cfg.drafter_base),
        world["merges"],
        N_NEW - 1,
        "mean",
        short,
    )
    with pytest.raises(ValueError, match="does not share the tokenizer"):
        check_drafter_matches_target(short, cfg.target)


def test_gate_fails_when_embedding_rows_differ(world):
    build_drafter(world["cfg"], log=lambda s: None, model_factory=world["factory"])
    target = world["cfg"].target
    _write(world["tmp"] / "target" / "config.json", {"vocab_size": world["total"] + 64})
    with pytest.raises(ValueError, match="embedding rows differ"):
        check_drafter_matches_target(world["cfg"].output_dir, target)


def test_build_rejects_focus(world):
    cfg = world["cfg"].model_copy(update={"init_method": "focus"})
    with pytest.raises(ValueError, match="init_method"):
        build_drafter(cfg, log=lambda s: None, model_factory=world["factory"])


def test_cli_build_and_check(world, monkeypatch):
    cfg = world["cfg"]
    path = world["tmp"] / "draft.yaml"
    section = {k: str(v) for k, v in cfg.model_dump().items() if k in ("drafter_base", "target")}
    section.update(eval_urdu=str(cfg.eval_urdu), eval_english=str(cfg.eval_english))
    path.write_text(yaml.safe_dump({"draft_build": section}), encoding="utf-8")
    real = draft_build.build_drafter
    monkeypatch.setattr(
        draft_build,
        "build_drafter",
        lambda c, log: real(c, log=log, model_factory=world["factory"]),
    )
    out = world["tmp"] / "cli_drafter"
    result = runner.invoke(
        cli.app, ["draft", "build", "--config", str(path), "--out", str(out), "--json"]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["gate"]["same_tokenizer"] is True

    ok = runner.invoke(cli.app, ["draft", "check", "--drafter", str(out), "--target", cfg.target])
    assert ok.exit_code == 0, ok.output
    bad = runner.invoke(
        cli.app, ["draft", "check", "--drafter", str(out), "--target", cfg.drafter_base]
    )
    assert bad.exit_code == 1 and "FAIL" in bad.output
