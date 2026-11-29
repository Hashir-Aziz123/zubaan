"""Build a drafter that shares the target model's extended vocabulary exactly.

Speculative decoding compares the drafter's token ids with the target's, so the two models must
use the same tokenizer: same vocabulary, same merges, same special tokens. The target (the
Stage 4 model) has 10,000 Urdu merges on top of the Qwen3 tokenizer, so a stock Qwen3-0.6B
cannot draft for it.

This module extends the drafter's base model with the merges that the target's own
``tokenizer.json`` adds on top of the base tokenizer. The merges are read from the target, not
from ``merges.json``, so the drafter cannot pick up a different list by accident. The steps:

1. check that the drafter's base tokenizer is exactly the tokenizer the target was extended from
   (only ``model.vocab`` and ``model.merges`` differ, and the base merges are a prefix);
2. extend the drafter's weights and tokenizer with those merges (Stage 2 code, ``mean`` init);
3. copy the target's ``tokenizer_config.json`` (chat template) and ``special_tokens_map.json``;
4. check the saved folder: the Stage 2 checks (English unchanged, Urdu round-trips, embedding rows
   match the vocabulary), and the drafter gate below.

The drafter gate (``check_drafter_matches_target``, success check 2 of the Stage 5 plan) is the
hard condition: the two ``tokenizer.json`` files tokenize identically and both models have the
same number of embedding rows. Nothing else in Stage 5 runs on a drafter that fails it.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path

from zubaan.config import DraftBuildConfig
from zubaan.extend.build import (
    METADATA_FILE,
    build_extended_model,
    saved_embedding_rows,
    verify_extended_folder,
)
from zubaan.extend.merge import assert_only_model_changed
from zubaan.extend.tokenizer_info import (
    find_local_files,
    inspect_tokenizer_json,
    load_tokenizer_json,
    same_tokenizer,
)
from zubaan.extend.train_bpe import Merge
from zubaan.io import read_lines
from zubaan.text.normalize import normalize_urdu

# Files that make the drafter's tokenizer behave like the target's beyond tokenizer.json.
TARGET_FILES = ("tokenizer_config.json", "special_tokens_map.json")
DRAFTER_METHODS = ("mean", "random")


def _parse_merge(entry) -> Merge:
    """A ``tokenizer.json`` merge entry (``[a, b]`` or ``"a b"``) as a ``Merge``."""
    if isinstance(entry, str):
        left, sep, right = entry.partition(" ")
        if not sep or not left or not right or " " in right:
            raise ValueError(f"cannot parse merge {entry!r}")
        return Merge(left, right, 0)
    left, right = entry
    return Merge(left, right, 0)


def added_merges(base: dict, target: dict) -> list[Merge]:
    """The merges ``target`` appends to ``base``, in order.

    Raises ``ValueError`` unless ``target`` is ``base`` with merges appended and nothing else
    changed (pre-tokenizer, added tokens and every base token id kept), which is exactly the
    condition for one set of merges to extend both models the same way.
    """
    try:
        assert_only_model_changed(base, target)
    except AssertionError as e:
        raise ValueError(
            f"the target tokenizer is not the drafter base's tokenizer with merges appended: {e}"
        ) from None
    n_base = len(base["model"]["merges"])
    new = [_parse_merge(m) for m in target["model"]["merges"][n_base:]]
    if not new:
        raise ValueError("the target tokenizer adds no merges to the drafter base's tokenizer")
    return new


def _rows_from_config(folder: Path) -> int | None:
    path = folder / "config.json"
    if not path.exists():
        return None
    return int(json.loads(path.read_text(encoding="utf-8"))["vocab_size"])


def _chat_template(folder: Path) -> str | None:
    path = folder / "tokenizer_config.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("chat_template")


def check_drafter_matches_target(drafter_dir: Path, target: str) -> dict:
    """The drafter gate: raise ``ValueError`` unless the drafter can draft for ``target``.

    Checks that both ``tokenizer.json`` files tokenize identically (``same_tokenizer``) and,
    when the target folder has a ``config.json``, that both models have the same number of
    embedding rows (vLLM and llama.cpp compare draft and target vocabulary sizes). The chat
    template is compared and reported, but a difference is not an error: drafting never applies
    it. ``target`` is a local folder or a Hub repo id.
    """
    drafter_dir = Path(drafter_dir)
    target_dir = find_local_files(target)
    drafter_tok = load_tokenizer_json(str(drafter_dir))
    target_tok = load_tokenizer_json(str(target_dir))
    if not same_tokenizer(drafter_tok, target_tok):
        raise ValueError(f"the drafter in {drafter_dir} does not share the tokenizer of {target}")
    vocab_size = inspect_tokenizer_json(target_tok).total_vocab_size
    drafter_rows = _rows_from_config(drafter_dir)
    target_rows = _rows_from_config(target_dir)
    if drafter_rows is not None and target_rows is not None and drafter_rows != target_rows:
        raise ValueError(
            f"embedding rows differ: drafter {drafter_rows}, target {target_rows}; "
            "speculative decoding needs the same vocabulary size"
        )
    target_template = _chat_template(target_dir)
    return {
        "same_tokenizer": True,
        "vocab_size": vocab_size,
        "drafter_rows": drafter_rows,
        "target_rows": target_rows,
        "chat_template_matches": (
            None if target_template is None else _chat_template(drafter_dir) == target_template
        ),
    }


def copy_target_files(target_dir: Path, out_dir: Path) -> list[str]:
    """Copy the target's tokenizer side files into the drafter folder, replacing the base's."""
    copied = []
    for name in TARGET_FILES:
        src = target_dir / name
        if src.exists():
            shutil.copy(src, out_dir / name)
            copied.append(name)
    return copied


def build_drafter(
    cfg: DraftBuildConfig,
    log: Callable[[str], None] = print,
    model_factory: Callable[[], object] | None = None,
) -> dict:
    """Extend ``cfg.drafter_base`` with the target's merges, save it, check it, return a summary.

    ``model_factory`` loads the drafter's base weights; it defaults to ``load_causal_lm`` with
    ``cfg.model_dtype`` on ``cfg.device`` and is replaced by a tiny model in tests.
    """
    if cfg.init_method not in DRAFTER_METHODS:
        raise ValueError(f"init_method must be one of {DRAFTER_METHODS} for a drafter")
    base = load_tokenizer_json(cfg.drafter_base)
    base_dir = find_local_files(cfg.drafter_base)
    target_dir = find_local_files(cfg.target)
    target_tok = load_tokenizer_json(str(target_dir))
    merges = added_merges(base, target_tok)
    log(f"The target adds {len(merges):,} merges to the drafter base's tokenizer.")

    if model_factory is None:
        from zubaan.audit.acceptance_lm import load_causal_lm

        def model_factory():
            return load_causal_lm(cfg.drafter_base, cfg.model_dtype, cfg.device)

    out_dir = Path(cfg.output_dir)
    log(f"Building the drafter with '{cfg.init_method}' init into {out_dir} ...")
    meta = build_extended_model(
        model_factory,
        base,
        base_dir,
        merges,
        len(merges),
        cfg.init_method,
        out_dir,
        seed=cfg.seed,
        base_model_name=cfg.drafter_base,
    )
    copied = copy_target_files(target_dir, out_dir)
    meta.update(
        {
            "role": "drafter",
            "target": cfg.target,
            "files_from_target": copied,
            "note": "Drafter for the target named here. New embedding rows are initialized, "
            "not trained.",
        }
    )
    (out_dir / METADATA_FILE).write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )

    urdu = [normalize_urdu(t) for t in read_lines(cfg.eval_urdu)]
    english = read_lines(cfg.eval_english)
    verified = verify_extended_folder(
        out_dir, base, urdu, english, expected_rows=meta["vocab_size"]
    )
    gate = check_drafter_matches_target(out_dir, str(target_dir))
    if saved_embedding_rows(out_dir) != gate["vocab_size"]:
        raise ValueError("the saved drafter's embedding rows differ from the target's vocabulary")
    log(f"Verified {out_dir}: {verified}; drafter gate: {gate}")
    return {"model_dir": str(out_dir), "metadata": meta, "verified": verified, "gate": gate}
