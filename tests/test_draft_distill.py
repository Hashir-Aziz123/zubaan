"""draft/distill.py on tiny random Qwen3 models: data layout, the loss, chunked gradients,
training, resume and merge. CPU, seconds."""

from __future__ import annotations

import json
import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from test_tune_data import make_chat_tokenizer  # noqa: E402

from zubaan.config import DistillConfig  # noqa: E402
from zubaan.draft.distill import (  # noqa: E402
    check_reply_record,
    distill_batch,
    load_data,
    merge_distilled,
    position_terms,
    reply_example,
    run_distill,
)
from zubaan.extend.build import METADATA_FILE  # noqa: E402
from zubaan.tune.data import hf_renderer, pad_batch, row_arrays  # noqa: E402
from zubaan.tune.sft import prepare_model  # noqa: E402

URDU = "پاکستان کا دارالحکومت اسلام آباد ہے"


def reply(i: int, lang: str = "urd", thinking: bool = False, cut: bool = False) -> dict:
    answer = URDU if lang == "urd" else "The capital is Islamabad"
    if thinking:
        content = f"<think>\nThe user asks {i}.\n</think>\n\n{answer}"
        if cut:
            content = f"<think>\nThe user asks {i} and I think and think"
    else:
        content = answer + (" and so on" if cut else "")
    return {
        "id": f"r{i}-{lang}-{'think' if thinking else 'nothink'}",
        "passage_id": f"p{i // 2}",
        "lang": lang,
        "thinking": thinking,
        "teacher": "stage4",
        "finish_reason": "length" if cut else "stop",
        "messages": [
            {"role": "user", "content": f"سوال {i}" if lang == "urd" else f"Question {i}"},
            {"role": "assistant", "content": content},
        ],
    }


@pytest.fixture
def world(tmp_path, tiny_base_json, tiny_qwen3):
    """Drafter and target folders (tiny Qwen3s, same chat tokenizer), replies, a config."""
    tok = make_chat_tokenizer(tiny_base_json)
    rows = len(tok)
    first_new = rows - 60
    dirs = {}
    for name, seed in (("drafter", 1), ("target", 2)):
        d = tmp_path / name
        tok.save_pretrained(d)
        tiny_qwen3(rows, seed=seed).save_pretrained(d)
        dirs[name] = d
    (dirs["drafter"] / METADATA_FILE).write_text(
        json.dumps({"first_new_id": first_new, "trained": True}), encoding="utf-8"
    )
    recs = [
        reply(i, "urd" if i % 3 else "eng", thinking=i % 2 == 0, cut=i % 7 == 0) for i in range(40)
    ]
    data = tmp_path / "replies.jsonl"
    data.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs), encoding="utf-8")
    cfg = DistillConfig(
        model_path=dirs["drafter"],
        target_path=dirs["target"],
        train_file=data,
        max_len=256,
        val_share=0.2,
        loss_chunk=7,
        output_dir=tmp_path / "distilled",
        epochs=1.0,
        micro_batch_size=1,
        grad_accum=2,
        lr_lora=1e-2,
        lr_new_rows=1e-2,
        warmup_steps=1,
        lora_rank=4,
        lora_alpha=8,
        lora_dropout=0.0,  # dropout would make the two gradient paths differ
        precision="fp32",
        gradient_checkpointing=False,
        device="cpu",
        target_device="cpu",
        log_every=1,
        eval_every=2,
        checkpoint_every=2,
    )
    return {"tok": tok, "cfg": cfg, "rows": rows, "first_new": first_new, "dirs": dirs}


def test_position_terms_worked_example():
    # Drafter q = (0.5, 0.3, 0.2), target p = (0.2, 0.5, 0.3), the reply's next token is 1.
    # Acceptance: sum min(p, q) = 0.2 + 0.3 + 0.2 = 0.7, so the TVD loss is 1 - 0.7 = 0.3.
    # KL(p || q) = 0.2 ln(0.2/0.5) + 0.5 ln(0.5/0.3) + 0.3 ln(0.3/0.2) = 0.1938.
    # Cross-entropy on token 1: -ln 0.3 = 1.204. Top tokens: drafter 0, target 1 (= next token).
    zq = torch.log(torch.tensor([[0.5, 0.3, 0.2]]))
    zp = torch.log(torch.tensor([[0.2, 0.5, 0.3]]))
    y = torch.tensor([1])
    kl = 0.2 * math.log(0.2 / 0.5) + 0.5 * math.log(0.5 / 0.3) + 0.3 * math.log(0.3 / 0.2)
    per, sums = position_terms(zq, zp, y, "fkl")
    assert float(per[0]) == pytest.approx(kl, abs=1e-6) and kl == pytest.approx(0.1938, abs=1e-4)
    assert float(sums["alpha"]) == pytest.approx(0.7, abs=1e-6)
    assert float(sums["ce"]) == pytest.approx(-math.log(0.3), abs=1e-6)
    assert float(sums["top1"]) == 0.0 and float(sums["target_agree"]) == 1.0
    per, _ = position_terms(zq, zp, y, "tvd")
    assert float(per[0]) == pytest.approx(0.3, abs=1e-6)
    per, _ = position_terms(zq, zp, y, "ce")
    assert float(per[0]) == pytest.approx(-math.log(0.3), abs=1e-6)
    with pytest.raises(ValueError, match="loss"):
        position_terms(zq, zp, y, "rkl")


def test_records_may_be_cut_inside_the_thinking():
    check_reply_record(reply(7, thinking=True, cut=True))
    bad = reply(1)
    bad["finish_reason"] = None
    with pytest.raises(ValueError, match="finish_reason"):
        check_reply_record(bad)
    bad = reply(1, thinking=True)
    bad["thinking"] = "yes"
    with pytest.raises(ValueError, match="true or false"):
        check_reply_record(bad)


def test_layout_is_the_measurement_layout(world):
    tok = world["tok"]
    render, encode = hf_renderer(tok)
    done = reply_example(reply(2, thinking=True), render, encode, tok.eos_token)
    prompt = tok.decode(done.ids[: done.n_prompt])
    assert prompt.endswith("<|im_start|>assistant\n")
    assert tok.decode(done.ids[done.n_prompt :]).endswith("<|im_end|>")
    cut = reply_example(reply(7, thinking=True, cut=True), render, encode, tok.eos_token)
    tail = tok.decode(cut.ids[cut.n_prompt :])
    assert tail.startswith("<think>") and "<|im_end|>" not in tail  # no end token it never wrote


def test_load_data_splits_by_passage_and_counts(world):
    data = load_data(world["cfg"], world["tok"])
    st = data["stats"]
    train_ids = {e.id for e in data["train"]}
    val_ids = {e.id for ex in data["val_groups"].values() for e in ex}
    assert train_ids and val_ids and not train_ids & val_ids
    assert st["train"]["replies"] + sum(v["replies"] for v in st["val"].values()) == 40
    assert st["train"]["cut_at_limit"] + sum(v["cut_at_limit"] for v in st["val"].values()) == 6
    assert set(data["val_groups"]) <= {"urd think", "urd nothink", "eng think", "eng nothink"}


def _models(world):
    from transformers import AutoModelForCausalLM

    cfg = world["cfg"]
    target = AutoModelForCausalLM.from_pretrained(cfg.target_path, dtype=torch.float32).eval()
    drafter = AutoModelForCausalLM.from_pretrained(cfg.model_path, dtype=torch.float32)
    peft_model, handle = prepare_model(drafter, cfg, world["first_new"])
    # Move every LoRA B off zero so the gradients reach both LoRA matrices.
    with torch.no_grad():
        for n, p in peft_model.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.05)
    peft_model.train()
    return peft_model, handle, target


@pytest.mark.parametrize("loss", ["fkl", "tvd", "ce"])
def test_chunked_gradient_equals_the_full_logit_gradient(world, loss):
    cfg = world["cfg"].model_copy(update={"loss": loss, "loss_chunk": 5})
    data = load_data(cfg, world["tok"])
    batch = pad_batch([row_arrays(data["train"][:2]), row_arrays(data["train"][2:3])], 0)
    peft_model, handle, target = _models(world)
    trainable = [p for p in peft_model.parameters() if p.requires_grad]

    ids, labels, pos = (torch.tensor(a) for a in batch)
    sel = labels[:, 1:] != -100
    zd = peft_model(input_ids=ids, position_ids=pos, use_cache=False).logits[:, :-1][sel]
    with torch.no_grad():
        zt = target(input_ids=ids, position_ids=pos, use_cache=False).logits[:, :-1][sel]
    per, _ = position_terms(zd, zt, labels[:, 1:][sel], loss)
    n = int(sel.sum())
    (per.sum() / n).backward()
    want = [p.grad.clone() for p in trainable]
    for p in trainable:
        p.grad = None

    sums, k = distill_batch(peft_model, target, batch, cfg, weight=1.0 / n)
    assert k == n and sums["loss"] == pytest.approx(float(per.sum().detach()), rel=1e-5)
    for w, p in zip(want, trainable, strict=True):
        assert torch.allclose(p.grad, w, atol=1e-6, rtol=1e-4)
    assert handle.new_rows.grad is not None and handle.new_rows.grad.abs().sum() > 0


def test_a_drafter_equal_to_the_target_accepts_everything(world):
    cfg = world["cfg"].model_copy(update={"model_path": world["cfg"].target_path})
    (cfg.model_path / METADATA_FILE).write_text(
        json.dumps({"first_new_id": world["first_new"]}), encoding="utf-8"
    )
    ev = run_distill(cfg, log=lambda s: None, eval_only=True)["eval"]
    assert ev["all"]["alpha"] == pytest.approx(1.0, abs=1e-5)
    assert ev["all"]["fkl"] == pytest.approx(0.0, abs=1e-5) and ev["all"]["top1"] == 1.0


def test_run_distill_learns_and_resumes_exactly(world):
    cfg = world["cfg"].model_copy(update={"epochs": 3.0})
    before = run_distill(cfg, log=lambda s: None, eval_only=True)["eval"]["all"]
    full = run_distill(cfg, log=lambda s: None)
    assert full["finished"] and full["total_steps"] >= 4
    after = full["evals"][-1]["eval"]["all"]
    assert after["fkl"] < before["fkl"] and after["alpha"] > before["alpha"]
    log = [json.loads(x) for x in (cfg.output_dir / "train_log.jsonl").read_text().splitlines()]
    assert all(0 <= r["alpha"] <= 1 for r in log if "alpha" in r)
    total = full["total_steps"]
    final = torch.load(cfg.output_dir / "checkpoints" / f"ckpt-{total:07d}" / "lora.pt")

    split = cfg.model_copy(update={"output_dir": cfg.output_dir.parent / "split"})
    first = run_distill(split, log=lambda s: None, stop_at_step=2)
    assert not first["finished"] and first["final_step"] == 2
    second = run_distill(split, log=lambda s: None)
    assert second["resumed_from_step"] == 2 and second["finished"]
    resumed = torch.load(split.output_dir / "checkpoints" / f"ckpt-{total:07d}" / "lora.pt")
    for k, v in final.items():
        assert torch.equal(v, resumed[k]), k
    with pytest.raises(ValueError, match="loss"):
        run_distill(split.model_copy(update={"loss": "tvd"}), log=lambda s: None)


def test_merge_changes_only_the_new_rows_and_records_the_stage(world):
    cfg = world["cfg"].model_copy(update={"merged_dtype": "float32"})
    run_distill(cfg, log=lambda s: None)
    out = merge_distilled(cfg, log=lambda s: None)
    assert out["merge_max_logit_diff"] < 1e-3
    folder = cfg.output_dir / "model"
    meta = json.loads((folder / METADATA_FILE).read_text(encoding="utf-8"))
    assert meta["stage5_distill"]["step"] == out["step"] and "fkl" in meta["stage5_distill"]["note"]
    from transformers import AutoModelForCausalLM

    merged = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32)
    original = AutoModelForCausalLM.from_pretrained(cfg.model_path, dtype=torch.float32)
    a, b = merged.get_input_embeddings().weight, original.get_input_embeddings().weight
    n = world["first_new"]
    assert torch.equal(a[:n], b[:n]) and not torch.equal(a[n:], b[n:])


def test_config_refuses_an_unknown_loss(world):
    with pytest.raises(ValueError, match="fkl, tvd or ce"):
        DistillConfig(loss="rkl")


def test_cli_distill_and_merge(world, tmp_path):
    import yaml
    from typer.testing import CliRunner

    from zubaan import cli

    cfg = world["cfg"]
    path = tmp_path / "distill.yaml"
    path.write_text(
        yaml.safe_dump({"draft_distill": json.loads(cfg.model_dump_json())}), encoding="utf-8"
    )
    runner = CliRunner()
    r = runner.invoke(cli.app, ["draft", "distill", "--config", str(path), "--eval-only"])
    assert r.exit_code == 0, r.output
    assert "alpha" in r.output
    r = runner.invoke(cli.app, ["draft", "distill", "--config", str(path), "--steps", "2"])
    assert r.exit_code == 0, r.output
    assert "stopped early at step 2" in r.output
    r = runner.invoke(cli.app, ["draft", "merge", "--config", str(path)])
    assert r.exit_code == 0, r.output
    assert "trained to step 2" in r.output


def test_loop_cut_worked_example_and_trimmed_layout(world):
    from zubaan.draft.distill import loop_cut

    assert loop_cut("a b a b a b a b", n=2) == 11  # after the third "a b"
    assert loop_cut("a b c d e f", n=2) is None
    tok = world["tok"]
    render, encode = hf_renderer(tok)
    sentence = "one two three four five six seven eight nine. "
    rec = reply(1, lang="eng")
    rec["messages"][-1]["content"] = "Start. " + sentence * 6
    full = reply_example(rec, render, encode, tok.eos_token)
    cut = reply_example(rec, render, encode, tok.eos_token, trim_loops=True)
    assert len(cut) < len(full) and cut.ids == full.ids[: len(cut)]  # a prefix of the real reply
    tail = tok.decode(cut.ids[cut.n_prompt :])
    assert "<|im_end|>" not in tail and tail.count("one two") == 3
