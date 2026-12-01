"""Distillation of the target into the drafter on the target's own replies (Stage 5, chunk 5).

The drafter (the continued-pretraining drafter of chunk 3) learns to predict the Stage 4 model's
next-token distribution on the Stage 4 model's own greedy replies (chunk 4, ``draft.replies``).

**The text is laid out exactly as it is measured.** Each reply becomes the token sequence of
``audit.chat_text``: the chat template on the prompt (generation prompt, the record's thinking
switch), then the reply as the server returned it, tokenized on its own, then the end-of-turn
token only if the reply stopped by itself. So a reply cut at the token limit (often inside the
thinking) trains no end token it never wrote. Only reply tokens are trained.

**The loss compares two distributions at every reply position.** With target probabilities ``p``
and drafter probabilities ``q`` over the vocabulary at one position:

* ``fkl`` (default): KL(p || q) = sum_v p_v (log p_v - log q_v), the usual distillation loss;
* ``tvd``: 1/2 sum_v |p_v - q_v| = 1 - sum_v min(p_v, q_v), which is one minus the acceptance
  probability of speculative sampling at that position, so it targets acceptance directly;
* ``ce``: -log q_y on the target's own token y, the plain baseline (the replies are greedy, so y
  is the target's top token: this trains the drafter's top choice toward the target's).

The loss is a mean over the reply positions of a whole optimizer step, as in Stage 4. Each step
also logs ``alpha`` (mean of sum_v min(p_v, q_v)), ``top1`` (the drafter's top token is the
target's: what greedy speculative decoding accepts) and ``target_agree`` (the target's top token
is the reply's next token; near 1 unless fp16 kernels or tokenization differ from the server's).

**Two GPUs** (plan change of 2026-11-29): the drafter trains on ``device``, the frozen fp16 target
runs on ``target_device``. The target's final hidden states stay on its GPU; for each chunk of
``loss_chunk`` positions its output head makes the fp16 logits there and only those cross to the
drafter's GPU. The 161,669-column logits are never held for a whole row: the drafter's loss is
computed chunk by chunk against detached hidden states, its gradient collected, then pushed
through the drafter's body once. One GPU (both devices the same) works the same way.

Training, checkpoints, Hub upload, resume and merge reuse Stage 4's (``tune.sft``): LoRA on the
attention and MLP projections plus the new rows in their own tensor.

Torch, transformers and peft are imported inside the functions that need them.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from zubaan.adapt.cpt import (
    TrainingDiverged,
    latest_checkpoint,
    load_checkpoint,
    lr_at,
    prune_checkpoints,
    save_checkpoint,
)
from zubaan.audit.chat_text import chat_text
from zubaan.config import DistillConfig
from zubaan.tune.data import (
    IGNORE,
    Encode,
    Example,
    Render,
    RowSampler,
    file_sha256,
    hf_renderer,
    is_validation,
    pack,
    pad_batch,
    row_arrays,
    total_steps,
)
from zubaan.tune.filters import has_loop
from zubaan.tune.sft import (
    _autocast,
    build_optimizer,
    check_packing,
    check_resume_compatible,
    first_new_id_of,
    merge_tuned,
    prepare_model,
    trained_targets,
)

LOSSES = ("fkl", "tvd", "ce")
METRICS = ("loss", "alpha", "top1", "target_agree", "fkl", "ce")
RESUME_FIELDS = (
    "max_len",
    "val_share",
    "loss",
    "trim_loops",
    "epochs",
    "micro_batch_size",
    "grad_accum",
    "lr_lora",
    "train_new_rows",
    "lr_new_rows",
    "warmup_steps",
    "min_lr_ratio",
    "lora_rank",
    "lora_alpha",
    "precision",
    "seed",
)
STAGE_KEY = "stage5_distill"


# data -------------------------------------------------------------------------------------------


def check_reply_record(record: dict) -> None:
    """Raise ValueError unless ``record`` is a usable reply record (notebook 20's format).

    Unlike Stage 4's ``check_record``, a thinking reply need not close its think block: replies
    cut at the token limit are the target's real output and are kept.
    """
    rid = record.get("id", "?")
    for key in ("id", "lang", "thinking", "messages"):
        if key not in record:
            raise ValueError(f"record {rid} has no '{key}'")
    if not isinstance(record["thinking"], bool):
        raise ValueError(f"record {rid}: thinking must be true or false")
    messages = record["messages"]
    if len(messages) < 2 or messages[-1].get("role") != "assistant":
        raise ValueError(f"record {rid}: the last of at least 2 messages must be assistant")
    if not (messages[-1].get("content") or "").strip():
        raise ValueError(f"record {rid}: empty reply")
    if record.get("finish_reason") not in ("stop", "length"):
        raise ValueError(f"record {rid}: finish_reason must be stop or length")


def load_replies(path: Path) -> list[dict]:
    """Reply records from a JSONL file, each checked; ids must be unique."""
    records = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                check_reply_record(rec)
                records.append(rec)
    ids = [r["id"] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate record ids")
    if not records:
        raise ValueError(f"{path} holds no replies")
    return records


def loop_cut(text: str, n: int = 8, max_repeats: int = 2) -> int | None:
    """Where a looping reply is cut by ``trim_loops``: the end of the first run of ``n``
    whitespace-separated words that occurs for the ``max_repeats + 1``-th time, or None.

    The kept text holds the loop's first repetitions, so the drafter still learns that the target
    repeats itself, without the hundreds of tokens of the same sentence that follow. Example
    (n = 2, max_repeats = 2): "a b a b a b a b" is cut after the third "a b", at character 11.
    """
    words = list(re.finditer(r"\S+", text))
    seen: dict[tuple[str, ...], int] = {}
    for i in range(len(words) - n + 1):
        key = tuple(w.group() for w in words[i : i + n])
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > max_repeats:
            return words[i + n - 1].end()
    return None


def reply_example(
    record: dict, render: Render, encode: Encode, eos: str, trim_loops: bool = False
) -> Example:
    """One reply as the token layout of ``audit.chat_text``: prompt, raw reply, end token if the
    reply stopped by itself. ``n_prompt`` marks where the trained reply starts.

    With ``trim_loops`` a looping reply (Stage 4's test) is cut at ``loop_cut`` and treated as
    unfinished: a prefix of the target's real output, with no end token.
    """
    reply = record["messages"][-1]["content"]
    finish = record.get("finish_reason")
    if trim_loops and has_loop(reply):
        cut = loop_cut(reply)
        if cut is not None:
            reply, finish = reply[:cut], "length"
    rec = {
        "prompt_id": record["id"],
        "reply_lang": record["lang"],
        "thinking": record["thinking"],
        "reply": reply,
        "finish_reason": finish,
    }
    text = chat_text(rec, record["messages"][:-1], render, encode, eos)
    return Example(record["id"], text.ids, text.reply_start)


def group_of(record: dict) -> str:
    """The evaluation group of a record: language and thinking mode, e.g. ``urd think``."""
    return f"{record['lang']} {'think' if record['thinking'] else 'nothink'}"


def encode_replies(
    records: Sequence[dict],
    render: Render,
    encode: Encode,
    eos: str,
    max_len: int,
    trim_loops: bool = False,
) -> tuple[list[Example], dict]:
    """Tokenize reply records; drop (and count) those longer than ``max_len`` tokens."""
    if max_len < 8:
        raise ValueError("max_len must be at least 8 tokens")
    examples, too_long, lengths = [], 0, []
    for rec in records:
        ex = reply_example(rec, render, encode, eos, trim_loops)
        if len(ex) > max_len:
            too_long += 1
            continue
        examples.append(ex)
        lengths.append(len(ex))
    lengths.sort()
    kept = {e.id for e in examples}
    used = [r for r in records if r["id"] in kept]
    stats = {
        "replies": len(examples),
        "dropped_too_long": too_long,
        "tokens": sum(lengths),
        "trained_tokens": sum(e.n_trained for e in examples),
        "median_tokens": lengths[len(lengths) // 2] if lengths else 0,
        "max_tokens": lengths[-1] if lengths else 0,
        "cut_at_limit": sum(r.get("finish_reason") == "length" for r in used),
        "loops": sum(has_loop(r["messages"][-1]["content"]) for r in used),
        "groups": {g: sum(group_of(r) == g for r in used) for g in sorted(map(group_of, used))},
    }
    return examples, stats


def load_data(cfg: DistillConfig, tokenizer) -> dict:
    """Read, split (Stage 4's rule: by passage), tokenize and pack. Deterministic for a file.

    Validation examples are packed per group (language and thinking mode) so the evaluation
    reports each group on its own.
    """
    render, encode = hf_renderer(tokenizer)
    eos = tokenizer.eos_token
    if not eos:
        raise ValueError("the tokenizer has no eos token (Qwen3: <|im_end|>)")
    records = load_replies(cfg.train_file)
    train_recs = [r for r in records if not is_validation(r, cfg.val_share)]
    val_recs = [r for r in records if is_validation(r, cfg.val_share)]
    train_ex, train_stats = encode_replies(
        train_recs, render, encode, eos, cfg.max_len, cfg.trim_loops
    )
    val_groups: dict[str, list[Example]] = {}
    val_stats = {}
    for g in sorted({group_of(r) for r in val_recs}):
        # Held-out replies are never trimmed: they are measured as the target wrote them.
        ex, st = encode_replies(
            [r for r in val_recs if group_of(r) == g], render, encode, eos, cfg.max_len
        )
        if ex:
            val_groups[g] = ex
            val_stats[g] = st
    train_rows = pack([len(e) for e in train_ex], cfg.max_len)
    fill = train_stats["tokens"] / (len(train_rows) * cfg.max_len) if train_rows else 0.0
    return {
        "train": train_ex,
        "train_rows": train_rows,
        "val_groups": val_groups,
        "stats": {
            "file": str(cfg.train_file),
            "train": {**train_stats, "rows": len(train_rows), "row_fill": round(fill, 4)},
            "val": val_stats,
        },
        "fingerprint": {
            "train_file_sha256": file_sha256(cfg.train_file),
            "train_rows": len(train_rows),
        },
    }


# the loss -----------------------------------------------------------------------------------------


def position_terms(draft_logits, target_logits, next_ids, loss: str):
    """Per-position loss (with gradient) and the metric sums for one chunk of positions.

    ``draft_logits`` and ``target_logits`` are (n, V); ``next_ids`` (n,) the reply's next tokens.
    Returns ``(loss_per_position, sums)`` where ``sums`` holds float tensors (no gradient) for
    ``alpha``, ``top1``, ``target_agree``, ``fkl`` and ``ce``, summed over the n positions.
    """
    import torch
    import torch.nn.functional as F

    if loss not in LOSSES:
        raise ValueError(f"loss must be one of {LOSSES}")
    log_q = F.log_softmax(draft_logits.float(), dim=-1)
    with torch.no_grad():
        log_p = F.log_softmax(target_logits.float(), dim=-1)
        p = log_p.exp()
    ce = -log_q.gather(-1, next_ids[:, None]).squeeze(-1)
    if loss == "fkl":
        per = F.kl_div(log_q, log_p, log_target=True, reduction="none").sum(-1)
    elif loss == "tvd":
        per = 0.5 * (p - log_q.exp()).abs().sum(-1)
    else:
        per = ce
    with torch.no_grad():
        q = log_q.exp()
        t_top = target_logits.argmax(-1)
        sums = {
            "alpha": torch.minimum(p, q).sum(-1).sum(),
            "top1": (draft_logits.argmax(-1) == t_top).float().sum(),
            "target_agree": (t_top == next_ids).float().sum(),
            "fkl": (p * (log_p - log_q)).sum(-1).sum(),
            "ce": ce.detach().sum(),
        }
    return per, sums


def _base(model):
    """The plain causal LM inside a peft wrapper (or the model itself)."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def hidden_states(model, ids, positions):
    """Final hidden states (after the last norm) of a packed batch, no output head."""
    return _base(model).model(input_ids=ids, position_ids=positions, use_cache=False)[0]


def output_head(model):
    """The output head; for the drafter it carries the new-rows hook of ``attach_new_rows``."""
    return _base(model).get_output_embeddings()


def batch_tensors(batch, device: str):
    """Ids and positions of a padded batch, the trained-position mask and the next tokens.

    Position ``i`` predicts token ``i + 1``; it is trained when that token is a reply token.
    """
    import torch

    ids, labels, positions = batch
    x = torch.tensor(ids, dtype=torch.long, device=device)
    y = torch.tensor(labels, dtype=torch.long, device=device)
    pos = torch.tensor(positions, dtype=torch.long, device=device)
    nxt = y[:, 1:]
    sel = nxt != IGNORE
    return x, pos, sel, nxt[sel]


def distill_batch(
    drafter,
    target,
    batch,
    cfg: DistillConfig,
    weight: float | None = None,
    scaler=None,
) -> tuple[dict, int]:
    """Metric sums of one padded batch, and its trained positions.

    With ``weight`` set the loss is backpropagated: each chunk's loss sum times ``weight`` (one
    over the trained positions of the whole step) goes into the gradient of the drafter's hidden
    states, which then flows through the drafter's body in one backward pass. Without it the
    batch is only measured (evaluation).
    """
    import torch

    x, pos, sel, nxt = batch_tensors(batch, cfg.device)
    n = int(sel.sum())
    if n == 0:
        return {}, 0
    tdev = cfg.target_device
    with torch.no_grad():
        h_t = hidden_states(target, x.to(tdev), pos.to(tdev))[:, :-1][sel.to(tdev)]
    train = weight is not None
    with torch.set_grad_enabled(train), _autocast(cfg.precision, cfg.device):
        h_d = hidden_states(drafter, x, pos)[:, :-1][sel]
    h_leaf = h_d.detach().requires_grad_(train)
    d_head, t_head = output_head(drafter), output_head(target)
    sums = {k: 0.0 for k in METRICS}
    for s in range(0, n, cfg.loss_chunk):
        e = min(n, s + cfg.loss_chunk)
        with torch.no_grad():
            z_t = t_head(h_t[s:e]).to(cfg.device)
        with torch.set_grad_enabled(train):
            with _autocast(cfg.precision, cfg.device):
                z_d = d_head(h_leaf[s:e])
            per, chunk = position_terms(z_d, z_t, nxt[s:e], cfg.loss)
            loss_sum = per.sum()
        if not torch.isfinite(loss_sum):
            raise TrainingDiverged(
                f"distillation loss is {loss_sum.item()}; with fp16 this is usually an overflow: "
                "set precision: fp32 and rerun the smoke test"
            )
        if train:
            scaled = loss_sum * weight
            (scaler.scale(scaled) if scaler is not None else scaled).backward()
        sums["loss"] += float(loss_sum.detach())
        for k, v in chunk.items():
            sums[k] += float(v)
    if train:
        h_d.backward(h_leaf.grad)
    return sums, n


def _batches(examples: Sequence[Example], rows, size: int, pad_id: int) -> list:
    out = []
    for i in range(0, len(rows), size):
        arrays = [row_arrays([examples[j] for j in row]) for row in rows[i : i + size]]
        out.append(pad_batch(arrays, pad_id))
    return out


def evaluate(drafter, target, val_batches: dict, cfg: DistillConfig) -> dict:
    """Mean metrics per reply position on held-out replies, per group and over all groups."""
    import torch

    was_training = drafter.training
    drafter.eval()
    out, total, total_n = {}, dict.fromkeys(METRICS, 0.0), 0
    try:
        with torch.no_grad():
            for group, batches in val_batches.items():
                sums, n = dict.fromkeys(METRICS, 0.0), 0
                for batch in batches:
                    s, k = distill_batch(drafter, target, batch, cfg)
                    for m in s:
                        sums[m] += s[m]
                    n += k
                if n:
                    out[group] = {**{m: sums[m] / n for m in METRICS}, "positions": n}
                    for m in METRICS:
                        total[m] += sums[m]
                    total_n += n
    finally:
        drafter.train(was_training)
    if total_n:
        out["all"] = {**{m: total[m] / total_n for m in METRICS}, "positions": total_n}
    return out


# training -----------------------------------------------------------------------------------------


def train(
    drafter,
    target,
    handle,
    sampler: RowSampler,
    examples: Sequence[Example],
    cfg: DistillConfig,
    pad_id: int,
    start_step: int = 0,
    optimizer=None,
    scaler=None,
    val_batches: dict | None = None,
    on_checkpoint: Callable[[Path, int], None] | None = None,
    checkpoint_meta: dict | None = None,
    log: Callable[[str], None] = print,
    log_path: Path | None = None,
    max_steps: int | None = None,
) -> dict:
    """Optimizer steps ``start_step .. total``; returns a summary with the history.

    The same loop as Stage 4's ``tune.sft.train`` (schedule, clipping, fp16 scaler, checkpoints,
    log), with ``distill_batch`` as the loss.
    """
    import torch

    per_step = cfg.micro_batch_size * cfg.grad_accum
    total = total_steps(len(sampler), per_step, cfg.epochs)
    stop = total if max_steps is None else min(total, start_step + max_steps)
    if optimizer is None:
        optimizer = build_optimizer(drafter, handle, cfg)
    ckpt_dir = cfg.output_dir / "checkpoints"
    warmup = min(cfg.warmup_steps, total)
    history: list[dict] = []
    t0, tokens_since, steps_since = time.time(), 0, 0
    drafter.train()

    def write(row: dict) -> None:
        history.append(row)
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(row) + "\n")

    for step in range(start_step, stop):
        for group in optimizer.param_groups:
            peak = cfg.lr_new_rows if group["name"] == "new" else cfg.lr_lora
            group["lr"] = lr_at(step, total, peak, warmup, cfg.min_lr_ratio)
        rows = sampler.rows_at(step * per_step, per_step)
        batches = _batches(examples, rows, cfg.micro_batch_size, pad_id)
        n_step = sum(trained_targets(b[1]) for b in batches)
        sums = dict.fromkeys(METRICS, 0.0)
        for batch in batches:
            s, k = distill_batch(drafter, target, batch, cfg, 1.0 / max(n_step, 1), scaler)
            for m in s:
                sums[m] += s[m]
            if k:
                tokens_since += sum(len(r) for r in batch[0])

        params = [p for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
        if scaler is not None:
            scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm))
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        done = step + 1
        steps_since += 1

        if done % cfg.log_every == 0 or done == stop:
            dt = max(time.time() - t0, 1e-9)
            row = {
                "step": done,
                **{m: sums[m] / max(n_step, 1) for m in METRICS},
                "step_seconds": dt / steps_since,
                "lr_lora": optimizer.param_groups[0]["lr"],
                "grad_norm": grad_norm,
                "reply_tokens": n_step,
                "epoch": sampler.epoch_of(done * per_step),
                "tokens_per_s": tokens_since / dt,
            }
            if cfg.device.startswith("cuda"):
                row["gpu_mem_gb"] = torch.cuda.max_memory_allocated(cfg.device) / 1e9
                row["target_gpu_mem_gb"] = torch.cuda.max_memory_allocated(cfg.target_device) / 1e9
            write(row)
            log(
                f"step {done}/{total} loss {row['loss']:.4f} alpha {row['alpha']:.3f} "
                f"top1 {row['top1']:.3f} grad {grad_norm:.2f} epoch {row['epoch']:.2f} "
                f"{row['tokens_per_s']:.0f} tok/s"
            )
            t0, tokens_since, steps_since = time.time(), 0, 0
        if val_batches and (done % cfg.eval_every == 0 or done == stop):
            metrics = evaluate(drafter, target, val_batches, cfg)
            write({"step": done, "eval": metrics})
            alphas = {g: round(v["alpha"], 4) for g, v in metrics.items()}
            log(f"step {done} eval alpha {json.dumps(alphas)}")
        if done % cfg.checkpoint_every == 0 or done == stop:
            path = save_checkpoint(ckpt_dir, done, drafter, handle, optimizer, scaler, cfg)
            if checkpoint_meta:
                meta_file = path / "meta.json"
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                meta.update(checkpoint_meta)
                meta_file.write_text(
                    json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n"
                )
            prune_checkpoints(ckpt_dir, cfg.keep_checkpoints)
            if on_checkpoint is not None:
                on_checkpoint(path, done)

    return {"final_step": stop, "total_steps": total, "finished": stop == total, "history": history}


def _load(path: Path, dtype, factory: Callable[[], object] | None):
    if factory is not None:
        return factory()
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(path, dtype=dtype)


def run_distill(
    cfg: DistillConfig,
    log: Callable[[str], None] = print,
    max_steps: int | None = None,
    stop_at_step: int | None = None,
    eval_only: bool = False,
    drafter_factory: Callable[[], object] | None = None,
    target_factory: Callable[[], object] | None = None,
    uploader: Callable[[Path, int], None] | None = None,
    downloader: Callable[[Path], Path | None] | None = None,
) -> dict:
    """Load both models and the replies, check them, train (or only evaluate), checkpoint, resume.

    The drafter must pass the drafter gate against the target (same tokenizer, same rows).
    ``eval_only`` measures the untrained-by-distillation drafter on the held-out replies and
    returns without training (the baseline row of the eval curve). With ``hub_repo`` set,
    checkpoints go to that private repo and a checkpoint found there is used to resume.
    """
    import torch
    from transformers import AutoTokenizer

    from zubaan.adapt.pipeline import download_hub_checkpoint, make_hub_uploader
    from zubaan.draft.build import check_drafter_matches_target

    if max_steps is not None and stop_at_step is not None:
        raise ValueError("give max_steps or stop_at_step, not both")
    for dev in (cfg.device, cfg.target_device):
        if dev.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"device {dev} needs a GPU (Kaggle: GPU T4 x2)")
    gate = check_drafter_matches_target(cfg.model_path, str(cfg.target_path))
    log(f"Drafter gate passed: {json.dumps(gate)}")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_path)
    data = load_data(cfg, tokenizer)
    log(f"Data: {json.dumps(data['stats'])}")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    torch.manual_seed(cfg.seed)
    t0 = time.time()
    half = cfg.precision == "fp16"
    target = _load(cfg.target_path, torch.float16 if half else torch.float32, target_factory)
    target = (target.half() if half else target.float()).to(cfg.target_device).eval()
    for p in target.parameters():
        p.requires_grad_(False)
    drafter = _load(cfg.model_path, torch.float32, drafter_factory).float().to(cfg.device)
    log(f"Models loaded in {time.time() - t0:.0f} s")
    packing_diff = check_packing(drafter, data["train"], cfg.device)
    log(f"Packing check (float32): max logit difference {packing_diff:.2e}")
    if half:
        drafter = drafter.half()
    if cfg.device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(cfg.device)
    peft_model, handle = prepare_model(drafter, cfg, first_new_id_of(cfg.model_path))
    val_batches = {
        g: _batches(ex, pack([len(e) for e in ex], cfg.max_len), cfg.micro_batch_size, pad_id)
        for g, ex in data["val_groups"].items()
    }
    summary = {
        "model_path": str(cfg.model_path),
        "target_path": str(cfg.target_path),
        "gate": gate,
        "data": data["stats"],
        "loss": cfg.loss,
        "packing_max_logit_diff": packing_diff,
    }
    if eval_only:
        summary["eval"] = evaluate(peft_model, target, val_batches, cfg)
        log(f"Eval only: {json.dumps(summary['eval'])}")
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        (cfg.output_dir / "eval_only.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
        )
        return summary

    optimizer = build_optimizer(peft_model, handle, cfg)
    scaler = torch.amp.GradScaler("cuda") if half and cfg.device.startswith("cuda") else None
    ckpt_dir = cfg.output_dir / "checkpoints"
    if uploader is None and cfg.hub_repo:
        uploader = make_hub_uploader(cfg.hub_repo, cfg.hub_private, cfg.milestone_every, log)
    if downloader is None and cfg.hub_repo:

        def downloader(directory: Path) -> Path | None:
            return download_hub_checkpoint(cfg.hub_repo, directory)

    start = 0
    if cfg.resume:
        ckpt = latest_checkpoint(ckpt_dir)
        if ckpt is None and downloader is not None:
            ckpt = downloader(ckpt_dir)
        if ckpt is not None:
            check_resume_compatible(ckpt, cfg, data["fingerprint"], RESUME_FIELDS)
            start = load_checkpoint(ckpt, peft_model, handle, optimizer, scaler)
            log(f"Resumed from {ckpt.name} (step {start})")
    if stop_at_step is not None:
        max_steps = max(0, stop_at_step - start)

    sampler = RowSampler(data["train_rows"], cfg.seed)
    result = train(
        peft_model,
        target,
        handle,
        sampler,
        data["train"],
        cfg,
        pad_id,
        start_step=start,
        optimizer=optimizer,
        scaler=scaler,
        val_batches=val_batches,
        on_checkpoint=uploader,
        checkpoint_meta={"data": data["fingerprint"]},
        log=log,
        log_path=cfg.output_dir / "train_log.jsonl",
        max_steps=max_steps,
    )
    summary.update(
        resumed_from_step=start,
        final_step=result["final_step"],
        total_steps=result["total_steps"],
        finished=result["finished"],
        evals=[h for h in result["history"] if "eval" in h],
    )
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    (cfg.output_dir / "distill_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    return summary


def merge_distilled(
    cfg: DistillConfig,
    checkpoint: Path | None = None,
    out_dir: Path | None = None,
    log: Callable[[str], None] = print,
    downloader: Callable[[Path], Path | None] | None = None,
) -> dict:
    """Fold the distillation LoRA and rows into the drafter and save it (``tune.sft.merge_tuned``:
    logits checked, frozen rows checked, tokenizer files unchanged), with a ``stage5_distill``
    metadata entry."""
    note = f"Distilled from {cfg.target_path} on its own replies ({cfg.loss} loss), merged."
    return merge_tuned(cfg, checkpoint, out_dir, log, downloader, STAGE_KEY, note)
