"""Run configuration. Every command can be driven from a YAML file so runs are reproducible."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class AuditConfig(BaseModel):
    tokenizer: str = Field(description="Hugging Face repo id or local path")
    corpus: Path = Field(description="UTF-8 text file, one text per line, target language")
    reference_corpus: Path | None = Field(
        default=None, description="Parallel corpus in the reference language (e.g. English)"
    )
    normalize: bool = True
    max_texts: int | None = None


class CompareConfig(BaseModel):
    models: list[str] = Field(description="Tokenizers to compare (HF repo ids or local paths)")
    corpus: Path = Field(description="Target-language file, one text per line")
    reference_corpus: Path = Field(description="Parallel reference-language file")
    normalize: bool = True
    max_texts: int | None = None
    output_dir: Path = Path("reports")


class AcceptanceConfig(BaseModel):
    draft: str = Field(description="Draft (small) model repo id or path")
    target: str = Field(description="Target (verifier) model; must share the draft's vocabulary")
    corpus: Path | None = Field(
        default=None, description="Target-language file, one text per line (or give chat)"
    )
    reference_corpus: Path | None = Field(default=None, description="Parallel reference file")
    chat: Path | None = Field(
        default=None,
        description="Chat check result of the target (zubaan tune check JSON): measure on its "
        "replies, reply tokens only, instead of a corpus",
    )
    prompts: Path | None = Field(
        default=None, description="Prompt file the chat check used (default: chat check v1)"
    )
    target_lang: str = "urd"
    reference_lang: str = "eng"
    normalize: bool = True
    max_texts: int | None = 50
    dtype: str = Field(default="bfloat16", description="float32 | bfloat16 | float16")
    device: str = "cpu"
    mode: str = Field(default="joint", description="joint (both loaded) | sequential")
    chunk_size: int = 16
    draft_cost: float | None = Field(
        default=None, description="Draft step time / target step time; None = parameter ratio"
    )
    output: Path = Path("reports/acceptance.json")

    @model_validator(mode="after")
    def _one_source(self) -> AcceptanceConfig:
        if (self.corpus is None) == (self.chat is None):
            raise ValueError("give exactly one of corpus and chat")
        return self


class UrduCorpusConfig(BaseModel):
    """Build the Urdu training text for tokenizer extension (zubaan data urdu)."""

    raw_dir: Path = Field(default=Path("data/raw"), description="Where the source is downloaded")
    out_dir: Path = Path("data/urdu")
    flores: Path = Field(
        default=Path("data/flores_urd.txt"),
        description="Evaluation sentences that must not appear in the training text",
    )
    max_mb: float | None = Field(
        default=100.0, description="Stop after this many MB of training text (None = all)"
    )
    heldout_percent: float = 1.0
    min_words: int = 5
    min_urdu_fraction: float = 0.7


class ExtendConfig(BaseModel):
    base_model: str
    corpus: Path
    heldout: Path | None = Field(default=None, description="Held-out Urdu lines for measuring")
    eval_urdu: Path = Path("data/flores_urd.txt")
    eval_english: Path = Path("data/flores_eng.txt")
    n_new_tokens: int = 10_000
    sizes: list[int] = Field(
        default=[5_000, 10_000, 20_000, 32_000], description="Vocabulary sizes to compare"
    )
    max_lines: int | None = Field(default=None, description="Use only the first N training lines")
    min_count: int = Field(default=2, description="A merge must save at least this many tokens")
    merges_file: Path = Path("outputs/extend/merges.json")
    # Quality evaluation (zubaan extend quality). Weights come from base_model; the tokenizer
    # the merges were learned on comes from tokenizer_model (default: base_model) and must be
    # identical to the weights' own tokenizer.
    tokenizer_model: str | None = None
    eval_sizes: list[int] = Field(default=[10_000, 20_000], description="New-token counts to test")
    init_methods: list[str] = Field(default=["mean", "random", "focus"])
    dtype: str = Field(default="float32", description="float32 | bfloat16 | float16")
    device: str = "cpu"
    quality_texts: int | None = Field(default=300, description="Texts per BPC set (None = all)")
    max_chars: int = Field(default=400, description="Skip BPC texts longer than this")
    belebele_questions: int | None = Field(default=100, description="Per language (None = 900)")
    batch_size: int = 2
    max_batch_tokens: int = Field(
        default=2048, description="Cap on padded tokens per forward pass (bounds GPU memory)"
    )
    focus_lines: int = Field(default=30_000, description="Corpus lines used for FOCUS vectors")
    focus_dim: int = 100
    seed: int = 0
    quality_output: Path = Path("reports/extend_quality.json")
    init_method: str = Field(default="mean", description="mean | focus | random")
    output_dir: Path = Field(
        default=Path("outputs/extend"),
        description="Tokenizer goes to <output_dir>/tokenizer, the model to <output_dir>/model",
    )
    model_dtype: str = Field(
        default="bfloat16", description="dtype of the saved model (Qwen3's own dtype)"
    )


class ExportConfig(BaseModel):
    """Export an extended model: GGUF (with a tokenizer parity check), Ollama, vLLM."""

    model_dir: Path = Field(
        default=Path("outputs/extend/model"), description="Folder written by 'zubaan extend build'"
    )
    base_model: str = Field(
        default="Qwen/Qwen3-1.7B", description="The model that was extended (tokenizer reference)"
    )
    output_dir: Path = Path("outputs/export")
    name: str = Field(default="qwen3-urdu", description="Prefix of the exported file names")
    llama_cpp_dir: Path = Field(
        default=Path("tools/llama.cpp-b12477"), description="llama.cpp checkout (converter script)"
    )
    llama_cpp_bin: Path | None = Field(
        default=None, description="Folder with llama-quantize and friends (default: <dir>/bin)"
    )
    python: str | None = Field(default=None, description="Python used to run the converter")
    outtype: str = "f16"
    quants: list[str] = Field(default=["Q4_K_M", "Q8_0"])
    calibration: Path = Field(
        default=Path("data/urdu/urdu_train.txt"),
        description="Urdu text for the importance matrix (never generic English)",
    )
    calibration_chars: int = 200_000
    imatrix_chunks: int = 40
    imatrix_ctx: int = 512
    threads: int | None = None
    parity_urdu: Path = Path("data/flores_urd.txt")
    parity_english: Path = Path("data/flores_eng.txt")
    max_parity_texts: int | None = Field(default=None, description="Per language (None = all)")
    parity_workers: int = 4
    max_model_len: int = 4096
    force: bool = Field(default=False, description="Rebuild files that already exist")
    # zubaan export check: generation samples and quantization cost (KL divergence vs f16)
    check_urdu: Path = Field(
        default=Path("data/flores_urd.txt"), description="Urdu text for the KL divergence check"
    )
    check_english: Path = Path("data/flores_eng.txt")
    check_chunks: int = Field(default=20, ge=1, description="llama-perplexity chunks per language")
    check_ctx: int = Field(default=512, ge=8)
    check_n_predict: int = Field(default=80, ge=1, description="Tokens per generation sample")
    check_scratch: Path | None = Field(
        default=None, description="Folder for the large f16 logits file (default: in output_dir)"
    )


class AdaptConfig(BaseModel):
    """Stage 3: continued pretraining of an extended model (zubaan adapt prepare | run)."""

    # Inputs
    model_path: Path = Field(
        default=Path("outputs/extend/model"), description="Folder written by 'zubaan extend run'"
    )
    urdu_corpus: Path = Path("data/urdu/urdu_train.txt")
    heldout: Path = Field(
        default=Path("data/urdu/urdu_heldout.txt"), description="Urdu lines for the eval curve"
    )
    english_corpus: Path = Field(
        default=Path("data/english/english_replay.txt"),
        description="English replay text; built from English Wikipedia if missing",
    )
    english_mb: float = Field(default=12.0, description="Size of the English replay text")
    guard_urdu: list[Path] = Field(
        default=[Path("data/flores_urd.txt")],
        description="Urdu evaluation texts no training line may copy (add the FLORES dev split)",
    )
    guard_english: list[Path] = [Path("data/flores_eng.txt")]
    guard_belebele: bool = Field(
        default=True, description="Also guard against Belebele passages (needs the datasets pkg)"
    )
    drop_overlaps: bool = Field(
        default=True, description="Drop training lines that overlap evaluation text (else raise)"
    )
    control: bool = Field(
        default=False,
        description=(
            "Control run (decision 6): model_path is the BASE model with its own tokenizer, "
            "no new rows, LoRA only (phase_a_steps must be 0)"
        ),
    )
    data_dir: Path = Field(default=Path("data/adapt"), description="Token blocks go here")
    block_size: int = 1024
    english_replay_ratio: float = Field(default=0.1, description="Share of English blocks")
    # Training
    output_dir: Path = Path("outputs/adapted")
    first_new_id: int | None = Field(
        default=None, description="First new token id (default: read from the model folder)"
    )
    phase_a_steps: int = Field(default=150, description="Optimizer steps training only new rows")
    phase_b_steps: int = Field(default=800, description="Steps training LoRA and the new rows")
    # 2 x 16 blocks of 1024 tokens = about 33k tokens per step, so about 470 steps per epoch
    micro_batch_size: int = 2
    grad_accum: int = 16
    lr_new_rows: float = 1e-3
    lr_lora: float = 2e-4
    warmup_steps: int = 50
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    lora_rank: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    precision: str = Field(default="fp16", description="fp16 (autocast) | fp32")
    gradient_checkpointing: bool = True
    device: str = "cuda"
    seed: int = 0
    # Monitoring, checkpoints, resume
    log_every: int = 10
    eval_every: int = 200
    eval_texts: int = 200
    eval_max_chars: int = 400
    checkpoint_every: int = 100
    keep_checkpoints: int = 2
    milestone_every: int = Field(
        default=0,
        description="Also keep a permanent copy of every Nth checkpoint on the Hub (0 = off)",
    )
    resume: bool = True
    hub_repo: str | None = Field(
        default=None, description="Private Hub repo for checkpoints, e.g. user/zubaan-qwen3-ckpt"
    )
    hub_private: bool = True
    # Merge and save (zubaan adapt merge)
    merged_dtype: str = Field(
        default="bfloat16", description="dtype of the saved model (Qwen3's own dtype)"
    )


class EvaluateConfig(BaseModel):
    """Stage 3 evaluation: score saved model folders on the same texts (zubaan adapt eval).

    Defaults reproduce the Stage 2 protocol (1000 texts of at most 400 characters per set, all
    900 Belebele questions, float32), so the rows can sit next to the Stage 2 table.
    """

    models: dict[str, str] = Field(
        description="Name -> model folder or Hub id, in table order. The first is the reference",
    )
    untrained: str | None = Field(
        default=None, description="Name of the extended model before training (for the checks)"
    )
    adapted: str | None = Field(default=None, description="Name of the adapted model")
    heldout: Path = Path("data/urdu/urdu_heldout.txt")
    eval_urdu: Path = Path("data/flores_urd.txt")
    eval_english: Path = Path("data/flores_eng.txt")
    quality_texts: int | None = Field(default=1000, description="Texts per BPC set (None = all)")
    max_chars: int = 400
    belebele_questions: int | None = Field(default=None, description="Per language (None = 900)")
    dtype: str = Field(default="float32", description="float32 | bfloat16 | float16")
    device: str = "cuda"
    batch_size: int = 4
    max_batch_tokens: int = 2048
    output: Path = Path("reports/adapt_quality.json")
    english_tolerance: float = Field(
        default=0.02, description="Allowed English bits per character above the reference"
    )


class ChatCheckConfig(BaseModel):
    """Stage 4: chat-behavior check of one served model (zubaan tune check)."""

    label: str = Field(description="Name of the model in the results, e.g. base or stage3")
    server_url: str = "http://127.0.0.1:8080"
    model: str = Field(default="model", description="Served model name sent in each request")
    gguf: Path | None = Field(
        default=None,
        description="Start llama-server on this GGUF for the run (else use a running server)",
    )
    llama_cpp_dir: Path = Path("tools/llama.cpp-b12477")
    llama_cpp_bin: Path | None = None
    threads: int | None = None
    ctx_size: int = Field(default=4096, description="llama-server context (prompt + reply)")
    prompts: Path | None = Field(default=None, description="Prompt set (default: the packaged v1)")
    max_prompts: int | None = Field(default=None, description="Use only the first N (smoke runs)")
    thinking_modes: list[bool] = [True, False]
    max_tokens_think: int = Field(default=2048, ge=1)
    max_tokens_no_think: int = Field(default=768, ge=1)
    workers: int = Field(default=1, ge=1, description="Requests in flight (1 for llama-server)")
    output: Path = Path("reports/chat_check.json")


class TuneFilterConfig(BaseModel):
    """Stage 4: filter and balance the generated conversations (zubaan tune filter)."""

    answers: list[Path] = Field(
        default=[
            Path("reports/tune_data_shard0/answers.jsonl"),
            Path("reports/tune_data_shard1/answers.jsonl"),
        ],
        description="answers.jsonl of every generation shard (notebook 13)",
    )
    out_dir: Path = Path("data/tune")
    review_n: int = Field(default=150, ge=1, description="Conversations sampled for a person")
    near_threshold: float = Field(
        default=0.6, gt=0, le=1, description="Word-set Jaccard that counts as a chat-check copy"
    )
    min_answer_words: int = Field(default=3, ge=1)
    prompts: Path | None = Field(default=None, description="Chat-check set (default: v1)")
    seed: int = 0


class TuneConfig(BaseModel):
    """Stage 4: chat SFT of the adapted model (zubaan tune run | merge)."""

    # Inputs
    model_path: Path = Field(
        default=Path("outputs/adapted/model"),
        description="Merged Stage 3 model folder (Kaggle: output of notebook 07)",
    )
    train_file: Path = Field(
        default=Path("data/tune/conversations.jsonl"),
        description="Filtered conversations, one JSON record per line (zubaan tune filter)",
    )
    max_len: int = Field(default=4096, ge=64, description="Tokens per packed row")
    val_share: float = Field(
        default=0.02, ge=0, lt=1, description="Share of passages held out for the eval loss"
    )
    # Training
    output_dir: Path = Path("outputs/tuned")
    epochs: float = Field(default=2.0, gt=0)
    micro_batch_size: int = Field(default=1, ge=1, description="Packed rows per forward pass")
    grad_accum: int = Field(default=16, ge=1)
    lr_lora: float = 1e-4
    train_new_rows: bool = Field(
        default=False,
        description="Also train the Stage 2 new embedding rows (plan: start frozen)",
    )
    lr_new_rows: float = 5e-5
    warmup_steps: int = 20
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    lora_rank: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    precision: str = Field(default="fp16", description="fp16 (autocast) | fp32")
    gradient_checkpointing: bool = True
    device: str = "cuda"
    seed: int = 0
    # Monitoring, checkpoints, resume
    log_every: int = 5
    eval_every: int = 50
    checkpoint_every: int = 50
    keep_checkpoints: int = 2
    milestone_every: int = 0
    resume: bool = True
    hub_repo: str | None = Field(
        default=None, description="Private Hub repo for checkpoints (needs HF_TOKEN)"
    )
    hub_private: bool = True
    # Merge (zubaan tune merge)
    merged_dtype: str = "bfloat16"


class DraftBuildConfig(BaseModel):
    """Extend a small model with the target's merges so it can draft for it (zubaan draft build)."""

    drafter_base: str = Field(
        default="Qwen/Qwen3-0.6B", description="Drafter's base model (HF repo id or local folder)"
    )
    target: str = Field(
        description="Target model folder (or its tokenizer folder): the drafter copies its merges"
    )
    output_dir: Path = Path("outputs/drafter/model")
    init_method: str = Field(default="mean", description="mean | random")
    model_dtype: str = Field(default="bfloat16", description="dtype of the saved drafter")
    device: str = "cpu"
    eval_urdu: Path = Path("data/flores_urd.txt")
    eval_english: Path = Path("data/flores_eng.txt")
    seed: int = 0


class DraftSpeedConfig(BaseModel):
    """Words per second of one served setup, with or without a drafter (zubaan draft speed)."""

    label: str = Field(description="Name of the setup in the results, e.g. stage4_ngram")
    server_url: str = "http://127.0.0.1:8080"
    model: str = Field(default="model", description="Served model name sent in each request")
    gguf: Path | None = Field(
        default=None,
        description="Start llama-server on this target GGUF (else use a running server)",
    )
    draft_gguf: Path | None = Field(default=None, description="llama-server draft model (-md)")
    spec_type: str | None = Field(
        default=None, description="llama-server --spec-type (draft-simple, ngram-simple, ...)"
    )
    draft_max: int | None = Field(default=None, description="llama-server --spec-draft-n-max")
    extra_args: list[str] = Field(
        default_factory=list,
        description="More llama-server arguments, e.g. --spec-ngram-simple-size-n 2",
    )
    llama_cpp_dir: Path = Path("tools/llama.cpp-b12477")
    llama_cpp_bin: Path | None = None
    threads: int | None = None
    ctx_size: int = 4096
    prompts: Path | None = Field(default=None, description="Prompt set (default: chat check v1)")
    per_lang: int | None = Field(
        default=None, description="Use only the first N prompts of each reply language"
    )
    max_tokens: int = Field(default=256, ge=1)
    enable_thinking: bool = False
    warmup: int = Field(default=2, ge=0)
    output: Path = Path("reports/draft_speed.json")


class SpeedSetup(BaseModel):
    """One llama-server setup of a speed suite: a target GGUF, with or without a drafter."""

    label: str = Field(pattern=r"^[A-Za-z0-9_.-]+$", description="Name, also the result file name")
    gguf: Path = Field(description="Target GGUF")
    draft_gguf: Path | None = Field(default=None, description="Draft model GGUF (-md)")
    spec_type: str | None = Field(default=None, description="llama-server --spec-type")
    draft_max: int | None = Field(default=None, description="llama-server --spec-draft-n-max")
    extra_args: list[str] = Field(default_factory=list)
    baseline: str | None = Field(
        default=None, description="Label of the same target without a drafter (for the speedup)"
    )


class DraftSuiteConfig(BaseModel):
    """Several llama-server setups measured one after another (zubaan draft suite).

    The shared settings apply to every setup. A setup whose result file exists with the same
    settings is kept, so a stopped suite continues where it stopped.
    """

    setups: list[SpeedSetup] = Field(min_length=1)
    output_dir: Path = Path("reports/draft_suite")
    repeat_first: bool = Field(
        default=True, description="Run the first setup again at the end, to measure drift"
    )
    n_boot: int = Field(default=2000, ge=100, description="Bootstrap resamples for speedup CIs")
    server_url: str = "http://127.0.0.1:8080"
    llama_cpp_dir: Path = Path("tools/llama.cpp-b12477")
    llama_cpp_bin: Path | None = None
    threads: int | None = None
    ctx_size: int = 4096
    prompts: Path | None = Field(default=None, description="Prompt set (default: chat check v1)")
    per_lang: int | None = None
    max_tokens: int = Field(default=256, ge=1)
    enable_thinking: bool = False
    warmup: int = Field(default=2, ge=0)

    @model_validator(mode="after")
    def _check_labels(self) -> DraftSuiteConfig:
        labels = [s.label for s in self.setups]
        if len(set(labels)) != len(labels):
            raise ValueError("setup labels must be unique")
        if self.repeat_first and f"{labels[0]}_repeat" in labels:
            raise ValueError(f"{labels[0]}_repeat is reserved for the repeat of the first setup")
        for s in self.setups:
            if s.baseline is not None and s.baseline not in labels:
                raise ValueError(f"{s.label}: baseline {s.baseline} is not a setup")
            if s.baseline == s.label:
                raise ValueError(f"{s.label} cannot be its own baseline")
        return self


class DraftEvaluateConfig(BaseModel):
    """Stage 5 success checks from saved results (zubaan draft evaluate)."""

    distill_summary: Path = Field(
        default=Path("reports/distilled/run/distill_summary.json"),
        description="Notebook 21's run summary (holds the drafter gate)",
    )
    drafter_export: Path = Field(
        default=Path("outputs/distilled/export/export_summary.json"),
        description="The distilled drafter's GGUF export summary (holds the parity check)",
    )
    acceptance: Path = Field(
        default=Path("reports/distilled/acceptance/summary.json"),
        description="Teacher-forced acceptance of every drafter (notebook 21)",
    )
    suite: Path = Field(
        default=Path("reports/draft_suite/suite_summary.json"),
        description="The llama.cpp speed suite summary",
    )
    vllm: Path | None = Field(default=None, description="vLLM rows in the suite format, if any")
    stock_setup: str = "stock_draft"
    stock_baseline: str | None = "stock_none"
    stage5_setups: list[str] = Field(
        default_factory=lambda: ["stage4_distilled", "stage4_ngram"],
        description="Stage 5 setups for the Urdu gap (same quantization as the stock setup)",
    )
    output: Path = Path("reports/draft_evaluate.json")


class NgramDrafterSpec(BaseModel):
    """One n-gram drafter setting for the offline replay (see ``draft.ngram``)."""

    name: str
    kind: str = Field(description="vllm (prompt lookup) or llama_simple (ngram-simple)")
    n_min: int = Field(ge=1, description="Shortest n-gram (vLLM prompt_lookup_min)")
    n_max: int = Field(ge=1, description="Longest n-gram (vLLM prompt_lookup_max)")
    k: int = Field(ge=1, description="Most tokens drafted per step")


def _default_ngram_drafters() -> list[NgramDrafterSpec]:
    from dataclasses import asdict

    from zubaan.draft.ngram import DEFAULT_DRAFTERS

    return [NgramDrafterSpec(**asdict(d)) for d in DEFAULT_DRAFTERS]


class DraftNgramConfig(BaseModel):
    """N-gram drafters replayed on the target's chat replies (zubaan draft ngram)."""

    chat: Path = Field(description="Chat check result of the target (zubaan tune check JSON)")
    tokenizer: str = Field(description="The target's tokenizer: model folder or repo id")
    prompts: Path | None = Field(default=None, description="Prompt file (default: chat check v1)")
    drafters: list[NgramDrafterSpec] = Field(default_factory=_default_ngram_drafters)
    output: Path = Path("reports/draft_ngram.json")


class DistillConfig(BaseModel):
    """Stage 5: distil the target into the drafter on the target's own replies
    (zubaan draft distill | merge)."""

    # Inputs
    model_path: Path = Field(
        default=Path("outputs/drafter_cpt/model"),
        description="The drafter to train: merged continued-pretraining drafter (notebook 19)",
    )
    target_path: Path = Field(
        default=Path("outputs/tuned/model"), description="The target (the Stage 4 model)"
    )
    train_file: Path = Field(
        default=Path("data/distill/replies.jsonl"),
        description="The target's replies, one record per line (notebook 20)",
    )
    max_len: int = Field(default=3072, ge=64, description="Tokens per packed row")
    val_share: float = Field(
        default=0.02, ge=0, lt=1, description="Share of passages held out (Stage 4's split rule)"
    )
    # Loss
    loss: str = Field(
        default="fkl",
        description="fkl (KL from the target's distribution) | tvd (1 - acceptance) | "
        "ce (cross-entropy on the target's tokens)",
    )
    loss_chunk: int = Field(
        default=256, ge=1, description="Positions per chunk of the 161,669-column logits"
    )
    trim_loops: bool = Field(
        default=False,
        description="Cut each looping training reply after its loop starts (held-out replies "
        "are never cut)",
    )
    # Training
    output_dir: Path = Path("outputs/distilled")
    epochs: float = Field(default=1.0, gt=0)
    micro_batch_size: int = Field(default=1, ge=1, description="Packed rows per forward pass")
    grad_accum: int = Field(default=8, ge=1)
    lr_lora: float = 2e-4
    train_new_rows: bool = True
    lr_new_rows: float = 2e-4
    warmup_steps: int = 10
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    lora_rank: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    precision: str = Field(default="fp16", description="fp16 (autocast) | fp32")
    gradient_checkpointing: bool = True
    device: str = Field(default="cuda:0", description="The drafter's device (trained)")
    target_device: str = Field(default="cuda:1", description="The frozen target's device")
    seed: int = 0
    # Monitoring, checkpoints, resume
    log_every: int = 5
    eval_every: int = 50
    checkpoint_every: int = 25
    keep_checkpoints: int = 2
    milestone_every: int = 0
    resume: bool = True
    hub_repo: str | None = Field(
        default=None, description="Private Hub repo for checkpoints (needs HF_TOKEN)"
    )
    hub_private: bool = True
    # Merge (zubaan draft merge)
    merged_dtype: str = "float16"

    @field_validator("loss")
    @classmethod
    def _known_loss(cls, v: str) -> str:
        if v not in ("fkl", "tvd", "ce"):
            raise ValueError("loss must be fkl, tvd or ce")
        return v


class BenchWorkload(BaseModel):
    """One workload of ``zubaan bench run``: a prompt set and how it is sent.

    ``kind`` chat: the chat-check prompts (``prompts``, default chat check v1) that have a reply
    language. ``kind`` items: a JSONL file of prepared items (``zubaan bench prompts`` writes the
    summarization set). Temperature 0 is greedy; otherwise each request gets the seed ``seed``
    plus a fixed number derived from its id, so a rerun sends the same requests.

    ``order`` interleave alternates the reply languages (Urdu, English, Urdu, ...; the rest of
    the longer list at the end). The chat check lists every Urdu prompt before the English ones,
    so on a GPU that slows down as it heats up, file order times all English replies at the
    hottest point (notebook 23, first run).
    """

    name: str = Field(pattern=r"^[A-Za-z0-9_.-]+$", description="Name, part of result file names")
    kind: str = Field(description="chat | items")
    prompts: Path | None = Field(default=None, description="chat: prompt file (default v1)")
    items: Path | None = Field(default=None, description="items: JSONL from zubaan bench prompts")
    per_lang: int | None = Field(default=None, ge=1, description="First n per reply language")
    max_tokens: int = Field(default=256, ge=1)
    temperature: float = Field(default=0.0, ge=0)
    top_p: float = Field(default=1.0, gt=0, le=1)
    top_k: int | None = None
    min_p: float | None = None
    seed: int = 0
    enable_thinking: bool = False
    concurrency: int = Field(default=1, ge=1, description="Requests in flight at once")
    order: str = Field(
        default="file",
        description="file: the prompt file's order | interleave: alternate the reply languages",
    )

    @model_validator(mode="after")
    def _check_kind(self) -> BenchWorkload:
        if self.kind not in ("chat", "items"):
            raise ValueError("kind must be chat or items")
        if self.order not in ("file", "interleave"):
            raise ValueError("order must be file or interleave")
        if self.kind == "items" and self.items is None:
            raise ValueError(f"{self.name}: kind items needs an items file")
        return self


class BenchConfig(BaseModel):
    """Every setup on every workload, one llama-server per setup (zubaan bench run).

    Results are written per setup and workload (``<setup>__<workload>.json``); a finished pair
    with the same settings is kept, so a stopped run continues where it stopped.
    """

    setups: list[SpeedSetup] = Field(min_length=1)
    workloads: list[BenchWorkload] = Field(min_length=1)
    output_dir: Path = Path("reports/bench")
    repeat_first: bool = Field(
        default=True,
        description="Run the first setup's first workload again at the end, to measure drift",
    )
    n_boot: int = Field(default=2000, ge=100)
    server_url: str = "http://127.0.0.1:8080"
    llama_cpp_dir: Path = Path("tools/llama.cpp-b12477")
    llama_cpp_bin: Path | None = None
    threads: int | None = None
    ctx_size: int = 4096
    warmup: int = Field(default=2, ge=0)
    server_args: list[str] = Field(
        default_factory=lambda: ["--cache-ram", "0"],
        description="Extra llama-server arguments for every setup. The default turns off the "
        "RAM cache of earlier prompts (8 GB by default in b12477), so a prompt sent again in a "
        "later workload pays for its own prefill",
    )
    references: dict[str, str] = Field(
        default_factory=dict,
        description="Setup -> another setup to compare it with (for example the Stage 4 model "
        "against the stock model at the same quantization): paired words-per-second and "
        "time-to-first-token ratios, on the same prompts",
    )

    @model_validator(mode="after")
    def _check_names(self) -> BenchConfig:
        for what, names in (
            ("setup labels", [s.label for s in self.setups]),
            ("workload names", [w.name for w in self.workloads]),
        ):
            if len(set(names)) != len(names):
                raise ValueError(f"{what} must be unique")
        labels = [s.label for s in self.setups]
        if self.repeat_first and f"{labels[0]}_repeat" in labels:
            raise ValueError(f"{labels[0]}_repeat is reserved for the drift repeat")
        for s in self.setups:
            if s.baseline is not None and (s.baseline not in labels or s.baseline == s.label):
                raise ValueError(f"{s.label}: baseline {s.baseline} is not another setup")
            if "__" in s.label:
                raise ValueError(f"{s.label}: '__' separates setup and workload in file names")
        for a, b in self.references.items():
            if a not in labels or b not in labels or a == b:
                raise ValueError(f"references: {a} -> {b} must name two different setups")
        return self


class BenchQualityConfig(BaseModel):
    """Quality next to speed: the saved quality results of earlier stages in one table
    (zubaan bench quality). Missing files are left out and named."""

    base_quality: Path = Field(
        default=Path("reports/adapt_quality.json"),
        description="zubaan adapt eval on the base and Stage 3 models (Stage 3)",
    )
    tune_quality: Path = Field(
        default=Path("reports/tune_eval/tune_quality.json"),
        description="Stage 3 and Stage 4 models with the same protocol (notebook 15)",
    )
    export_check: Path = Field(
        default=Path("reports/export_16/export_check.json"),
        description="Quantization cost of the Stage 4 GGUFs (notebook 16)",
    )
    base_export_check: Path | None = Field(
        default=Path("outputs/base-gguf/quantized/export_check.json"),
        description="Quantization cost of the stock GGUF (zubaan export check on the laptop)",
    )
    output: Path = Path("reports/bench/quality.json")


class ProjectConfig(BaseModel):
    """Top-level config file: any section may be omitted."""

    audit: AuditConfig | None = None
    compare: CompareConfig | None = None
    acceptance: AcceptanceConfig | None = None
    urdu_corpus: UrduCorpusConfig | None = None
    extend: ExtendConfig | None = None
    export: ExportConfig | None = None
    adapt: AdaptConfig | None = None
    evaluate: EvaluateConfig | None = None
    chat_check: ChatCheckConfig | None = None
    tune_filter: TuneFilterConfig | None = None
    tune: TuneConfig | None = None
    draft_build: DraftBuildConfig | None = None
    draft_speed: DraftSpeedConfig | None = None
    draft_suite: DraftSuiteConfig | None = None
    draft_evaluate: DraftEvaluateConfig | None = None
    draft_ngram: DraftNgramConfig | None = None
    draft_distill: DistillConfig | None = None
    bench: BenchConfig | None = None
    bench_quality: BenchQualityConfig | None = None


def load_config(path: str | Path) -> ProjectConfig:
    with Path(path).open(encoding="utf-8") as f:
        return ProjectConfig.model_validate(yaml.safe_load(f) or {})
