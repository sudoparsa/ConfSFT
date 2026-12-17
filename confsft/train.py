"""Iterative on-policy ConfSFT.

Each round samples reasoning rollouts from the current policy, builds
confidence labels at decision points, and fine-tunes only on those labels.
"""

from __future__ import annotations

import gc
import inspect
import json
import logging
import os
import re
import textwrap
from datetime import timedelta
import random
import sys
from dataclasses import asdict, dataclass, fields
from typing import Optional

import numpy as np
import torch
from accelerate.state import PartialState
import torch.nn.functional as F

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
)


class ChunkedLossTrainer(Trainer):
    """Trainer that computes logits + CE only at supervised label positions.

    SFT labels here are extremely sparse (<1% of tokens are non-masked) because
    only the confidence numeric values at Wait positions are supervised. Computing
    logits over the full [B, T, V] tensor is wasteful and memory-heavy under
    FSDP + gradient_checkpointing. Passing logits_to_keep to the model reduces
    this to [B, K, V] where K is the number of active positions (~5-100).
    """

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")  # [B, T]

        # Shift: position i predicts label i+1. Find positions in [0, T-2]
        # where at least one batch element has a non-masked label.
        shifted_label_mask = labels[..., 1:] != -100  # [B, T-1]
        positions_to_keep = shifted_label_mask.any(dim=0).nonzero(as_tuple=True)[0]  # [K]

        if positions_to_keep.numel() == 0:
            zero = torch.zeros((), device=labels.device, dtype=torch.float32, requires_grad=True)
            return (zero, None) if return_outputs else zero

        # Model returns only [B, K, V] logits instead of [B, T, V].
        outputs = model(**inputs, logits_to_keep=positions_to_keep)
        kept_logits = outputs.logits  # [B, K, V]
        kept_labels = labels[..., 1:][:, positions_to_keep]  # [B, K]

        loss = F.cross_entropy(
            kept_logits.reshape(-1, kept_logits.size(-1)),
            kept_labels.reshape(-1),
            ignore_index=-100,
        )
        return (loss, outputs) if return_outputs else loss

    def _save_checkpoint(self, model, trial=None):
        super()._save_checkpoint(model, trial)
        # HF rotate_checkpoints can lag or keep extras. Disk cannot hold one
        # 8B dump per save_steps (~20 per group). Keep only the newest rolling dir.
        if self.args.should_save:
            keep = max(1, int(self.args.save_total_limit or 1))
            _keep_only_latest_trainer_checkpoints(self.args.output_dir, keep=keep)

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        """Load weights from either single-process HF dumps or FSDP checkpoints.

        HuggingFace Trainer always calls ``load_fsdp_model`` when FSDP is on,
        which only looks for ``pytorch_model_fsdp.bin``. Single-process runs (and
        our FSDP ``save_model``) write ``model.safetensors`` instead, which would
        make resuming fail with FileNotFoundError. Load the HF dump into FSDP, or
        skip reload when those weights were already used as ``from_pretrained``.
        """
        if model is None:
            model = self.model
        fsdp_bin = os.path.join(resume_from_checkpoint, "pytorch_model_fsdp.bin")
        has_fsdp_bin = os.path.isfile(fsdp_bin)
        has_hf = _checkpoint_has_weights(resume_from_checkpoint)
        skip_reload = bool(getattr(self, "_confsft_skip_fsdp_weight_reload", False))

        if self.is_fsdp_enabled:
            if skip_reload and has_hf:
                logger.info(
                    "FSDP: model already loaded from HF dump %s; skipping load_fsdp_model",
                    resume_from_checkpoint,
                )
                return
            if has_hf and not has_fsdp_bin:
                logger.info(
                    "FSDP: loading HF full weights into wrapped model from %s",
                    resume_from_checkpoint,
                )
                self._load_hf_full_into_fsdp(resume_from_checkpoint, model)
                return
            return super()._load_from_checkpoint(resume_from_checkpoint, model)

        if has_fsdp_bin and not has_hf:
            logger.info("1-GPU: loading FSDP FULL_STATE_DICT bin %s", fsdp_bin)
            state_dict = torch.load(fsdp_bin, map_location="cpu", weights_only=True)
            load_result = model.load_state_dict(state_dict, strict=False)
            del state_dict
            if load_result is not None and hasattr(load_result, "missing_keys"):
                self._issue_warnings_after_load(load_result)
            return
        return super()._load_from_checkpoint(resume_from_checkpoint, model)

    def _load_hf_full_into_fsdp(self, checkpoint: str, model) -> None:
        """Load ``model.safetensors`` / ``pytorch_model.bin`` into an FSDP module."""
        from accelerate.utils.fsdp_utils import _prepare_sd_options, _set_model_state_dict
        from torch.distributed.fsdp.fully_sharded_data_parallel import FullyShardedDataParallel as FSDP

        accelerator = self.accelerator
        fsdp_plugin = accelerator.state.fsdp_plugin
        accelerator.wait_for_everyone()
        is_multi = accelerator.num_processes > 1
        fsdp_plugin.state_dict_config.offload_to_cpu = is_multi
        fsdp_plugin.state_dict_config.rank0_only = is_multi
        ctx = FSDP.state_dict_type(
            model,
            fsdp_plugin.state_dict_type,
            fsdp_plugin.state_dict_config,
            fsdp_plugin.optim_state_dict_config,
        )
        state_dict: dict = {}
        if accelerator.is_main_process or not is_multi:
            safe = os.path.join(checkpoint, "model.safetensors")
            bin_path = os.path.join(checkpoint, "pytorch_model.bin")
            if os.path.isfile(safe):
                from safetensors.torch import load_file

                logger.info("FSDP rank0 loading %s", safe)
                state_dict = load_file(safe, device="cpu")
            elif os.path.isfile(bin_path):
                logger.info("FSDP rank0 loading %s", bin_path)
                state_dict = torch.load(bin_path, map_location="cpu", weights_only=True)
            else:
                raise FileNotFoundError(f"No HF full weights in {checkpoint}")
        with ctx:
            _set_model_state_dict(
                model, state_dict, sd_options=_prepare_sd_options(fsdp_plugin)
            )
        del state_dict
        accelerator.wait_for_everyone()

    def _save(self, output_dir: str | None = None, state_dict: dict | None = None) -> None:
        """Write bf16 weights. Cast in place so the fp32 gather is not kept.

        FSDP mixed-precision ``FULL_STATE_DICT`` gather is fp32 (~32G for 8B).
        The old dict-comprehension copy kept fp32 + bf16 at once (~48G on rank
        0) and can exhaust host memory while writing shards. Replacing tensors
        one-by-one drops the fp32 copy first.
        """
        if state_dict is not None and getattr(self.args, "bf16", False):
            for key, value in list(state_dict.items()):
                if (
                    torch.is_tensor(value)
                    and torch.is_floating_point(value)
                    and value.dtype != torch.bfloat16
                ):
                    state_dict[key] = value.detach().to(dtype=torch.bfloat16)
                    del value
            gc.collect()
        super()._save(output_dir, state_dict=state_dict)

    def _save_optimizer_and_scheduler(self, output_dir: str) -> None:
        """FSDP: weights already in ``model.safetensors``. Do not gather Adafactor.

        ``FSDP.optim_state_dict`` asserts ranks share the same Adafactor RMS,
        which fails when ranks drift by a rounding error. Scheduler still
        saves; resume uses a fresh Adafactor.
        """
        if self.is_fsdp_enabled:
            if self.args.should_save:
                torch.save(
                    self.lr_scheduler.state_dict(),
                    os.path.join(output_dir, "scheduler.pt"),
                )
            return
        super()._save_optimizer_and_scheduler(output_dir)

    def _load_optimizer_and_scheduler(self, checkpoint):
        """Skip optimizer when 1-GPU ``optimizer.pt`` and FSDP ``optimizer.bin`` mismatch.

        Adafactor state is not portable across world size. Trainer state (global
        step / data skip) and the LR schedule still resume.
        """
        if checkpoint is None:
            return
        opt_pt = os.path.join(checkpoint, "optimizer.pt")
        opt_bin = os.path.join(checkpoint, "optimizer.bin")
        sched = os.path.join(checkpoint, "scheduler.pt")
        if self.is_fsdp_enabled:
            if os.path.isfile(opt_bin):
                return super()._load_optimizer_and_scheduler(checkpoint)
            logger.warning(
                "Cross-topology resume: no FSDP optimizer.bin in %s; "
                "fresh Adafactor, restoring LR scheduler if present",
                checkpoint,
            )
            if os.path.isfile(sched):
                self.lr_scheduler.load_state_dict(
                    torch.load(sched, map_location="cpu", weights_only=True)
                )
            return
        if os.path.isfile(opt_pt):
            return super()._load_optimizer_and_scheduler(checkpoint)
        logger.warning(
            "Cross-topology resume: no optimizer.pt in %s; "
            "fresh Adafactor, restoring LR scheduler if present",
            checkpoint,
        )
        if os.path.isfile(sched):
            self.lr_scheduler.load_state_dict(
                torch.load(sched, map_location="cpu", weights_only=True)
            )

from .metrics import (
    FRAC_LOOPY_STOP_THRESHOLD,
    answers_equivalent,
    compute_accuracy_metrics,
    compute_wait_calibration_mse,
    _merge_confidence_mse_partials,
    compute_format_metrics,
    compute_label_coverage_metrics,
    compute_loop_garbage_metrics,
)
from .data import extract_boxed_answer, MathDataArgs, load_math_datasets, load_extra_eval_dataset
from .rollouts import (
    RolloutRecord,
    append_jsonl,
    build_rollout_records,
    generate_hf_rollouts,
    generate_vllm_rollouts,
    load_generated_rollouts_jsonl,
    save_generated_rollouts_jsonl,
)
from .sft import (
    ConfidenceSFTDataset,
    DataCollatorForConfidenceSFT,
    build_sft_examples,
)
import confsft.sft as _sft_module

logger = logging.getLogger(__name__)


@dataclass
class ModelArgs:
    model_name_or_path: str = "Qwen/Qwen3-1.7B"
    torch_dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    cache_dir: Optional[str] = None
    trust_remote_code: bool = True
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: Optional[str] = None
    load_in_4bit: bool = False
    # System prompt injected before the user message (e.g. "detailed thinking on" for Nemotron).
    # Leave empty/None for models that use no system prompt (Qwen3 default).
    system_prompt: Optional[str] = None


@dataclass
class RolloutArgs:
    num_rollouts: int = 5
    max_new_tokens: int = 32768
    max_trial_answer_tokens: int = 32
    train_generation_batch_size: int = 4
    eval_generation_batch_size: int = 4
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: Optional[int] = 20
    min_p: Optional[float] = None
    eval_num_rollouts: int = 1
    max_val_mse_checks: Optional[int] = None
    # Wall-clock cap per model.generate() call during rollout inference (seconds).
    # Prevents a single pathological completion from wedging a rank for hours.
    max_generation_time_sec: Optional[float] = 900.0
    # Rollout inference backend (training always uses Transformers + Trainer).
    use_vllm: bool = False
    vllm_tensor_parallel_size: int = 1
    vllm_gpu_memory_utilization: float = 0.90
    vllm_max_model_len: int = 32768
    vllm_enforce_eager: bool = False
    vllm_enable_reasoning: bool = True
    # Train rollouts only: stop generation at the first ``Wait`` in thinking.
    train_stop_at_first_wait: bool = True
    # Keep special tokens when decoding rollout completions. Needed for models
    # whose thinking delimiter is a special token that skip_special_tokens would
    # strip (e.g. Gemma 4's <channel|>). Nemotron/Qwen: leave False.
    keep_special_tokens: bool = False


@dataclass
class ConfidenceTrainingArgs:
    output_dir: str = "outputs/qwen3-1p7b-confidence-sft"
    num_epochs: int = 5
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    max_length: int = 4096
    # After tokenization (and max_length truncation), drop SFT examples longer
    # than this. None = keep all.
    drop_examples_over_length: Optional[int] = None
    logging_steps: int = 5
    save_total_limit: int = 1
    # Mid-epoch Trainer saves (checkpoint-{step} under checkpoints/epoch-N/).
    # 0 = no rolling saves (legacy). When >0, at most ONE rolling dir is kept
    # on disk (older ones deleted immediately after each save). After the group
    # writes epoch-N weights, that last rolling dir is deleted too.
    sft_save_steps: int = 0
    seed: int = 42
    bf16: bool = True
    fp16: bool = False
    gradient_checkpointing: bool = True
    report_to: str = "none"
    wandb_project: Optional[str] = None
    wandb_entity: Optional[str] = None
    run_name: Optional[str] = None
    # Set by the orchestrator when vLLM runs in a separate single-process step.
    epoch_index: Optional[int] = None
    precomputed_train_rollouts_jsonl: Optional[str] = None
    # Directory of pre-SFT rollouts from a previous run (its ``rollouts/`` dir).
    # When set, ONLY the base-model (pre-SFT) rollouts are seeded from here to skip
    # their generation: ``train_label_epoch1.jsonl`` (epoch-1 train rollouts) and
    # ``val_eval_epoch0.jsonl`` / ``val2_eval_epoch0.jsonl`` (epoch-0 val baseline).
    # Every later epoch's train and val rollouts are still generated online by this
    # run's own checkpoints — the run never trains offline on another model's
    # rollouts. Reuse is cross-scheme-safe because the stored confidence GT is
    # scheme-independent (geometric mean of trial-answer probabilities); the bucket
    # scheme only enters at SFT-example build and probe time. Train-label seeding
    # matches the current group's problems by text and remaps sample_index, so a
    # larger first-group dump can seed a finer split whose first group is a
    # prefix of those problems. Files are only used if the resulting row count
    # matches, and never overwrite rollouts this run already produced.
    presft_rollouts_dir: Optional[str] = None
    save_final_checkpoint: bool = True
    save_every_epoch: bool = True
    sft_passes_per_rollout: int = 1
    # Stop the epoch loop when frac_loopy exceeds this (checked after each plot update).
    stop_frac_loopy: float = FRAC_LOOPY_STOP_THRESHOLD
    # Fraction of ``Wait`` tokens in the thinking trace to annotate per train rollout.
    # 1.0 = all Waits; 0.1 = first 10% (at least one when any exist).  None = epoch/N curriculum.
    train_wait_coverage_fraction: Optional[float] = None
    # Stop train rollouts at the first thinking-block ``Wait`` for epochs 1..N (inclusive).
    # 0 = use ``RolloutArgs.train_stop_at_first_wait`` for every epoch (legacy behaviour).
    train_stop_at_first_wait_until_epoch: int = 0
    # SFT loss targets (see ``resolve_train_sft_supervision``). Default matches prior runs.
    train_sft_supervision: str = "injected_wait_numeric"
    # Optional two-phase schedule: early mode for epochs 1..boundary, late for epochs > boundary.
    train_sft_supervision_early: Optional[str] = None
    train_sft_supervision_late: Optional[str] = None
    train_sft_supervision_boundary_epoch: int = 1
    # Bucket scheme: "digit_10" (default, 10 quantile digits) or "verbal_3" (low/medium/high).
    bucket_scheme: str = "digit_10"
    # End-of-thinking delimiter for scoping in-thinking Waits. Nemotron/Qwen use
    # "</think>"; Gemma 4 uses "<channel|>". Set to match the model family.
    think_end_marker: str = "</think>"
    # Regex for the confidence-injection anchor. Default the "Wait" self-verification
    # token; set to "\\n\\n" to anchor on paragraph breaks instead (much denser).
    anchor_regex: str = r"\bWait\b"
    # When set, decision points are every N completion tokens (fixed interval,
    # independent of the model's thinking style) and anchor_regex is ignored.
    # Token boundaries come from anchor_tokenizer (default: model_name_or_path).
    anchor_every_n_tokens: Optional[int] = None
    anchor_tokenizer: Optional[str] = None
    # Fraction of anchors to keep for SFT, selected by next-token entropy (highest
    # kept). Only applies to `per_wait_prefix`. 1.0 = keep all anchors (default).
    # < 1.0 triggers a per-anchor entropy forward pass during annotation, then
    # keeps only the top-fraction highest-entropy anchors across the training set —
    # useful to thin a dense anchor (e.g. "\\n\\n") down to real decision points.
    anchor_entropy_keep_fraction: float = 1.0
    # If True (per_wait_prefix only), the priming prefix is preceded by
    # "The answer is {ANS}. " where ANS is the cleaned trial answer at that Wait.
    # The probe adds the same preamble so train/probe contexts match; loss still
    # covers only the bucket label. Default False (unchanged behaviour).
    prefix_include_trial_answer: bool = False
    # If True (per_wait_prefix only), the bucket labels are randomly permuted across
    # all anchors before SFT (seeded by ``shuffle_buckets_seed``). Preserves the
    # bucket-label marginal but breaks the context→confidence mapping — the
    # shuffled-label control isolating whether the confidence *content* drives the
    # effect vs merely predicting a bucket token at each Wait. Default False.
    shuffle_buckets: bool = False
    shuffle_buckets_seed: int = 42
    # (per_wait_prefix only) Cap the number of supervised Waits per rollout. When a
    # rollout has more anchors than this, a deterministic random subset of this size
    # is kept for SFT (Wait order preserved). None = supervise every Wait (default).
    max_supervised_waits_per_rollout: Optional[int] = None
    max_supervised_waits_seed: int = 42
    # (per_wait_prefix only) Source of the per-anchor confidence value that gets
    # bucketed into the SFT label. "trial_prob" = the probed trial-answer
    # token-prob geomean (the method). Controls that keep format identical but
    # swap the signal: "position" = anchor token-position / thinking-token count
    # (purely positional, no logits); "binary_correct" = 1.0 if the trial answer
    # is correct else 0.0. Default "trial_prob" (unchanged behaviour).
    confidence_source: str = "trial_prob"
    # If True, the SFT step trains only on rollouts whose final boxed answer is
    # correct (rejection-sampled SFT). All other steps — rollout generation,
    # confidence probing, train/val metrics — still see the full set.
    sft_correct_only: bool = False
    # If True, the upfront confidence instruction is omitted from the user prompt
    # (rollouts AND probe contexts). Required by the `per_wait_prefix` supervision
    # mode, which redefines the scale inline at each Wait.
    drop_upfront_confidence_instruction: bool = False
    # After a preemption or restart, resume from the latest checkpoint in output_dir.
    resume: bool = True
    # ── Group-curriculum training ────────────────────────────────────────────
    # When True, the loaded train set is shuffled once (group_shuffle_seed) and
    # split into ``num_groups`` near-equal disjoint groups. Each "epoch" of the
    # loop then trains on ONE group: generate rollouts from the current model,
    # SFT on that group, validate on the (constant) held-out val set, checkpoint.
    # Rollouts are regenerated per group from the evolving model, so it is an
    # online curriculum rather than repeated passes over the full set. The number
    # of loop iterations equals ``num_groups`` (num_epochs is overridden to match)
    # unless ``max_train_groups`` caps it.
    group_curriculum: bool = False
    num_groups: int = 10
    group_shuffle_seed: int = 42
    # Train only the first N groups, then stop. None = all groups (the default,
    # matching prior behaviour where num_epochs is overridden to num_groups).
    max_train_groups: Optional[int] = None
    # Run held-out val generation every N training epochs/groups (and always on
    # the last epoch). 1 = prior behaviour (val after every update). Raise this
    # for on-policy runs with many small groups so val cost does not dominate.
    # 0 = never generate val during training (epoch-0 may still copy
    # ``val_eval_epoch0.jsonl`` from ``presft_rollouts_dir``). Use this when
    # validation is run separately after training.
    eval_every_n_epochs: int = 1
    # After each epoch, delete older ``checkpoints/epoch-*`` dirs, keeping the
    # last N plus every eval epoch. None = keep all (prior behaviour). Set this
    # for high-frequency on-policy runs; next-group generation only needs the
    # latest checkpoint.
    keep_last_n_checkpoints: Optional[int] = None
    # (per_wait_prefix only) When capping supervised Waits per rollout
    # (max_supervised_waits_per_rollout), pick anchors spread EVENLY across the
    # trajectory instead of a random subset. Default False (random subset).
    max_supervised_waits_even: bool = False
    # When False, the slow per-Wait confidence probe (_sharded_wait_calibration)
    # is skipped on TRAIN rollouts — it produces calibration MSE, MABD, bucket
    # exact-match, spearman, emit-rate, and is the dominant per-epoch cost. The
    # VAL probe is unaffected. Fast train metrics (loss, accuracy, output tokens)
    # are always computed. Default True (probe train + val, prior behaviour).
    compute_train_wait_calibration: bool = True
    # When False, the slow per-Wait confidence probe (_sharded_wait_calibration)
    # is skipped on VAL rollouts too (both the epoch-0 baseline and each epoch's
    # post-training val). Fast val metrics (accuracy, health, format, declared
    # confidence MSE) are still computed. Default True (prior behaviour).
    compute_val_wait_calibration: bool = True


SFT_SUPERVISION_MODES = frozenset({
    "injected_wait_numeric",   # loss on GT numeric inside injected <confidence> before each Wait
    "injected_wait_format",    # loss on full ``<confidence>X</confidence>\\nWait`` at injected Waits
    "injected_wait_bucket",    # loss on single quantile-bucket digit (0-9) inside injected tags
    "emitted_confidence_numeric",  # loss on GT numeric at model-emitted <confidence> tags only
    "per_wait_prefix",         # one example per Wait, natural-English priming prefix, no XML
    "plain_completion",        # RFT/plain-SFT baseline: loss on the whole completion, no confidence
})


def resolve_train_stop_at_first_wait(
    epoch: int,
    rollout_args: RolloutArgs,
    train_args: ConfidenceTrainingArgs,
) -> bool:
    """Whether train rollouts for *epoch* stop at the first thinking-block ``Wait``."""
    until = int(train_args.train_stop_at_first_wait_until_epoch or 0)
    if until > 0:
        return epoch <= until
    return rollout_args.train_stop_at_first_wait


def resolve_train_sft_supervision(epoch: int, train_args: ConfidenceTrainingArgs) -> str:
    """SFT supervision mode for *epoch* (validated against ``SFT_SUPERVISION_MODES``)."""
    boundary = int(train_args.train_sft_supervision_boundary_epoch or 1)
    if train_args.train_sft_supervision_late and epoch > boundary:
        mode = train_args.train_sft_supervision_late
    elif train_args.train_sft_supervision_early and epoch <= boundary:
        mode = train_args.train_sft_supervision_early
    else:
        mode = train_args.train_sft_supervision
    if mode not in SFT_SUPERVISION_MODES:
        raise ValueError(
            f"Unknown train_sft_supervision mode {mode!r}; "
            f"expected one of {sorted(SFT_SUPERVISION_MODES)}"
        )
    return mode


def annotation_mode_for_supervision(supervision: str) -> str:
    """Rollout annotation backend for an SFT supervision mode."""
    if supervision in (
        "injected_wait_numeric",
        "injected_wait_format",
        "injected_wait_bucket",
        "per_wait_prefix",
        # Plain-SFT/RFT baseline needs no confidence, but reuse inject_at_wait so
        # the run still logs comparable confidence-dist metrics (bonus, ignored by
        # training, which supervises the raw completion).
        "plain_completion",
    ):
        return "inject_at_wait"
    if supervision == "emitted_confidence_numeric":
        return "score_emitted_tags"
    raise ValueError(supervision)


def _sharded_wait_calibration(
    model,
    tokenizer,
    records: list,
    *,
    rollout_args: RolloutArgs,
    dist_state: PartialState,
    system_prompt: Optional[str] = None,
    sft_supervision: str = "injected_wait_numeric",
    declared_output_path: Optional[str] = None,
    max_waits_per_rollout: Optional[int] = None,
) -> dict:
    """Distributed wait-level calibration (prefix label vs trial-answer GT)."""
    rank = dist_state.process_index
    world = dist_state.num_processes
    partial = compute_wait_calibration_mse(
        model,
        tokenizer,
        records,
        max_trial_tokens=rollout_args.max_trial_answer_tokens,
        max_checks=rollout_args.max_val_mse_checks,
        rank=rank,
        world_size=world,
        system_prompt=system_prompt,
        bucket_gt=(sft_supervision in ("injected_wait_bucket", "per_wait_prefix")),
        max_waits_per_rollout=max_waits_per_rollout,
    )
    if world > 1:
        gathered: list = [None] * world
        torch.distributed.all_gather_object(gathered, partial)
        merged = _merge_confidence_mse_partials(gathered)
    else:
        merged = partial
    if declared_output_path and _is_main_process():
        rows = merged.pop("per_wait_rows", [])
        os.makedirs(os.path.dirname(declared_output_path), exist_ok=True)
        with open(declared_output_path, "w", encoding="utf-8") as _f:
            for row in rows:
                _f.write(json.dumps(row, ensure_ascii=False) + "\n")
    else:
        merged.pop("per_wait_rows", None)
    return merged


def _train_wait_coverage_fraction(epoch: int, train_args: ConfidenceTrainingArgs) -> float:
    """Resolve how many thinking-block ``Wait`` tokens to annotate on train rollouts."""
    if train_args.train_wait_coverage_fraction is not None:
        return min(1.0, max(0.0, float(train_args.train_wait_coverage_fraction)))
    return min(1.0, epoch / max(1, train_args.num_epochs))


def _broadcast_stop_flag(dist_state: PartialState, local_stop: bool) -> bool:
    if dist_state.num_processes <= 1:
        return local_stop
    payload = [local_stop]
    torch.distributed.broadcast_object_list(payload, src=0)
    return bool(payload[0])


def _broadcast_object(dist_state: PartialState, value, *, src: int = 0):
    if dist_state.num_processes <= 1:
        return value
    payload = [value]
    torch.distributed.broadcast_object_list(payload, src=src)
    return payload[0]


@dataclass
class ResumeState:
    """Where to continue after a restart, using the same output directory."""

    start_epoch: int
    epoch0_done: bool
    all_done: bool


def _read_metrics_by_epoch(metrics_path: str) -> dict[int, dict]:
    by_epoch: dict[int, dict] = {}
    if not os.path.isfile(metrics_path):
        return by_epoch
    with open(metrics_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "epoch" in rec:
                by_epoch[int(rec["epoch"])] = rec
    return by_epoch


def _load_bucket_calibration(metrics_path: str, scheme: str) -> Optional[tuple[list[float], list[float]]]:
    """Look up persisted (breakpoints, midpoints) from the epoch-1 record.

    Returns None if no record, no key, or no entry for *scheme*. Used on resume
    to restore the quantile-calibrated breakpoints before the first SFT step
    of the resumed epoch.
    """
    by_epoch = _read_metrics_by_epoch(metrics_path)
    rec = by_epoch.get(1)
    if rec is None:
        return None
    cal = rec.get("bucket_calibration")
    if not isinstance(cal, dict):
        return None
    entry = cal.get(scheme)
    if not isinstance(entry, dict):
        return None
    bp = entry.get("breakpoints")
    mp = entry.get("midpoints")
    if not isinstance(bp, list) or not isinstance(mp, list):
        return None
    return [float(x) for x in bp], [float(x) for x in mp]


def _is_epoch0_complete(rec: dict) -> bool:
    return rec.get("val_eval_accuracy") is not None or rec.get("train_label_accuracy") is not None


def _is_training_epoch_complete(rec: dict) -> bool:
    if rec.get("train_loss") is None:
        return False
    if rec.get("val_eval_accuracy") is not None or rec.get("train_label_accuracy") is not None:
        return True
    # eval_every_n_epochs=0 writes val_eval_accuracy=None on purpose after SFT.
    return "val_eval_accuracy" in rec


def _checkpoint_dir(output_dir: str, epoch: int) -> str:
    return os.path.join(output_dir, "checkpoints", f"epoch-{epoch}")


def _checkpoint_has_weights(path: str) -> bool:
    """True when ``path`` has a loadable full-model dump (not tokenizer-only)."""
    if not os.path.isdir(path):
        return False
    if os.path.isfile(os.path.join(path, "model.safetensors")):
        return True
    if os.path.isfile(os.path.join(path, "pytorch_model.bin")):
        return True
    try:
        names = os.listdir(path)
    except OSError:
        return False
    return any(n.startswith("model-") and n.endswith(".safetensors") for n in names)


def _checkpoint_ready(path: str) -> bool:
    return (
        os.path.isdir(path)
        and os.path.isfile(os.path.join(path, "config.json"))
        and _checkpoint_has_weights(path)
    )


def _lora_adapter_ready(path: str) -> bool:
    """True for adapter-only dirs (gpt-oss LoRA dumps have no full ``config.json``)."""
    if not os.path.isdir(path):
        return False
    if not os.path.isfile(os.path.join(path, "adapter_config.json")):
        return False
    return os.path.isfile(os.path.join(path, "adapter_model.safetensors")) or os.path.isfile(
        os.path.join(path, "adapter_model.bin")
    )


def _checkpoint_is_resumable(path: str) -> bool:
    """Mid-ckpt is usable only with weights AND ``trainer_state.json``.

    A crashed FSDP save can leave a tokenizer + partial ``model.safetensors``
    with no trainer state (checkpoint-400 on 7475652). Those must not be
    treated as resume points.
    """
    return _checkpoint_has_weights(path) and os.path.isfile(
        os.path.join(path, "trainer_state.json")
    )


def _drop_incomplete_trainer_checkpoints(epoch_dir: str) -> None:
    import shutil

    if not os.path.isdir(epoch_dir):
        return
    try:
        names = os.listdir(epoch_dir)
    except OSError:
        return
    for name in names:
        if not name.startswith("checkpoint-"):
            continue
        path = os.path.join(epoch_dir, name)
        if os.path.isdir(path) and not _checkpoint_is_resumable(path):
            logger.warning("Removing incomplete mid-epoch checkpoint %s", path)
            shutil.rmtree(path, ignore_errors=True)


def _list_trainer_checkpoints(epoch_dir: str) -> list[tuple[int, str]]:
    if not os.path.isdir(epoch_dir):
        return []
    found: list[tuple[int, str]] = []
    try:
        names = os.listdir(epoch_dir)
    except OSError:
        return []
    for name in names:
        if not name.startswith("checkpoint-"):
            continue
        suffix = name.split("-", 1)[-1]
        try:
            step = int(suffix)
        except ValueError:
            continue
        path = os.path.join(epoch_dir, name)
        if os.path.isdir(path) and _checkpoint_is_resumable(path):
            found.append((step, path))
    found.sort()
    return found


def _latest_trainer_checkpoint(epoch_dir: str) -> Optional[str]:
    """Newest ``checkpoint-{step}`` under an epoch dir, or None."""
    found = _list_trainer_checkpoints(epoch_dir)
    if not found:
        return None
    return found[-1][1]


def _keep_only_latest_trainer_checkpoints(epoch_dir: str, keep: int = 1) -> None:
    """Delete rolling ``checkpoint-*`` dirs, keeping only the newest ``keep``.

    Disk is tight: a group can be >1000 steps. We never accumulate one ckpt per
    save. ``keep=0`` removes all rolling dirs (used after the group-final dump).
    """
    import shutil

    found = _list_trainer_checkpoints(epoch_dir)
    if keep < 0:
        keep = 0
    to_drop = found if keep == 0 else found[:-keep]
    for step, path in to_drop:
        logger.info("Removing extra mid-epoch trainer checkpoint %s", path)
        shutil.rmtree(path, ignore_errors=True)


def _prune_trainer_mid_checkpoints(epoch_dir: str) -> None:
    """Delete every rolling ``checkpoint-*`` after group-final weights exist."""
    _keep_only_latest_trainer_checkpoints(epoch_dir, keep=0)


def _eval_every_n_epochs(train_args: "ConfidenceTrainingArgs") -> int:
    """Resolved val cadence. ``None`` → 1 (legacy). ``0`` means val is off."""
    n = train_args.eval_every_n_epochs
    if n is None:
        return 1
    return int(n)


def _should_run_val_eval(epoch: int, train_args: "ConfidenceTrainingArgs") -> bool:
    """Whether this training epoch should generate held-out val rollouts."""
    n = _eval_every_n_epochs(train_args)
    if n <= 0:
        return False
    if n == 1:
        return True
    if epoch >= int(train_args.num_epochs):
        return True
    return epoch % n == 0


def _is_kept_eval_epoch(epoch: int, eval_every_n_epochs: int, num_epochs: int) -> bool:
    n = 1 if eval_every_n_epochs is None else int(eval_every_n_epochs)
    if n <= 0:
        return False
    if n == 1:
        return True
    return epoch == num_epochs or (epoch > 0 and epoch % n == 0)


def _prune_old_checkpoints(
    output_dir: str,
    current_epoch: int,
    *,
    eval_every_n_epochs: int,
    keep_last_n: Optional[int],
    num_epochs: int,
) -> None:
    """Drop intermediate checkpoints so high-frequency runs do not fill disk."""
    if keep_last_n is None or int(keep_last_n) < 1:
        return
    ckpt_root = os.path.join(output_dir, "checkpoints")
    if not os.path.isdir(ckpt_root):
        return
    keep = set(range(max(1, current_epoch - int(keep_last_n) + 1), current_epoch + 1))
    for epoch in range(1, current_epoch + 1):
        if _is_kept_eval_epoch(epoch, eval_every_n_epochs, num_epochs):
            keep.add(epoch)
    import shutil
    for name in os.listdir(ckpt_root):
        if not name.startswith("epoch-"):
            continue
        try:
            epoch = int(name.split("-", 1)[1])
        except ValueError:
            continue
        if epoch in keep:
            continue
        path = os.path.join(ckpt_root, name)
        logger.info(
            "Pruning checkpoint %s (keep last %d + eval epochs)",
            path,
            int(keep_last_n),
        )
        shutil.rmtree(path, ignore_errors=True)


def _expected_train_label_rows(n_samples: int, num_rollouts: int) -> int:
    return n_samples * num_rollouts


def _even_split(items: list, k: int) -> list[list]:
    """Split ``items`` into ``k`` contiguous near-equal groups (sizes differ by
    at most 1; the first ``len % k`` groups get one extra), like np.array_split.
    """
    n = len(items)
    base, rem = divmod(n, k)
    groups: list[list] = []
    start = 0
    for i in range(k):
        size = base + (1 if i < rem else 0)
        groups.append(items[start : start + size])
        start += size
    return groups


def _seed_rollout_file_from_dir(seed_dir: str, output_dir: str, filename: str) -> bool:
    """Copy ``seed_dir/filename`` into ``output_dir/rollouts/`` if it exists there
    and is not already present locally. Rank-0 only. Returns True if copied.

    Used by ``presft_rollouts_dir`` to reuse a previous run's pre-SFT rollouts and
    skip generation. Never clobbers a file this run already produced/resumed.
    """
    import shutil
    src = os.path.join(seed_dir, filename)
    dst = os.path.join(output_dir, "rollouts", filename)
    if not os.path.isfile(src) or os.path.isfile(dst):
        return False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst)
    return True


def _seed_train_label_epoch1_from_presft(
    seed_dir: str,
    output_dir: str,
    epoch_train_samples: list[dict],
    num_rollouts: int,
) -> bool:
    """Filter a previous run's pre-SFT ``train_label_epoch1.jsonl`` to this group.

    Matches by problem text and remaps ``sample_index`` to this group's 0..n-1
    order. Rank-0 only. Never clobbers a file this run already produced.
    Returns True if a complete matching file was written.
    """
    src = os.path.join(seed_dir, "train_label_epoch1.jsonl")
    dst = os.path.join(output_dir, "rollouts", "train_label_epoch1.jsonl")
    if not os.path.isfile(src) or os.path.isfile(dst):
        return False
    by_problem: dict[str, list[dict]] = {}
    with open(src, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            by_problem.setdefault(str(obj.get("problem", "")), []).append(obj)
    selected: list[dict] = []
    for new_idx, sample in enumerate(epoch_train_samples):
        problem = str(sample.get("problem", ""))
        rows = by_problem.get(problem)
        if not rows:
            logger.warning(
                "[presft_rollouts] train seed missing problem %d (%s...); not seeding.",
                new_idx,
                problem[:80],
            )
            return False
        if len(rows) != num_rollouts:
            logger.warning(
                "[presft_rollouts] train seed has %d rollouts for problem %d, "
                "expected %d; not seeding.",
                len(rows),
                new_idx,
                num_rollouts,
            )
            return False
        for obj in sorted(rows, key=lambda r: int(r.get("rollout_index", 0))):
            rec = dict(obj)
            rec["sample_index"] = new_idx
            selected.append(rec)
    expected = len(epoch_train_samples) * num_rollouts
    if len(selected) != expected:
        return False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w", encoding="utf-8") as f:
        for rec in selected:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    logger.info(
        "[presft_rollouts] seeded train_label_epoch1.jsonl with %d rollouts "
        "(%d problems) filtered from %s",
        len(selected),
        len(epoch_train_samples),
        seed_dir,
    )
    return True


def _seed_and_reuse_eval_split(
    *,
    dist_state,
    train_args,
    rollout_args,
    epoch: int,
    split: str,
    samples: list,
    num_rollouts: int,
    eval_model,
    eval_tokenizer,
    system_prompt,
    allow_generate: bool = True,
) -> list:
    """Return eval rollouts for *split*, reusing already-present rollouts when possible.

    Reuse precedence:
      1. If ``{split}_epoch{N}.jsonl`` already exists in this run's output_dir with a
         matching row count, reuse it (supports resuming a failed run — the file was
         produced by this run's own model, so it stays online-correct).
      2. Only for the pre-SFT baseline (``epoch == 0``, base model), seed the file
         from ``presft_rollouts_dir`` first. Post-training val (epoch>0) is generated
         by this run's checkpoints and is never seeded from another run.
      3. Otherwise generate fresh, unless ``allow_generate`` is False (used when
         ``eval_every_n_epochs=0`` so training never generates validation rollouts).

    All eval confidence (GT + declared) is re-probed downstream with the current
    model, so only the reasoning generation is skipped.
    """
    path = os.path.join(train_args.output_dir, "rollouts", f"{split}_epoch{epoch}.jsonl")
    if train_args.presft_rollouts_dir and epoch == 0 and dist_state.is_main_process:
        if _seed_rollout_file_from_dir(
            train_args.presft_rollouts_dir, train_args.output_dir, f"{split}_epoch{epoch}.jsonl"
        ):
            logger.info(
                "[presft_rollouts] seeded %s_epoch0.jsonl (pre-SFT baseline) from %s",
                split, train_args.presft_rollouts_dir,
            )
    dist_state.wait_for_everyone()
    expected = _expected_train_label_rows(len(samples), num_rollouts)
    local_ok = (
        _train_label_jsonl_usable(path, expected) if dist_state.is_main_process else False
    )
    if _broadcast_object(dist_state, local_ok):
        if dist_state.is_main_process:
            logger.info(
                "[rollouts] reusing %s (%d rollouts); skipping %s generation.",
                path, expected, split,
            )
        return _load_train_label_records(path)
    if not allow_generate:
        if dist_state.is_main_process:
            logger.info(
                "[rollouts] %s missing and eval_every_n_epochs<=0; not generating %s.",
                path, split,
            )
        return []
    return generate_and_log_split(
        eval_model,
        eval_tokenizer,
        samples,
        epoch=epoch,
        split=split,
        rollout_args=rollout_args,
        output_dir=train_args.output_dir,
        num_rollouts=num_rollouts,
        batch_size=rollout_args.eval_generation_batch_size,
        dist_state=dist_state,
        system_prompt=system_prompt,
    )


def _generated_staging_usable(path: str, expected_rows: int) -> bool:
    """True if a per-rank HF generation shard has the expected complete rows."""
    if expected_rows <= 0 or not os.path.isfile(path):
        return False
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                return False
            if rec.get("completion") is None:
                return False
            n += 1
    return n == expected_rows


def _train_label_jsonl_usable(path: str, expected_rows: int) -> bool:
    if not os.path.isfile(path):
        return False
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            n += 1
            if n == 1:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    return False
                if not rec.get("annotated_completion"):
                    return False
    return n == expected_rows


def _load_train_label_records(path: str) -> list[RolloutRecord]:
    records: list[RolloutRecord] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            checks = obj.get("confidence_checks") or []
            records.append(
                RolloutRecord(
                    epoch=int(obj["epoch"]),
                    split=str(obj["split"]),
                    sample_index=int(obj["sample_index"]),
                    rollout_index=int(obj["rollout_index"]),
                    problem=str(obj["problem"]),
                    answer=str(obj.get("answer", "")),
                    prompt_text=str(obj.get("prompt_text", "")),
                    completion=str(obj["completion"]),
                    annotated_completion=str(obj.get("annotated_completion", "")),
                    confidence_checks=checks,
                    completion_tokens=int(obj.get("completion_tokens", 0)),
                    wall_time=float(obj.get("wall_time", 0.0)),
                )
            )
    records.sort(key=lambda r: (r.sample_index, r.rollout_index))
    return records


def _detect_resume_state(
    output_dir: str,
    metrics_path: str,
    num_epochs: int,
) -> ResumeState:
    by_epoch = _read_metrics_by_epoch(metrics_path)
    epoch0_done = 0 in by_epoch and _is_epoch0_complete(by_epoch[0])

    start_epoch = num_epochs + 1
    for epoch in range(1, num_epochs + 1):
        rec = by_epoch.get(epoch)
        if rec is not None and _is_training_epoch_complete(rec):
            continue
        start_epoch = epoch
        break

    return ResumeState(
        start_epoch=start_epoch,
        epoch0_done=epoch0_done,
        all_done=start_epoch > num_epochs,
    )


def _training_metrics_from_epoch_record(rec: dict) -> dict:
    training = dict(rec.get("training") or {})
    if rec.get("train_loss") is not None:
        training.setdefault("train_loss", rec["train_loss"])
    training.setdefault("train_examples", training.get("train_examples", 0))
    training.setdefault("checkpoint_dir", training.get("checkpoint_dir", ""))
    return training


def _epoch_metrics_complete(epoch: int, rec: dict | None) -> bool:
    if rec is None:
        return False
    if epoch == 0:
        return _is_epoch0_complete(rec)
    return _is_training_epoch_complete(rec)


def _should_refresh_epoch_plot(
    metrics_path: str, plots_dir: str, epoch: int
) -> bool:
    """Skip replotting when a finished epoch already has its overview PNG."""
    overview = os.path.join(plots_dir, f"metrics_epoch{epoch:02d}.png")
    if not os.path.isfile(overview):
        return True
    rec = _read_metrics_by_epoch(metrics_path).get(epoch)
    if _epoch_metrics_complete(epoch, rec):
        return False
    return True


def _should_stop_for_loopy_rollouts(
    dist_state: PartialState,
    *,
    train_label_health: dict | None,
    val_eval_health: dict | None,
    threshold: float,
    epoch: int,
    context: str,
) -> bool:
    train_frac = (train_label_health or {}).get("frac_loopy", 0.0)
    val_frac = (val_eval_health or {}).get("frac_loopy", 0.0)
    worst = max(train_frac, val_frac)
    local_stop = dist_state.is_main_process and worst > threshold
    stop = _broadcast_stop_flag(dist_state, local_stop)
    if stop and dist_state.is_main_process:
        logger.error(
            "Stopping training: frac_loopy %.1f%% > %.1f%% threshold (%s, epoch %d). "
            "train_label=%.1f%% val_eval=%.1f%%",
            100.0 * worst,
            100.0 * threshold,
            context,
            epoch,
            100.0 * train_frac,
            100.0 * val_frac,
        )
    return stop


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )
    # Suppress noisy HuggingFace hub HTTP traffic (cache-check requests).
    for _noisy in ("httpx", "httpcore", "huggingface_hub.file_download"):
        logging.getLogger(_noisy).setLevel(logging.WARNING)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rank() -> int:
    return int(os.environ.get("RANK", "0"))


def _local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def _is_main_process() -> bool:
    return _rank() == 0


def _dtype(name: str):
    return {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }[name.lower()]


def load_model_and_tokenizer(
    args: ModelArgs,
    pretrained_override: Optional[str] = None,
    *,
    for_fsdp: bool = False,
):
    quantization_config = None
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=_dtype(args.torch_dtype),
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    pretrained = pretrained_override or args.model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(
        pretrained,
        cache_dir=args.cache_dir,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if torch.cuda.is_available() and world_size > 1:
        torch.cuda.set_device(_local_rank())

    # Generation / probing never go through accelerate.prepare(), so each rank
    # must load a full replica on its device. SFT does go through Trainer+FSDP:
    # keep ACCELERATE_USE_FSDP / FSDP_CPU_RAM_EFFICIENT_LOADING so non-rank-0
    # loads empty weights and FSDP shards instead of every rank holding a full copy.
    device_map = None
    _saved_env: dict[str, str] = {}
    if not for_fsdp:
        if world_size > 1 and torch.cuda.is_available():
            device_map = {"": f"cuda:{_local_rank()}"}
        else:
            device_map = "auto" if torch.cuda.is_available() else None
        for _key in ("ACCELERATE_USE_FSDP", "FSDP_CPU_RAM_EFFICIENT_LOADING"):
            _val = os.environ.pop(_key, None)
            if _val is not None:
                _saved_env[_key] = _val

    try:
        from_pretrained_kwargs = dict(
            cache_dir=args.cache_dir,
            trust_remote_code=args.trust_remote_code,
            dtype=_dtype(args.torch_dtype),
            attn_implementation=args.attn_implementation,
            quantization_config=quantization_config,
        )
        if device_map is not None:
            from_pretrained_kwargs["device_map"] = device_map
        model = AutoModelForCausalLM.from_pretrained(pretrained, **from_pretrained_kwargs)
    finally:
        os.environ.update(_saved_env)

    if args.use_lora:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        if args.load_in_4bit:
            model = prepare_model_for_kbit_training(model)
        target_modules = (
            [m.strip() for m in args.lora_target_modules.split(",") if m.strip()]
            if args.lora_target_modules
            else "all-linear"
        )
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()

    if not for_fsdp and world_size > 1 and torch.cuda.is_available():
        model.to(torch.device("cuda", _local_rank()))

    return model, tokenizer


def _dataset_to_list(ds) -> list[dict]:
    return [{"problem": row["problem"], "answer": row.get("answer", "")} for row in ds]


def _write_metrics(path: str, record: dict, dist_state=None, *, replace_epoch: bool = False) -> None:
    # Use accelerate PartialState when available; fall back to RANK env var.
    is_main = (
        dist_state.is_main_process
        if dist_state is not None
        else _is_main_process()
    )
    if not is_main:
        return
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
        epoch_key = record.get("epoch")
        if replace_epoch and epoch_key is not None and os.path.isfile(path):
            lines = open(path, encoding="utf-8").readlines()
            replaced = False
            for i in range(len(lines) - 1, -1, -1):
                try:
                    existing = json.loads(lines[i])
                except json.JSONDecodeError:
                    continue
                if existing.get("epoch") == epoch_key:
                    lines[i] = line
                    replaced = True
                    break
            if replaced:
                with open(path, "w", encoding="utf-8") as f:
                    f.writelines(lines)
                return
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
    except Exception as exc:
        logger.error("Failed to write metrics to %s: %s", path, exc)


def _save_config(output_dir: str, *args) -> None:
    if not _is_main_process():
        return
    os.makedirs(output_dir, exist_ok=True)
    payload = {}
    for arg in args:
        payload[arg.__class__.__name__] = asdict(arg)
    with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _weights_path_for_epoch(epoch: int, model_args: ModelArgs, train_args: ConfidenceTrainingArgs) -> str:
    if epoch == 1:
        return model_args.model_name_or_path
    return os.path.join(train_args.output_dir, "checkpoints", f"epoch-{epoch - 1}")


def generate_and_log_split(
    model,
    tokenizer,
    samples: list[dict],
    *,
    epoch: int,
    split: str,
    rollout_args: RolloutArgs,
    output_dir: str,
    num_rollouts: int,
    batch_size: int,
    dist_state=None,
    generated: Optional[list[tuple[int, int, str]]] = None,
    stop_at_first_wait: bool = False,
    system_prompt: Optional[str] = None,
) -> list:
    """Generate rollouts for *samples* and log them."""
    model.eval()
    world_size = dist_state.num_processes if dist_state is not None else 1
    rank = dist_state.process_index if dist_state is not None else 0

    if generated is None:
        rank_indices = list(range(rank, len(samples), world_size))
        rank_samples = [samples[i] for i in rank_indices]
        local_rows = generate_hf_rollouts(
            model,
            tokenizer,
            rank_samples,
            num_rollouts=num_rollouts,
            max_new_tokens=rollout_args.max_new_tokens,
            temperature=rollout_args.temperature,
            top_p=rollout_args.top_p,
            top_k=rollout_args.top_k,
            min_p=rollout_args.min_p,
            batch_size=batch_size,
            global_sample_indices=rank_indices,
            rank=rank,
            max_time=rollout_args.max_generation_time_sec,
            stop_at_first_wait=stop_at_first_wait,
            system_prompt=system_prompt,
            keep_special_tokens=rollout_args.keep_special_tokens,
        )
        global_rows = [
            (rank_indices[local_idx], rollout_idx, completion)
            for local_idx, rollout_idx, completion in local_rows
        ]
        if world_size > 1:
            gathered: list = [None] * world_size
            torch.distributed.all_gather_object(gathered, global_rows)
            generated = sorted(
                [row for rank_rows in gathered for row in rank_rows],
                key=lambda t: (t[0], t[1]),
            )
        else:
            generated = global_rows

    rank_generated = [t for i, t in enumerate(generated) if i % world_size == rank]
    rank_records = build_rollout_records(
        model,
        tokenizer,
        samples,
        rank_generated,
        epoch=epoch,
        split=split,
        max_trial_tokens=rollout_args.max_trial_answer_tokens,
        coverage_fraction=1.0,
        system_prompt=system_prompt,
    )
    if world_size > 1:
        gathered_records: list = [None] * world_size
        torch.distributed.all_gather_object(gathered_records, rank_records)
        records = sorted(
            [r for rank_recs in gathered_records for r in rank_recs],
            key=lambda r: (r.sample_index, r.rollout_index),
        )
    else:
        records = rank_records

    dict_records = [asdict(r) for r in records]
    is_main = dist_state.is_main_process if dist_state is not None else _is_main_process()
    if is_main:
        epoch_path = os.path.join(output_dir, "rollouts", f"{split}_epoch{epoch}.jsonl")
        os.makedirs(os.path.dirname(epoch_path), exist_ok=True)
        with open(epoch_path, "w", encoding="utf-8") as _ef:
            for _r in dict_records:
                _ef.write(json.dumps(_r, ensure_ascii=False) + "\n")
        append_jsonl(os.path.join(output_dir, "rollouts", "all_rollouts.jsonl"), dict_records)
    return records


def _filter_sft_correct_records(records: list) -> list:
    """Keep only rollouts whose final boxed answer matches ground truth.

    Same accuracy check used by ``compute_accuracy_metrics``.
    """
    kept = []
    for r in records:
        gt = getattr(r, "answer", "") or ""
        if not gt:
            continue
        pred = extract_boxed_answer(r.completion)
        if answers_equivalent(pred, gt):
            kept.append(r)
    return kept


def _unwrap_fsdp_module(mod):
    """Walk FSDP / DDP wrappers down to the real nn.Module."""
    seen = set()
    while mod is not None and id(mod) not in seen:
        seen.add(id(mod))
        inner = getattr(mod, "_fsdp_wrapped_module", None) or getattr(mod, "module", None)
        if inner is None or inner is mod:
            return mod
        mod = inner
    return mod


def _confsft_fsdp_safe_embed_row(embed, token_id, like: torch.Tensor) -> torch.Tensor:
    """Return ``embed.weight[token_id]`` even when FSDP flattened the table to 1-D.

    ``Gemma4Model.forward`` indexes ``embed_tokens.weight[pad_token_id, :]`` from
    *outside* the embedding FSDP unit. After wrapping ``Gemma4TextScaledWordEmbedding``,
    that ``.weight`` is a 1-D shard and raises ``IndexError: too many indices for
    tensor of dimension 1``. Routing through ``embed(ids)`` lets FSDP
    all-gather, then we undo ``Gemma4TextScaledWordEmbedding``'s scale so the row
    matches a raw ``.weight`` lookup.
    """
    idx = torch.tensor([int(token_id)], device=like.device, dtype=torch.long)
    row = embed(idx).squeeze(0)
    inner = _unwrap_fsdp_module(embed)
    scale = getattr(inner, "embed_scale", None)
    if scale is None:
        scale = getattr(inner, "scalar_embed_scale", 1.0)
    if torch.is_tensor(scale):
        scale = scale.to(device=row.device, dtype=row.dtype)
    else:
        scale = row.new_tensor(scale)
    return row / scale


_GEMMA4_PAD_WEIGHT_LOOKUP = (
    "pad_embedding = self.language_model.embed_tokens.weight[self.config.text_config.pad_token_id, :]"
)
_GEMMA4_PAD_WEIGHT_LOOKUP_FIXED = (
    "pad_embedding = _confsft_fsdp_safe_embed_row("
    "self.language_model.embed_tokens, self.config.text_config.pad_token_id, inputs_embeds)"
)


def _patch_gemma4_fsdp_pad_embedding() -> bool:
    """Rewrite Gemma4's pad-row lookup so FSDP-sharded ``embed_tokens`` still works."""
    try:
        from transformers.models.gemma4 import modeling_gemma4 as gemma4_mod
        from transformers.models.gemma4.modeling_gemma4 import Gemma4Model
    except ImportError:
        return False
    if getattr(Gemma4Model, "_confsft_fsdp_pad_patched", False):
        return True
    src = textwrap.dedent(inspect.getsource(Gemma4Model.forward))
    if _GEMMA4_PAD_WEIGHT_LOOKUP not in src:
        logger.warning(
            "Gemma4 pad-embedding lookup not found in Gemma4Model.forward; "
            "FSDP-sharded embed_tokens may IndexError (transformers source changed)."
        )
        return False
    # Keep the existing @merge_with_config_defaults / @can_return_tuple wrappers.
    # Re-executing those decorators at module scope breaks @auto_docstring.
    lines = src.splitlines(True)
    while lines and lines[0].lstrip().startswith("@"):
        lines.pop(0)
    patched = "".join(lines).replace(
        _GEMMA4_PAD_WEIGHT_LOOKUP, _GEMMA4_PAD_WEIGHT_LOOKUP_FIXED, 1
    )
    ns = dict(gemma4_mod.__dict__)
    ns["_confsft_fsdp_safe_embed_row"] = _confsft_fsdp_safe_embed_row
    exec(compile(patched, "<confsft_gemma4_pad_patch>", "exec"), ns)
    new_fn = ns["forward"]
    holder = Gemma4Model.forward
    if not hasattr(holder, "__wrapped__"):
        Gemma4Model.forward = new_fn
    else:
        while hasattr(holder.__wrapped__, "__wrapped__"):
            holder = holder.__wrapped__
        holder.__wrapped__ = new_fn
    Gemma4Model._confsft_fsdp_pad_patched = True
    gemma4_mod._confsft_fsdp_safe_embed_row = _confsft_fsdp_safe_embed_row
    if _is_main_process():
        logger.info(
            "Patched Gemma4Model.forward pad-embedding lookup for FSDP-sharded embed_tokens"
        )
    return True


def _mark_gemma4_ple_for_fsdp(model) -> bool:
    """Give E4B per-layer embeddings a distinct class so FSDP can shard them.

    TRANSFORMER_BASED_WRAP matches on class name, and both ``embed_tokens`` and
    ``embed_tokens_per_layer`` are ``Gemma4TextScaledWordEmbedding``. Wrapping that
    class shards the regular table too, which breaks ``.weight[pad_id, :]``.
    Tag only the large per-layer embedding (PLE) module so ``embed_tokens`` stays 2-D.
    """
    stack = [model]
    seen = set()
    marked = False
    while stack:
        obj = stack.pop()
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        ple = getattr(obj, "embed_tokens_per_layer", None)
        if ple is not None and type(ple).__name__ != "Gemma4TextPerLayerEmbedding":
            ple.__class__ = type("Gemma4TextPerLayerEmbedding", (type(ple),), {})
            marked = True
        for name in ("model", "language_model", "text_model"):
            child = getattr(obj, name, None)
            if child is not None and child is not obj:
                stack.append(child)
    if marked and _is_main_process():
        logger.info(
            "Tagged embed_tokens_per_layer as Gemma4TextPerLayerEmbedding "
            "so FSDP shards PLE without sharding embed_tokens"
        )
    return marked


def run_epoch_training(
    model_args: "ModelArgs",
    weights_path: str,
    train_records: list,
    *,
    epoch: int,
    train_args: ConfidenceTrainingArgs,
    sft_supervision: str,
    system_prompt: Optional[str] = None,
) -> dict:
    use_fsdp = os.environ.get("ACCELERATE_USE_FSDP", "").lower() in {"1", "true", "yes"}
    epoch_dir = os.path.join(train_args.output_dir, "checkpoints", f"epoch-{epoch}")
    _drop_incomplete_trainer_checkpoints(epoch_dir)
    resume_ckpt = None
    weights_to_load = weights_path
    skip_fsdp_weight_reload = False
    if train_args.resume:
        resume_ckpt = _latest_trainer_checkpoint(epoch_dir)
        if resume_ckpt and _checkpoint_has_weights(resume_ckpt):
            # Single-process Trainer dumps are model.safetensors, not
            # pytorch_model_fsdp.bin. Load them as the FSDP init so resuming uses
            # the trained weights instead of crashing in load_fsdp_model.
            weights_to_load = resume_ckpt
            skip_fsdp_weight_reload = True
            if _is_main_process():
                logger.info(
                    "Resume: loading model weights from %s (HF dump; 1-GPU↔FSDP safe)",
                    resume_ckpt,
                )
        elif resume_ckpt and _is_main_process():
            logger.info("Resume: trainer_state from %s (no HF full weights in dir)", resume_ckpt)
    model, tokenizer = load_model_and_tokenizer(
        model_args, pretrained_override=weights_to_load, for_fsdp=use_fsdp
    )
    if use_fsdp:
        _mark_gemma4_ple_for_fsdp(model)
        _patch_gemma4_fsdp_pad_embedding()
    frozen_towers = []
    for obj in (model, getattr(model, "model", None)):
        if obj is None:
            continue
        for name in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
            mod = getattr(obj, name, None)
            if mod is None:
                continue
            mod.requires_grad_(False)
            frozen_towers.append(name)
    if _is_main_process() and frozen_towers:
        logger.info("SFT: froze unused multimodal modules %s", sorted(set(frozen_towers)))
    examples = build_sft_examples(
        tokenizer,
        train_records,
        max_length=train_args.max_length,
        supervision=sft_supervision,
        system_prompt=system_prompt,
    )
    drop_over = train_args.drop_examples_over_length
    if drop_over is not None and examples:
        kept = []
        dropped = []
        for ex in examples:
            n_tok = len(ex.input_ids)
            if n_tok > int(drop_over):
                dropped.append((ex.sample_index, ex.rollout_index, ex.wait_index, n_tok))
            else:
                kept.append(ex)
        if _is_main_process():
            logger.info(
                "[sft_examples] drop_examples_over_length=%d dropped %d/%d; remaining=%d dropped=%s",
                int(drop_over),
                len(dropped),
                len(dropped) + len(kept),
                len(kept),
                dropped,
            )
        examples = kept
    if examples:
        # Log a snippet of the first supervised span so we can verify the label
        # being trained on (digit vs verbal) without manually decoding tensors.
        ex = examples[0]
        supervised_ids = [tid for tid, lbl in zip(ex.input_ids, ex.labels) if lbl != -100]
        logger.info(
            "[sft_examples] epoch=%d supervision=%s bucket_scheme=%s n_examples=%d "
            "first_supervised_tokens=%r decoded=%r",
            epoch, sft_supervision, _sft_module.BUCKET_SCHEME,
            len(examples), supervised_ids[:8],
            tokenizer.decode(supervised_ids[:8], skip_special_tokens=True),
        )
    if not examples:
        logger.warning(
            "No SFT examples for epoch %s (supervision=%s); skipping SFT.",
            epoch,
            sft_supervision,
        )
        return {"train_loss": None, "train_examples": 0, "sft_supervision": sft_supervision}

    train_dataset = ConfidenceSFTDataset(examples)

    # HuggingFace Trainer raises if both GC flags are true. Multi-GPU FSDP
    # checkpoints in the accelerate yaml; 1-GPU (no FSDP) uses Trainer GC.
    use_trainer_gc = not use_fsdp
    use_fsdp_ac = use_fsdp
    if _is_main_process():
        logger.info(
            "SFT: fsdp=%s trainer_gradient_checkpointing=%s fsdp_activation_checkpointing=%s",
            use_fsdp,
            use_trainer_gc,
            use_fsdp_ac,
        )

    # warmup_ratio → warmup_steps. Divide by world_size: under FSDP the data is
    # sharded across ranks, so the HF Trainer's actual optimizer-step count is
    # per-rank — omitting world_size over-counts steps and inflates the warmup.
    import math as _math
    _world_size = int(os.environ.get("WORLD_SIZE", "1"))
    _total_steps = _math.ceil(
        len(train_dataset)
        / (train_args.per_device_train_batch_size * train_args.gradient_accumulation_steps * _world_size)
    )
    _warmup_steps = max(1, round(train_args.warmup_ratio * _total_steps))

    _save_steps = int(train_args.sft_save_steps or 0)
    _save_kwargs: dict = {"save_strategy": "no"}
    if _save_steps > 0:
        _save_kwargs = {
            "save_strategy": "steps",
            "save_steps": _save_steps,
            "save_total_limit": max(1, int(train_args.save_total_limit or 1)),
            "save_on_each_node": False,
        }
        if _is_main_process():
            logger.info(
                "SFT rolling checkpoints every %d steps (keep %s) under %s",
                _save_steps,
                _save_kwargs["save_total_limit"],
                epoch_dir,
            )

    args = TrainingArguments(
        output_dir=epoch_dir,
        num_train_epochs=train_args.sft_passes_per_rollout,
        per_device_train_batch_size=train_args.per_device_train_batch_size,
        gradient_accumulation_steps=train_args.gradient_accumulation_steps,
        learning_rate=train_args.learning_rate,
        warmup_steps=_warmup_steps,
        weight_decay=train_args.weight_decay,
        max_grad_norm=train_args.max_grad_norm,
        logging_steps=train_args.logging_steps,
        report_to=[] if train_args.report_to == "none" else [train_args.report_to],
        run_name=train_args.run_name,
        bf16=train_args.bf16,
        fp16=train_args.fp16,
        gradient_checkpointing=use_trainer_gc,
        remove_unused_columns=False,
        optim="adafactor",
        **_save_kwargs,
    )
    if use_trainer_gc or use_fsdp_ac:
        model.config.use_cache = False

    trainer = ChunkedLossTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        data_collator=DataCollatorForConfidenceSFT(tokenizer),
    )
    trainer._confsft_skip_fsdp_weight_reload = skip_fsdp_weight_reload
    if resume_ckpt and _is_main_process():
        logger.info(
            "Resuming SFT from %s (skip_fsdp_weight_reload=%s)",
            resume_ckpt,
            skip_fsdp_weight_reload,
        )
    result = trainer.train(resume_from_checkpoint=resume_ckpt)
    if train_args.save_every_epoch:
        trainer.save_model(epoch_dir)
        if _is_main_process() and _checkpoint_has_weights(epoch_dir):
            _prune_trainer_mid_checkpoints(epoch_dir)
    metrics = dict(result.metrics)
    metrics["train_examples"] = len(examples)
    metrics["checkpoint_dir"] = epoch_dir
    metrics["steps_per_epoch"] = _total_steps
    # Capture per-step train loss from Trainer log history for fine-grained plotting.
    metrics["step_losses"] = [
        {"step": entry["step"], "loss": float(entry["loss"])}
        for entry in trainer.state.log_history
        if "loss" in entry and "step" in entry
    ]
    model.config.use_cache = True
    metrics["sft_supervision"] = sft_supervision
    return metrics


def _flatten_experiment_config(config: dict) -> dict:
    """Accept saved nested run dumps (``ModelArgs``/… sections) and drop unknown keys.

    Training configs are flat. Offline probe/eval often pass the nested
    ``outputs/<run>/config.json``. Extra keys (``eval_vllm_max_model_len``,
    ``reasoning_effort``, …) are ignored so HfArgumentParser does not crash.
    """
    nested = ("ModelArgs", "MathDataArgs", "RolloutArgs", "ConfidenceTrainingArgs")
    if any(isinstance(config.get(name), dict) for name in nested):
        flat: dict = {}
        for key, value in config.items():
            if key in nested and isinstance(value, dict):
                flat.update(value)
            elif key not in nested and not isinstance(value, dict):
                flat[key] = value
        eval_len = flat.get("eval_vllm_max_model_len")
        if eval_len is not None:
            try:
                flat["vllm_max_model_len"] = max(
                    int(flat.get("vllm_max_model_len") or 0),
                    int(eval_len),
                )
            except (TypeError, ValueError):
                pass
        config = flat
    known = {
        f.name
        for cls in (ModelArgs, MathDataArgs, RolloutArgs, ConfidenceTrainingArgs)
        for f in fields(cls)
    }
    return {k: v for k, v in config.items() if k in known}


def parse_experiment_from_argv(argv: list[str]) -> tuple[ModelArgs, MathDataArgs, RolloutArgs, ConfidenceTrainingArgs]:
    """Parse config JSON (first arg) plus CLI overrides into experiment dataclasses."""
    parser = HfArgumentParser((ModelArgs, MathDataArgs, RolloutArgs, ConfidenceTrainingArgs))
    if len(argv) >= 1 and argv[0].endswith(".json"):
        with open(argv[0], "r", encoding="utf-8") as f:
            config = json.load(f)
        if not isinstance(config, dict):
            raise ValueError(f"config {argv[0]} is not a JSON object")
        config = _flatten_experiment_config(config)
        config_args: list[str] = []
        for key, value in config.items():
            if value is None:
                continue
            config_args.append(f"--{key}")
            config_args.append(str(value).lower() if isinstance(value, bool) else str(value))
        return parser.parse_args_into_dataclasses(args=config_args + argv[1:])
    if not argv:
        return parser.parse_args_into_dataclasses()
    return parser.parse_args_into_dataclasses(args=argv)


def _maybe_init_wandb(train_args: "ConfidenceTrainingArgs", dist_state) -> object | None:
    """Initialize Weights & Biases on the main process only.

    Returns the wandb module on success, None when wandb is not configured or
    not installed.

    Resumes the same wandb run across crashes by writing the run id to
    ``<output_dir>/wandb_run_id.txt``.
    """
    if not dist_state.is_main_process:
        return None
    if train_args.report_to != "wandb":
        return None
    try:
        import wandb as _wandb  # type: ignore[import-not-found]
    except Exception:
        logger.warning("[wandb] requested but wandb is not installed; skipping")
        return None

    output_dir = train_args.output_dir
    run_name = train_args.run_name or os.path.basename(os.path.normpath(output_dir))
    project = train_args.wandb_project or "confsft"
    run_id_file = os.path.join(output_dir, "wandb_run_id.txt")
    run_id = None
    if os.path.isfile(run_id_file):
        try:
            with open(run_id_file) as _f:
                run_id = _f.read().strip() or None
        except OSError:
            run_id = None

    init_kwargs = dict(
        project=project,
        name=run_name,
        config={
            "output_dir": output_dir,
            "num_epochs": train_args.num_epochs,
            "sft_passes_per_rollout": train_args.sft_passes_per_rollout,
            "train_sft_supervision": train_args.train_sft_supervision,
            "bucket_scheme": getattr(train_args, "bucket_scheme", None),
            "max_length": train_args.max_length,
            "learning_rate": train_args.learning_rate,
            "gradient_accumulation_steps": train_args.gradient_accumulation_steps,
        },
        dir=output_dir,
    )
    if train_args.wandb_entity:
        init_kwargs["entity"] = train_args.wandb_entity
    if run_id:
        init_kwargs["id"] = run_id
        init_kwargs["resume"] = "allow"

    try:
        _wandb.init(**init_kwargs)
    except Exception as e:
        logger.warning("[wandb] init failed: %s; continuing without wandb", e)
        return None

    new_id = getattr(getattr(_wandb, "run", None), "id", None)
    if new_id and not run_id:
        try:
            with open(run_id_file, "w") as _f:
                _f.write(new_id)
        except OSError as e:
            logger.warning("[wandb] could not persist run id to %s: %s", run_id_file, e)
    logger.info("[wandb] initialized: project=%s name=%s id=%s", project, run_name, new_id)
    return _wandb


def _flatten_for_wandb(metrics: dict, parent: str = "", sep: str = "/") -> dict:
    """Flatten nested metrics dict into wandb-friendly key/value pairs.

    Skips lists, NaN/Inf, None, and string values; keeps numeric leaves only
    so the wandb dashboard groups them under their parent metric name.
    """
    import math
    flat: dict = {}
    for k, v in metrics.items():
        key = f"{parent}{sep}{k}" if parent else str(k)
        if isinstance(v, dict):
            flat.update(_flatten_for_wandb(v, key, sep))
        elif isinstance(v, bool):
            flat[key] = int(v)
        elif isinstance(v, (int, float)):
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                continue
            flat[key] = v
    return flat


def _log_epoch_to_wandb(wandb_module, epoch_metrics: dict, epoch: int) -> None:
    if wandb_module is None:
        return
    try:
        flat = _flatten_for_wandb(epoch_metrics)
        flat["epoch"] = epoch
        wandb_module.log(flat, step=epoch)
    except Exception as e:
        logger.warning("[wandb] log failed at epoch %d: %s", epoch, e)


def configure_sft_globals(
    train_args: "ConfidenceTrainingArgs", tokenizer_path: Optional[str] = None
) -> None:
    """Push scheme/anchor/confidence settings from the config into the sft module.

    The probe, annotation, and label helpers read these as module globals, so
    they must be set before any rollout is labeled.
    """
    _sft_module.BUCKET_SCHEME = train_args.bucket_scheme
    _sft_module.DROP_CONFIDENCE_INSTRUCTION = bool(train_args.drop_upfront_confidence_instruction)
    _sft_module.THINK_END_MARKER = train_args.think_end_marker
    if train_args.anchor_every_n_tokens:
        _sft_module.ANCHOR_RE = _sft_module.TokenIntervalAnchors(
            int(train_args.anchor_every_n_tokens),
            train_args.anchor_tokenizer or tokenizer_path,
        )
    else:
        _sft_module.ANCHOR_RE = re.compile(train_args.anchor_regex)
    _sft_module.ANCHOR_ENTROPY_KEEP_FRACTION = float(train_args.anchor_entropy_keep_fraction)
    _sft_module.PREFIX_INCLUDE_TRIAL_ANSWER = bool(train_args.prefix_include_trial_answer)
    _sft_module.SHUFFLE_BUCKETS = bool(train_args.shuffle_buckets)
    _sft_module.SHUFFLE_BUCKETS_SEED = int(train_args.shuffle_buckets_seed)
    _sft_module.MAX_SUPERVISED_WAITS_PER_ROLLOUT = train_args.max_supervised_waits_per_rollout
    _sft_module.MAX_SUPERVISED_WAITS_SEED = int(train_args.max_supervised_waits_seed)
    _sft_module.MAX_SUPERVISED_WAITS_EVEN = bool(train_args.max_supervised_waits_even)
    if train_args.confidence_source not in _sft_module.CONFIDENCE_SOURCES:
        raise ValueError(
            f"confidence_source={train_args.confidence_source!r} not in "
            f"{sorted(_sft_module.CONFIDENCE_SOURCES)}"
        )
    _sft_module.CONFIDENCE_SOURCE = train_args.confidence_source


def main() -> None:
    _setup_logging()
    model_args, data_args, rollout_args, train_args = parse_experiment_from_argv(sys.argv[1:])
    configure_sft_globals(train_args, model_args.model_name_or_path)
    if train_args.wandb_project:
        os.environ.setdefault("WANDB_PROJECT", train_args.wandb_project)

    os.makedirs(train_args.output_dir, exist_ok=True)
    _config_snapshot = os.path.join(train_args.output_dir, "config.json")
    if not (train_args.resume and os.path.isfile(_config_snapshot)):
        _save_config(train_args.output_dir, model_args, data_args, rollout_args, train_args)
    elif _is_main_process():
        logger.info("Resume: keeping existing config snapshot at %s", _config_snapshot)

    train_ds, val_ds = load_math_datasets(data_args)
    train_samples = _dataset_to_list(train_ds)
    val_samples = _dataset_to_list(val_ds)
    val2_ds = load_extra_eval_dataset(data_args)
    val2_samples = _dataset_to_list(val2_ds) if val2_ds is not None else None
    logger.info(
        "Loaded %d train, %d val%s samples.",
        len(train_samples),
        len(val_samples),
        f", {len(val2_samples)} val2" if val2_samples else "",
    )

    # ── Group curriculum: shuffle once + split into num_groups near-equal groups ──
    # Each loop iteration ("epoch") trains on one group; num_epochs is overridden
    # to num_groups. The shuffle is seeded so every rank + every resume produces
    # the identical partition (no broadcast needed).
    train_groups: list[list] | None = None
    if train_args.group_curriculum:
        shuffled = list(train_samples)
        random.Random(train_args.group_shuffle_seed).shuffle(shuffled)
        train_groups = _even_split(shuffled, train_args.num_groups)
        train_args.num_epochs = train_args.num_groups
        if train_args.max_train_groups is not None:
            train_args.num_epochs = min(
                train_args.num_groups, max(1, int(train_args.max_train_groups))
            )
        logger.info(
            "Group curriculum: shuffled %d train samples (seed=%d) into %d groups; "
            "size_hist=%s first_group=%d. training %d group(s) (max_train_groups=%s).",
            len(train_samples),
            train_args.group_shuffle_seed,
            train_args.num_groups,
            {n: sum(len(g) == n for g in train_groups) for n in sorted({len(g) for g in train_groups})},
            len(train_groups[0]) if train_groups else 0,
            train_args.num_epochs,
            train_args.max_train_groups,
        )

    system_prompt = model_args.system_prompt or None

    # PyTorch's default process-group timeout is 30 minutes.  Skewed HF rollout
    # shards (some ranks still generating while others wait at barrier) hit that
    # limit and raise Gloo "Timed out waiting ... for recv".  Extend via env.
    _dist_timeout_sec = int(os.environ.get("TORCH_DISTRIBUTED_TIMEOUT_SEC", str(4 * 3600)))
    logger.info(
        "Distributed timeout=%ds (set TORCH_DISTRIBUTED_TIMEOUT_SEC to override).",
        _dist_timeout_sec,
    )
    dist_state = PartialState(timeout=timedelta(seconds=_dist_timeout_sec))
    wandb_module = _maybe_init_wandb(train_args, dist_state)
    model = None
    tokenizer = None
    metrics_path = os.path.join(train_args.output_dir, "metrics.jsonl")

    if train_args.epoch_index is not None:
        epoch_iter = [train_args.epoch_index]
        resume_state = ResumeState(
            start_epoch=train_args.epoch_index,
            epoch0_done=0 in _read_metrics_by_epoch(metrics_path),
            all_done=False,
        )
    elif train_args.resume:
        local_resume = (
            _detect_resume_state(
                train_args.output_dir, metrics_path, train_args.num_epochs
            )
            if dist_state.is_main_process
            else None
        )
        resume_state = _broadcast_object(dist_state, local_resume)
        if resume_state.all_done:
            logger.info(
                "Resume: all %d training epochs already complete in %s; exiting.",
                train_args.num_epochs,
                metrics_path,
            )
            return
        epoch_iter = list(
            range(resume_state.start_epoch, train_args.num_epochs + 1)
        )
        logger.info(
            "Resume: continuing from epoch %d/%d (epoch-0 baseline %s).",
            resume_state.start_epoch,
            train_args.num_epochs,
            "done" if resume_state.epoch0_done else "pending",
        )
    else:
        resume_state = ResumeState(
            start_epoch=1, epoch0_done=False, all_done=False
        )
        epoch_iter = list(range(1, train_args.num_epochs + 1))

    # Restore quantile-calibrated bucket breakpoints from the epoch-1 metrics
    # record (if any). This must happen on EVERY rank before the SFT loop so
    # that all ranks share an identical _bucket_for / _bucket_label mapping.
    # When the run is starting fresh, this is a no-op — calibration runs after
    # epoch-1 annotation below.
    calibration_loaded = False
    if train_args.train_sft_supervision == "injected_wait_bucket":
        cal_pair = _load_bucket_calibration(metrics_path, train_args.bucket_scheme)
        if cal_pair is not None:
            bp, mp = cal_pair
            _sft_module.apply_calibrated_breakpoints(bp, mp)
            calibration_loaded = True
            if _is_main_process():
                logger.info(
                    "[bucket_calibration] restored from epoch-1 record: scheme=%s "
                    "breakpoints=%s midpoints=%s",
                    train_args.bucket_scheme, bp, mp,
                )

    for epoch in epoch_iter:
        # Group curriculum: this iteration trains on group[epoch-1]; otherwise the
        # full train set. Expected rollout rows (for resume/reuse checks) is per-set.
        epoch_train_samples = (
            train_groups[epoch - 1] if train_groups is not None else train_samples
        )
        _expected_label_rows = _expected_train_label_rows(
            len(epoch_train_samples), rollout_args.num_rollouts
        )
        weights_path = _weights_path_for_epoch(epoch, model_args, train_args)
        stop_at_first_wait = resolve_train_stop_at_first_wait(
            epoch, rollout_args, train_args
        )
        sft_supervision = resolve_train_sft_supervision(epoch, train_args)
        annotation_mode = annotation_mode_for_supervision(sft_supervision)
        if _is_main_process():
            logger.info(
                "Epoch %d schedule: stop_at_first_wait=%s  sft_supervision=%s  annotation=%s",
                epoch,
                stop_at_first_wait,
                sft_supervision,
                annotation_mode,
            )

        if model is not None:
            del model
            model = None
        tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        staging_dir = os.path.join(train_args.output_dir, "staging")
        if dist_state.is_main_process:
            os.makedirs(staging_dir, exist_ok=True)
        dist_state.wait_for_everyone()

        train_label_path = os.path.join(
            train_args.output_dir, "rollouts", f"train_label_epoch{epoch}.jsonl"
        )
        if train_args.presft_rollouts_dir and epoch == 1 and dist_state.is_main_process:
            # Only epoch-1 train rollouts are pre-SFT (base model). Epoch>1 rollouts
            # are generated by this run's own checkpoints and must stay online.
            # Filter the seed file to this group's problems (a finer split's first
            # group is a prefix of a coarser split's first group under the same shuffle).
            _seed_train_label_epoch1_from_presft(
                train_args.presft_rollouts_dir,
                train_args.output_dir,
                epoch_train_samples,
                rollout_args.num_rollouts,
            )
        dist_state.wait_for_everyone()
        local_reuse_label = (
            _train_label_jsonl_usable(train_label_path, _expected_label_rows)
            if dist_state.is_main_process
            else False
        )
        reuse_train_label = _broadcast_object(dist_state, local_reuse_label)

        if reuse_train_label:
            if dist_state.is_main_process:
                logger.info(
                    "Reusing %s (%d labeled rollouts); skipping train generation.",
                    train_label_path,
                    _expected_label_rows,
                )
            model, tokenizer = load_model_and_tokenizer(
                model_args, pretrained_override=weights_path
            )
            train_label_records = _load_train_label_records(train_label_path)
            generated_train = None
        else:
            logger.info(
                "Epoch %d/%d: generating training rollouts (weights=%s, use_vllm=%s, precomputed=%s).",
                epoch,
                train_args.num_epochs,
                weights_path,
                rollout_args.use_vllm,
                bool(train_args.precomputed_train_rollouts_jsonl),
            )

        if not reuse_train_label and train_args.precomputed_train_rollouts_jsonl:
            generated_train = load_generated_rollouts_jsonl(train_args.precomputed_train_rollouts_jsonl)
            model, tokenizer = load_model_and_tokenizer(model_args, pretrained_override=weights_path)
        elif not reuse_train_label and rollout_args.use_vllm:
            tp = int(rollout_args.vllm_tensor_parallel_size)
            world_size = int(os.environ.get("WORLD_SIZE", "1"))
            if world_size > 1 and tp > 1:
                logger.warning(
                    "Accelerate is using %d processes (one GPU per rank). "
                    "vLLM tensor_parallel_size=%d is incompatible; using 1. "
                    "Set use_vllm to false, or vllm_tensor_parallel_size to 1.",
                    world_size,
                    tp,
                )
                tp = 1
            staging = os.path.join(staging_dir, f"train_label_epoch{epoch}_gen.jsonl")
            if dist_state.is_main_process:
                tok_v = AutoTokenizer.from_pretrained(
                    weights_path,
                    cache_dir=model_args.cache_dir,
                    trust_remote_code=model_args.trust_remote_code,
                )
                if tok_v.pad_token is None:
                    tok_v.pad_token = tok_v.eos_token
                tok_v.padding_side = "left"
                gen_rows = generate_vllm_rollouts(
                    weights_path,
                    tok_v,
                    epoch_train_samples,
                    num_rollouts=rollout_args.num_rollouts,
                    max_new_tokens=rollout_args.max_new_tokens,
                    temperature=rollout_args.temperature,
                    top_p=rollout_args.top_p,
                    top_k=rollout_args.top_k,
                    min_p=rollout_args.min_p,
                    batch_size=rollout_args.train_generation_batch_size,
                    tensor_parallel_size=tp,
                    gpu_memory_utilization=rollout_args.vllm_gpu_memory_utilization,
                    max_model_len=rollout_args.vllm_max_model_len,
                    trust_remote_code=model_args.trust_remote_code,
                    enable_reasoning=rollout_args.vllm_enable_reasoning,
                    enforce_eager=rollout_args.vllm_enforce_eager,
                    stop_at_first_wait=stop_at_first_wait,
                    system_prompt=system_prompt,
                )
                save_generated_rollouts_jsonl(staging, gen_rows)
                del tok_v
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            logger.info(
                "Rank %d: barrier after vLLM train rollout staging.",
                dist_state.process_index,
            )
            dist_state.wait_for_everyone()
            generated_train = load_generated_rollouts_jsonl(staging)
            model, tokenizer = load_model_and_tokenizer(model_args, pretrained_override=weights_path)
        elif not reuse_train_label:
            # Data-parallel HF inference: each rank generates rollouts for its own
            # shard of samples (indices rank, rank+W, rank+2W, ...), saves to a
            # per-rank staging file, then all ranks wait and merge. synced_gpus=False
            # in generate_hf_rollouts prevents Transformers from coordinating across
            # the distributed process group (which causes NaN with independent models).
            world_size = dist_state.num_processes
            rank = dist_state.process_index
            rank_indices = list(range(rank, len(epoch_train_samples), world_size))
            rank_samples = [epoch_train_samples[i] for i in rank_indices]

            rank_staging = os.path.join(staging_dir, f"train_label_epoch{epoch}_hf_rank{rank}.jsonl")
            expected_rank_rows = len(rank_samples) * rollout_args.num_rollouts
            reuse_rank_staging = _generated_staging_usable(rank_staging, expected_rank_rows)
            model, tokenizer = load_model_and_tokenizer(model_args, pretrained_override=weights_path)
            if reuse_rank_staging:
                logger.info(
                    "Resume: reusing %s (%d rollouts); skipping rank %d train generation.",
                    rank_staging,
                    expected_rank_rows,
                    rank,
                )
            else:
                local_rows = generate_hf_rollouts(
                    model,
                    tokenizer,
                    rank_samples,
                    num_rollouts=rollout_args.num_rollouts,
                    max_new_tokens=rollout_args.max_new_tokens,
                    temperature=rollout_args.temperature,
                    top_p=rollout_args.top_p,
                    top_k=rollout_args.top_k,
                    min_p=rollout_args.min_p,
                    batch_size=rollout_args.train_generation_batch_size,
                    global_sample_indices=rank_indices,
                    rank=rank,
                    max_time=rollout_args.max_generation_time_sec,
                    stop_at_first_wait=stop_at_first_wait,
                    system_prompt=system_prompt,
                    keep_special_tokens=rollout_args.keep_special_tokens,
                )
                # Remap local sample indices back to global indices before saving.
                global_rows = [
                    (rank_indices[local_idx], rollout_idx, completion)
                    for local_idx, rollout_idx, completion in local_rows
                ]
                save_generated_rollouts_jsonl(rank_staging, global_rows)
                logger.info(
                    "Rank %d: finished HF train rollout shard (%d samples); barrier before merge.",
                    dist_state.process_index,
                    len(rank_samples),
                )
            dist_state.wait_for_everyone()
            logger.info("Rank %d: passed HF train rollout barrier.", dist_state.process_index)

            # Merge per-rank files into one sorted list that all ranks can use.
            generated_train = []
            for r in range(world_size):
                r_staging = os.path.join(staging_dir, f"train_label_epoch{epoch}_hf_rank{r}.jsonl")
                generated_train.extend(load_generated_rollouts_jsonl(r_staging))
            generated_train.sort(key=lambda t: (t[0], t[1]))
            # Reuse the model already in memory for annotation — no need to reload.

        coverage_fraction = _train_wait_coverage_fraction(epoch, train_args)
        if not reuse_train_label:
            if _is_main_process() and annotation_mode == "inject_at_wait":
                if train_args.train_wait_coverage_fraction is not None:
                    logger.info(
                        "Epoch %d: annotating %.0f%% of thinking-block Wait tokens (train_wait_coverage_fraction).",
                        epoch,
                        100.0 * coverage_fraction,
                    )
                else:
                    logger.info(
                        "Epoch %d: annotating %.0f%% of thinking-block Wait tokens (epoch/num_epochs curriculum).",
                        epoch,
                        100.0 * coverage_fraction,
                    )
            elif _is_main_process():
                logger.info(
                    "Epoch %d: scoring trial-answer GT at thinking anchors (no XML tags).",
                    epoch,
                )

            # Shard annotation across ranks so each GPU annotates 1/world_size of
            # the rollouts in parallel (avoids 4× redundant model inference).
            _ann_world = dist_state.num_processes
            _ann_rank = dist_state.process_index
            rank_generated = [t for i, t in enumerate(generated_train) if i % _ann_world == _ann_rank]
            rank_records = build_rollout_records(
                model,
                tokenizer,
                epoch_train_samples,
                rank_generated,
                epoch=epoch,
                split="train_label",
                max_trial_tokens=rollout_args.max_trial_answer_tokens,
                coverage_fraction=coverage_fraction,
                annotation_mode=annotation_mode,
                system_prompt=system_prompt,
            )
            # Gather each rank's slice onto all ranks, then sort to restore order.
            if _ann_world > 1:
                _gathered: list[list] = [None] * _ann_world  # type: ignore[assignment]
                torch.distributed.all_gather_object(_gathered, rank_records)
            else:
                _gathered = [rank_records]
            train_label_records = sorted(
                [r for _slice in _gathered for r in _slice],
                key=lambda r: (r.sample_index, r.rollout_index),
            )

            if _is_main_process():
                dict_train = [asdict(r) for r in train_label_records]
                # Overwrite per-epoch file so stale records from restarted runs never mix in.
                os.makedirs(os.path.dirname(train_label_path), exist_ok=True)
                with open(train_label_path, "w", encoding="utf-8") as _lf:
                    for _r in dict_train:
                        _lf.write(json.dumps(_r, ensure_ascii=False) + "\n")
                append_jsonl(
                    os.path.join(train_args.output_dir, "rollouts", "all_rollouts.jsonl"),
                    dict_train,
                )

        # ── Quantile-calibrate bucket breakpoints (epoch 1 only) ──────────────
        # Computes K-1 percentile cuts from the actual epoch-1 confidence
        # distribution so each bucket holds ~1/K of the mass. Fixed for all
        # subsequent epochs and persisted under the epoch-1 metrics record.
        # Rank 0 computes; result is broadcast to every rank so _bucket_for /
        # _bucket_label agree across the process group.
        bucket_calibration_payload: dict | None = None
        if (
            epoch == 1
            and sft_supervision == "injected_wait_bucket"
            and not calibration_loaded
        ):
            if dist_state.is_main_process:
                bp, mp = _sft_module.calibrate_bucket_breakpoints(train_label_records)
                payload = (list(bp), list(mp))
            else:
                payload = None
            payload = _broadcast_object(dist_state, payload)
            if payload is not None:
                bp, mp = payload
                _sft_module.apply_calibrated_breakpoints(bp, mp)
                calibration_loaded = True
                bucket_calibration_payload = {
                    train_args.bucket_scheme: {"breakpoints": bp, "midpoints": mp}
                }
                if _is_main_process():
                    logger.info(
                        "[bucket_calibration] computed at epoch 1: scheme=%s "
                        "breakpoints=%s midpoints=%s",
                        train_args.bucket_scheme, bp, mp,
                    )

        # ── Pre-training health snapshot ──────────────────────────────────────
        # Computed before training so the user can abort a bad run immediately.
        if stop_at_first_wait:
            train_label_accuracy = None
        else:
            train_label_accuracy = compute_accuracy_metrics(train_label_records)
        train_label_health   = compute_loop_garbage_metrics(train_label_records)
        train_label_fmt      = compute_format_metrics(train_label_records)
        if _is_main_process():
            acc_msg = (
                f"accuracy={train_label_accuracy['accuracy']:.3f}  "
                if train_label_accuracy is not None
                else "accuracy=n/a (train rollouts stop at first Wait)  "
            )
            logger.info(
                "Epoch %d training rollouts — %sloopy=%.1f%%  garbage=%.1f%%  "
                "format_rate=%.3f  coverage=%.2f  (abort now if these look bad)",
                epoch,
                acc_msg,
                100.0 * train_label_health["frac_loopy"],
                100.0 * train_label_health["frac_garbage"],
                train_label_fmt["format_rate"],
                coverage_fraction,
            )

        if _should_stop_for_loopy_rollouts(
            dist_state,
            train_label_health=train_label_health,
            val_eval_health=None,
            threshold=train_args.stop_frac_loopy,
            epoch=epoch,
            context="pre-train train_label rollouts",
        ):
            break

        # ── Epoch-0 baseline (written once, before the first training epoch) ──
        # Train rollouts are already in hand.  Also run val_eval with the same
        # (pre-training) model so we have a clean baseline on held-out problems.
        # All ranks must agree (preemption/requeue reuses the same output_dir).
        if epoch == min(epoch_iter):
            if dist_state.is_main_process:
                if train_args.resume:
                    local_epoch0_done = resume_state.epoch0_done
                else:
                    local_epoch0_done = False
                    if os.path.isfile(metrics_path):
                        by_e0 = _read_metrics_by_epoch(metrics_path)
                        rec0 = by_e0.get(0)
                        local_epoch0_done = rec0 is not None and _is_epoch0_complete(rec0)
            else:
                local_epoch0_done = False
            epoch0_done = _broadcast_object(dist_state, local_epoch0_done)
            if not epoch0_done:
                n_eval = _eval_every_n_epochs(train_args)
                allow_val_generate = n_eval > 0
                if val_samples:
                    logger.info(
                        "Epoch 0 baseline: val evaluation rollouts with base model "
                        "(allow_generate=%s).",
                        allow_val_generate,
                    )
                    val_baseline_records = _seed_and_reuse_eval_split(
                        dist_state=dist_state,
                        train_args=train_args,
                        rollout_args=rollout_args,
                        epoch=0,
                        split="val_eval",
                        samples=val_samples,
                        num_rollouts=rollout_args.eval_num_rollouts,
                        eval_model=model,
                        eval_tokenizer=tokenizer,
                        system_prompt=system_prompt,
                        allow_generate=allow_val_generate,
                    )
                    val2_baseline_records = None
                    if val2_samples:
                        val2_baseline_records = _seed_and_reuse_eval_split(
                            dist_state=dist_state,
                            train_args=train_args,
                            rollout_args=rollout_args,
                            epoch=0,
                            split="val2_eval",
                            samples=val2_samples,
                            num_rollouts=rollout_args.eval_num_rollouts,
                            eval_model=model,
                            eval_tokenizer=tokenizer,
                            system_prompt=system_prompt,
                            allow_generate=allow_val_generate,
                        )
                    dist_state.wait_for_everyone()
                    if train_args.compute_train_wait_calibration:
                        train_wait_mse = _sharded_wait_calibration(
                            model, tokenizer, train_label_records,
                            rollout_args=rollout_args, dist_state=dist_state,
                            system_prompt=system_prompt,
                            sft_supervision=sft_supervision,
                            declared_output_path=os.path.join(
                                train_args.output_dir, "rollouts", "train_wait_declared_epoch0.jsonl"
                            ),
                        )
                    else:
                        train_wait_mse = _merge_confidence_mse_partials([])
                    if train_args.compute_val_wait_calibration and val_baseline_records:
                        val_wait_mse = _sharded_wait_calibration(
                            model, tokenizer, val_baseline_records,
                            rollout_args=rollout_args, dist_state=dist_state,
                            system_prompt=system_prompt,
                            sft_supervision=sft_supervision,
                            declared_output_path=os.path.join(
                                train_args.output_dir, "rollouts", "val_wait_declared_epoch0.jsonl"
                            ),
                        )
                    else:
                        val_wait_mse = _merge_confidence_mse_partials([])
                    dist_state.wait_for_everyone()
                    baseline_metrics = {
                        "epoch": 0,
                        "coverage_fraction": coverage_fraction,
                        "train_label_accuracy": train_label_accuracy,
                        "train_label_health":   train_label_health,
                        "train_label_format":   train_label_fmt,
                        "train_wait_confidence_mse": train_wait_mse,
                        "val_wait_confidence_mse": val_wait_mse,
                    }
                    if val_baseline_records:
                        baseline_metrics["val_eval_accuracy"] = compute_accuracy_metrics(val_baseline_records)
                        baseline_metrics["val_eval_health"] = compute_loop_garbage_metrics(val_baseline_records)
                        baseline_metrics["val_eval_format"] = compute_format_metrics(val_baseline_records)
                    else:
                        baseline_metrics["val_eval_accuracy"] = None
                        baseline_metrics["val_eval_health"] = None
                        baseline_metrics["val_eval_format"] = None
                    if val2_baseline_records:
                        baseline_metrics["val2_eval_accuracy"] = compute_accuracy_metrics(val2_baseline_records)
                        baseline_metrics["val2_eval_health"]   = compute_loop_garbage_metrics(val2_baseline_records)
                        baseline_metrics["val2_eval_format"]   = compute_format_metrics(val2_baseline_records)
                else:
                    logger.info("Epoch 0 baseline: no val samples, skipping val generation.")
                    baseline_metrics = {
                        "epoch": 0,
                        "coverage_fraction": coverage_fraction,
                        "train_label_accuracy": train_label_accuracy,
                        "train_label_health":   train_label_health,
                        "train_label_format":   train_label_fmt,
                    }
                _write_metrics(metrics_path, baseline_metrics, dist_state=dist_state)
                dist_state.wait_for_everyone()
                if dist_state.is_main_process:
                    from .plotting import plot_epoch_metrics

                    _log_epoch_to_wandb(wandb_module, baseline_metrics, 0)
                    plots_dir = os.path.join(train_args.output_dir, "plots")
                    if _should_refresh_epoch_plot(metrics_path, plots_dir, 0):
                        plot_path = plot_epoch_metrics(
                            metrics_path, plots_dir, current_epoch=0
                        )
                        if plot_path:
                            logger.info("Epoch 0 (base model) metrics plot → %s", plot_path)
                    else:
                        logger.info(
                            "Resume: keeping existing epoch-0 plots in %s", plots_dir
                        )
                if _should_stop_for_loopy_rollouts(
                    dist_state,
                    train_label_health=train_label_health,
                    val_eval_health=baseline_metrics.get("val_eval_health"),
                    threshold=train_args.stop_frac_loopy,
                    epoch=0,
                    context="epoch-0 baseline plots",
                ):
                    break
            else:
                if dist_state.is_main_process:
                    logger.info(
                        "Resume: epoch-0 baseline already in %s; skipping val generation.",
                        metrics_path,
                    )
                dist_state.wait_for_everyone()

        label_metrics = compute_label_coverage_metrics(train_label_records)

        dist_state.wait_for_everyone()
        epoch_ckpt_path = os.path.abspath(_checkpoint_dir(train_args.output_dir, epoch))
        local_skip_train = (
            _checkpoint_ready(epoch_ckpt_path)
            if dist_state.is_main_process
            else False
        )
        skip_training = _broadcast_object(dist_state, local_skip_train)
        if skip_training:
            if dist_state.is_main_process:
                logger.info(
                    "Resume: checkpoint %s exists; skipping SFT for epoch %d.",
                    epoch_ckpt_path,
                    epoch,
                )
            by_epoch = (
                _read_metrics_by_epoch(metrics_path)
                if dist_state.is_main_process
                else {}
            )
            prior = by_epoch.get(epoch)
            if prior is not None:
                train_metrics = _training_metrics_from_epoch_record(prior)
            else:
                train_metrics = {
                    "train_loss": None,
                    "train_examples": 0,
                    "checkpoint_dir": epoch_ckpt_path,
                }
        else:
            del model, tokenizer
            model = None
            tokenizer = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            sft_records = train_label_records
            if train_args.sft_correct_only:
                sft_records = _filter_sft_correct_records(train_label_records)
                if _is_main_process():
                    logger.info(
                        "[sft_correct_only] kept %d / %d rollouts (correct only)",
                        len(sft_records), len(train_label_records),
                    )
            train_metrics = run_epoch_training(
                model_args,
                weights_path,
                sft_records,
                epoch=epoch,
                train_args=train_args,
                sft_supervision=sft_supervision,
                system_prompt=system_prompt,
            )

        # Rank 0 writes the checkpoint; other ranks finish the FSDP allgather
        # first.  Wait here so no rank tries to read the file before it is
        # fully flushed to disk.
        dist_state.wait_for_everyone()

        # Load a fresh non-FSDP model from the just-saved epoch checkpoint for
        # eval inference.  The FSDP-wrapped training model cannot be used for
        # generate() because its weights are sharded (embed_tokens is not 2-D).
        # Use an absolute path so transformers 5.x never mistakes a missing
        # local directory for a HuggingFace Hub repo ID.
        epoch_ckpt = epoch_ckpt_path
        if not _checkpoint_ready(epoch_ckpt):
            logger.warning(
                "Epoch %d checkpoint not found at %s (training may have been skipped). "
                "Using rollout weights for eval.",
                epoch, epoch_ckpt,
            )
            epoch_ckpt = weights_path

        run_val = bool(val_samples) and _should_run_val_eval(epoch, train_args)
        if run_val:
            # Load a fresh non-FSDP model from the just-saved epoch checkpoint for
            # eval inference.  The FSDP-wrapped training model cannot be used for
            # generate() because its weights are sharded (embed_tokens is not 2-D).
            # Use an absolute path so transformers 5.x never mistakes a missing
            # local directory for a HuggingFace Hub repo ID.
            logger.info("Epoch %d: post-training val evaluation rollouts (HF).", epoch)
            eval_model, eval_tokenizer = load_model_and_tokenizer(model_args, pretrained_override=epoch_ckpt)
            val_eval_records = _seed_and_reuse_eval_split(
                dist_state=dist_state,
                train_args=train_args,
                rollout_args=rollout_args,
                epoch=epoch,
                split="val_eval",
                samples=val_samples,
                num_rollouts=rollout_args.eval_num_rollouts,
                eval_model=eval_model,
                eval_tokenizer=eval_tokenizer,
                system_prompt=system_prompt,
            )
            val2_eval_records = None
            if val2_samples:
                val2_eval_records = _seed_and_reuse_eval_split(
                    dist_state=dist_state,
                    train_args=train_args,
                    rollout_args=rollout_args,
                    epoch=epoch,
                    split="val2_eval",
                    samples=val2_samples,
                    num_rollouts=rollout_args.eval_num_rollouts,
                    eval_model=eval_model,
                    eval_tokenizer=eval_tokenizer,
                    system_prompt=system_prompt,
                )

            dist_state.wait_for_everyone()
            val_mse_payload = _merge_confidence_mse_partials([])

            if train_args.compute_train_wait_calibration:
                train_wait_mse_payload = _sharded_wait_calibration(
                    eval_model,
                    eval_tokenizer,
                    train_label_records,
                    rollout_args=rollout_args,
                    dist_state=dist_state,
                    system_prompt=system_prompt,
                    sft_supervision=sft_supervision,
                    declared_output_path=os.path.join(
                        train_args.output_dir, "rollouts", f"train_wait_declared_epoch{epoch}.jsonl"
                    ),
                )
            else:
                train_wait_mse_payload = _merge_confidence_mse_partials([])
            if train_args.compute_val_wait_calibration:
                val_wait_mse_payload = _sharded_wait_calibration(
                    eval_model,
                    eval_tokenizer,
                    val_eval_records,
                    rollout_args=rollout_args,
                    dist_state=dist_state,
                    system_prompt=system_prompt,
                    sft_supervision=sft_supervision,
                    declared_output_path=os.path.join(
                        train_args.output_dir, "rollouts", f"val_wait_declared_epoch{epoch}.jsonl"
                    ),
                )
            else:
                val_wait_mse_payload = _merge_confidence_mse_partials([])
            dist_state.wait_for_everyone()

            del eval_model, eval_tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            val_eval_accuracy = compute_accuracy_metrics(val_eval_records)
            val_eval_health   = compute_loop_garbage_metrics(val_eval_records)
            val_eval_fmt      = compute_format_metrics(val_eval_records)
        else:
            skipped_val = bool(val_samples)
            if skipped_val and dist_state.is_main_process:
                n_eval = _eval_every_n_epochs(train_args)
                if n_eval <= 0:
                    logger.info(
                        "Epoch %d: skipping val eval (eval_every_n_epochs=%d; val offloaded).",
                        epoch,
                        n_eval,
                    )
                else:
                    next_eval = min(
                        train_args.num_epochs,
                        ((epoch // n_eval) + 1) * n_eval,
                    )
                    logger.info(
                        "Epoch %d: skipping val eval (eval_every_n_epochs=%d; next eval at epoch %d).",
                        epoch,
                        n_eval,
                        next_eval,
                    )
            val_eval_records   = []
            val2_eval_records  = None
            val_mse_payload    = _merge_confidence_mse_partials([])
            val_wait_mse_payload   = _merge_confidence_mse_partials([])
            # Write null val metrics on skipped epochs so plots do not show fake 0.0.
            if skipped_val:
                val_eval_accuracy = None
                val_eval_health   = None
                val_eval_fmt      = None
            else:
                val_eval_accuracy  = compute_accuracy_metrics([])
                val_eval_health    = compute_loop_garbage_metrics([])
                val_eval_fmt       = compute_format_metrics([])
            # No val: optionally still probe calibration on train records.
            if train_args.compute_train_wait_calibration:
                eval_model, eval_tokenizer = load_model_and_tokenizer(model_args, pretrained_override=epoch_ckpt)
                train_wait_mse_payload = _sharded_wait_calibration(
                    eval_model,
                    eval_tokenizer,
                    train_label_records,
                    rollout_args=rollout_args,
                    dist_state=dist_state,
                    system_prompt=system_prompt,
                    sft_supervision=sft_supervision,
                    declared_output_path=os.path.join(
                        train_args.output_dir, "rollouts", f"train_wait_declared_epoch{epoch}.jsonl"
                    ),
                )
                dist_state.wait_for_everyone()
                del eval_model, eval_tokenizer
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                train_wait_mse_payload = _merge_confidence_mse_partials([])

        # Back-fill train_label into the (epoch-1) record that is already on disk.
        # We update the last line that has "epoch": epoch-1 in metrics.jsonl.
        if _is_main_process() and os.path.exists(metrics_path):
            _prev_epoch = epoch - 1
            _lines = open(metrics_path, encoding="utf-8").readlines()
            _patched = False
            for _i in range(len(_lines) - 1, -1, -1):
                try:
                    _rec = json.loads(_lines[_i])
                except json.JSONDecodeError:
                    continue
                if _rec.get("epoch") == _prev_epoch:
                    _rec.setdefault("train_label_accuracy", train_label_accuracy)
                    _rec.setdefault("train_label_health",   train_label_health)
                    _rec.setdefault("train_label_format",   train_label_fmt)
                    _lines[_i] = json.dumps(_rec, ensure_ascii=False, default=str) + "\n"
                    _patched = True
                    break
            if _patched:
                with open(metrics_path, "w", encoding="utf-8") as _mf:
                    _mf.writelines(_lines)

        epoch_metrics = {
            "epoch": epoch,
            "coverage_fraction": coverage_fraction,
            "train_stop_at_first_wait": stop_at_first_wait,
            "sft_supervision": sft_supervision,
            "bucket_scheme": train_args.bucket_scheme,
            "train_loss": train_metrics.get("train_loss"),
            "training":   train_metrics,
            "labeling":   label_metrics,
            "val_eval_accuracy":  val_eval_accuracy,
            "val_eval_health":    val_eval_health,
            "val_eval_format":    val_eval_fmt,
            "val_confidence_mse": val_mse_payload,
            "train_wait_confidence_mse": train_wait_mse_payload,
            "val_wait_confidence_mse": val_wait_mse_payload,
            "train_bucket_distribution": train_wait_mse_payload.get("bucket_distribution"),
            "val_bucket_distribution":   val_wait_mse_payload.get("bucket_distribution"),
            "train_bucket_confusion":    train_wait_mse_payload.get("bucket_confusion"),
            "val_bucket_confusion":      val_wait_mse_payload.get("bucket_confusion"),
        }
        if bucket_calibration_payload is not None:
            epoch_metrics["bucket_calibration"] = bucket_calibration_payload
        if val2_eval_records:
            epoch_metrics["val2_eval_accuracy"] = compute_accuracy_metrics(val2_eval_records)
            epoch_metrics["val2_eval_health"]   = compute_loop_garbage_metrics(val2_eval_records)
            epoch_metrics["val2_eval_format"]   = compute_format_metrics(val2_eval_records)
        _write_metrics(
            metrics_path,
            epoch_metrics,
            dist_state=dist_state,
            replace_epoch=True,
        )
        if dist_state.is_main_process:
            from .plotting import plot_epoch_metrics

            _log_epoch_to_wandb(wandb_module, epoch_metrics, epoch)
            logger.info("Epoch %d metrics: %s", epoch, json.dumps(epoch_metrics, indent=2, default=str))

            # ── Generate plots ────────────────────────────────────────────────
            plots_dir = os.path.join(train_args.output_dir, "plots")
            if _should_refresh_epoch_plot(metrics_path, plots_dir, epoch):
                plot_path = plot_epoch_metrics(
                    metrics_path, plots_dir, current_epoch=epoch
                )
                if plot_path:
                    logger.info("Epoch %d metrics plot → %s", epoch, plot_path)
            else:
                logger.info(
                    "Resume: keeping existing plots for epoch %d in %s",
                    epoch,
                    plots_dir,
                )

        if _should_stop_for_loopy_rollouts(
            dist_state,
            train_label_health=train_label_health,
            val_eval_health=val_eval_health,
            threshold=train_args.stop_frac_loopy,
            epoch=epoch,
            context="end-of-epoch plots",
        ):
            break

        if dist_state.is_main_process:
            _prune_old_checkpoints(
                train_args.output_dir,
                epoch,
                eval_every_n_epochs=train_args.eval_every_n_epochs,
                keep_last_n=train_args.keep_last_n_checkpoints,
                num_epochs=train_args.num_epochs,
            )

        logger.info(
            "Rank %d: end-of-epoch %d barrier before next iteration.",
            dist_state.process_index,
            epoch,
        )
        dist_state.wait_for_everyone()

    if train_args.save_final_checkpoint:
        final_epoch = epoch_iter[-1]
        if final_epoch == train_args.num_epochs:
            final_dir = os.path.join(train_args.output_dir, "final")
            epoch_ckpt = os.path.abspath(
                os.path.join(train_args.output_dir, "checkpoints", f"epoch-{final_epoch}")
            )
            # The outer-scope `model` is always None by the end of the epoch
            # loop because `run_epoch_training` loads + frees its own copy.
            # The per-epoch checkpoint at checkpoints/epoch-{N}/ already IS the
            # trained final model (saved via trainer.save_model inside
            # run_epoch_training when save_every_epoch=True). Mirror it to
            # "final/" by copying so downstream tools that expect
            # outputs/<run>/final/ keep working.
            if dist_state.is_main_process:
                if os.path.isdir(epoch_ckpt):
                    import shutil
                    if os.path.isdir(final_dir):
                        shutil.rmtree(final_dir)
                    shutil.copytree(epoch_ckpt, final_dir)
                    logger.info(
                        "Final checkpoint mirrored from %s to %s", epoch_ckpt, final_dir,
                    )
                else:
                    logger.warning(
                        "No epoch-%d checkpoint at %s; skipping final/ mirror.",
                        final_epoch, epoch_ckpt,
                    )
            dist_state.wait_for_everyone()

    if wandb_module is not None and dist_state.is_main_process:
        try:
            wandb_module.finish()
            logger.info("[wandb] run finished")
        except Exception as e:
            logger.warning("[wandb] finish failed: %s", e)


if __name__ == "__main__":
    main()
