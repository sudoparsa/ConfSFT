"""Reasoning rollouts and decision points.

Sample trajectories from the current policy, find decision points (default
marker ``Wait``, before the end-of-thinking marker), and attach a confidence
label at each retained point.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from dataclasses import asdict, dataclass
from typing import Iterable, Optional

import torch
from tqdm.auto import tqdm
from transformers import StoppingCriteria, StoppingCriteriaList

from .confidence import score_trial_answer_confidence
from .prompts import build_messages

logger = logging.getLogger(__name__)


WAIT_RE = re.compile(r"\bWait\b")
CONFIDENCE_RE = re.compile(r"<confidence>\s*(\d|[01](?:\.\d{1,2})?)\s*</confidence>")


def truncate_at_first_wait(completion: str) -> str:
    """Keep completion through the first thinking-block ``Wait`` (inclusive)."""
    m = WAIT_RE.search(completion)
    if m is None:
        return completion
    return completion[: m.end()]


class _StopWhenAllHitWait(StoppingCriteria):
    """Stop generation once every sequence in the batch has emitted ``Wait``."""

    def __init__(self, tokenizer, prompt_len: int, batch_size: int):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.batch_size = batch_size
        self._done = [False] * batch_size

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        for i in range(self.batch_size):
            if self._done[i]:
                continue
            gen_ids = input_ids[i, self.prompt_len :]
            if gen_ids.shape[0] < 4:
                continue
            text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            if WAIT_RE.search(text):
                self._done[i] = True
        return all(self._done)


@dataclass
class ConfidenceCheck:
    wait_index: int
    char_start: int
    char_end: int
    confidence_raw: float
    confidence_rounded: float
    trial_answer: str
    trial_token_probs: list[float]
    # Entropy (nats) of the model's next-token distribution at this anchor's
    # token — i.e. how uncertain the model is about what follows the anchor.
    # Only populated when anchor-entropy filtering is active; else None.
    next_token_entropy: Optional[float] = None


@dataclass
class RolloutRecord:
    epoch: int
    split: str
    sample_index: int
    rollout_index: int
    problem: str
    answer: str
    prompt_text: str
    completion: str
    annotated_completion: str
    confidence_checks: list[dict]
    completion_tokens: int
    wall_time: float


def append_jsonl(path: str, records: Iterable[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_generated_rollouts_jsonl(path: str, rows: list[tuple[int, int, str]]) -> None:
    """Persist ``(sample_index, rollout_index, completion)`` for multi-process staging."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for sample_index, rollout_index, completion in rows:
            f.write(
                json.dumps(
                    {
                        "sample_index": sample_index,
                        "rollout_index": rollout_index,
                        "completion": completion,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def load_generated_rollouts_jsonl(path: str) -> list[tuple[int, int, str]]:
    rows: list[tuple[int, int, str]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rows.append((int(obj["sample_index"]), int(obj["rollout_index"]), obj["completion"]))
    rows.sort(key=lambda t: (t[0], t[1]))
    return rows


def _chat_prompt_ids(tokenizer, problem: str, system_prompt: str | None = None) -> list[int]:
    from .sft import BUCKET_SCHEME, DROP_CONFIDENCE_INSTRUCTION
    prompt = build_messages(
        problem,
        system_prompt=system_prompt,
        bucket_scheme=BUCKET_SCHEME,
        drop_confidence_instruction=DROP_CONFIDENCE_INSTRUCTION,
    )
    try:
        ids = tokenizer.apply_chat_template(
            prompt,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=True,
        )
    except TypeError:
        ids = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True)
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    return list(ids)


def _chat_prompt_text(tokenizer, problem: str, system_prompt: str | None = None) -> str:
    from .sft import BUCKET_SCHEME, DROP_CONFIDENCE_INSTRUCTION
    prompt = build_messages(
        problem,
        system_prompt=system_prompt,
        bucket_scheme=BUCKET_SCHEME,
        drop_confidence_instruction=DROP_CONFIDENCE_INSTRUCTION,
    )
    try:
        return tokenizer.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
    except TypeError:
        return tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate_hf_rollouts(
    model,
    tokenizer,
    samples: list[dict],
    *,
    num_rollouts: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int | None,
    min_p: float | None,
    batch_size: int,
    global_sample_indices: list[int] | None = None,
    rank: int = 0,
    max_time: float | None = None,
    stop_at_first_wait: bool = False,
    system_prompt: str | None = None,
    keep_special_tokens: bool = False,
) -> list[tuple[int, int, str]]:
    """Return ``(sample_index, rollout_index, completion)`` triples.

    Follows the official Qwen3 generation pattern: each unique prompt is
    tokenized once (no cross-sample padding), then replicated ``batch_size``
    times so that multiple rollouts for the same sample are generated in one
    forward pass.  This avoids padding-induced garbage that appears when
    prompts of different lengths share a batch.
    """
    generation_kwargs: dict = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "temperature": max(temperature, 1e-6),
        "top_p": top_p,
        "pad_token_id": tokenizer.eos_token_id,
        "synced_gpus": False,
    }
    if top_k is not None:
        generation_kwargs["top_k"] = top_k
    if min_p is not None and float(min_p) > 0.0:
        generation_kwargs["min_p"] = float(min_p)
    if max_time is not None and max_time > 0:
        generation_kwargs["max_time"] = float(max_time)

    device = next(model.parameters()).device
    rows: list[tuple[int, int, str]] = []

    for local_idx, sample in enumerate(tqdm(samples, desc="rank{} rollouts".format(rank))):
        global_idx = (
            global_sample_indices[local_idx]
            if global_sample_indices is not None
            else local_idx
        )
        logger.info(
            "Rank %d: generating %d rollouts for train sample %d (%d/%d)",
            rank, num_rollouts, global_idx, local_idx + 1, len(samples),
        )
        prompt_text = _chat_prompt_text(tokenizer, sample["problem"], system_prompt=system_prompt)
        # Tokenize once for this prompt — official Qwen3 pattern, no padding.
        model_inputs = tokenizer([prompt_text], return_tensors="pt").to(device)
        prompt_len = model_inputs["input_ids"].shape[1]

        # Generate all rollouts for this sample in chunks of batch_size.
        rollout_idx = 0
        while rollout_idx < num_rollouts:
            chunk_size = min(batch_size, num_rollouts - rollout_idx)
            # Expand the single prompt to chunk_size copies.
            batch_inputs = {
                k: v.expand(chunk_size, -1) for k, v in model_inputs.items()
            }
            gen_kwargs = dict(generation_kwargs)
            if stop_at_first_wait:
                gen_kwargs["stopping_criteria"] = StoppingCriteriaList(
                    [_StopWhenAllHitWait(tokenizer, prompt_len, chunk_size)]
                )
            out = model.generate(**batch_inputs, **gen_kwargs)
            for i in range(chunk_size):
                # Slice off the prompt tokens to get only the generated part.
                completion_ids = out[i][prompt_len:]
                completion = tokenizer.decode(
                    completion_ids, skip_special_tokens=not keep_special_tokens
                )
                if keep_special_tokens:
                    # Keeping special tokens preserves model-specific thinking
                    # delimiters (e.g. Gemma's <channel|>), but also leaves the
                    # turn/eos markers in — cut the completion at the first one.
                    for _term in (getattr(tokenizer, "eos_token", None), "<end_of_turn>"):
                        if _term and _term in completion:
                            completion = completion.split(_term)[0]
                if stop_at_first_wait:
                    completion = truncate_at_first_wait(completion)
                rows.append((local_idx, rollout_idx + i, completion))
            rollout_idx += chunk_size

    return rows


def generate_vllm_rollouts(
    model_path: str,
    tokenizer,
    samples: list[dict],
    *,
    num_rollouts: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int | None,
    min_p: float | None,
    batch_size: int,
    tensor_parallel_size: int,
    gpu_memory_utilization: float,
    max_model_len: int,
    trust_remote_code: bool,
    enable_reasoning: bool = True,
    enforce_eager: bool = False,
    stop_at_first_wait: bool = False,
    system_prompt: str | None = None,
) -> list[tuple[int, int, str]]:
    """Batched rollout generation with vLLM (completions only, same prompts as HF path)."""
    try:
        from vllm import LLM, SamplingParams
    except ImportError as e:
        raise ImportError(
            "vLLM is not installed. pip install vllm (see https://docs.vllm.ai) or set use_vllm=false."
        ) from e

    sampling_kwargs: dict = {
        "temperature": max(float(temperature), 1e-6),
        "top_p": float(top_p),
        "max_tokens": int(max_new_tokens),
    }
    if top_k is not None:
        sampling_kwargs["top_k"] = int(top_k)
    if min_p is not None and float(min_p) > 0.0:
        sampling_kwargs["min_p"] = float(min_p)
    if stop_at_first_wait:
        sampling_kwargs["stop"] = ["Wait"]
    sampling = SamplingParams(**sampling_kwargs)

    llm_kwargs: dict = {
        "model": model_path,
        "tensor_parallel_size": int(tensor_parallel_size),
        "trust_remote_code": trust_remote_code,
        "gpu_memory_utilization": float(gpu_memory_utilization),
        "max_model_len": int(max_model_len),
        "enforce_eager": enforce_eager,
    }
    if enable_reasoning:
        llm_kwargs["enable_reasoning"] = True
    try:
        llm = LLM(**llm_kwargs)
    except TypeError:
        llm_kwargs.pop("enable_reasoning", None)
        llm = LLM(**llm_kwargs)

    prompts: list[str] = []
    index_pairs: list[tuple[int, int]] = []
    for sample_idx, sample in enumerate(samples):
        prompt_text = _chat_prompt_text(tokenizer, sample["problem"], system_prompt=system_prompt)
        for rollout_idx in range(num_rollouts):
            prompts.append(prompt_text)
            index_pairs.append((sample_idx, rollout_idx))

    rows: list[tuple[int, int, str]] = []
    for start in tqdm(range(0, len(prompts), batch_size), desc="vllm generating"):
        batch = prompts[start : start + batch_size]
        try:
            outputs = llm.generate(batch, sampling_params=sampling, use_tqdm=False)
        except TypeError:
            outputs = llm.generate(batch, sampling_params=sampling)
        for out in outputs:
            text = out.outputs[0].text if out.outputs else ""
            if stop_at_first_wait:
                text = truncate_at_first_wait(text)
            sample_idx, rollout_idx = index_pairs[len(rows)]
            rows.append((sample_idx, rollout_idx, text))

    del llm
    try:
        import gc

        gc.collect()
    except Exception:
        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows


def _thinking_boundary(completion: str) -> int:
    from .sft import THINK_END_MARKER
    think_end = completion.find(THINK_END_MARKER)
    return think_end if think_end != -1 else len(completion)


@torch.no_grad()
def _anchor_next_token_entropies(
    model,
    tokenizer,
    prompt_ids: list[int],
    completion: str,
    matches: list,
    *,
    max_tokens: int = 16384,
) -> list[Optional[float]]:
    """Entropy (nats) of the model's next-token distribution at each anchor.

    One teacher-forced forward over ``prompt_ids + completion``. For each anchor
    match, we locate the completion token whose char span covers the anchor's
    LAST char (robust when the anchor spans multiple tokens, e.g. ``\\n\\n`` split
    into two ``\\n`` tokens — we want the FINAL anchor token) and read the logits
    at that position, which predict the token *following the whole anchor* (never
    the anchor's own second half). High entropy ⇒ the model is
    uncertain about how to continue past the break (a real decision point);
    low entropy ⇒ a rote formatting break. Returns a list aligned to ``matches``
    (``None`` for anchors that fall beyond ``max_tokens``).
    """
    enc = tokenizer(completion, add_special_tokens=False, return_offsets_mapping=True)
    comp_ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    tok_index_for: list[Optional[int]] = []
    for m in matches:
        # Anchor's LAST char: for a multi-token anchor ("\n\n" → "\n","\n") this
        # is the final anchor token, whose next-token logits predict the token
        # that genuinely FOLLOWS the whole anchor (not the anchor's second half).
        s = m.end() - 1
        ti = next((i for i, (a, b) in enumerate(offsets) if a <= s < b), None)
        tok_index_for.append(ti)

    n_prompt = len(prompt_ids)
    keep = max(0, min(len(comp_ids), max_tokens - n_prompt))
    if keep == 0:
        return [None] * len(matches)
    device = next(model.parameters()).device
    input_ids = torch.tensor([prompt_ids + comp_ids[:keep]], device=device)
    logits = model(input_ids).logits[0]  # [L, V]
    entropies: list[Optional[float]] = []
    for ti in tok_index_for:
        if ti is None or ti >= keep:
            entropies.append(None)
            continue
        pos = n_prompt + ti  # logits[pos] predicts the token after the anchor
        lp = torch.log_softmax(logits[pos].float(), dim=-1)
        entropies.append(float(-(lp.exp() * lp).sum().item()))
    del logits, input_ids
    return entropies


def annotate_emitted_confidence_tags(
    model,
    tokenizer,
    *,
    epoch: int,
    split: str,
    sample_index: int,
    rollout_index: int,
    problem: str,
    answer: str,
    completion: str,
    max_trial_tokens: int,
    system_prompt: str | None = None,
) -> RolloutRecord:
    """Score ground-truth confidence at each model-emitted ``<confidence>`` tag in thinking."""
    prompt_ids = _chat_prompt_ids(tokenizer, problem, system_prompt=system_prompt)
    prompt_text = _chat_prompt_text(tokenizer, problem, system_prompt=system_prompt)
    think_boundary = _thinking_boundary(completion)
    checks: list[ConfidenceCheck] = []

    for tag_index, match in enumerate(CONFIDENCE_RE.finditer(completion)):
        if match.start() >= think_boundary:
            continue
        prefix_text = completion[: match.start()]
        prefix_ids = tokenizer(prefix_text, add_special_tokens=False).input_ids
        result = score_trial_answer_confidence(
            model,
            tokenizer,
            prompt_ids + prefix_ids,
            max_new_tokens=max_trial_tokens,
        )
        checks.append(
            ConfidenceCheck(
                wait_index=tag_index,
                char_start=match.start(),
                char_end=match.end(),
                confidence_raw=result.raw_confidence,
                confidence_rounded=result.rounded_confidence,
                trial_answer=result.generated_text,
                trial_token_probs=result.token_probs,
            )
        )

    return RolloutRecord(
        epoch=epoch,
        split=split,
        sample_index=sample_index,
        rollout_index=rollout_index,
        problem=problem,
        answer=answer,
        prompt_text=prompt_text,
        completion=completion,
        annotated_completion=completion,
        confidence_checks=[asdict(c) for c in checks],
        completion_tokens=len(tokenizer(completion, add_special_tokens=False).input_ids),
        wall_time=time.time(),
    )


def annotate_rollout(
    model,
    tokenizer,
    *,
    epoch: int,
    split: str,
    sample_index: int,
    rollout_index: int,
    problem: str,
    answer: str,
    completion: str,
    max_trial_tokens: int,
    coverage_fraction: float = 1.0,
    annotation_mode: str = "inject_at_wait",
    system_prompt: str | None = None,
) -> RolloutRecord:
    """Annotate a single rollout with per-anchor trial-answer confidence.

    Does not rewrite the completion. SFT adds the priming prefix at example-build
    time (``per_wait_prefix``); there is no XML tag slot.

    *annotation_mode*:
      - ``inject_at_wait``: probe GT before thinking-block anchors
        (``coverage_fraction`` applies).
      - ``score_emitted_tags``: legacy — probe GT at each ``<confidence>`` in the
        completion. Unused by current configs.

    *coverage_fraction* controls curriculum learning: only the first
    ``ceil(fraction × num_waits)`` Wait tokens are annotated.  Set to 1.0
    (default) to annotate all Wait tokens, as used for eval splits.
    """
    if annotation_mode == "score_emitted_tags":
        return annotate_emitted_confidence_tags(
            model,
            tokenizer,
            epoch=epoch,
            split=split,
            sample_index=sample_index,
            rollout_index=rollout_index,
            problem=problem,
            answer=answer,
            completion=completion,
            max_trial_tokens=max_trial_tokens,
            system_prompt=system_prompt,
        )
    if annotation_mode != "inject_at_wait":
        raise ValueError(f"Unknown annotation_mode: {annotation_mode!r}")
    prompt_ids = _chat_prompt_ids(tokenizer, problem, system_prompt=system_prompt)
    prompt_text = _chat_prompt_text(tokenizer, problem, system_prompt=system_prompt)
    checks: list[ConfidenceCheck] = []

    # Only annotate Wait tokens that appear inside the <think> block.
    # Waits in the answer section (after </think>) are natural English or
    # loop artifacts — training on them teaches the wrong behavior.
    think_boundary = _thinking_boundary(completion)

    from .sft import (
        ANCHOR_RE,
        ANCHOR_ENTROPY_KEEP_FRACTION,
        MAX_SUPERVISED_WAITS_PER_ROLLOUT,
        MAX_SUPERVISED_WAITS_EVEN,
        even_keep_indices,
    )
    all_matches = [m for m in ANCHOR_RE.finditer(completion) if m.start() < think_boundary]
    n_waits = len(all_matches)
    # Coverage curriculum: only the first k anchors are eligible (>=1 when any exist).
    n_annotate = max(1, math.ceil(coverage_fraction * n_waits)) if n_waits > 0 else 0
    candidate_indices = list(range(n_annotate))

    # Anchor-entropy selection (per rollout). Entropy of the token FOLLOWING each
    # anchor tells a real decision point (high) from a rote formatting break (low).
    # One extra forward over the rollout — cheap vs the per-anchor confidence probe
    # — so we compute it BEFORE probing and keep only the highest-entropy fraction.
    # Those survivors are the only anchors we then probe AND supervise (dropping
    # rote "\n\n" breaks is the whole point). No-op when keep_fraction == 1.0.
    anchor_entropies: list[Optional[float]] = [None] * n_waits
    if ANCHOR_ENTROPY_KEEP_FRACTION < 1.0 and candidate_indices:
        anchor_entropies = _anchor_next_token_entropies(
            model, tokenizer, prompt_ids, completion, all_matches
        )
        scored = [
            (i, anchor_entropies[i])
            for i in candidate_indices
            if anchor_entropies[i] is not None
        ]
        if scored:
            keep_n = max(1, math.ceil(ANCHOR_ENTROPY_KEEP_FRACTION * len(scored)))
            # Highest entropy first; position tie-break keeps it deterministic.
            top = sorted(scored, key=lambda x: (x[1], -x[0]), reverse=True)[:keep_n]
            candidate_indices = sorted(i for i, _ in top)

    # Cap PROBED/supervised anchors to the budget, spread evenly across whatever
    # survived the entropy filter. Only bites when the kept fraction still exceeds
    # the cap (e.g. a very long rollout). Identical selection to the SFT builder,
    # so the SFT-time cap is then a no-op.
    _cap = MAX_SUPERVISED_WAITS_PER_ROLLOUT
    if _cap is not None and MAX_SUPERVISED_WAITS_EVEN and len(candidate_indices) > _cap:
        candidate_indices = [
            candidate_indices[i] for i in even_keep_indices(len(candidate_indices), _cap)
        ]

    annotate_indices: set[int] = set(candidate_indices)

    for wait_index, match in enumerate(all_matches):
        if wait_index not in annotate_indices:
            # Leave this Wait unannotated — it stays unchanged in the output.
            continue
        prefix_text = completion[: match.start()]
        prefix_ids = tokenizer(prefix_text, add_special_tokens=False).input_ids
        result = score_trial_answer_confidence(
            model,
            tokenizer,
            prompt_ids + prefix_ids,
            max_new_tokens=max_trial_tokens,
        )
        checks.append(
            ConfidenceCheck(
                wait_index=wait_index,
                char_start=match.start(),
                char_end=match.end(),
                confidence_raw=result.raw_confidence,
                confidence_rounded=result.rounded_confidence,
                trial_answer=result.generated_text,
                trial_token_probs=result.token_probs,
                next_token_entropy=anchor_entropies[wait_index],
            )
        )

    return RolloutRecord(
        epoch=epoch,
        split=split,
        sample_index=sample_index,
        rollout_index=rollout_index,
        problem=problem,
        answer=answer,
        prompt_text=prompt_text,
        completion=completion,
        annotated_completion=completion,
        confidence_checks=[asdict(c) for c in checks],
        completion_tokens=len(tokenizer(completion, add_special_tokens=False).input_ids),
        wall_time=time.time(),
    )


def build_rollout_records(
    model,
    tokenizer,
    samples: list[dict],
    generated: list[tuple[int, int, str]],
    *,
    epoch: int,
    split: str,
    max_trial_tokens: int,
    coverage_fraction: float = 1.0,
    annotation_mode: str = "inject_at_wait",
    system_prompt: str | None = None,
) -> list[RolloutRecord]:
    records = []
    for sample_idx, rollout_idx, completion in tqdm(generated, desc=f"annotating {split}"):
        sample = samples[sample_idx]
        records.append(
            annotate_rollout(
                model,
                tokenizer,
                epoch=epoch,
                split=split,
                sample_index=sample_idx,
                rollout_index=rollout_idx,
                problem=sample["problem"],
                answer=sample.get("answer", ""),
                completion=completion,
                max_trial_tokens=max_trial_tokens,
                coverage_fraction=coverage_fraction,
                annotation_mode=annotation_mode,
                system_prompt=system_prompt,
            )
        )
    return records
