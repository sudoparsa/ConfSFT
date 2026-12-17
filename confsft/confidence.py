"""Confidence labels.

At a decision point, append the answer-elicitation prompt and greedily
generate a trial answer. The label is the geometric mean of the token
probabilities of that answer. The gold answer is not used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from .prompts import TRIAL_ANSWER_PROMPT


def _geomean(probs: list[float], cap: Optional[int] = None) -> float:
    """Geometric mean of chosen-token probabilities.

    When *cap* is set and the sequence is longer, only the first *cap* tokens
    are averaged (DEER coding: first 50 tokens if the program is longer).
    """
    import math as _math

    if cap is not None and len(probs) > cap:
        probs = probs[:cap]
    if not probs:
        return 0.0
    return float(_math.exp(sum(_math.log(max(p, 1e-12)) for p in probs) / len(probs)))


# ── Scheme-aware regex builders ────────────────────────────────────────────────
# The active bucket scheme (sft.BUCKET_SCHEME) is set by train.py at startup,
# so the regexes are built lazily and cached per scheme name. Label alternation
# is longest-first so multi-word labels like "highly likely" match before their
# prefix "likely".

def _match_label_prefix(text: str) -> Optional[str]:
    """Return the longest active-scheme label that is a prefix of *text* (after lstrip).

    Recovers a bucket label from truncated prefix-probe output (e.g. the model
    emits "highly likely\\nWait, ..."). Whitespace-splitting would chop
    multi-word labels in half, so we do a longest-match lookup against the
    active scheme's vocabulary instead.
    """
    from .sft import BUCKET_SCHEME, SCHEME_CONFIGS
    stripped = text.lstrip()
    for label in sorted(SCHEME_CONFIGS[BUCKET_SCHEME].labels, key=len, reverse=True):
        if stripped.startswith(label):
            # Reject regurgitation of the instruction's "|" list:
            # the model emitted the label followed by a divider, not committed to one.
            tail = stripped[len(label):]
            if tail.startswith("|"):
                return None
            return label
    return None


def _decode_bucket(label) -> Optional[float]:
    """Decode a bucket label to its midpoint (scheme-aware).

    Returns None for cross-scheme labels (e.g. verbal label under a digit
    scheme, or a digit emission under a verbal scheme), so callers can fall
    back instead of crashing.
    """
    from .sft import BUCKET_SCHEME, SCHEME_CONFIGS, current_midpoints
    cfg = SCHEME_CONFIGS[BUCKET_SCHEME]
    midpoints = current_midpoints()
    if isinstance(label, int):
        # Integer labels are only valid under digit schemes.
        if cfg.is_digit and 0 <= label < cfg.K:
            return midpoints[label]
        return None
    if isinstance(label, str):
        if label in cfg.labels:
            return midpoints[cfg.labels.index(label)]
        if cfg.is_digit and label.isdigit():
            idx = int(label)
            if 0 <= idx < cfg.K:
                return midpoints[idx]
    return None


@dataclass
class TrialAnswerConfidence:
    raw_confidence: float
    rounded_confidence: float
    generated_text: str
    token_ids: list[int]
    token_probs: list[float]
    bucket_label: int | str | None = None  # int for digit schemes, str for verbal schemes; None for unparsed/float fallback


def _forward_next_token(model, **kwargs):
    """Run one decode/prefill step but materialize only the last-token logits.

    HuggingFace Llama defaults to ``logits_to_keep=0``, which means *all*
    positions. Materializing logits for a long reasoning prefix over a large
    vocabulary is expensive, and each decision point prefills the whole
    reasoning prefix before decoding a short trial answer.
    """
    try:
        return model(**kwargs, logits_to_keep=1)
    except TypeError:
        return model(**kwargs)


def _stop_token_ids(
    tokenizer,
    extra_stop_strings: Optional[list[str]] = None,
    *,
    stop_strings: Optional[list[str]] = None,
) -> set[int]:
    if stop_strings is None:
        from .sft import THINK_END_MARKER
        stop_strings = ["}", "\n", "\n\n", THINK_END_MARKER]
    if extra_stop_strings:
        stop_strings = list(stop_strings) + list(extra_stop_strings)
    ids: set[int] = set()
    for text in stop_strings:
        ids.update(tokenizer(text, add_special_tokens=False).input_ids)
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return ids


@torch.no_grad()
def score_prefix_confidence(
    model,
    tokenizer,
    context_input_ids: list[int],
    *,
    max_new_tokens: int = 32,
    device: Optional[torch.device | str] = None,
    answer_prefix: Optional[str] = None,
) -> TrialAnswerConfidence:
    """Greedily decode the bucket label after the active scheme's priming prefix.

    Used when the supervision mode is ``per_wait_prefix`` — there are no XML
    tags. Wraps ``context_input_ids`` with the priming-prefix sentence + " "
    and greedy-decodes; parses the first valid digit (digit schemes) or longest
    label prefix (verbal schemes) from the generated text. Stop tokens are
    newline / period / brace; the trailing period in the training format gives
    a natural stop signal at probe time.

    ``answer_prefix`` (when set) is the trial answer at this Wait; it is turned
    into "The answer is {ANS}. " and prepended to the priming prefix, matching the
    SFT format under ``prefix_include_trial_answer``.
    """
    from .prompts import PRIMING_PREFIX_BY_SCHEME, answer_preamble
    from .sft import BUCKET_SCHEME

    preamble = answer_preamble(answer_prefix) if answer_prefix is not None else ""
    prefix_text = preamble + PRIMING_PREFIX_BY_SCHEME[BUCKET_SCHEME] + " "
    # Leading space mirrors the SFT format (`{sep}{prefix} {label}.`), so the
    # tokenizer sees the same boundary it saw during training.
    open_ids = tokenizer(" " + prefix_text, add_special_tokens=False).input_ids
    model_device = device or next(model.parameters()).device
    input_ids = torch.tensor([context_input_ids + open_ids], device=model_device)
    stop_ids = _stop_token_ids(tokenizer, stop_strings=[".", "\n", "\n\n", "}"])

    generated: list[int] = []
    probs: list[float] = []
    past_key_values = None
    next_input = input_ids
    for step in range(max_new_tokens):
        outputs = _forward_next_token(
            model,
            input_ids=next_input,
            past_key_values=past_key_values,
            use_cache=True,
        )
        logits = outputs.logits[:, -1, :]
        past_key_values = outputs.past_key_values
        token_probs = F.softmax(logits.float(), dim=-1)
        prob, token_id = torch.max(token_probs, dim=-1)
        token = int(token_id.item())
        generated.append(token)
        probs.append(float(prob.item()))
        if step > 0 and token in stop_ids:
            break
        next_input = token_id.view(1, 1)

    generated_text = tokenizer.decode(generated, skip_special_tokens=True)
    return parse_prefix_generation(
        generated_text, generated, probs, stop_ids=stop_ids
    )


def parse_prefix_generation(
    generated_text: str,
    token_ids: list[int],
    token_probs: list[float],
    stop_ids: Optional[set[int]] = None,
) -> TrialAnswerConfidence:
    """Parse a prefix-probe decode (HF greedy or vLLM) into a bucket label.

    Shared by the HF Wait probe and the vLLM gpt-oss path so emit_rate /
    ``model_prediction`` stay on the same scheme regex.
    """
    from .sft import SCHEME_CONFIGS, BUCKET_SCHEME, _bucket_for

    cfg = SCHEME_CONFIGS[BUCKET_SCHEME]
    captured: Optional[str] = None
    if cfg.is_percent:
        # Valid emission is an integer percent "X%" or a bare integer "X" (0-100).
        # The negative lookahead rejects a value that continues into more digits or
        # a decimal point (e.g. "0.97", "1234"), so only a clean integer counts as
        # an emit — anything else stays unparsed and shows up in bucket_emit_rate.
        # A valid value is snapped to a bucket with the same ceil logic as the GT
        # (e.g. "97%" → "98%").
        m = re.match(r"\s*(\d{1,3})(?![\d.])\s*%?", generated_text)
        if m:
            pct = min(max(int(m.group(1)), 0), 100)
            captured = cfg.labels[_bucket_for(pct / 100.0)]
    elif cfg.is_digit:
        head = generated_text.lstrip()
        if head and head[0].isdigit():
            idx = int(head[0])
            if 0 <= idx < cfg.K:
                captured = head[0]
    else:
        prefix_match = _match_label_prefix(generated_text)
        if prefix_match is not None:
            captured = prefix_match

    bucket_label: int | str | None = None
    raw: Optional[float] = None
    if captured is not None:
        decoded = _decode_bucket(int(captured) if cfg.is_digit else captured)
        if decoded is not None:
            bucket_label = int(captured) if cfg.is_digit else captured
            raw = decoded
    if raw is None:
        # Probe failed to parse a valid label — fall back to mean greedy-token prob
        # (legacy behaviour, keeps the metric continuous).
        stops = stop_ids or set()
        answer_probs = (
            token_probs[:-1]
            if token_ids and token_ids[-1] in stops and len(token_probs) > 1
            else token_probs
        )
        raw = float(sum(answer_probs) / max(1, len(answer_probs)))
    rounded = round(raw + 1e-8, 2)

    return TrialAnswerConfidence(
        raw_confidence=raw,
        rounded_confidence=rounded,
        generated_text=generated_text,
        token_ids=list(token_ids),
        token_probs=list(token_probs),
        bucket_label=bucket_label,
    )


@torch.no_grad()
def score_trial_answer_confidence(
    model,
    tokenizer,
    context_input_ids: list[int],
    *,
    max_new_tokens: int = 32,
    device: Optional[torch.device | str] = None,
    stop_strings: Optional[list[str]] = None,
    trial_prompt: Optional[str] = None,
    decoded_stop_substrings: Optional[list[str]] = None,
    confidence_token_cap: Optional[int] = None,
) -> TrialAnswerConfidence:
    """Greedily generate a trial answer and average chosen-token probabilities.

    The context should be the chat prompt plus the reasoning prefix before the
    reconsideration point. We append the fixed final-answer cue from the project
    description, then score the model's own greedy answer tokens.

    *decoded_stop_substrings* defaults to ``["}"]`` (math boxed close). Pass
    ``["```"]`` for code so a closing fence stops the trial without treating
    braces or newlines as EOS. *confidence_token_cap* averages only the first
    N token probs when the generation is longer (DEER coding: 50).
    """
    model_device = device or next(model.parameters()).device
    cue = TRIAL_ANSWER_PROMPT if trial_prompt is None else trial_prompt
    trial_ids = tokenizer(cue, add_special_tokens=False).input_ids
    input_ids = torch.tensor([context_input_ids + trial_ids], device=model_device)
    stop_ids = _stop_token_ids(tokenizer, stop_strings=stop_strings)
    decoded_stops = ["}"] if decoded_stop_substrings is None else list(decoded_stop_substrings)

    generated: list[int] = []
    probs: list[float] = []
    past_key_values = None
    next_input = input_ids

    for step in range(max_new_tokens):
        outputs = _forward_next_token(
            model,
            input_ids=next_input,
            past_key_values=past_key_values,
            use_cache=True,
        )
        logits = outputs.logits[:, -1, :]
        past_key_values = outputs.past_key_values
        token_probs = F.softmax(logits.float(), dim=-1)
        prob, token_id = torch.max(token_probs, dim=-1)
        token = int(token_id.item())
        generated.append(token)
        probs.append(float(prob.item()))

        if token in stop_ids and step > 0:
            break
        decoded = tokenizer.decode(generated, skip_special_tokens=True)
        if step > 0 and any(s and s in decoded for s in decoded_stops):
            break

        next_input = token_id.view(1, 1)

    # Do not let an immediate stop token turn the score into NaN or undefined.
    answer_probs = probs[:-1] if generated and generated[-1] in stop_ids and len(probs) > 1 else probs
    raw = _geomean(answer_probs, cap=confidence_token_cap)
    return TrialAnswerConfidence(
        raw_confidence=raw,
        rounded_confidence=round(raw + 1e-8, 2),
        generated_text=tokenizer.decode(generated, skip_special_tokens=True),
        token_ids=generated,
        token_probs=probs,
    )


@torch.no_grad()
def score_trial_answer_confidence_batch(
    model,
    tokenizer,
    context_input_ids_batch: list[list[int]],
    *,
    max_new_tokens: int = 32,
    device: Optional[torch.device | str] = None,
    stop_strings: Optional[list[str]] = None,
    trial_prompt: Optional[str] = None,
    decoded_stop_substrings: Optional[list[str]] = None,
    confidence_token_cap: Optional[int] = None,
) -> list[TrialAnswerConfidence]:
    """Batched equivalent of :func:`score_trial_answer_confidence`.

    Contexts are left-padded so the final prompt token is aligned across the
    batch. Greedy answer generation then shares each model forward pass while
    preserving the exact per-example confidence calculation.
    """
    if not context_input_ids_batch:
        return []
    model_device = device or next(model.parameters()).device
    cue = TRIAL_ANSWER_PROMPT if trial_prompt is None else trial_prompt
    trial_ids = tokenizer(cue, add_special_tokens=False).input_ids
    decoded_stops = ["}"] if decoded_stop_substrings is None else list(decoded_stop_substrings)
    sequences = [list(context) + trial_ids for context in context_input_ids_batch]
    max_length = max(len(sequence) for sequence in sequences)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    input_ids = torch.full(
        (len(sequences), max_length),
        int(pad_id),
        dtype=torch.long,
        device=model_device,
    )
    attention_mask = torch.zeros(
        (len(sequences), max_length),
        dtype=torch.long,
        device=model_device,
    )
    for row, sequence in enumerate(sequences):
        length = len(sequence)
        input_ids[row, -length:] = torch.tensor(sequence, dtype=torch.long, device=model_device)
        attention_mask[row, -length:] = 1

    stop_ids = _stop_token_ids(tokenizer, stop_strings=stop_strings)
    generated: list[list[int]] = [[] for _ in sequences]
    probabilities: list[list[float]] = [[] for _ in sequences]
    active = [True] * len(sequences)
    past_key_values = None
    next_input = input_ids
    next_attention_mask = attention_mask

    for step in range(max_new_tokens):
        outputs = _forward_next_token(
            model,
            input_ids=next_input,
            attention_mask=next_attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
        )
        logits = outputs.logits[:, -1, :]
        past_key_values = outputs.past_key_values
        token_probs = F.softmax(logits.float(), dim=-1)
        chosen_probs, token_ids = torch.max(token_probs, dim=-1)

        for row in range(len(sequences)):
            if not active[row]:
                token_ids[row] = int(pad_id)
                continue
            token = int(token_ids[row].item())
            generated[row].append(token)
            probabilities[row].append(float(chosen_probs[row].item()))
            decoded = tokenizer.decode(generated[row], skip_special_tokens=True)
            if (token in stop_ids and step > 0) or (
                step > 0 and any(s and s in decoded for s in decoded_stops)
            ):
                active[row] = False
        if not any(active):
            break

        next_input = token_ids.view(-1, 1)
        next_attention_mask = torch.cat(
            [
                next_attention_mask,
                torch.tensor(
                    [[1 if is_active else 0] for is_active in active],
                    dtype=next_attention_mask.dtype,
                    device=model_device,
                ),
            ],
            dim=1,
        )

    results: list[TrialAnswerConfidence] = []
    for tokens, probs in zip(generated, probabilities):
        answer_probs = (
            probs[:-1]
            if tokens and tokens[-1] in stop_ids and len(probs) > 1
            else probs
        )
        raw = _geomean(answer_probs, cap=confidence_token_cap)
        results.append(
            TrialAnswerConfidence(
                raw_confidence=raw,
                rounded_confidence=round(raw + 1e-8, 2),
                generated_text=tokenizer.decode(tokens, skip_special_tokens=True),
                token_ids=tokens,
                token_probs=probs,
            )
        )
    return results
