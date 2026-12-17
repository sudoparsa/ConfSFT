"""Validation metrics for a ConfSFT round: accuracy and generated length."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import asdict, dataclass

from .confidence import (
    TrialAnswerConfidence,
    _geomean,
    parse_prefix_generation,
    score_prefix_confidence,
    score_trial_answer_confidence,
)
from .data import extract_final_math_answer
from .prompts import PRIMING_PREFIX_BY_SCHEME, TRIAL_ANSWER_PROMPT, answer_preamble
from .rollouts import _chat_prompt_ids


@dataclass
class FormatMetrics:
    wait_count: int
    confidence_before_wait_count: int
    format_rate: float
    rollout_count: int
    rollouts_with_wait: int
    rollouts_with_confidence: int


@dataclass
class ConfidenceMSEMetrics:
    declared_count: int
    mse: float | None
    mae: float | None
    mean_declared: float | None   # average declared prefix-label midpoint
    mean_probed: float | None     # average trial-answer GT at those same points
    mean_error: float | None      # mean signed error (declared − probed)
    bucket_exact_acc: float | None = None  # fraction where declared bucket == GT bucket (bucket mode only)
    bucket_emit_rate: float | None = None  # fraction of probes where model emitted a single digit (vs float)
    mean_rollout_spearman: float | None = None  # mean per-rollout Spearman(model_prediction, gt_confidence)
    mean_abs_bucket_distance: float | None = None  # mean |declared_idx - gt_idx| / (K-1); 0=perfect, [0,1] across K


def compute_format_metrics(records: list) -> dict:
    wait_count = 0
    with_wait = 0
    from .sft import ANCHOR_RE
    for record in records:
        waits = list(ANCHOR_RE.finditer(record.completion))
        if waits:
            with_wait += 1
        wait_count += len(waits)
    n = max(1, len(records))
    metrics = FormatMetrics(
        wait_count=wait_count,
        confidence_before_wait_count=0,
        format_rate=0.0,
        rollout_count=len(records),
        rollouts_with_wait=with_wait,
        rollouts_with_confidence=0,
    )
    d = asdict(metrics)
    d["confidence_tag_count"] = 0
    d["mean_confidence_tags"] = 0.0
    d["mean_wait_count"] = wait_count / n
    return d


def compute_label_coverage_metrics(records: list) -> dict:
    checks = [c for record in records for c in record.confidence_checks]
    return {
        "label/wait_count": len(checks),
        "label/rollouts_with_wait": sum(1 for record in records if record.confidence_checks),
        "label/avg_confidence": (
            sum(c["confidence_rounded"] for c in checks) / len(checks) if checks else None
        ),
    }


# ── Answer accuracy ───────────────────────────────────────────────────────────

def _normalize_math_answer(s: str) -> str:
    """Light normalization for mathematical answer strings."""
    s = s.strip()
    # Strip common LaTeX spacing commands that don't affect value.
    s = re.sub(r"\\[,!; ]", "", s)
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "")
    # Collapse internal whitespace.
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _parse_numeric(s: str) -> float | None:
    """Try to parse s as a float, handling simple fractions like 3/4."""
    try:
        return float(s)
    except ValueError:
        pass
    # Simple fraction: "3/4"
    parts = s.split("/")
    if len(parts) == 2:
        try:
            return float(parts[0]) / float(parts[1])
        except (ValueError, ZeroDivisionError):
            pass
    return None


def answers_equivalent(pred: str, gold: str) -> bool:
    """Return True if *pred* and *gold* represent the same mathematical value.

    Follows the CoDE-Stop / MATH-500 evaluation convention:
    1. Exact string match after light normalization.
    2. Numeric match (float equality with tolerance, handling ``a/b`` fractions).
    """
    pred = _normalize_math_answer(pred)
    gold = _normalize_math_answer(gold)
    if not pred or not gold:
        return False
    if pred == gold:
        return True
    pv = _parse_numeric(pred)
    gv = _parse_numeric(gold)
    if pv is not None and gv is not None:
        return abs(pv - gv) < 1e-6
    return False


def _unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k for a single problem (Chen et al. 2021).

    Probability that at least one of k rollouts (drawn without replacement from n
    total, c of them correct) is correct: ``1 - C(n-c, k) / C(n, k)``. k is clamped
    to n, so with n == k this reduces to "any correct" (1.0 iff c > 0).
    """
    from math import comb
    k = min(k, n)
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def compute_accuracy_metrics(records: list, pass_k: int = 8) -> dict:
    """Compute per-rollout pass@1 accuracy.

    Uses the last ``\\boxed{...}`` payload when present, otherwise the last
    number near the end of the completion (see ``extract_final_math_answer``).

    Records must have ``completion`` (model output) and ``answer`` (ground truth)
    fields, as produced by ``annotate_rollout``.
    """
    correct = 0
    total = 0
    sample_correct: dict[int, bool] = {}
    sample_counts: dict[int, list[int]] = {}  # idx -> [num_correct, num_rollouts]
    for record in records:
        gt = getattr(record, "answer", "") or ""
        if not gt:
            continue
        total += 1
        pred = extract_final_math_answer(record.completion)
        is_correct = answers_equivalent(pred, gt)
        if is_correct:
            correct += 1
        # Track per-sample: a sample is "solved" if any rollout is correct.
        idx = getattr(record, "sample_index", -1)
        sample_correct[idx] = sample_correct.get(idx, False) or is_correct
        counts = sample_counts.setdefault(idx, [0, 0])
        counts[0] += int(is_correct)
        counts[1] += 1
    n_samples = len(sample_correct)
    samples_solved = sum(sample_correct.values())
    # Unbiased pass@k averaged over problems (k clamped per-problem to its rollout
    # count). With eval_num_rollouts == k this equals pass_at_any.
    pass_at_k = (
        sum(_unbiased_pass_at_k(n, c, pass_k) for c, n in sample_counts.values())
        / n_samples
        if n_samples
        else 0.0
    )
    return {
        "accuracy": correct / max(1, total),          # per-rollout pass@1
        "pass_at_any": samples_solved / max(1, n_samples),  # per-sample pass@any
        f"pass_at_{pass_k}": pass_at_k,                # unbiased pass@k (Chen et al.)
        "pass_k": pass_k,
        "correct": correct,
        "total": total,
        "samples_solved": samples_solved,
        "n_samples": n_samples,
    }


# ── Loop and garbage detection ─────────────────────────────────────────────────

# Per-rollout repetition score above this → counted as "loopy".
LOOP_SCORE_LOOPY_THRESHOLD = 0.15
# Stop training when frac_loopy (fraction of loopy rollouts) exceeds this.
FRAC_LOOPY_STOP_THRESHOLD = 0.15


def _repetition_score(text: str, ngram_size: int = 8) -> float:
    """Fraction of word n-grams that are exact repeats of an earlier n-gram.

    0.0 = no repetition (healthy reasoning), 1.0 = the whole text is looping.
    Threshold used in reporting: > 0.15 → loopy.
    """
    words = text.split()
    if len(words) < ngram_size * 2:
        return 0.0
    ngrams = [tuple(words[i : i + ngram_size]) for i in range(len(words) - ngram_size + 1)]
    seen: set[tuple] = set()
    repeated = 0
    for ng in ngrams:
        if ng in seen:
            repeated += 1
        seen.add(ng)
    return repeated / len(ngrams)


def _non_ascii_ratio(text: str) -> float:
    """Fraction of characters that are non-ASCII *and* not CJK/punctuation.

    CJK characters (U+2E80–U+9FFF, U+F900–U+FAFF, U+FE30–U+FE4F,
    U+FF00–U+FFEF, U+20000–U+2A6DF) are excluded because Qwen3 naturally
    mixes Chinese into reasoning and that is not corruption.  Only truly
    unexpected high-codepoint characters (e.g. corrupted byte sequences,
    RTL markers, exotic symbols) are counted.

    Threshold used in reporting: > 0.02 → garbage.
    """
    if not text:
        return 0.0

    def _is_garbage_char(c: str) -> bool:
        cp = ord(c)
        if cp <= 127:
            return False
        # Allow CJK unified ideographs and common CJK blocks
        if 0x2E80 <= cp <= 0x9FFF:   # CJK radicals, unified ideographs
            return False
        if 0xF900 <= cp <= 0xFAFF:   # CJK compatibility ideographs
            return False
        if 0xFE30 <= cp <= 0xFE4F:   # CJK compatibility forms
            return False
        if 0xFF00 <= cp <= 0xFFEF:   # Fullwidth / halfwidth forms
            return False
        if 0x20000 <= cp <= 0x2A6DF: # CJK extension B
            return False
        # Allow common math / Greek / Latin-extended used in reasoning
        if 0x00C0 <= cp <= 0x024F:   # Latin extended
            return False
        if 0x0370 <= cp <= 0x03FF:   # Greek
            return False
        if 0x2200 <= cp <= 0x22FF:   # Mathematical operators
            return False
        return True

    return sum(_is_garbage_char(c) for c in text) / len(text)


def compute_loop_garbage_metrics(records: list) -> dict:
    """Compute rollout health metrics: repetition (loop) and corruption (garbage).

    Both indicators are designed to catch model degradation early — either the
    model repeating itself in a reasoning loop, or producing non-ASCII junk.
    """
    loop_scores: list[float] = []
    garbage_scores: list[float] = []
    lengths: list[int] = []
    has_boxed: list[bool] = []
    token_counts: list[int] = []

    for record in records:
        text = record.completion
        loop_scores.append(_repetition_score(text))
        garbage_scores.append(_non_ascii_ratio(text))
        lengths.append(len(text.split()))
        has_boxed.append(r"\boxed{" in text or r"\boxed {" in text)
        ct = getattr(record, "completion_tokens", None)
        if ct is not None:
            token_counts.append(int(ct))

    n = max(1, len(records))
    loop_thresh = LOOP_SCORE_LOOPY_THRESHOLD
    garbage_thresh = 0.02

    result = {
        "mean_loop_score": sum(loop_scores) / n,
        "max_loop_score": max(loop_scores) if loop_scores else 0.0,
        "frac_loopy": sum(s > loop_thresh for s in loop_scores) / n,
        "mean_garbage_score": sum(garbage_scores) / n,
        "frac_garbage": sum(s > garbage_thresh for s in garbage_scores) / n,
        "mean_length_words": sum(lengths) / n,
        "frac_has_boxed": sum(has_boxed) / n,
    }
    if token_counts:
        result["mean_completion_tokens"] = sum(token_counts) / len(token_counts)
        result["max_completion_tokens"]  = max(token_counts)
    return result


# ── Confidence calibration ────────────────────────────────────────────────────

def _spearman(xs: list, ys: list) -> float:
    n = len(xs)
    if n < 2:
        return float("nan")
    def _ranks(lst):
        order = sorted(range(n), key=lambda i: lst[i])
        r = [0.0] * n
        for rank, idx in enumerate(order):
            r[idx] = rank + 1.0
        return r
    rx, ry = _ranks(xs), _ranks(ys)
    d2 = sum((rx[i] - ry[i]) ** 2 for i in range(n))
    return 1.0 - 6.0 * d2 / (n * (n ** 2 - 1))


def _bucket_stats(per_wait_rows: list[dict]) -> tuple[dict, list[list[int]]]:
    """Compute bucket distribution and confusion matrix from per-wait rows.

    Returns (distribution_dict, confusion_matrix) where:
    - distribution_dict maps label -> count for model_prediction values
    - confusion_matrix is a list-of-lists [gt_bucket][pred_bucket] raw counts
      using gt_digit to determine the GT bucket index
    """
    from .sft import BUCKET_SCHEME, SCHEME_CONFIGS, _bucket_for

    cfg = SCHEME_CONFIGS[BUCKET_SCHEME]
    labels = cfg.labels
    n = cfg.K
    label_to_idx = {l: i for i, l in enumerate(labels)}

    distribution: dict[str, int] = {l: 0 for l in labels}
    confusion: list[list[int]] = [[0] * n for _ in range(n)]

    for row in per_wait_rows:
        pred = row.get("model_prediction")
        gt_digit = row.get("gt_digit")

        # Normalize pred to a label string.
        # For verbal schemes, float predictions (pre-SFT fallback) are bucketed
        # into the active scheme's label space.
        if pred is None:
            pred_key = None
        elif isinstance(pred, str):
            # str pred is either a digit string (digit scheme) or a verbal label.
            pred_key = pred
        elif isinstance(pred, (int, float)) and not cfg.is_digit:
            # Float fallback under verbal scheme → bucket to verbal label.
            pred_key = labels[_bucket_for(float(pred))]
        else:
            pred_key = str(pred)
        pred_idx = label_to_idx.get(pred_key) if pred_key is not None else None

        if pred_key in distribution:
            distribution[pred_key] += 1

        if pred_idx is not None and gt_digit is not None:
            if isinstance(gt_digit, str):
                gt_idx = label_to_idx.get(gt_digit)
            else:
                gt_idx = int(gt_digit)
            if gt_idx is not None and 0 <= gt_idx < n:
                confusion[gt_idx][pred_idx] += 1

    return distribution, confusion


def _prediction_to_float(pred) -> float:
    """Convert model_prediction (int, float, or verbal label) to a float for ranking."""
    from .sft import BUCKET_SCHEME, SCHEME_CONFIGS, current_midpoints
    cfg = SCHEME_CONFIGS[BUCKET_SCHEME]
    midpoints = current_midpoints()
    if isinstance(pred, str):
        if pred in cfg.labels:
            return midpoints[cfg.labels.index(pred)]
        return float(pred)
    return float(pred)


def _mean_rollout_spearman(per_wait_rows: list[dict]) -> float | None:
    """Mean per-rollout Spearman(model_prediction, gt_confidence)."""
    rollouts: dict[tuple, list[dict]] = defaultdict(list)
    for row in per_wait_rows:
        key = (row["sample_index"], row["rollout_index"])
        rollouts[key].append(row)
    rhos = []
    for rows in rollouts.values():
        preds = [_prediction_to_float(r["model_prediction"]) for r in rows]
        gts = [r["gt_confidence"] for r in rows]
        if len(preds) >= 2:
            rhos.append(_spearman(preds, gts))
    if not rhos:
        return None
    valid = [r for r in rhos if r == r]  # drop NaN
    return sum(valid) / len(valid) if valid else None


def _merge_confidence_mse_partials(partials: list) -> dict:
    """Merge per-rank partial calibration stats into one metrics dict."""
    from .sft import BUCKET_SCHEME, SCHEME_CONFIGS

    errors: list[float] = []
    abs_errors: list[float] = []
    declared_vals: list[float] = []
    probed_vals: list[float] = []
    declared_buckets: list[int] = []
    probed_buckets: list[int] = []
    abs_bucket_distances: list[int] = []
    bucket_emit_counts: list[int] = []
    bucket_probe_counts: list[int] = []
    per_wait_rows: list[dict] = []
    for partial in partials:
        if not partial:
            continue
        errors.extend(partial.get("errors", []))
        abs_errors.extend(partial.get("abs_errors", []))
        declared_vals.extend(partial.get("declared_vals", []))
        probed_vals.extend(partial.get("probed_vals", []))
        declared_buckets.extend(partial.get("declared_buckets", []))
        probed_buckets.extend(partial.get("probed_buckets", []))
        abs_bucket_distances.extend(partial.get("abs_bucket_distances", []))
        bucket_emit_counts.append(partial.get("bucket_emit_count", 0))
        bucket_probe_counts.append(partial.get("bucket_probe_count", 0))
        per_wait_rows.extend(partial.get("per_wait_rows", []))
    signed_errors = [d - p for d, p in zip(declared_vals, probed_vals)]
    exact_matches = [d == p for d, p in zip(declared_buckets, probed_buckets)]
    bucket_exact_acc = sum(exact_matches) / len(exact_matches) if exact_matches else None
    total_emits = sum(bucket_emit_counts)
    total_probes = sum(bucket_probe_counts)
    bucket_emit_rate = total_emits / total_probes if total_probes > 0 else None
    K = SCHEME_CONFIGS[BUCKET_SCHEME].K
    if abs_bucket_distances and K > 1:
        mean_abs_bucket_distance = (sum(abs_bucket_distances) / len(abs_bucket_distances)) / (K - 1)
    else:
        mean_abs_bucket_distance = None
    metrics = ConfidenceMSEMetrics(
        declared_count=len(declared_vals),
        mse=sum(errors) / len(errors) if errors else None,
        mae=sum(abs_errors) / len(abs_errors) if abs_errors else None,
        mean_declared=sum(declared_vals) / len(declared_vals) if declared_vals else None,
        mean_probed=sum(probed_vals) / len(probed_vals) if probed_vals else None,
        mean_error=sum(signed_errors) / len(signed_errors) if signed_errors else None,
        bucket_exact_acc=bucket_exact_acc,
        bucket_emit_rate=bucket_emit_rate,
        mean_rollout_spearman=_mean_rollout_spearman(per_wait_rows),
        mean_abs_bucket_distance=mean_abs_bucket_distance,
    )
    d = asdict(metrics)
    d["per_wait_rows"] = per_wait_rows
    d["bucket_distribution"], d["bucket_confusion"] = _bucket_stats(per_wait_rows)
    return d


def _thinking_wait_matches(completion: str) -> list[re.Match]:
    """``Wait`` tokens inside the thinking block only (same rule as annotation)."""
    from .sft import THINK_END_MARKER, ANCHOR_RE
    think_end = completion.find(THINK_END_MARKER)
    think_boundary = think_end if think_end != -1 else len(completion)
    return [m for m in ANCHOR_RE.finditer(completion) if m.start() < think_boundary]


_EMPTY_WAIT_PARTIAL = {
    "errors": [],
    "abs_errors": [],
    "declared_vals": [],
    "probed_vals": [],
    "declared_buckets": [],
    "probed_buckets": [],
    "abs_bucket_distances": [],
    "bucket_emit_count": 0,
    "bucket_probe_count": 0,
    "per_wait_rows": [],
}


def _prompt_ids_for_record(tokenizer, record, system_prompt: str | None = None) -> list[int]:
    """Prefer the stored Harmony/chat prompt so gpt-oss prefixes match the dump."""
    text = getattr(record, "prompt_text", None) or ""
    if str(text).strip():
        ids = tokenizer(text, add_special_tokens=False).input_ids
        return list(ids)
    return _chat_prompt_ids(tokenizer, record.problem, system_prompt=system_prompt)


def _collect_wait_jobs(
    tokenizer,
    records: list,
    *,
    max_checks: int | None,
    rank: int,
    world_size: int,
    max_waits_per_rollout: int | None,
    system_prompt: str | None,
) -> list[tuple[object, int, list[int]]]:
    if world_size > 1:
        records = records[rank::world_size]
        if max_checks is not None:
            base = max_checks // world_size
            extra = max_checks % world_size
            max_checks = base + (1 if rank < extra else 0)
            if max_checks <= 0:
                return []
    from .sft import even_keep_indices

    jobs: list[tuple[object, int, list[int]]] = []
    for record in records:
        prompt_ids = _prompt_ids_for_record(tokenizer, record, system_prompt=system_prompt)
        matches = _thinking_wait_matches(record.completion)
        keep_indices = even_keep_indices(len(matches), max_waits_per_rollout)
        for wait_index in keep_indices:
            match = matches[wait_index]
            prefix = record.completion[: match.start()]
            prefix_ids = tokenizer(prefix, add_special_tokens=False).input_ids
            jobs.append((record, wait_index, prompt_ids + list(prefix_ids)))
            if max_checks is not None and len(jobs) >= max_checks:
                return jobs
    return jobs


def _finalize_wait_calibration(
    items: list[tuple[object, int, TrialAnswerConfidence, TrialAnswerConfidence]],
    *,
    bucket_gt: bool,
    rank: int,
    world_size: int,
) -> dict:
    errors: list[float] = []
    abs_errors: list[float] = []
    declared_vals: list[float] = []
    probed_vals: list[float] = []
    declared_buckets: list[int] = []
    probed_buckets: list[int] = []
    abs_bucket_distances: list[int] = []
    bucket_emit_count = 0
    bucket_probe_count = 0
    per_wait_rows: list[dict] = []
    import logging as _logging

    for checked, (record, wait_index, trial, declared_probe) in enumerate(items):
        if checked < 3:
            _logging.getLogger(__name__).info(
                "[wait_probe] epoch=%s wait=%d generated_text=%r bucket_label=%r gt=%.6f",
                getattr(record, "epoch", "?"),
                wait_index,
                declared_probe.generated_text,
                declared_probe.bucket_label,
                trial.raw_confidence,
            )
        gt_raw = trial.raw_confidence
        bucket_probe_count += 1
        if declared_probe.bucket_label is not None:
            bucket_emit_count += 1
        if bucket_gt:
            from .sft import BUCKET_SCHEME, SCHEME_CONFIGS, _bucket_for, _bucket_to_value

            cfg = SCHEME_CONFIGS[BUCKET_SCHEME]
            gt_bucket = _bucket_for(gt_raw)
            gt = _bucket_to_value(gt_bucket)
            if declared_probe.bucket_label is None:
                declared_bucket = _bucket_for(declared_probe.raw_confidence)
            elif isinstance(declared_probe.bucket_label, str):
                if declared_probe.bucket_label in cfg.labels:
                    declared_bucket = cfg.labels.index(declared_probe.bucket_label)
                else:
                    declared_bucket = _bucket_for(declared_probe.raw_confidence)
            else:
                declared_bucket = int(declared_probe.bucket_label)
            declared_buckets.append(declared_bucket)
            probed_buckets.append(gt_bucket)
            abs_bucket_distances.append(abs(declared_bucket - gt_bucket))
            gt_digit: int | str | None = (
                cfg.labels[gt_bucket] if not cfg.is_digit else gt_bucket
            )
        else:
            gt_digit = None
            gt = gt_raw
        declared = declared_probe.raw_confidence
        err = declared - gt
        errors.append(err * err)
        abs_errors.append(abs(err))
        declared_vals.append(declared)
        probed_vals.append(gt)
        per_wait_rows.append({
            "epoch": record.epoch,
            "sample_index": record.sample_index,
            "rollout_index": record.rollout_index,
            "wait_index": wait_index,
            "model_prediction": (
                declared_probe.bucket_label
                if declared_probe.bucket_label is not None
                else declared_probe.raw_confidence
            ),
            "gt_confidence": gt_raw,
            "gt_trial_answer": trial.generated_text,
            "gt_digit": gt_digit,
        })

    if bucket_probe_count > 0:
        from collections import Counter as _Counter

        emit_rate = bucket_emit_count / bucket_probe_count
        bucket_dist = _Counter(declared_buckets) if declared_buckets else _Counter()
        _logging.getLogger(__name__).info(
            "[wait_probe_summary] rank=%d probes=%d bucket_emit_rate=%.3f declared_bucket_dist=%s",
            rank,
            bucket_probe_count,
            emit_rate,
            dict(bucket_dist),
        )

    partial = {
        "errors": errors,
        "abs_errors": abs_errors,
        "declared_vals": declared_vals,
        "probed_vals": probed_vals,
        "declared_buckets": declared_buckets,
        "probed_buckets": probed_buckets,
        "abs_bucket_distances": abs_bucket_distances,
        "bucket_emit_count": bucket_emit_count,
        "bucket_probe_count": bucket_probe_count,
        "per_wait_rows": per_wait_rows,
    }
    if world_size > 1:
        return partial
    return _merge_confidence_mse_partials([partial])


def compute_wait_calibration_mse(
    model,
    tokenizer,
    records: list,
    *,
    max_trial_tokens: int,
    max_tag_tokens: int = 32,
    max_checks: int | None = None,
    rank: int = 0,
    world_size: int = 1,
    system_prompt: str | None = None,
    bucket_gt: bool = False,
    max_waits_per_rollout: int | None = None,
) -> dict:
    """Calibration at thinking anchors: prefix-declared label vs trial-answer GT.

    Declared confidence is the priming-prefix decode (English prefix + label).
    Trial GT is the unrounded greedy-token geomean.

    When ``bucket_gt=True``, the MSE target is the bucket midpoint of that raw
    GT so a perfect prefix label shows zero error. ``gt_confidence`` in
    ``per_wait_rows`` is still the raw geomean.

    ``max_waits_per_rollout`` caps how many Waits are probed in one completion.
    Over-budget rollouts keep ``cap`` anchors at the midpoints of equal bins
    (``even_keep_indices``), so a 800-Wait trace cannot dominate the plots.
    """
    from . import sft as _sft

    jobs = _collect_wait_jobs(
        tokenizer,
        records,
        max_checks=max_checks,
        rank=rank,
        world_size=world_size,
        max_waits_per_rollout=max_waits_per_rollout,
        system_prompt=system_prompt,
    )
    if not jobs:
        if world_size > 1:
            return dict(_EMPTY_WAIT_PARTIAL)
        return _merge_confidence_mse_partials([dict(_EMPTY_WAIT_PARTIAL)])

    items: list[tuple[object, int, TrialAnswerConfidence, TrialAnswerConfidence]] = []
    for record, wait_index, context in jobs:
        trial = score_trial_answer_confidence(
            model,
            tokenizer,
            context,
            max_new_tokens=max_trial_tokens,
        )
        declared_probe = score_prefix_confidence(
            model,
            tokenizer,
            context,
            max_new_tokens=max_tag_tokens,
            answer_prefix=(trial.generated_text if _sft.PREFIX_INCLUDE_TRIAL_ANSWER else None),
        )
        items.append((record, wait_index, trial, declared_probe))
    return _finalize_wait_calibration(
        items, bucket_gt=bucket_gt, rank=rank, world_size=world_size,
    )
