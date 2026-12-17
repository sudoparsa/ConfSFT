"""Confidence-supervised fine-tuning examples.

Each example is prompt(x) + reasoning prefix + priming prefix + percentage
label. Cross-entropy is applied only to the label tokens.
"""

from __future__ import annotations

import logging
import random
import re
from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .rollouts import CONFIDENCE_RE, WAIT_RE, _chat_prompt_ids

logger = logging.getLogger(__name__)


@dataclass
class ConfidenceSFTExample:
    input_ids: list[int]
    labels: list[int]
    sample_index: int
    rollout_index: int
    wait_index: int


class ConfidenceSFTDataset(Dataset):
    def __init__(self, examples: list[ConfidenceSFTExample]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        ex = self.examples[idx]
        return {
            "input_ids": ex.input_ids,
            "labels": ex.labels,
            "sample_index": ex.sample_index,
            "rollout_index": ex.rollout_index,
            "wait_index": ex.wait_index,
        }


# ── Bucket scheme registry ─────────────────────────────────────────────────────
# Schemes vary by label vocabulary (digit / verbal / percentage) and number of
# classes K. Set via TrainArgs.bucket_scheme.
#
# Verbal labels use the Sherman Kent estimative-probability scale (lowercased).
# For digit/verbal schemes, breakpoints are uniform [i/K] at module import and
# train.py calls calibrate_bucket_breakpoints() after epoch-1 annotation to
# overwrite them with K-1 quantile cuts from the actual confidence distribution.
#
# Percentage schemes (is_percent=True) use a FIXED, non-quantile mapping: K
# evenly-spaced buckets over (0, 1], labelled "s%", "2s%", ..., "100%" where the
# step s = 100/K. A confidence c maps to the smallest bucket whose percentage is
# >= c (ceil to the grid), e.g. with K=50 (2% steps) 0.981 → "100%", and with
# K=100 (1% steps) 0.9901 → "100%". These never get quantile-calibrated — they
# are only used with per_wait_prefix supervision, which skips calibration.


@dataclass
class SchemeConfig:
    K: int
    labels: list[str]      # ordered low-confidence → high-confidence
    is_digit: bool
    is_percent: bool = False


def _percent_labels(K: int) -> list[str]:
    """Bucket labels "s%", "2s%", ..., "100%" for a K-bucket percentage grid."""
    step = 100.0 / K
    return [f"{(i + 1) * step:g}%" for i in range(K)]


SCHEME_CONFIGS: dict[str, SchemeConfig] = {
    "digit_3":  SchemeConfig(K=3,  labels=["0", "1", "2"], is_digit=True),
    "digit_5":  SchemeConfig(K=5,  labels=["0", "1", "2", "3", "4"], is_digit=True),
    "digit_10": SchemeConfig(K=10, labels=[str(i) for i in range(10)], is_digit=True),
    "verbal_3": SchemeConfig(
        K=3,
        labels=["unlikely", "even chance", "likely"],
        is_digit=False,
    ),
    "verbal_5": SchemeConfig(
        K=5,
        labels=["highly unlikely", "unlikely", "even chance", "likely", "highly likely"],
        is_digit=False,
    ),
    "verbal_10": SchemeConfig(
        K=10,
        labels=[
            "almost no chance", "highly unlikely", "chances are slight",
            "unlikely", "less than even", "better than even",
            "likely", "very good chance", "highly likely", "almost certain",
        ],
        is_digit=False,
    ),
    "percent_50": SchemeConfig(K=50, labels=_percent_labels(50), is_digit=False, is_percent=True),
    "percent_20": SchemeConfig(K=20, labels=_percent_labels(20), is_digit=False, is_percent=True),
    "percent_100": SchemeConfig(K=100, labels=_percent_labels(100), is_digit=False, is_percent=True),
}

BUCKET_SCHEME: str = "digit_10"

# Set by train.py at startup. When True, build_user_prompt skips the upfront
# confidence instruction — used by the `per_wait_prefix` supervision mode where
# the scale is redefined inline at each Wait.
DROP_CONFIDENCE_INSTRUCTION: bool = False

# Set by train.py at startup. End-of-thinking delimiter used to scope which
# ``Wait`` tokens are "inside the thinking block". Nemotron/Qwen use ``</think>``;
# Gemma 4 uses ``<channel|>``. Read fresh at call time by rollouts/metrics/confidence.
THINK_END_MARKER: str = "</think>"

# Set by train.py at startup. Regex whose matches are the confidence-injection
# anchors (points where GT confidence is scored and an SFT example is created).
# Default is the ``Wait`` self-verification token; set to r"\n\n" to anchor on
# paragraph breaks instead. Read fresh at call time in rollouts/sft/metrics.
# ``TokenIntervalAnchors`` (below) is a drop-in replacement for fixed-interval
# decision points.
ANCHOR_RE = re.compile(r"\bWait\b")


class _OffsetMatch:
    """Zero-width stand-in for ``re.Match`` at a fixed character offset."""

    __slots__ = ("_pos",)

    def __init__(self, pos: int):
        self._pos = pos

    def start(self) -> int:
        return self._pos

    def end(self) -> int:
        return self._pos

    def span(self) -> tuple[int, int]:
        return (self._pos, self._pos)

    def group(self, *_args) -> str:
        return ""


class TokenIntervalAnchors:
    """Drop-in for ``ANCHOR_RE``: a decision point every ``every`` completion tokens.

    Positions depend only on token count, not on what the model writes. Each
    anchor sits at the start of token ``every * j`` (j >= 1), so the prefix ends on
    a token boundary of the original completion.
    """

    def __init__(self, every: int, tokenizer_path: str | None):
        if every <= 0:
            raise ValueError(f"anchor_every_n_tokens must be positive, got {every}")
        self.every = int(every)
        self.tokenizer_path = tokenizer_path
        self.pattern = f"<every {self.every} tokens>"
        self._tokenizer = None
        self._cache: dict[str, list[int]] = {}

    def _tok(self):
        if self._tokenizer is None:
            if not self.tokenizer_path:
                raise ValueError("anchor_every_n_tokens needs anchor_tokenizer or model_name_or_path")
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_path)
        return self._tokenizer

    def _starts(self, text: str) -> list[int]:
        starts = self._cache.get(text)
        if starts is None:
            offsets = self._tok()(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            starts = [int(offsets[i][0]) for i in range(self.every, len(offsets), self.every)]
            if len(self._cache) >= 4096:
                self._cache.clear()
            self._cache[text] = starts
        return starts

    def finditer(self, text: str):
        return iter([_OffsetMatch(s) for s in self._starts(text)])

    def search(self, text: str):
        starts = self._starts(text)
        return _OffsetMatch(starts[0]) if starts else None

# Set by train.py at startup. When < 1.0, per_wait_prefix keeps only the
# highest-next-token-entropy anchors. Entropy is computed and the top fraction
# selected PER ROLLOUT at annotate time (rollouts.py), so only the survivors get
# the confidence probe + an SFT example. 1.0 = keep every anchor (default).
ANCHOR_ENTROPY_KEEP_FRACTION = 1.0

# Set by train.py at startup. When True, the `per_wait_prefix` priming prefix is
# preceded by "The answer is {ANS}. " where ANS is the cleaned trial answer at that
# Wait (from confidence_check["trial_answer"]). The probe adds the same preamble so
# train/probe contexts match. Loss is still only on the bucket label. Default off.
PREFIX_INCLUDE_TRIAL_ANSWER = False

# Set by train.py at startup. When True, the bucket labels for `per_wait_prefix`
# SFT examples are randomly permuted across all anchors (seeded) before training.
# This preserves the exact bucket-label marginal but destroys the mapping from
# reasoning context → confidence — the shuffled-label control that isolates
# whether the *content* of the confidence signal (vs merely predicting a bucket
# token at each Wait) drives the effect. Default off (labels stay aligned).
SHUFFLE_BUCKETS = False
SHUFFLE_BUCKETS_SEED = 42

# Cap on the number of supervised Waits (anchors) per rollout for per_wait_prefix.
# When set and a rollout has more passing anchors than the cap, a deterministic
# random subset of size `cap` is kept (seeded per-rollout so every rank selects the
# same subset), preserving Wait order. None = no cap (supervise every Wait).
MAX_SUPERVISED_WAITS_PER_ROLLOUT = None
MAX_SUPERVISED_WAITS_SEED = 42

# Set by train.py at startup. When True, the per-rollout Wait subsample (see
# MAX_SUPERVISED_WAITS_PER_ROLLOUT) picks anchors spread EVENLY across the
# trajectory (midpoint of `cap` equal bins) instead of a random subset — so the
# supervised Waits sample the whole reasoning chain rather than clustering.
# Deterministic (no seed needed); Wait order preserved. Default False (random).
MAX_SUPERVISED_WAITS_EVEN = False


def even_keep_indices(n: int, cap: int | None) -> list[int]:
    """Indices of `cap` anchors spread evenly across a sequence of length `n`.

    Takes the midpoint of each of `cap` equal bins over [0, n): the kept anchors
    sample the whole trajectory rather than clustering (important for a dense
    anchor like ``\\n\\n``). Distinct (bins are >=1 wide since n > cap) and
    deterministic. Returns ``range(n)`` unchanged when n <= cap or cap is None.
    """
    if cap is None or n <= cap:
        return list(range(n))
    return sorted({min(int((i + 0.5) * n / cap), n - 1) for i in range(cap)})


# Set by train.py at startup. Selects what the per-anchor confidence value is
# BEFORE bucketing (per_wait_prefix only). All sources go through the identical
# bucket scheme + format, so the only thing that changes across these ablations
# is the *content* of the confidence signal:
#   "trial_prob"     — the probed trial-answer token-prob geomean (the method;
#                      confidence["confidence_rounded"]). Default.
#   "position"       — token position of the anchor within thinking, i.e.
#                      (#tokens before the Wait) / (#thinking tokens). Monotone
#                      in [0,1], purely positional — no model logits involved.
#   "binary_correct" — 1.0 if the trial answer at this anchor is correct, else
#                      0.0 (maps to the top / bottom bucket of the scheme).
CONFIDENCE_SOURCE = "trial_prob"
CONFIDENCE_SOURCES = frozenset({"trial_prob", "position", "binary_correct"})


def _uniform_breakpoints(K: int) -> list[float]:
    return [round(i / K, 4) for i in range(1, K)]


def _uniform_midpoints(K: int) -> list[float]:
    return [round((2 * i + 1) / (2 * K), 4) for i in range(K)]


def _percent_edges(K: int) -> list[float]:
    """Upper edges of the K percentage buckets, i.e. [s, 2s, ..., 100-s]/100."""
    return [round((i + 1) / K, 4) for i in range(K - 1)]


def _percent_values(K: int) -> list[float]:
    """Representative value of each percentage bucket: [s, 2s, ..., 100]/100."""
    return [round((i + 1) / K, 4) for i in range(K)]


def _seed_breakpoints(cfg: SchemeConfig) -> list[float]:
    return _percent_edges(cfg.K) if cfg.is_percent else _uniform_breakpoints(cfg.K)


def _seed_midpoints(cfg: SchemeConfig) -> list[float]:
    return _percent_values(cfg.K) if cfg.is_percent else _uniform_midpoints(cfg.K)


_BREAKPOINTS_BY_SCHEME: dict[str, list[float]] = {
    name: _seed_breakpoints(cfg) for name, cfg in SCHEME_CONFIGS.items()
}
_MIDPOINTS_BY_SCHEME: dict[str, list[float]] = {
    name: _seed_midpoints(cfg) for name, cfg in SCHEME_CONFIGS.items()
}


def current_breakpoints() -> list[float]:
    return _BREAKPOINTS_BY_SCHEME[BUCKET_SCHEME]


def current_midpoints() -> list[float]:
    return _MIDPOINTS_BY_SCHEME[BUCKET_SCHEME]


def _bucket_for(c: float) -> int:
    """Map a probed confidence in [0,1] to a bucket index (scheme-aware).

    Percentage schemes use a fixed ceil-to-grid mapping (the smallest bucket
    whose percentage is >= c); all other schemes scan the (possibly calibrated)
    breakpoints.
    """
    cfg = SCHEME_CONFIGS[BUCKET_SCHEME]
    if cfg.is_percent:
        # Smallest bucket index i such that (i+1)/K >= c. The tiny epsilon keeps
        # values that land exactly on a grid point in their own bucket (so
        # c=0.98 with K=50 → "98%", while c=0.981 → "100%").
        import math
        idx = math.ceil(c * cfg.K - 1e-9) - 1
        return max(0, min(idx, cfg.K - 1))
    breakpoints = current_breakpoints()
    for i, edge in enumerate(breakpoints):
        if c < edge:
            return i
    return len(breakpoints)


def _bucket_label(c: float) -> str:
    """Return the string label for a confidence value (scheme-aware)."""
    return SCHEME_CONFIGS[BUCKET_SCHEME].labels[_bucket_for(c)]


def _bucket_to_value(b: int) -> float:
    """Decode a bucket index back to its midpoint float (scheme-aware)."""
    return current_midpoints()[b]


# ── Insertion helpers ──────────────────────────────────────────────────────────

def _conf_insertion(confidence_rounded: float) -> str:
    """The text inserted before each annotated Wait: <confidence>X.XX</confidence>\n"""
    return f"<confidence>{confidence_rounded:.2f}</confidence>\n"


def _conf_bucket_insertion(confidence_rounded: float) -> str:
    """Bucket-mode insertion: label inside injected tags (digit or verbal, scheme-aware)."""
    return f"<confidence>{_bucket_label(confidence_rounded)}</confidence>\n"


def _confidence_value_char_span(confidence_rounded: float) -> tuple[int, int]:
    """Character offsets of the numeric value inside the insertion (not tags/Wait)."""
    val = f"{confidence_rounded:.2f}"
    tag = f"<confidence>{val}</confidence>\n"
    start = tag.index(val)
    return start, start + len(val)


def _confidence_bucket_char_span() -> tuple[int, int]:
    """Character offsets of the label inside any bucket insertion (scheme-aware).

    Callers that need a per-record span should use ``_injected_wait_spans``
    instead — it computes the label length per insertion (which varies across
    multi-token verbal labels).
    """
    start = len("<confidence>")
    label = SCHEME_CONFIGS[BUCKET_SCHEME].labels[0]
    return start, start + len(label)


def _format_char_span(confidence_rounded: float) -> tuple[int, int]:
    """Character span covering ``<confidence>X</confidence>\\nWait`` (inclusive of Wait)."""
    insertion = _conf_insertion(confidence_rounded)
    return 0, len(insertion) + len("Wait")


def _spans_to_label_tokens(
    tokenizer,
    text: str,
    completion_ids: list[int],
    char_spans: list[tuple[int, int]],
) -> list[int]:
    """Map character spans in *text* to per-token labels (-100 masked)."""
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    labels_completion = [-100] * len(completion_ids)
    for char_start, char_end in char_spans:
        for tok_i, (cs, ce) in enumerate(offsets):
            if ce > char_start and cs < char_end:
                labels_completion[tok_i] = completion_ids[tok_i]
    return labels_completion


def calibrate_bucket_breakpoints(records: list) -> tuple[list[float], list[float]]:
    """Compute quantile breakpoints from first-generation rollouts and update module globals.

    Call this once after epoch-1 rollouts are annotated but before any SFT step.
    The breakpoints are fixed for all subsequent epochs — records from later epochs
    should NOT be passed here.

    Generalized for any K: emits ``K - 1`` percentile cuts at evenly-spaced
    quantiles so each bucket holds ~1/K of the observed confidence mass.
    Applies to both digit and verbal schemes (the user wants identical
    breakpoint logic so digit vs verbal can be compared fairly).

    Updates ``_BREAKPOINTS_BY_SCHEME[BUCKET_SCHEME]`` and
    ``_MIDPOINTS_BY_SCHEME[BUCKET_SCHEME]`` in place. Returns the calibrated
    ``(breakpoints, midpoints)`` so the caller can broadcast to other ranks.
    """
    cfg = SCHEME_CONFIGS[BUCKET_SCHEME]
    K = cfg.K

    vals = sorted(
        c["confidence_raw"]
        for r in records
        for c in (r.confidence_checks if hasattr(r, "confidence_checks") else r.get("confidence_checks", []))
    )
    if not vals:
        return current_breakpoints(), current_midpoints()

    n = len(vals)

    def _percentile(p: float) -> float:
        return vals[min(int(n * p / 100.0), n - 1)]

    new_breakpoints = [round(_percentile(100.0 * i / K), 4) for i in range(1, K)]

    edges = [0.0] + new_breakpoints + [1.0]
    new_midpoints: list[float] = []
    for i in range(len(edges) - 1):
        bucket_vals = [v for v in vals if edges[i] <= v < edges[i + 1]]
        if not bucket_vals:
            bucket_vals = [(edges[i] + edges[i + 1]) / 2]
        new_midpoints.append(round(sum(bucket_vals) / len(bucket_vals), 4))

    _BREAKPOINTS_BY_SCHEME[BUCKET_SCHEME] = new_breakpoints
    _MIDPOINTS_BY_SCHEME[BUCKET_SCHEME] = new_midpoints
    return new_breakpoints, new_midpoints


def apply_calibrated_breakpoints(breakpoints: list[float], midpoints: list[float]) -> None:
    """Install pre-computed breakpoints + midpoints for the active scheme.

    Used on non-rank-0 processes after rank 0 calibrates, and on every rank
    when resuming a run from disk.
    """
    cfg = SCHEME_CONFIGS[BUCKET_SCHEME]
    if len(breakpoints) != cfg.K - 1:
        raise ValueError(
            f"breakpoints length {len(breakpoints)} != K-1 ({cfg.K - 1}) for scheme {BUCKET_SCHEME}"
        )
    if len(midpoints) != cfg.K:
        raise ValueError(
            f"midpoints length {len(midpoints)} != K ({cfg.K}) for scheme {BUCKET_SCHEME}"
        )
    _BREAKPOINTS_BY_SCHEME[BUCKET_SCHEME] = list(breakpoints)
    _MIDPOINTS_BY_SCHEME[BUCKET_SCHEME] = list(midpoints)


def _injected_wait_spans(record, supervision: str) -> list[tuple[int, int]]:
    """Character spans in the (possibly rebuilt) completion for inject-at-wait supervision.

    For ``injected_wait_bucket`` the completion text is the bucket-format version
    (built on the fly in ``build_sft_examples``); for all other modes it is
    ``record.annotated_completion`` (float-format, stored in the JSONL).
    """
    conf_spans: list[tuple[int, int]] = []
    checks_by_wait = {c["wait_index"]: c for c in record.confidence_checks}
    is_bucket = supervision == "injected_wait_bucket"
    for wait_index, match in enumerate(WAIT_RE.finditer(record.completion)):
        check = checks_by_wait.get(wait_index)
        if check is None:
            continue
        rounded = float(check["confidence_rounded"])
        insertion = _conf_bucket_insertion(rounded) if is_bucket else _conf_insertion(rounded)
        inserted_before = sum(
            len(_conf_bucket_insertion(float(checks_by_wait[w]["confidence_rounded"])) if is_bucket
                else _conf_insertion(checks_by_wait[w]["confidence_rounded"]))
            for w in range(wait_index)
            if w in checks_by_wait
        )
        prefix_in_original = record.completion[: match.start()]
        ann_start = len(prefix_in_original) + inserted_before
        if supervision == "injected_wait_format":
            rel_start, rel_end = _format_char_span(rounded)
            conf_spans.append((ann_start + rel_start, ann_start + rel_end))
        elif is_bucket:
            insertion_text = _conf_bucket_insertion(rounded)
            label = _bucket_label(rounded)
            rel_start = len("<confidence>")
            rel_end = rel_start + len(label)
            conf_spans.append((ann_start + rel_start, ann_start + rel_end))
        else:
            val_rel_start, val_rel_end = _confidence_value_char_span(rounded)
            conf_spans.append((ann_start + val_rel_start, ann_start + val_rel_end))
    return conf_spans


def _completion_with_gt_emitted_tags(record) -> tuple[str, list[tuple[int, int]]]:
    """Rewrite emitted tags to GT numeric values; return text and numeric char spans."""
    checks_by_index = {c["wait_index"]: c for c in record.confidence_checks}
    pieces: list[str] = []
    spans: list[tuple[int, int]] = []
    last = 0
    for tag_index, match in enumerate(CONFIDENCE_RE.finditer(record.completion)):
        check = checks_by_index.get(tag_index)
        if check is None:
            continue
        rounded = float(check["confidence_rounded"])
        tag_text = f"<confidence>{rounded:.2f}</confidence>"
        pieces.append(record.completion[last : match.start()])
        prefix_len = sum(len(p) for p in pieces)
        val_start = prefix_len + len("<confidence>")
        val_end = val_start + len(f"{rounded:.2f}")
        pieces.append(tag_text)
        spans.append((val_start, val_end))
        last = match.end()
    pieces.append(record.completion[last:])
    return "".join(pieces), spans


def _priming_prefix_text() -> str:
    """Active-scheme priming prefix sentence (no trailing space or label)."""
    from .prompts import PRIMING_PREFIX_BY_SCHEME
    return PRIMING_PREFIX_BY_SCHEME[BUCKET_SCHEME]


def _anchor_confidence_value(tokenizer, record, match, check, think_tok_cache: dict) -> float:
    """Per-anchor confidence in [0,1] before bucketing, per ``CONFIDENCE_SOURCE``.

    ``think_tok_cache`` memoizes each record's total thinking-token count
    (keyed by ``id(record)``) so the ``position`` source doesn't re-tokenize the
    whole thinking block once per anchor.
    """
    if CONFIDENCE_SOURCE == "trial_prob":
        return float(check["confidence_rounded"])
    if CONFIDENCE_SOURCE == "position":
        rid = id(record)
        total = think_tok_cache.get(rid)
        if total is None:
            think_end = record.completion.find(THINK_END_MARKER)
            think_text = record.completion[:think_end] if think_end != -1 else record.completion
            total = len(tokenizer(think_text, add_special_tokens=False).input_ids)
            think_tok_cache[rid] = total
        if total <= 0:
            return 0.0
        tokens_so_far = len(
            tokenizer(record.completion[: match.start()], add_special_tokens=False).input_ids
        )
        return min(1.0, tokens_so_far / total)
    if CONFIDENCE_SOURCE == "binary_correct":
        from .metrics import answers_equivalent
        from .prompts import clean_trial_answer
        pred = clean_trial_answer(check.get("trial_answer", ""))
        return 1.0 if answers_equivalent(pred, record.answer or "") else 0.0
    raise ValueError(f"Unknown CONFIDENCE_SOURCE: {CONFIDENCE_SOURCE!r}")


def _per_wait_prefix_examples(
    tokenizer,
    records: list,
    *,
    max_length: int,
    system_prompt: str | None,
) -> list[ConfidenceSFTExample]:
    """One SFT example per Wait. Context = rollout up to Wait i, then the
    scheme's priming-prefix sentence, then the GT bucket label, then a period.
    Loss is computed only on the label characters. The context contains no
    other Waits' prefix/labels — train context matches probe context exactly.
    """
    from .rollouts import _chat_prompt_ids  # noqa: F401  (anchors via module-global ANCHOR_RE)
    prefix_sentence = _priming_prefix_text()  # e.g. "From 0 (very low) to 4 (very high), my confidence in the answer so far is"

    # Pass 1: collect anchors passing the thinking-boundary filter, in a
    # deterministic order (identical on every rank so the shuffle stays consistent).
    # Anchor-entropy selection already happened at annotate time (rollouts.py):
    # only the highest-entropy anchors have a confidence_check, so iterating the
    # stored checks here inherits that filter — no extra entropy step needed.
    anchors: list[tuple] = []  # (record, wait_index, match, check, prompt_ids)
    _n_capped_rollouts = 0
    for record in records:
        if not record.confidence_checks:
            continue
        checks_by_wait = {c["wait_index"]: c for c in record.confidence_checks}
        prompt_ids = _chat_prompt_ids(tokenizer, record.problem, system_prompt=system_prompt)
        # Restrict to Waits inside the thinking block (matches probe behaviour).
        think_end = record.completion.find(THINK_END_MARKER)
        think_boundary = think_end if think_end != -1 else len(record.completion)
        rec_anchors: list[tuple] = []
        for wait_index, match in enumerate(ANCHOR_RE.finditer(record.completion)):
            if match.start() >= think_boundary:
                continue
            check = checks_by_wait.get(wait_index)
            if check is None:
                continue
            rec_anchors.append((record, wait_index, match, check, prompt_ids))
        # Cap supervised Waits per rollout: keep a subset of size `cap`, either
        # spread evenly across the trajectory (MAX_SUPERVISED_WAITS_EVEN) or a
        # deterministic random subset. Same on every rank; Wait order preserved.
        cap = MAX_SUPERVISED_WAITS_PER_ROLLOUT
        if cap is not None and len(rec_anchors) > cap:
            n = len(rec_anchors)
            if MAX_SUPERVISED_WAITS_EVEN:
                keep_idx = even_keep_indices(n, cap)
            else:
                rng = random.Random(f"{MAX_SUPERVISED_WAITS_SEED}-{record.sample_index}-{record.rollout_index}")
                keep_idx = sorted(rng.sample(range(n), cap))
            rec_anchors = [rec_anchors[i] for i in keep_idx]
            _n_capped_rollouts += 1
        anchors.extend(rec_anchors)
    if MAX_SUPERVISED_WAITS_PER_ROLLOUT is not None:
        logger.info(
            "[max_supervised_waits] cap=%d -> %d rollouts had their Waits subsampled; %d total supervised anchors",
            MAX_SUPERVISED_WAITS_PER_ROLLOUT, _n_capped_rollouts, len(anchors),
        )

    # Bucket label per anchor, from a confidence value whose source is set by
    # CONFIDENCE_SOURCE (probed trial-prob = the method; else position / binary
    # correctness — controls that keep the format identical but swap the signal).
    # Then optionally permute the labels across anchors: preserves the exact
    # bucket-label marginal but destroys the reasoning-context → confidence
    # mapping (shuffled-label control).
    _think_tok_cache: dict = {}
    conf_values = [
        _anchor_confidence_value(tokenizer, record, match, check, _think_tok_cache)
        for record, _, match, check, _ in anchors
    ]
    labels_seq = [_bucket_label(v) for v in conf_values]
    if CONFIDENCE_SOURCE != "trial_prob":
        logger.info(
            "[confidence_source=%s] labelled %d anchors from %s confidence (not model logits)",
            CONFIDENCE_SOURCE, len(labels_seq), CONFIDENCE_SOURCE,
        )
    if SHUFFLE_BUCKETS:
        random.Random(SHUFFLE_BUCKETS_SEED).shuffle(labels_seq)
        logger.info(
            "[shuffle_buckets] permuted %d bucket labels (seed=%d) — labels decoupled from anchor context",
            len(labels_seq), SHUFFLE_BUCKETS_SEED,
        )

    # Pass 2: build one SFT example per anchor with the (possibly shuffled) label.
    examples: list[ConfidenceSFTExample] = []
    for (record, wait_index, match, check, prompt_ids), label in zip(anchors, labels_seq):
        rollout_before = record.completion[: match.start()]
        # Add a separating space if the rollout doesn't already end with whitespace,
        # so the prefix sentence doesn't run into the prior token.
        sep = "" if (not rollout_before or rollout_before[-1].isspace()) else " "
        # Optionally state the trial answer before the priming prefix (probe adds
        # the same preamble). Loss still covers only the bucket label.
        preamble = ""
        if PREFIX_INCLUDE_TRIAL_ANSWER:
            from .prompts import answer_preamble
            preamble = answer_preamble(check.get("trial_answer", ""))
        assertion = f"{sep}{preamble}{prefix_sentence} {label}."
        completion_text = rollout_before + assertion
        # Label characters are the last `len(label)` chars before the trailing period.
        label_end_char = len(completion_text) - 1  # exclude '.'
        label_start_char = label_end_char - len(label)
        char_spans = [(label_start_char, label_end_char)]
        completion_ids = tokenizer(completion_text, add_special_tokens=False).input_ids
        input_ids = prompt_ids + completion_ids
        labels_completion = _spans_to_label_tokens(
            tokenizer, completion_text, completion_ids, char_spans
        )
        labels = [-100] * len(prompt_ids) + labels_completion
        if len(input_ids) > max_length:
            overflow = len(input_ids) - max_length
            input_ids = input_ids[overflow:]
            labels = labels[overflow:]
            if all(l == -100 for l in labels):
                continue
        if all(l == -100 for l in labels):
            # Label characters didn't map to any token (e.g. tokenizer offsets
            # missed the boundary). Skip silently rather than emit a dead example.
            continue
        examples.append(
            ConfidenceSFTExample(
                input_ids=input_ids,
                labels=labels,
                sample_index=record.sample_index,
                rollout_index=record.rollout_index,
                wait_index=wait_index,
            )
        )
    return examples


def build_sft_examples(
    tokenizer,
    records: list,
    *,
    max_length: int,
    supervision: str = "injected_wait_numeric",
    system_prompt: str | None = None,
) -> list[ConfidenceSFTExample]:
    """Build SFT examples with supervised spans.

    *supervision*:
      - ``injected_wait_numeric``: GT numeric inside injected tags before Waits.
      - ``injected_wait_format``: full ``<confidence>X</confidence>\\nWait`` at injected Waits.
      - ``injected_wait_bucket``: single digit 0-9 (quantile bucket) inside injected tags.
      - ``emitted_confidence_numeric``: GT numeric at model-emitted ``<confidence>`` tags only.
      - ``per_wait_prefix``: one example per Wait with a natural-English priming
        prefix sentence; loss on the bucket label only. No XML tags.
      - ``plain_completion``: RFT / plain-SFT baseline — one example per rollout,
        loss on the ENTIRE model completion (reasoning + answer). No confidence
        apparatus; uses the raw (un-annotated) completion. Pair with
        ``sft_correct_only`` for rejection-sampled SFT on correct rollouts only.
    """
    if supervision == "per_wait_prefix":
        return _per_wait_prefix_examples(
            tokenizer, records, max_length=max_length, system_prompt=system_prompt
        )
    examples: list[ConfidenceSFTExample] = []
    for record in records:
        if supervision == "plain_completion":
            completion_text = record.completion or ""
            if not completion_text:
                continue
            # Supervise every completion token (standard next-token SFT).
            char_spans = [(0, len(completion_text))]
        elif supervision in ("injected_wait_numeric", "injected_wait_format"):
            if not record.confidence_checks:
                continue
            # Rebuild the tagged completion from checks. Annotation no longer
            # writes XML into annotated_completion (prefix SFT is the method).
            checks_by_wait = {c["wait_index"]: c for c in record.confidence_checks}
            pieces: list[str] = []
            last = 0
            for wait_index, match in enumerate(ANCHOR_RE.finditer(record.completion)):
                if wait_index not in checks_by_wait:
                    continue
                rounded = float(checks_by_wait[wait_index]["confidence_rounded"])
                pieces.append(record.completion[last : match.start()])
                pieces.append(_conf_insertion(rounded))
                last = match.start()
            pieces.append(record.completion[last:])
            completion_text = "".join(pieces)
            char_spans = _injected_wait_spans(record, supervision)
        elif supervision == "injected_wait_bucket":
            if not record.confidence_checks:
                continue
            # Rebuild annotated_completion with bucket-format insertions on the fly.
            # The stored annotated_completion uses float format; we don't touch it.
            checks_by_wait = {c["wait_index"]: c for c in record.confidence_checks}
            pieces: list[str] = []
            last = 0
            for wait_index, match in enumerate(ANCHOR_RE.finditer(record.completion)):
                if wait_index not in checks_by_wait:
                    continue
                rounded = float(checks_by_wait[wait_index]["confidence_rounded"])
                pieces.append(record.completion[last : match.start()])
                pieces.append(_conf_bucket_insertion(rounded))
                last = match.start()
            pieces.append(record.completion[last:])
            completion_text = "".join(pieces)
            char_spans = _injected_wait_spans(record, supervision)
        elif supervision == "emitted_confidence_numeric":
            if not record.confidence_checks:
                continue
            completion_text, char_spans = _completion_with_gt_emitted_tags(record)
        else:
            raise ValueError(f"Unknown supervision mode: {supervision!r}")

        if not char_spans:
            continue

        prompt_ids = _chat_prompt_ids(tokenizer, record.problem, system_prompt=system_prompt)
        completion_ids = tokenizer(completion_text, add_special_tokens=False).input_ids
        input_ids = prompt_ids + completion_ids
        labels_completion = _spans_to_label_tokens(
            tokenizer, completion_text, completion_ids, char_spans
        )
        labels = [-100] * len(prompt_ids) + labels_completion

        if len(input_ids) > max_length:
            overflow = len(input_ids) - max_length
            input_ids = input_ids[overflow:]
            labels = labels[overflow:]
            if all(label == -100 for label in labels):
                continue

        examples.append(
            ConfidenceSFTExample(
                input_ids=input_ids,
                labels=labels,
                sample_index=record.sample_index,
                rollout_index=record.rollout_index,
                wait_index=0,
            )
        )
    return examples


class DataCollatorForConfidenceSFT:
    def __init__(self, tokenizer, pad_to_multiple_of: int | None = 8):
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        pad_id = self.tokenizer.pad_token_id
        input_tensors = [torch.tensor(f["input_ids"], dtype=torch.long) for f in features]
        label_tensors = [torch.tensor(f["labels"], dtype=torch.long) for f in features]
        input_ids = pad_sequence(input_tensors, batch_first=True, padding_value=pad_id)
        labels = pad_sequence(label_tensors, batch_first=True, padding_value=-100)
        attention_mask = input_ids.ne(pad_id).long()
        if self.pad_to_multiple_of:
            target_len = ((input_ids.shape[1] + self.pad_to_multiple_of - 1) // self.pad_to_multiple_of) * self.pad_to_multiple_of
            if target_len > input_ids.shape[1]:
                pad = target_len - input_ids.shape[1]
                input_ids = torch.nn.functional.pad(input_ids, (0, pad), value=pad_id)
                labels = torch.nn.functional.pad(labels, (0, pad), value=-100)
                attention_mask = torch.nn.functional.pad(attention_mask, (0, pad), value=0)
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}
