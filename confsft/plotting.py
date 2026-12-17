"""Per-round training curves for ConfSFT.

Outputs per call to ``plot_epoch_metrics``:
  plots/metrics_epoch{N:02d}.png          — combined 7-panel overview
  plots/epoch{N:02d}/accuracy.png         — answer accuracy
  plots/epoch{N:02d}/format_rate.png      — avg thinking anchors per rollout
  plots/epoch{N:02d}/calibration.png       — prefix-declared label vs trial GT (val)
  plots/epoch{N:02d}/calibration_wait.png — all thinking Wait: prefix vs trial GT
  plots/epoch{N:02d}/loop_score.png       — loopy rollout fraction
  plots/epoch{N:02d}/garbage_score.png    — garbage rollout fraction
  plots/epoch{N:02d}/train_loss.png       — step-level train loss with epoch markers
  plots/epoch{N:02d}/output_tokens.png    — avg output tokens per rollout
  plots/epoch{N:02d}/raw_confidence_dist.png    — histogram of raw model confidence (0-1), train+val
  plots/epoch{N:02d}/raw_confidence_by_correctness_val.png    — raw confidence, correct vs incorrect (val)
  plots/epoch{N:02d}/raw_confidence_by_correctness_train.png  — raw confidence, correct vs incorrect (train)
  plots/epoch{N:02d}/predicted_bucket_dist.png  — bar plot of predicted bucket distribution, train+val
"""

from __future__ import annotations

import json
import os
from typing import Any

import matplotlib
matplotlib.use("Agg")  # headless: no display needed
import matplotlib.ticker
import matplotlib.pyplot as plt

from .data import extract_boxed_answer
from .metrics import FRAC_LOOPY_STOP_THRESHOLD, answers_equivalent


# ── Data loading ───────────────────────────────────────────────────────────────

def load_metrics_history(metrics_path: str) -> list:
    records = []
    if not os.path.exists(metrics_path):
        return records
    with open(metrics_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return sorted(records, key=lambda r: r.get("epoch", 0))


def _get(record, *keys, **kwargs):
    default = kwargs.get("default", float("nan"))
    v = record
    for k in keys:
        if isinstance(v, dict):
            v = v.get(k)
        else:
            v = None
            break
    try:
        return float(v) if v is not None else default
    except (TypeError, ValueError):
        return default


def _series(records, *keys):
    return [_get(r, *keys) for r in records]


# ── Shared style ───────────────────────────────────────────────────────────────

_STYLES = {
    "train_label": dict(marker="o", color="steelblue", linewidth=1.8, label="train (pre-epoch rollouts)"),
    "val_eval":    dict(marker="^", color="seagreen",  linewidth=1.8, label="val eval"),
}

_SINGLE_FIG_SIZE = (7, 4)   # size for individual saved panels
_SINGLE_DPI      = 130

# X-axis label for the time-series panels. "Epoch" normally; set to "Group" by
# plot_epoch_metrics when the run uses the group curriculum (each x-tick = one
# 30-problem group, not a full-set epoch).
_X_AXIS_LABEL = "Epoch"


def _draw(ax, epochs, ys, style):
    pairs = [(e, y) for e, y in zip(epochs, ys) if y == y]
    if pairs:
        xs, vs = zip(*pairs)
        ax.plot(xs, vs, **style)


def _fmt_ax(ax, title, ylabel="", ylim=None, fontsize=10):
    ax.set_title(title, fontsize=fontsize, fontweight="bold", pad=6)
    ax.set_xlabel(_X_AXIS_LABEL, fontsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(fontsize=7, loc="best")
    ax.grid(True, alpha=0.25)
    ax.tick_params(labelsize=7)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))


# ── Per-panel draw functions ───────────────────────────────────────────────────
# Each function receives (ax, records, epochs) and fills the axes in-place.

def _panel_accuracy(ax, records, epochs, fontsize=10):
    # Val-only: train accuracy is on a different 30-problem group each iteration
    # under the group curriculum, so a train trend line would be misleading. See
    # _panel_train_accuracy for the (per-group) train view.
    _draw(ax, epochs, _series(records, "val_eval_accuracy", "accuracy"), _STYLES["val_eval"])
    _fmt_ax(ax, "Val Answer Accuracy\n(per-rollout pass@1)", "accuracy", (0, 1), fontsize)


def _panel_pass_at_8(ax, records, epochs, fontsize=10):
    # Unbiased pass@8 (Chen et al.) on the held-out val set — a headline metric.
    _draw(ax, epochs, _series(records, "val_eval_accuracy", "pass_at_8"), _STYLES["val_eval"])
    _fmt_ax(ax, "Val pass@8\n(unbiased, over eval rollouts)", "pass@8", (0, 1), fontsize)


def _panel_train_accuracy(ax, records, epochs, fontsize=10):
    # Fast train metric. NOTE under the group curriculum each point is a DIFFERENT
    # 30-problem group, so read it as a per-group health signal, not a trend.
    _draw(ax, epochs, _series(records, "train_label_accuracy", "accuracy"), _STYLES["train_label"])
    _fmt_ax(ax, "Train Answer Accuracy\n(per-rollout pass@1, per-group)", "accuracy", (0, 1), fontsize)


def _panel_format_rate(ax, records, epochs, fontsize=10):
    _draw(ax, epochs, _series(records, "train_label_format", "mean_wait_count"), _STYLES["train_label"])
    _draw(ax, epochs, _series(records, "val_eval_format",    "mean_wait_count"), _STYLES["val_eval"])
    _fmt_ax(ax, "Avg Thinking Anchors per Rollout", "anchors / rollout", fontsize=fontsize)


def _panel_calibration(ax, records, epochs, fontsize=10):
    # Primary axis: prefix-declared vs trial-answer GT (same series as wait calibration).
    _draw(ax, epochs, _series(records, "val_wait_confidence_mse", "mean_declared"),
          dict(marker="o", color="steelblue", linewidth=1.8, label="declared (prefix label)"))
    _draw(ax, epochs, _series(records, "val_wait_confidence_mse", "mean_probed"),
          dict(marker="^", color="seagreen", linewidth=1.8, label="probed (trial GT)"))
    _draw(ax, epochs, _series(records, "val_wait_confidence_mse", "mean_error"),
          dict(marker="s", color="firebrick", linewidth=1.2, linestyle="--", label="mean error (decl−prob)"))
    ax.axhline(0, color="gray", linewidth=0.6, linestyle=":")
    _fmt_ax(
        ax,
        "Prefix-declared Calibration (val)\n(priming prefix vs trial-answer GT)",
        "confidence",
        fontsize=fontsize,
    )


def _panel_calibration_wait(ax, records, epochs, fontsize=10):
    """All thinking ``Wait`` points: prefix-declared label vs trial-answer ground truth."""
    _draw(
        ax, epochs, _series(records, "train_wait_confidence_mse", "mean_declared"),
        dict(marker="o", color="steelblue", linewidth=1.8, label="train prefix@Wait"),
    )
    _draw(
        ax, epochs, _series(records, "train_wait_confidence_mse", "mean_probed"),
        dict(marker="o", color="steelblue", linewidth=1.2, linestyle="--", label="train trial GT"),
    )
    _draw(
        ax, epochs, _series(records, "val_wait_confidence_mse", "mean_declared"),
        dict(marker="^", color="seagreen", linewidth=1.8, label="val prefix@Wait"),
    )
    _draw(
        ax, epochs, _series(records, "val_wait_confidence_mse", "mean_probed"),
        dict(marker="^", color="seagreen", linewidth=1.2, linestyle="--", label="val trial GT"),
    )
    ax.axhline(0, color="gray", linewidth=0.6, linestyle=":")
    _fmt_ax(
        ax,
        "Wait Calibration (all thinking Wait)\n(prefix label vs trial-answer GT)",
        "confidence",
        fontsize=fontsize,
    )


def _panel_loop(ax, records, epochs, fontsize=10):
    _draw(ax, epochs, _series(records, "train_label_health", "frac_loopy"), _STYLES["train_label"])
    _draw(ax, epochs, _series(records, "val_eval_health",    "frac_loopy"), _STYLES["val_eval"])
    ax.axhline(
        FRAC_LOOPY_STOP_THRESHOLD,
        color="red",
        linewidth=0.8,
        linestyle="--",
        alpha=0.6,
        label=f"stop threshold {FRAC_LOOPY_STOP_THRESHOLD:.0%}",
    )
    _fmt_ax(ax, "Fraction of Loopy Rollouts\n(word n-gram repetition > 15%)", "fraction", (0, 1), fontsize)


def _panel_garbage(ax, records, epochs, fontsize=10):
    _draw(ax, epochs, _series(records, "train_label_health", "frac_garbage"), _STYLES["train_label"])
    _draw(ax, epochs, _series(records, "val_eval_health",    "frac_garbage"), _STYLES["val_eval"])
    ax.axhline(0.02, color="red", linewidth=0.8, linestyle="--", alpha=0.6, label="threshold 2%")
    _fmt_ax(ax, "Fraction of Garbage Rollouts\n(non-ASCII ratio > 2%)", "fraction", (0, 1), fontsize)


def _panel_train_loss(ax, records, epochs, fontsize=10):
    """Plot per-step train loss with vertical lines at epoch boundaries.

    Falls back to per-epoch loss if step-level data is not present (old runs).
    """
    all_steps = []
    all_losses = []
    boundary_steps = []   # global step at the START of each epoch (for vlines)
    cum = 0

    for rec in records:
        training = rec.get("training", {})
        step_losses = training.get("step_losses", [])
        spe = training.get("steps_per_epoch", 0) or 0

        if step_losses:
            boundary_steps.append(cum)
            for entry in step_losses:
                all_steps.append(cum + entry["step"])
                all_losses.append(entry["loss"])
            # Advance by the highest step seen, which correctly covers all SFT passes.
            cum += max(e["step"] for e in step_losses)

    has_step_data = bool(all_steps)

    if has_step_data:
        ax.plot(all_steps, all_losses, color="firebrick", linewidth=1.2, label="train loss")
        # Draw epoch-boundary lines and label them.
        for ep_num, bstep in enumerate(boundary_steps, start=1):
            ax.axvline(bstep, color="dimgray", linewidth=0.8, linestyle="--", alpha=0.5)
            ax.text(
                bstep, 1.0, "E{}".format(ep_num),
                transform=ax.get_xaxis_transform(),
                fontsize=6, ha="left", va="bottom", color="dimgray",
            )
        ax.set_xlabel("Step", fontsize=8)
        ax.set_title("Train Loss per Step\n(dashed lines = epoch starts)", fontsize=fontsize,
                     fontweight="bold", pad=6)
    else:
        # Old runs without step-level data — fall back to epoch granularity.
        loss_vals = _series(records, "train_loss")
        pairs_loss = [(e, v) for e, v in zip(epochs, loss_vals) if v == v]
        if pairs_loss:
            xs, vs = zip(*pairs_loss)
            ax.plot(xs, vs, "o-", color="firebrick", linewidth=1.8, label="train loss")
        ax.set_xlabel(_X_AXIS_LABEL, fontsize=8)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.set_title("Train Loss per Epoch", fontsize=fontsize, fontweight="bold", pad=6)

    ax.set_ylabel("Train loss", fontsize=8)
    ax.legend(fontsize=7, loc="best")
    ax.grid(True, alpha=0.25)
    ax.tick_params(labelsize=7)


def _panel_tokens(ax, records, epochs, fontsize=10):
    # Val-only headline metric (train data changes per group — see _panel_train_tokens).
    _draw(ax, epochs, _series(records, "val_eval_health", "mean_completion_tokens"), _STYLES["val_eval"])
    maxs = _series(records, "val_eval_health", "max_completion_tokens")
    avgs = _series(records, "val_eval_health", "mean_completion_tokens")
    triples = [(e, a, m) for e, a, m in zip(epochs, avgs, maxs) if a == a and m == m]
    if triples:
        xs, ys_avg, ys_max = zip(*triples)
        ax.fill_between(xs, ys_avg, ys_max, color="seagreen", alpha=0.12)
    _fmt_ax(ax, "Val Output Tokens per Rollout\n(shaded band = avg → max)", "tokens", fontsize=fontsize)


def _panel_train_tokens(ax, records, epochs, fontsize=10):
    # Fast train metric; per-group under the group curriculum (different problems
    # each point) — a health signal, not a trend.
    _draw(ax, epochs, _series(records, "train_label_health", "mean_completion_tokens"), _STYLES["train_label"])
    maxs = _series(records, "train_label_health", "max_completion_tokens")
    avgs = _series(records, "train_label_health", "mean_completion_tokens")
    triples = [(e, a, m) for e, a, m in zip(epochs, avgs, maxs) if a == a and m == m]
    if triples:
        xs, ys_avg, ys_max = zip(*triples)
        ax.fill_between(xs, ys_avg, ys_max, color="steelblue", alpha=0.12)
    _fmt_ax(ax, "Train Output Tokens per Rollout\n(per-group; shaded = avg → max)", "tokens", fontsize=fontsize)


def _panel_wait_count(ax, records, epochs, fontsize=10):
    _draw(ax, epochs, _series(records, "train_label_format", "mean_wait_count"), _STYLES["train_label"])
    _draw(ax, epochs, _series(records, "val_eval_format",    "mean_wait_count"), _STYLES["val_eval"])
    _fmt_ax(ax, "Avg Wait Tokens per Rollout\n(thinking-block only)", "Wait tokens / rollout", fontsize=fontsize)


def _panel_bucket_acc(ax, records, epochs, fontsize=10):
    """Exact bucket match accuracy: fraction where declared digit == GT bucket."""
    _draw(
        ax, epochs, _series(records, "train_wait_confidence_mse", "bucket_exact_acc"),
        dict(marker="o", color="steelblue", linewidth=1.8, label="train"),
    )
    _draw(
        ax, epochs, _series(records, "val_wait_confidence_mse", "bucket_exact_acc"),
        dict(marker="^", color="seagreen", linewidth=1.8, label="val"),
    )
    # Random baseline is 1/K. Read K from any record's bucket_scheme + dist length.
    K = None
    for r in records:
        dist = (r.get("train_wait_confidence_mse") or {}).get("bucket_distribution")
        if isinstance(dist, dict) and dist:
            K = len(dist)
            break
    baseline = 1.0 / K if K else 0.1
    ax.axhline(baseline, color="gray", linewidth=0.8, linestyle="--", alpha=0.7,
               label=f"random baseline ({baseline:.2f})")
    _fmt_ax(
        ax,
        "Bucket Exact-Match Accuracy\n(declared label == GT bucket)",
        "accuracy",
        (0, 1),
        fontsize=fontsize,
    )


def _panel_spearman(ax, records, epochs, fontsize=10):
    """Mean per-rollout Spearman(model_prediction, gt_confidence)."""
    _draw(
        ax, epochs, _series(records, "train_wait_confidence_mse", "mean_rollout_spearman"),
        dict(marker="o", color="steelblue", linewidth=1.8, label="train"),
    )
    _draw(
        ax, epochs, _series(records, "val_wait_confidence_mse", "mean_rollout_spearman"),
        dict(marker="^", color="seagreen", linewidth=1.8, label="val"),
    )
    ax.axhline(0.0, color="gray", linewidth=0.8, linestyle="--", alpha=0.7, label="ρ=0 (no correlation)")
    _fmt_ax(
        ax,
        "Mean Per-Rollout Spearman\n(model_prediction rank vs gt_confidence rank)",
        "ρ",
        (-1, 1),
        fontsize=fontsize,
    )


def _panel_bucket_emit_rate(ax, records, epochs, fontsize=10):
    """Fraction of calibration probes where model emitted a single digit (vs float)."""
    _draw(
        ax, epochs, _series(records, "train_wait_confidence_mse", "bucket_emit_rate"),
        dict(marker="o", color="steelblue", linewidth=1.8, label="train"),
    )
    _draw(
        ax, epochs, _series(records, "val_wait_confidence_mse", "bucket_emit_rate"),
        dict(marker="^", color="seagreen", linewidth=1.8, label="val"),
    )
    ax.axhline(0.0, color="gray", linewidth=0.6, linestyle=":")
    ax.axhline(1.0, color="gray", linewidth=0.6, linestyle=":")
    _fmt_ax(
        ax,
        "Bucket Label Emit Rate\n(fraction of probes emitting a valid scheme label)",
        "fraction",
        (0, 1),
        fontsize=fontsize,
    )


def _panel_mean_abs_bucket_distance(ax, records, epochs, fontsize=10):
    """Graded calibration: mean |declared_idx - gt_idx| normalized by (K-1).

    0 = perfect; ~0.5 ≈ random for K=10 uniform; larger means
    off-by-many-buckets. Comparable across K because it's normalized.
    """
    _draw(
        ax, epochs, _series(records, "train_wait_confidence_mse", "mean_abs_bucket_distance"),
        dict(marker="o", color="steelblue", linewidth=1.8, label="train"),
    )
    _draw(
        ax, epochs, _series(records, "val_wait_confidence_mse", "mean_abs_bucket_distance"),
        dict(marker="^", color="seagreen", linewidth=1.8, label="val"),
    )
    ax.axhline(0.0, color="gray", linewidth=0.6, linestyle=":")
    _fmt_ax(
        ax,
        "Mean Abs Bucket Distance (normalized)\n0 = perfect; comparable across K",
        "|pred - gt| / (K-1)",
        (0, 1),
        fontsize=fontsize,
    )


# ── Panel registry ─────────────────────────────────────────────────────────────

_PANELS = [
    # Headline metrics — validation only (train data changes per group).
    ("accuracy",                   _panel_accuracy),
    ("pass_at_8",                  _panel_pass_at_8),
    ("output_tokens",              _panel_tokens),
    # Fast train-side metrics (per-group under the group curriculum).
    ("train_accuracy",             _panel_train_accuracy),
    ("train_output_tokens",        _panel_train_tokens),
    ("train_loss",                 _panel_train_loss),
    # Diagnostics.
    ("format_rate",                _panel_format_rate),
    ("wait_count",                 _panel_wait_count),
    ("loop_score",                 _panel_loop),
    ("garbage_score",              _panel_garbage),
    # Val confidence-probe panels (train series absent when the train probe is off).
    ("calibration",                _panel_calibration),
    ("bucket_acc",                 _panel_bucket_acc),
    ("mean_abs_bucket_distance",   _panel_mean_abs_bucket_distance),
    ("spearman",                   _panel_spearman),
    ("bucket_emit_rate",           _panel_bucket_emit_rate),
]


# ── Per-epoch distribution snapshots ────────────────────────────────────────────
# Unlike the panels above (time series over epochs), these show the distribution
# of confidence at a single epoch, for train and val overlaid.

def _load_declared_gt_confidence(rollouts_dir: str, split: str, epoch: int) -> list:
    """Raw ``gt_confidence`` floats (model token-prob confidence in [0,1]) for a
    split+epoch, read from ``{split}_wait_declared_epoch{N}.jsonl``."""
    path = os.path.join(rollouts_dir, f"{split}_wait_declared_epoch{epoch}.jsonl")
    vals: list = []
    if not os.path.exists(path):
        return vals
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            v = obj.get("gt_confidence")
            if isinstance(v, (int, float)):
                vals.append(float(v))
    return vals


def _plot_raw_confidence_dist(panel_dir: str, rollouts_dir: str, epoch: int) -> None:
    """Histogram of the model's raw confidence (gt_confidence, 0–1) at each Wait."""
    series = []
    for split, color in (("train", "steelblue"), ("val", "seagreen")):
        vals = _load_declared_gt_confidence(rollouts_dir, split, epoch)
        if vals:
            series.append((split, color, vals))
    if not series:
        return
    fig, ax = plt.subplots(figsize=_SINGLE_FIG_SIZE)
    for split, color, vals in series:
        weights = [1.0 / len(vals)] * len(vals)
        ax.hist(
            vals, bins=25, range=(0.0, 1.0), weights=weights,
            color=color, alpha=0.45, edgecolor="white", linewidth=0.3,
            label=f"{split} (n={len(vals)})",
        )
    ax.set_title(
        "Epoch {:d} — Raw Confidence Distribution\n(model token-prob confidence at each Wait)".format(epoch),
        fontsize=11, fontweight="bold", pad=6,
    )
    ax.set_xlabel("raw confidence (0–1)", fontsize=8)
    ax.set_ylabel("fraction of Waits", fontsize=8)
    ax.set_xlim(0.0, 1.0)
    ax.legend(fontsize=7, loc="best")
    ax.grid(True, alpha=0.25)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(panel_dir, "raw_confidence_dist.png"), dpi=_SINGLE_DPI, bbox_inches="tight")
    plt.close(fig)


def _confidence_rollout_file(rollouts_dir: str, split: str, epoch: int):
    """Resolve the full-rollout file (with completions + confidence_checks) for the
    model state *after `epoch` SFT epochs*, so train and val panels are aligned:

      val   → val_eval_epoch{epoch}.jsonl                (epoch 0 = base)
      train → train_label_epoch{epoch+1}.jsonl           (rollouts are generated at
              the START of the next epoch from the just-trained model; epoch 0 =
              train_label_epoch1 = pre-SFT base).

    Returns a path or None. NOTE: the aligned *train* file for epoch N is written at
    the start of epoch N+1, so it is absent when epoch N is plotted live mid-run, and
    the final epoch has no aligned train file at all (its train panel is skipped).
    """
    if split == "val":
        p = os.path.join(rollouts_dir, f"val_eval_epoch{epoch}.jsonl")
        return p if os.path.exists(p) else None
    if split == "train":
        p = os.path.join(rollouts_dir, f"train_label_epoch{epoch + 1}.jsonl")
        return p if os.path.exists(p) else None
    return None


def _load_confidence_by_correctness(rollouts_dir: str, split: str, epoch: int):
    """Pool per-Wait ``confidence_raw`` values, split by whether each rollout's
    boxed answer is correct. Reads the model-state-aligned full-rollout file (see
    ``_confidence_rollout_file``), which carries both the completion and the
    confidence_checks.

    Returns ``(correct_vals, incorrect_vals, n_correct_rollouts, n_incorrect_rollouts)``
    or ``None`` if the file is absent.
    """
    path = _confidence_rollout_file(rollouts_dir, split, epoch)
    if path is None:
        return None
    corr, inc, ncorr, ninc = [], [], 0, 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            gt = obj.get("answer") or ""
            if not gt:
                continue
            is_correct = answers_equivalent(extract_boxed_answer(obj.get("completion", "")), gt)
            vals = [c["confidence_raw"] for c in (obj.get("confidence_checks") or [])
                    if isinstance(c.get("confidence_raw"), (int, float))]
            if is_correct:
                ncorr += 1
                corr.extend(vals)
            else:
                ninc += 1
                inc.extend(vals)
    return corr, inc, ncorr, ninc


def _plot_confidence_dist_by_correctness(panel_dir: str, rollouts_dir: str, split: str, epoch: int) -> None:
    """Histogram of raw confidence at each Wait, correct vs incorrect rollouts."""
    got = _load_confidence_by_correctness(rollouts_dir, split, epoch)
    if got is None:
        return
    corr, inc, ncorr, ninc = got
    series = [s for s in (
        ("correct", "seagreen", corr, ncorr),
        ("incorrect", "firebrick", inc, ninc),
    ) if s[2]]
    if not series:
        return
    fig, ax = plt.subplots(figsize=_SINGLE_FIG_SIZE)
    for label, color, vals, nroll in series:
        weights = [1.0 / len(vals)] * len(vals)
        ax.hist(
            vals, bins=25, range=(0.0, 1.0), weights=weights,
            color=color, alpha=0.45, edgecolor="white", linewidth=0.3,
            label=f"{label} ({nroll} rollouts, {len(vals)} Waits)",
        )
    ax.set_title(
        "Epoch {:d} — Raw Confidence by Correctness ({})\n"
        "(model token-prob confidence at each Wait)".format(epoch, split),
        fontsize=11, fontweight="bold", pad=6,
    )
    ax.set_xlabel("raw confidence (0–1)", fontsize=8)
    ax.set_ylabel("fraction of Waits", fontsize=8)
    ax.set_xlim(0.0, 1.0)
    ax.legend(fontsize=7, loc="best")
    ax.grid(True, alpha=0.25)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(
        os.path.join(panel_dir, f"raw_confidence_by_correctness_{split}.png"),
        dpi=_SINGLE_DPI, bbox_inches="tight",
    )
    plt.close(fig)


def _plot_predicted_bucket_dist(panel_dir: str, record, epoch: int) -> None:
    """Bar plot of the distribution of the model's predicted (declared) bucket."""
    if not record:
        return

    def _dist(key):
        d = (record.get(key) or {}).get("bucket_distribution")
        return d if isinstance(d, dict) and d else None

    train_d = _dist("train_wait_confidence_mse")
    val_d = _dist("val_wait_confidence_mse")
    labels = list((train_d or val_d or {}).keys())
    if not labels:
        return
    x = list(range(len(labels)))
    width = 0.4
    fig, ax = plt.subplots(figsize=_SINGLE_FIG_SIZE)
    for d, offset, color, name in (
        (train_d, -width / 2, "steelblue", "train"),
        (val_d, width / 2, "seagreen", "val"),
    ):
        if not d:
            continue
        total = sum(d.values()) or 1
        ys = [d.get(l, 0) / total for l in labels]
        ax.bar([xi + offset for xi in x], ys, width=width, color=color, alpha=0.8,
               label=f"{name} (n={sum(d.values())})")
    ax.set_title(
        "Epoch {:d} — Predicted Bucket Distribution\n(model declared confidence bucket)".format(epoch),
        fontsize=11, fontweight="bold", pad=6,
    )
    ax.set_xlabel("bucket", fontsize=8)
    ax.set_ylabel("fraction of Waits", fontsize=8)
    step = max(1, len(labels) // 12)
    ax.set_xticks(x[::step])
    ax.set_xticklabels([labels[i] for i in x[::step]], rotation=45, ha="right", fontsize=6)
    ax.legend(fontsize=7, loc="best")
    ax.grid(True, axis="y", alpha=0.25)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(panel_dir, "predicted_bucket_dist.png"), dpi=_SINGLE_DPI, bbox_inches="tight")
    plt.close(fig)


# ── Public API ─────────────────────────────────────────────────────────────────

def plot_epoch_metrics(
    metrics_path,
    plots_dir,
    current_epoch,
):
    """Save individual panel PNGs and a combined overview figure.

    Individual panels → ``plots_dir/epoch{N:02d}/<name>.png``
    Combined overview → ``plots_dir/metrics_epoch{N:02d}.png``

    Returns the path of the combined figure, or None if no data.
    """
    records = load_metrics_history(metrics_path)
    if not records:
        return None

    # Relabel the x-axis "Group" when the run uses the group curriculum (read from
    # the run's config snapshot next to metrics.jsonl).
    global _X_AXIS_LABEL
    _X_AXIS_LABEL = "Epoch"
    _cfg_path = os.path.join(os.path.dirname(os.path.normpath(metrics_path)), "config.json")
    if os.path.exists(_cfg_path):
        try:
            with open(_cfg_path, encoding="utf-8") as _cf:
                _cfg = json.load(_cf)
            # config.json is nested by dataclass name (e.g. ConfidenceTrainingArgs).
            if any(
                isinstance(v, dict) and v.get("group_curriculum")
                for v in _cfg.values()
            ):
                _X_AXIS_LABEL = "Group"
        except (json.JSONDecodeError, OSError):
            pass

    os.makedirs(plots_dir, exist_ok=True)
    epochs = [r.get("epoch", i + 1) for i, r in enumerate(records)]

    # ── Individual panel figures ───────────────────────────────────────────────
    panel_dir = os.path.join(plots_dir, "epoch{:02d}".format(current_epoch))
    os.makedirs(panel_dir, exist_ok=True)

    for name, draw_fn in _PANELS:
        fig, ax = plt.subplots(figsize=_SINGLE_FIG_SIZE)
        fig.suptitle(
            "Epoch {:d} — {}".format(current_epoch, name.replace("_", " ").title()),
            fontsize=11, fontweight="bold",
        )
        draw_fn(ax, records, epochs, fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(panel_dir, "{}.png".format(name)), dpi=_SINGLE_DPI, bbox_inches="tight")
        plt.close(fig)

    # ── Per-epoch distribution snapshots (train + val overlaid) ────────────────
    rollouts_dir = os.path.join(os.path.dirname(os.path.normpath(plots_dir)), "rollouts")
    current_record = next((r for r in records if r.get("epoch") == current_epoch), None)
    _plot_raw_confidence_dist(panel_dir, rollouts_dir, current_epoch)
    _plot_confidence_dist_by_correctness(panel_dir, rollouts_dir, "val", current_epoch)
    _plot_confidence_dist_by_correctness(panel_dir, rollouts_dir, "train", current_epoch)
    _plot_predicted_bucket_dist(panel_dir, current_record, current_epoch)

    # ── Combined overview figure (3 × 3 grid, 7 panels used) ──────────────────
    n_cols = 3
    n_rows = (len(_PANELS) + n_cols - 1) // n_cols   # ceil
    fig = plt.figure(figsize=(6 * n_cols, 5 * n_rows))
    fig.suptitle(
        "Training Progress — after Epoch {:d}".format(current_epoch),
        fontsize=13, fontweight="bold", y=1.01,
    )

    for idx, (name, draw_fn) in enumerate(_PANELS):
        ax = fig.add_subplot(n_rows, n_cols, idx + 1)
        draw_fn(ax, records, epochs)

    # Hide any unused grid cells.
    total_cells = n_rows * n_cols
    for idx in range(len(_PANELS), total_cells):
        fig.add_subplot(n_rows, n_cols, idx + 1).set_visible(False)

    fig.tight_layout()
    overview_path = os.path.join(plots_dir, "metrics_epoch{:02d}.png".format(current_epoch))
    fig.savefig(overview_path, dpi=_SINGLE_DPI, bbox_inches="tight")
    plt.close(fig)
    return overview_path
