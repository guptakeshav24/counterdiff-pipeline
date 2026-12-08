#!/usr/bin/env python3
"""Turns the same two pickles `report` reads (labeled_pairs.pkl,
small_region_labeled_pairs.pkl) into PNG figures and a CSV table, for
pasting into the thesis.

Deliberately reuses compute_confusion_by_property_and_metric,
build_confusion_report, and compare_small_region_recall_gap from
counterdiff.evaluation rather than re-deriving precision/recall/F1 from the
raw labels, so these figures can never drift from what `report` prints.

Usage:
    python scripts/visualize_report.py --config configs/config.yaml

Also reads pairs.pkl and scored_pairs.pkl (the same files
dump_raw_counts.py and metric_threshold_sensitivity.py read) for two more
figures: the reverse-direction recovery rate is the checker's own verdict
on PairKind.REVERSE pairs, not anything the 9 metrics predict, so it has
to come from pairs.pkl directly rather than labeled_pairs.pkl, which
drops Pair.kind entirely. The sensitivity sweep recalibrates thresholds
at several percentiles the same way metric_threshold_sensitivity.py does,
reusing calibrate_thresholds/resolve_threshold/binarize_score rather than
a separate implementation.

Writes into <build_dir>/outputs/figures/:
    precision_recall_f1_1.png       - one subplot per metric, grouped bars by property (first half of metrics)
    precision_recall_f1_2.png       - same, second half of metrics -- split in two so each subplot stays
                                       large enough to read instead of shrinking further as metric count grows
    small_region_recall_gap_1.png   - the study's central result, as a dumbbell plot (first half of properties)
    small_region_recall_gap_2.png   - same, second half of properties -- split in two for the same reason
    reverse_recovery_rate.png       - Table 5.2, one bar per property
    reverse_only_precision_recall_f1_1.png - metric detection on complete reverse comparisons, first half of metrics
    reverse_only_precision_recall_f1_2.png - same, second half of metrics
    threshold_sensitivity_gap.png   - Tables 5.4-5.6, gap vs percentile, one subplot per property
    attribution_heatmap_1.png       - evaluation/attribution.py's matrix as a heatmap, true property (rows) vs.
    attribution_heatmap_2.png         evaluated property (columns), one subplot per metric, split in two
    attribution_rates_1.png         - three rates with different denominators per property: own-property
    attribution_rates_2.png           recall, cross-property false-positive rate, and exact attribution rate
    report_table.csv                - every number in the first two figures, in one table

The attribution figures read attribution_matrix.csv and
detection_and_attribution_report.csv from attribution-analysis, so they
use exactly the same complete-case subset. They are skipped if those
reports do not exist yet.

Reverse-only metric figures read reverse_only_metrics.csv from
run_evaluation.py reverse-only-metrics. They are skipped if that report
does not exist. Undefined rates are marked N/A, not plotted as zero.
"""

import argparse
import csv
import pickle
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import matplotlib

matplotlib.use("Agg")  # headless: this runs on remote machines with no display
import matplotlib.pyplot as plt
import numpy as np

from counterdiff.evaluation.attribution import AttributionReportRow
from counterdiff.evaluation.binarize import binarize_score, resolve_threshold
from counterdiff.evaluation.calibration import calibrate_thresholds
from counterdiff.evaluation.confusion import LabeledPair, compute_confusion_by_property_and_metric
from counterdiff.evaluation.report import (
    build_confusion_report,
    compare_small_region_recall_gap,
)
from counterdiff.pipeline import _load_config, _metric_directions
from counterdiff.types import PairKind, Property

# Precision/recall/F1 charts use blue, orange, and aqua in that order.
# Attribution charts reuse these colors for target recall, off-target responses,
# and exact attribution, so recall is blue there rather than orange.
_BLUE = "#2a78d6"
_ORANGE = "#eb6834"
_AQUA = "#1baf7a"
_METRIC_ORDER = ["ssim", "lpips", "clip_similarity", "sam_score", "detector_grounded", "vlm_judge"]

# Sequential blue ramp, two steps: main pool (lighter, step 300) vs
# small-region (darker, step 600) in the recall-gap dumbbell. Same hue, two
# shades, per the dataviz skill's rule for before/after-per-item charts -
# this is one measure (recall) under two conditions, not two identities.
_MAIN_POOL_SHADE = "#6da7ec"
_SMALL_REGION_SHADE = "#184f95"
_CRITICAL = "#d03b3b"  # status color, reserved: marks a gap that got worse

_INK = "#0b0b0b"
_MUTED = "#898781"
_GRID = "#e1e0d9"
_BASELINE = "#c3c2b7"
_SURFACE = "#fcfcfb"

# dataviz skill's validated categorical palette, slots 1-4 in fixed order,
# assigned to the four metric categories (not to individual metrics -- 9
# metrics is past the 3-4 series this palette validates all-pairs for, but
# every metric's own category is one of these four, each with at most 3
# metrics in it, so coloring by category and distinguishing metrics within
# a category by line style stays inside the safe zone).
_YELLOW = "#eda100"
_CATEGORY_COLOR = {
    "pixel-level": _BLUE,
    "embedding-based": _ORANGE,
    "detector-grounded": _AQUA,
    "VLM-based": _YELLOW,
}
_METRIC_CATEGORY = {
    "ssim": "pixel-level",
    "lpips": "pixel-level",
    "clip_similarity": "embedding-based",
    "dino_similarity": "embedding-based",
    "sam_score": "embedding-based",
    "detector_grounded": "detector-grounded",
    "segmentation_consistency": "detector-grounded",
    "vlm_judge": "VLM-based",
    "vlm_qa_judge": "VLM-based",
}
_LINE_STYLES = ["-", "--", ":"]  # cycled within a category, by metric


def _style_axes(ax) -> None:
    ax.set_facecolor(_SURFACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    # Black, not the muted tan/gray this used before: on a dense multi-panel
    # figure the lighter axis lines and tick labels were disappearing
    # against the surface at normal viewing/print size.
    ax.spines["left"].set_color(_INK)
    ax.spines["bottom"].set_color(_INK)
    ax.tick_params(colors=_INK, labelsize=9)
    ax.yaxis.grid(True, color=_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def plot_precision_recall_f1(
    confusion, properties: list[str], metrics: list[str], out_path: Path, title_suffix: str = ""
) -> None:
    n_metrics = len(metrics)
    # 2 per row, not 3: each subplot gets noticeably more width for its
    # property labels and legend, which is what was cramped at 3 per row.
    n_cols = 2
    n_rows = (n_metrics + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.4 * n_cols, 4.0 * n_rows), facecolor=_SURFACE)
    axes = axes.flatten() if n_metrics > 1 else [axes]

    x = range(len(properties))
    bar_width = 0.25

    for i, metric_name in enumerate(metrics):
        ax = axes[i]
        _style_axes(ax)
        precision = [confusion.get((prop, metric_name), None) for prop in properties]
        recall = [c.recall if c else 0.0 for c in precision]
        f1 = [c.f1 if c else 0.0 for c in precision]
        precision_vals = [c.precision if c else 0.0 for c in precision]

        ax.bar([xi - bar_width for xi in x], precision_vals, width=bar_width, color=_BLUE, label="Precision", zorder=2)
        ax.bar(list(x), recall, width=bar_width, color=_ORANGE, label="Recall", zorder=2)
        ax.bar([xi + bar_width for xi in x], f1, width=bar_width, color=_AQUA, label="F1", zorder=2)

        ax.set_title(metric_name, color=_INK, fontsize=11, fontweight="bold", loc="left")
        ax.set_ylim(0, 1.05)
        ax.set_xticks(list(x))
        ax.set_xticklabels(properties, rotation=30, ha="right", color=_INK)

    for ax in axes[n_metrics:]:
        ax.axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(
        "Precision / Recall / F1 by property and metric" + title_suffix,
        color=_INK,
        fontsize=13,
        fontweight="bold",
        y=1.08,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=160, facecolor=_SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_reverse_only_metrics(
    rows, metrics: list[str], properties: list[str], out_path: Path, title_suffix: str = ""
) -> None:
    """Plot saved reverse-only results without recomputing or filling missing rates."""
    n_cols = 2
    n_rows = (len(metrics) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.4 * n_cols, 4.4 * n_rows), facecolor=_SURFACE)
    axes = np.asarray(axes).reshape(-1)
    by_key = {(row["property"], row["metric"]): row for row in rows}
    x = np.arange(len(properties))
    bar_width = 0.25
    series = [("precision", "Precision", _BLUE), ("recall", "Recall", _ORANGE), ("f1", "F1", _AQUA)]

    for ax, metric in zip(axes, metrics):
        _style_axes(ax)
        for offset, (field, label, color) in zip([-bar_width, 0, bar_width], series):
            values = [
                float(row[field]) if (row := by_key.get((prop, metric))) and row[field] else np.nan
                for prop in properties
            ]
            ax.bar(x + offset, values, width=bar_width, color=color, label=label, zorder=2)
            for position, value in zip(x + offset, values):
                if not np.isfinite(value):
                    ax.text(
                        position, 0.02, "N/A", rotation=90, ha="center", va="bottom",
                        fontsize=7, color=_INK,
                    )
        labels = []
        for prop in properties:
            row = by_key.get((prop, metric))
            labels.append(
                f"{prop}\n(n={row['n_reverse_pairs']}; drift={row['n_drift']})"
                if row else f"{prop}\n(no data)"
            )
        ax.set_title(metric, color=_INK, fontsize=11, fontweight="bold", loc="left")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Rate", color=_INK)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", color=_INK, fontsize=8)

    for ax in axes[len(metrics):]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle(
        "Reverse-only metric detection: precision / recall / F1" + title_suffix,
        color=_INK, fontsize=13, fontweight="bold", y=1.05,
    )
    fig.text(
        0.5, 0.01,
        "Complete cases; existing thresholds reused (not held-out validation). "
        "N/A = undefined or unavailable; n = evaluated comparisons.",
        ha="center", color=_INK, fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(out_path, dpi=160, facecolor=_SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_small_region_recall_gap(gaps, out_path: Path, title_suffix: str = "") -> None:
    # Sorted by property first (stable grouping), then by gap descending
    # within each property, so the worst small-region blind spots in each
    # property sort to the top of their block - the whole point of this
    # figure is to make those stand out.
    ordered = sorted(gaps, key=lambda g: (g.property.value, -g.gap))
    labels = [f"{g.property.value} / {g.metric_name}" for g in ordered]

    fig, ax = plt.subplots(figsize=(8, 0.42 * len(ordered) + 1.2), facecolor=_SURFACE)
    _style_axes(ax)

    y = range(len(ordered))
    for yi, gap in zip(y, ordered):
        ax.plot(
            [gap.small_region_recall, gap.main_pool_recall],
            [yi, yi],
            color=_GRID,
            linewidth=2,
            zorder=1,
        )
        label_color = _CRITICAL if gap.gap > 0.15 else _MUTED
        ax.annotate(
            f"{gap.gap:+.2f}",
            xy=(max(gap.main_pool_recall, gap.small_region_recall) + 0.03, yi),
            va="center",
            fontsize=8,
            color=label_color,
        )

    main_pool_x = [g.main_pool_recall for g in ordered]
    small_region_x = [g.small_region_recall for g in ordered]
    ax.scatter(main_pool_x, list(y), color=_MAIN_POOL_SHADE, s=45, zorder=2, label="Main pool recall")
    ax.scatter(small_region_x, list(y), color=_SMALL_REGION_SHADE, s=45, zorder=2, label="Small-region recall")

    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, color=_INK, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Recall", color=_INK, fontsize=10)
    ax.set_title(
        "Small-region recall gap (the main result)" + title_suffix,
        color=_INK,
        fontsize=13,
        fontweight="bold",
        loc="left",
    )
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=_SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_reverse_recovery_rate(recovery_by_property: dict[str, float], out_path: Path) -> None:
    properties = sorted(recovery_by_property)
    rates = [recovery_by_property[p] for p in properties]

    fig, ax = plt.subplots(figsize=(6, 4), facecolor=_SURFACE)
    _style_axes(ax)
    x = range(len(properties))
    bars = ax.bar(list(x), rates, width=0.55, color=_BLUE, zorder=2)
    for bar, rate in zip(bars, rates):
        ax.annotate(
            f"{rate:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, rate),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color=_INK,
        )

    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Recovery rate", color=_INK, fontsize=10)
    ax.set_xticks(list(x))
    ax.set_xticklabels(properties, color=_INK)
    ax.set_title(
        "Reverse-direction recovery rate by property",
        color=_INK,
        fontsize=13,
        fontweight="bold",
        loc="left",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=_SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_threshold_sensitivity_gap(
    gap_by_property_metric_percentile: dict[str, dict[str, dict[float, float]]],
    percentiles: list[float],
    out_path: Path,
) -> None:
    properties = sorted(gap_by_property_metric_percentile)
    n_props = len(properties)
    # 2 per row, not all properties crammed into one row: that squeezed
    # each panel's x-axis (5 percentiles) and legend past the point of
    # being readable once there were more than 2-3 properties.
    n_cols = 2
    n_rows = (n_props + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.4 * n_cols, 4.0 * n_rows), facecolor=_SURFACE, squeeze=False)
    axes = axes.flatten()

    style_index_by_category: dict[str, int] = {}
    for ax, prop in zip(axes, properties):
        _style_axes(ax)
        ax.axhline(0, color=_INK, linewidth=1, zorder=1)
        metrics = sorted(gap_by_property_metric_percentile[prop])
        for metric_name in metrics:
            category = _METRIC_CATEGORY.get(metric_name, "VLM-based")
            style_idx = style_index_by_category.get(category, 0)
            style_index_by_category[category] = style_idx + 1
            gaps_by_percentile = gap_by_property_metric_percentile[prop][metric_name]
            y = [gaps_by_percentile[p] for p in percentiles]
            ax.plot(
                percentiles,
                y,
                color=_CATEGORY_COLOR[category],
                linestyle=_LINE_STYLES[style_idx % len(_LINE_STYLES)],
                linewidth=1.6,
                marker="o",
                markersize=3,
                zorder=2,
            )
        ax.set_title(prop, color=_INK, fontsize=11, fontweight="bold", loc="left")
        ax.set_xlabel("Calibration percentile", color=_INK, fontsize=9)
        ax.set_ylabel("Recall gap (main pool minus small-region)", color=_INK, fontsize=9)
        style_index_by_category.clear()

    for ax in axes[n_props:]:
        ax.axis("off")

    handles = [plt.Line2D([0], [0], color=color, linewidth=2) for color in _CATEGORY_COLOR.values()]
    fig.legend(
        handles, list(_CATEGORY_COLOR.keys()), loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02)
    )
    fig.suptitle(
        "Threshold sensitivity: small-region recall gap across calibration percentiles",
        color=_INK,
        fontsize=13,
        fontweight="bold",
        y=1.07,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=160, facecolor=_SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_attribution_heatmap(cells, metrics: list[str], out_path: Path, title_suffix: str = "") -> None:
    """Show threshold response rates for complete sibling comparisons, not the full pool.
    Diagonal cells show target recall; other cells show off-target responses.
    Allowed checker overlaps mean those responses are not always false alarms.
    """
    properties = [p.value for p in Property]
    n_metrics = len(metrics)
    # 2 per row, same reasoning as the other figures: up to 9 metrics
    # worth of 5x5 grids doesn't fit legibly crammed into one row.
    n_cols = 2
    n_rows = (n_metrics + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.2 * n_cols, 6.0 * n_rows), facecolor=_SURFACE)
    axes = axes.flatten() if n_metrics > 1 else [axes]
    # Generous spacing, set up front rather than via tight_layout: each
    # panel's rotated x-tick labels and axis titles were colliding with
    # the next row's heatmap title and the next column's y-tick labels
    # at the default spacing once there was more than one row.
    fig.subplots_adjust(hspace=0.55, wspace=0.5)

    cmap = plt.get_cmap("Blues")  # sequential, single hue light->dark, per dataviz convention
    im = None
    for i, metric_name in enumerate(metrics):
        ax = axes[i]
        matrix = np.full((len(properties), len(properties)), np.nan)
        for ti, true_prop in enumerate(properties):
            for ei, eval_prop in enumerate(properties):
                cell = cells.get(metric_name, {}).get(true_prop, {}).get(eval_prop)
                if cell and cell["total"]:
                    matrix[ti, ei] = cell["fired"] / cell["total"]

        im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(properties)))
        ax.set_yticks(range(len(properties)))
        ax.set_xticklabels(properties, rotation=30, ha="right", color=_INK, fontsize=8)
        ax.set_yticklabels(properties, color=_INK, fontsize=8)
        ax.set_xlabel("Evaluated under property's threshold", color=_INK, fontsize=9)
        ax.set_ylabel("True changed property", color=_INK, fontsize=9)
        ax.set_title(metric_name, color=_INK, fontsize=11, fontweight="bold", loc="left")
        for spine in ax.spines.values():
            spine.set_color(_INK)
        ax.tick_params(colors=_INK)

        for ti in range(len(properties)):
            for ei in range(len(properties)):
                value = matrix[ti, ei]
                if np.isnan(value):
                    continue
                text_color = "white" if value > 0.6 else _INK
                ax.text(
                    ei, ti, f"{value:.2f}", ha="center", va="center", color=text_color,
                    fontsize=8, fontweight="bold" if ti == ei else "normal",
                )
                if ti == ei:
                    # Outlines the diagonal (recall) cell so it reads as "the true-property
                    # cell" at a glance, distinct from the leakage cells around it -- not a
                    # good/bad judgement, so plain ink, not the reserved status red.
                    ax.add_patch(plt.Rectangle((ei - 0.5, ti - 0.5), 1, 1, fill=False, edgecolor=_INK, linewidth=2))

    for ax in axes[n_metrics:]:
        ax.axis("off")

    if im is not None:
        fig.colorbar(im, ax=list(axes[:n_metrics]), shrink=0.6, label="Fired rate", pad=0.02)
    fig.suptitle(
        "Attribution matrix: fired rate by true property vs. evaluated threshold" + title_suffix,
        color=_INK,
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.savefig(out_path, dpi=160, facecolor=_SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_attribution_rates(rows, metrics: list[str], properties: list[str], out_path: Path, title_suffix: str = "") -> None:
    """Plot target recall, mean off-target response, and exact attribution.
    Exact attribution counts target-only responses among detected targets, not all pairs.
    These rates use different denominators.
    """
    n_metrics = len(metrics)
    n_cols = 2
    n_rows = (n_metrics + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.4 * n_cols, 4.0 * n_rows), facecolor=_SURFACE)
    axes = axes.flatten() if n_metrics > 1 else [axes]

    by_key = {(row.metric_name, row.property): row for row in rows}
    x = range(len(properties))
    bar_width = 0.25

    def _nan_to_zero(value: float) -> float:
        return 0.0 if value != value else value  # NaN != NaN

    for i, metric_name in enumerate(metrics):
        ax = axes[i]
        _style_axes(ax)
        recall = [_nan_to_zero(by_key[(metric_name, p)].detect_recall) if (metric_name, p) in by_key else 0.0 for p in properties]
        fpr = [_nan_to_zero(by_key[(metric_name, p)].offdiagonal_fpr) if (metric_name, p) in by_key else 0.0 for p in properties]
        exact = [_nan_to_zero(by_key[(metric_name, p)].exact_attribution_rate) if (metric_name, p) in by_key else 0.0 for p in properties]

        ax.bar([xi - bar_width for xi in x], recall, width=bar_width, color=_BLUE, label="Own-property recall", zorder=2)
        ax.bar(list(x), fpr, width=bar_width, color=_ORANGE, label="Cross-property false-positive rate", zorder=2)
        ax.bar([xi + bar_width for xi in x], exact, width=bar_width, color=_AQUA, label="Exact attribution rate", zorder=2)

        ax.set_title(metric_name, color=_INK, fontsize=11, fontweight="bold", loc="left")
        ax.set_ylim(0, 1.05)
        ax.set_xticks(list(x))
        ax.set_xticklabels(properties, rotation=30, ha="right", color=_INK)

    for ax in axes[n_metrics:]:
        ax.axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle(
        "Attribution: own-property recall vs. cross-property leakage" + title_suffix,
        color=_INK,
        fontsize=13,
        fontweight="bold",
        y=1.12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=160, facecolor=_SURFACE, bbox_inches="tight")
    plt.close(fig)


def write_report_table(confusion_rows, gaps, out_path: Path) -> None:
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "property",
                "metric",
                "precision",
                "recall",
                "f1",
                "small_region_recall",
                "recall_gap",
            ]
        )
        gap_by_key = {(g.property.value, g.metric_name): g for g in gaps}
        for row in confusion_rows:
            key = (row.property.value, row.metric_name)
            gap = gap_by_key.get(key)
            writer.writerow(
                [
                    row.property.value,
                    row.metric_name,
                    f"{row.counts.precision:.4f}",
                    f"{row.counts.recall:.4f}",
                    f"{row.counts.f1:.4f}",
                    f"{gap.small_region_recall:.4f}" if gap else "",
                    f"{gap.gap:+.4f}" if gap else "",
                ]
            )


def _compute_reverse_recovery_rate(pairs) -> dict[str, float]:
    reverse_pairs = [p for p in pairs if p.kind == PairKind.REVERSE]
    recovered: Counter[str] = Counter()
    drifted: Counter[str] = Counter()
    for pair in reverse_pairs:
        result = pair.checker_results.get(pair.property)
        if result is None:
            continue
        if result.changed:
            drifted[pair.property.value] += 1
        else:
            recovered[pair.property.value] += 1

    rates = {}
    for prop in sorted(set(recovered) | set(drifted)):
        n = recovered[prop] + drifted[prop]
        if n:
            rates[prop] = recovered[prop] / n
    return rates


def _label_at_percentile(scored_pairs, higher_score_means_more_similar, percentile):
    thresholds = calibrate_thresholds(scored_pairs, higher_score_means_more_similar, percentile=percentile)
    labeled_pairs = []
    small_region_labeled_pairs = []
    for scored_pair in scored_pairs:
        try:
            threshold = resolve_threshold(scored_pair.metric_name, scored_pair.property.value, thresholds)
        except KeyError:
            continue
        labeled_pair = LabeledPair(
            property=scored_pair.property,
            metric_name=scored_pair.metric_name,
            metric_label=binarize_score(
                scored_pair.raw_score, threshold, higher_score_means_more_similar[scored_pair.metric_name]
            ),
            ground_truth_label=scored_pair.ground_truth_label,
        )
        labeled_pairs.append(labeled_pair)
        if scored_pair.is_small_region:
            small_region_labeled_pairs.append(labeled_pair)
    return labeled_pairs, small_region_labeled_pairs


def _compute_sensitivity_gaps(
    scored_pairs, percentiles: list[float]
) -> dict[str, dict[str, dict[float, float]]]:
    higher_score_means_more_similar = _metric_directions()
    gap_by_property_metric_percentile: dict[str, dict[str, dict[float, float]]] = {}
    for percentile in percentiles:
        labeled_pairs, small_region_labeled_pairs = _label_at_percentile(
            scored_pairs, higher_score_means_more_similar, percentile
        )
        main_confusion = compute_confusion_by_property_and_metric(labeled_pairs)
        small_confusion = compute_confusion_by_property_and_metric(small_region_labeled_pairs)
        for (prop, metric_name), main_counts in main_confusion.items():
            small_counts = small_confusion.get((prop, metric_name))
            if small_counts is None:
                continue
            gap_by_property_metric_percentile.setdefault(prop.value, {}).setdefault(metric_name, {})[
                percentile
            ] = (main_counts.recall - small_counts.recall)
    # Drop any (property, metric) that isn't present at every percentile in
    # the sweep, e.g. viewpoint's empty small-region subset -- a partial
    # line would mislead more than an absent one.
    for metrics in gap_by_property_metric_percentile.values():
        for metric_name in list(metrics):
            if set(metrics[metric_name]) != set(percentiles):
                del metrics[metric_name]
    return {prop: metrics for prop, metrics in gap_by_property_metric_percentile.items() if metrics}


def _split_in_half(items: list) -> tuple[list, list]:
    """First half, second half, first half getting the extra item on an odd
    count -- used to split a figure's subplots/rows across two separate PNGs
    once there'd otherwise be too many to stay readable in one image."""
    midpoint = (len(items) + 1) // 2
    return items[:midpoint], items[midpoint:]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    config = _load_config(Path(args.config))
    with open(config["output"]["labeled_pairs_path"], "rb") as f:
        labeled_pairs = pickle.load(f)
    with open(config["output"]["small_region_labeled_pairs_path"], "rb") as f:
        small_region_labeled_pairs = pickle.load(f)

    main_confusion = compute_confusion_by_property_and_metric(labeled_pairs)
    small_region_confusion = compute_confusion_by_property_and_metric(small_region_labeled_pairs)
    confusion_rows = build_confusion_report(main_confusion)
    gaps = compare_small_region_recall_gap(main_confusion, small_region_confusion)

    properties = sorted({row.property.value for row in confusion_rows})
    metrics_present = {row.metric_name for row in confusion_rows}
    metrics = [m for m in _METRIC_ORDER if m in metrics_present]
    metrics += sorted(metrics_present - set(metrics))  # any metric not in the known order, appended

    out_dir = Path(config["build_dir"]) / "outputs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Split across two PNGs each, not one: with up to 9 metrics or 5
    # properties x up to 9 metrics worth of rows, a single image either
    # shrank every subplot or grew every row-label font past comfortable
    # reading size. Halving the metric/property count per image undoes that.
    metrics_1, metrics_2 = _split_in_half(metrics)
    plot_precision_recall_f1(
        main_confusion, properties, metrics_1, out_dir / "precision_recall_f1_1.png", title_suffix=" (1 of 2)"
    )
    plot_precision_recall_f1(
        main_confusion, properties, metrics_2, out_dir / "precision_recall_f1_2.png", title_suffix=" (2 of 2)"
    )

    gap_properties = sorted({g.property.value for g in gaps})
    gap_properties_1, gap_properties_2 = _split_in_half(gap_properties)
    gaps_1 = [g for g in gaps if g.property.value in gap_properties_1]
    gaps_2 = [g for g in gaps if g.property.value in gap_properties_2]
    if gaps_1:
        plot_small_region_recall_gap(gaps_1, out_dir / "small_region_recall_gap_1.png", title_suffix=" (1 of 2)")
    if gaps_2:
        plot_small_region_recall_gap(gaps_2, out_dir / "small_region_recall_gap_2.png", title_suffix=" (2 of 2)")

    write_report_table(confusion_rows, gaps, out_dir / "report_table.csv")

    with open(config["output"]["pairs_path"], "rb") as f:
        pairs = pickle.load(f)
    recovery_by_property = _compute_reverse_recovery_rate(pairs)
    if recovery_by_property:
        plot_reverse_recovery_rate(recovery_by_property, out_dir / "reverse_recovery_rate.png")

    reverse_report_path = out_dir.parent / "reverse_only_metrics.csv"
    if reverse_report_path.exists():
        with open(reverse_report_path, newline="") as f:
            reverse_rows = list(csv.DictReader(f))
        if reverse_rows:
            reverse_metrics_present = {row["metric"] for row in reverse_rows}
            reverse_metrics = [m for m in _METRIC_ORDER if m in reverse_metrics_present]
            reverse_metrics += sorted(reverse_metrics_present - set(reverse_metrics))
            reverse_properties = sorted({row["property"] for row in reverse_rows})
            for part, metric_group in enumerate(_split_in_half(reverse_metrics), start=1):
                if metric_group:
                    plot_reverse_only_metrics(
                        reverse_rows, metric_group, reverse_properties,
                        out_dir / f"reverse_only_precision_recall_f1_{part}.png",
                        title_suffix=f" ({part} of 2)",
                    )

    with open(config["output"]["scored_pairs_path"], "rb") as f:
        scored_pairs = pickle.load(f)
    percentiles = [1.0, 2.0, 5.0, 10.0, 20.0]
    sensitivity_gaps = _compute_sensitivity_gaps(scored_pairs, percentiles)
    if sensitivity_gaps:
        plot_threshold_sensitivity_gap(sensitivity_gaps, percentiles, out_dir / "threshold_sensitivity_gap.png")

    attribution_report_path = out_dir.parent / "detection_and_attribution_report.csv"
    attribution_matrix_path = out_dir.parent / "attribution_matrix.csv"
    if attribution_report_path.exists() and attribution_matrix_path.exists():
        cells = {}
        with open(attribution_matrix_path, newline="") as f:
            for row in csv.DictReader(f):
                total = int(row["n_pairs"])
                cells.setdefault(row["metric"], {}).setdefault(row["true_property"], {})[
                    row["evaluated_property"]
                ] = {"total": total, "fired": float(row["fired_rate"]) * total}
        with open(attribution_report_path, newline="") as f:
            attribution_rows = [
                AttributionReportRow(
                    metric_name=row["metric"], property=row["property"],
                    detect_precision=float(row["detect_precision"]), detect_recall=float(row["detect_recall"]),
                    detect_f1=float(row["detect_f1"]), offdiagonal_fpr=float(row["attribution_offdiagonal_fpr"]),
                    exact_attribution_rate=float(row["attribution_exact_rate"]), n_pairs=int(row["n_pairs"]),
                )
                for row in csv.DictReader(f)
            ]
        if attribution_rows:
            attribution_metrics_present = sorted(cells)
            attribution_metrics = [m for m in _METRIC_ORDER if m in attribution_metrics_present]
            attribution_metrics += sorted(set(attribution_metrics_present) - set(attribution_metrics))
            attribution_properties = sorted({row.property for row in attribution_rows})

            am_1, am_2 = _split_in_half(attribution_metrics)
            plot_attribution_heatmap(cells, am_1, out_dir / "attribution_heatmap_1.png", title_suffix=" (1 of 2)")
            plot_attribution_heatmap(cells, am_2, out_dir / "attribution_heatmap_2.png", title_suffix=" (2 of 2)")
            plot_attribution_rates(
                attribution_rows, am_1, attribution_properties, out_dir / "attribution_rates_1.png",
                title_suffix=" (1 of 2)",
            )
            plot_attribution_rates(
                attribution_rows, am_2, attribution_properties, out_dir / "attribution_rates_2.png",
                title_suffix=" (2 of 2)",
            )

    print(f"Wrote figures and table to {out_dir}")


if __name__ == "__main__":
    main()
