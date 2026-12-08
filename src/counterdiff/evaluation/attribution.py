"""Apply each metric's score to all five property thresholds on complete sibling pairs.
Count target detections, other-property responses, and target-only responses.
Leave out reverse pairs because they do not have checker results for all properties.
"""

from __future__ import annotations

import pickle
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from counterdiff.evaluation.binarize import binarize_score, resolve_threshold
from counterdiff.types import ConfusionCounts, PairKind, Property

Cells = dict[str, dict[str, dict[str, dict[str, int]]]]
PerPairPatterns = dict[str, dict[str, list[bool]]]


@dataclass
class _ScoringRun:
    num_pairs: int
    num_metrics: int
    rows: list[tuple[str, tuple[str, ...]]] = field(default_factory=list)
    failures: list[tuple[str, str]] = field(default_factory=list)
    scores_path: Path | None = None
    num_scores: int | None = None


def _read_scoring_runs(log_paths: list[Path]) -> list[_ScoringRun]:
    """Read full scoring logs or grep -H output.
    Keep each run's pair boundaries so scores can be matched to the right pairs.
    """
    runs: dict[str, _ScoringRun] = {}
    for path in log_paths:
        with open(path) as f:
            for line in f:
                prefix = re.match(r"^(.*\.log):(?:\d+:)?", line)
                key = prefix.group(1) if prefix else str(path)
                start = re.search(r"\[INFO\] Scoring (\d+) pairs against (\d+) metrics", line)
                failure = re.search(r"\[ERROR\] metric=(\S+) FAILED on row=([^,\s]+)", line)
                progress = re.search(r"\[INFO\] scored (\d+)/(\d+) pairs \(row=([^)]*)\)", line)
                end = re.search(r"\[INFO\] Wrote (\d+) scored \(pair, metric\) results to (.+)", line)
                if start:
                    if key in runs:
                        raise ValueError(f"{key}: duplicate scoring-run header")
                    runs[key] = _ScoringRun(int(start[1]), int(start[2]))
                elif failure or progress or end:
                    if key not in runs:
                        raise ValueError(f"{key}: missing scoring-run header")
                    run = runs[key]
                    if run.scores_path is not None:
                        raise ValueError(f"{key}: scoring events after completion")
                    if failure:
                        run.failures.append((failure[1], failure[2]))
                    elif progress:
                        if int(progress[1]) != len(run.rows) + 1 or int(progress[2]) != run.num_pairs:
                            raise ValueError(f"{key}: missing or out-of-order pair progress")
                        if any(row != progress[3] for _, row in run.failures):
                            raise ValueError(f"{key}: failure row does not match its pair boundary")
                        failed = tuple(metric for metric, _ in run.failures)
                        if len(set(failed)) != len(failed):
                            raise ValueError(f"{key}: duplicate failure for the same pair/metric")
                        run.rows.append((progress[3], failed))
                        run.failures.clear()
                    else:
                        run.num_scores = int(end[1])
                        run.scores_path = Path(end[2].strip())
    if not runs:
        raise ValueError("No scoring runs found in the supplied logs")
    for key, run in runs.items():
        if run.scores_path is None or len(run.rows) != run.num_pairs or run.failures:
            raise ValueError(f"{key}: incomplete scoring log")
        expected = run.num_pairs * run.num_metrics - sum(len(failed) for _, failed in run.rows)
        if expected != run.num_scores:
            raise ValueError(f"{key}: logged failures do not explain the final score count")
    return list(runs.values())


def _pair_key(pair) -> tuple:
    return (
        pair.kind, pair.property, str(pair.source_image), str(pair.before_image),
        str(pair.after_image), pair.instruction, pair.source_row_id,
    )


def _score_key(score) -> tuple:
    return (
        score.property, score.metric_name, float(score.raw_score).hex(),
        score.ground_truth_label, score.is_small_region,
    )


def load_complete_scoring_inputs(
    config: dict, metrics: list[str], score_logs: list[Path], *, pair_kind: PairKind
):
    """Check saved shards against their logs and keep complete pairs of the requested kind.
    Do all filtering in memory.
    Leave the saved pickle files and thresholds unchanged.
    """
    pairs_path = Path(config["output"]["pairs_path"])
    scored_path = Path(config["output"]["scored_pairs_path"])
    with open(pairs_path, "rb") as f:
        pairs = pickle.load(f)
    with open(scored_path, "rb") as f:
        merged_scores = pickle.load(f)
    indices = {_pair_key(pair): i for i, pair in enumerate(pairs)}
    if len(indices) != len(pairs):
        raise ValueError("Duplicate pair identities in pairs.pkl; cannot establish a unique mapping")
    blocks: dict[int, list] = {}
    shard_score_keys = []
    for run in _read_scoring_runs(score_logs):
        if run.num_metrics != len(metrics):
            raise ValueError(f"{run.scores_path}: metric count differs from the current metric list")
        shard_pairs_path = (
            pairs_path if run.scores_path.resolve() == scored_path.resolve()
            else run.scores_path.parent / pairs_path.name
        )
        with open(shard_pairs_path, "rb") as f:
            shard_pairs = pickle.load(f)
        with open(run.scores_path, "rb") as f:
            shard_scores = pickle.load(f)
        if len(shard_pairs) != run.num_pairs or len(shard_scores) != run.num_scores:
            raise ValueError(f"{run.scores_path}: saved artifacts do not match the completed log")
        offset = 0
        for pair, (row, failed) in zip(shard_pairs, run.rows):
            index = indices.get(_pair_key(pair))
            if index is None or index in blocks or pair != pairs[index]:
                raise ValueError(f"{shard_pairs_path}: unknown, changed, or repeated pair")
            if row != str(pair.source_row_id) or not set(failed) <= set(metrics):
                raise ValueError(f"{run.scores_path}: row or metric names do not match the log")
            successful_metrics = [name for name in metrics if name not in failed]
            block = shard_scores[offset : offset + len(successful_metrics)]
            if [score.metric_name for score in block] != successful_metrics:
                raise ValueError(f"{run.scores_path}: score order does not match logged metric failures")
            is_small = (
                pair.changed_region_area_ratio is not None
                and pair.changed_region_area_ratio < config["small_region_threshold"]
            )
            for score in block:
                if (
                    score.property != pair.property
                    or score.ground_truth_label != pair.checker_results[pair.property].changed
                    or score.is_small_region != is_small
                ):
                    raise ValueError(f"{run.scores_path}: score metadata does not match pair row={row}")
            blocks[index] = block
            offset += len(block)
        if offset != len(shard_scores):
            raise ValueError(f"{run.scores_path}: scores remain after reconstructing all pairs")
        shard_score_keys.append([_score_key(score) for score in shard_scores])
    if len(blocks) != len(pairs):
        raise ValueError("The supplied scoring runs do not cover every pair exactly once")

    merged_keys = [_score_key(score) for score in merged_scores]
    if sum(map(len, shard_score_keys)) != len(merged_keys):
        raise ValueError("Shard score totals do not match merged scored_pairs.pkl")
    offset = 0
    # Merging keeps each shard together, rather than restoring the original pair order.
    # Check that order and use each shard's pairs to identify its scores.
    while shard_score_keys:
        candidates = [
            i for i, keys in enumerate(shard_score_keys)
            if merged_keys[offset : offset + len(keys)] == keys
        ]
        if not candidates:
            raise ValueError("Merged scored_pairs.pkl does not match the saved scoring shards")
        keys = shard_score_keys.pop(candidates[0])
        offset += len(keys)

    counts = {
        prop.value: {"available": 0, "excluded": 0, "retained": 0}
        for prop in Property
    }
    clean_pairs, clean_scores = [], []
    for i, pair in enumerate(pairs):
        if pair.kind != pair_kind:
            continue
        count = counts[pair.property.value]
        count["available"] += 1
        if len(blocks[i]) != len(metrics):
            count["excluded"] += 1
            continue
        count["retained"] += 1
        clean_pairs.append(pair)
        clean_scores.extend(blocks[i])
    return clean_pairs, clean_scores, counts


def load_complete_attribution_inputs(config: dict, metrics: list[str], score_logs: list[Path]):
    """Check the saved inputs and keep complete sibling comparisons.
    Return the pairs and scores needed for attribution analysis.
    """
    return load_complete_scoring_inputs(config, metrics, score_logs, pair_kind=PairKind.SIBLING)


def reconstruct_scores_per_pair(pairs, scored_pairs, num_metrics: int) -> list[dict[str, float]]:
    """Group scores by pair and check that their details match.
    First use load_complete_scoring_inputs for the needed pair kind to establish order.
    Matching lengths alone cannot prove the order after merging shards.
    """
    expected = len(pairs) * num_metrics
    if len(scored_pairs) != expected:
        raise ValueError(
            f"scored_pairs has {len(scored_pairs)} entries but {len(pairs)} pairs x {num_metrics} "
            f"metrics = {expected} were expected. This means at least one metric failed on at least "
            "one pair during run-metrics. Use attribution-analysis --score-logs "
            "<complete-scoring-logs-or-grep-map> to exclude incomplete pairs safely."
        )
    scores_by_pair = []
    idx = 0
    for pair in pairs:
        block = scored_pairs[idx : idx + num_metrics]
        if len({sp.metric_name for sp in block}) != num_metrics or any(
            sp.property != pair.property
            or sp.ground_truth_label != pair.checker_results[pair.property].changed
            for sp in block
        ):
            raise ValueError("Score block does not match its pair or contains duplicate metrics")
        scores_by_pair.append({sp.metric_name: sp.raw_score for sp in block})
        idx += num_metrics
    return scores_by_pair


def build_attribution_matrix(
    pairs, scored_pairs, thresholds, higher_score_means_more_similar: dict[str, bool]
) -> tuple[Cells, PerPairPatterns]:
    """Return response counts by metric, target property, and tested property.
    Also return target-only flags for pairs where the target was detected.
    Skip missing thresholds rather than treating them as no change.
    """
    metrics = sorted(higher_score_means_more_similar)
    if {sp.metric_name for sp in scored_pairs} - set(metrics):
        raise ValueError("Scored pairs contain metrics not present in the metric directions")
    num_metrics = len(metrics)
    scores_by_pair = reconstruct_scores_per_pair(pairs, scored_pairs, num_metrics)
    properties = list(Property)

    cells: Cells = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: {"fired": 0, "total": 0})))
    per_pair_patterns: PerPairPatterns = defaultdict(lambda: defaultdict(list))

    for pair, scores in zip(pairs, scores_by_pair):
        if pair.kind != PairKind.SIBLING:
            continue
        true_prop = pair.property
        for metric_name in metrics:
            raw_score = scores.get(metric_name)
            if raw_score is None:
                continue
            fired_by_property: dict[Property, bool] = {}
            any_missing_threshold = False
            for eval_prop in properties:
                if eval_prop not in pair.checker_results:
                    continue  # Skip a property if its checker result is missing.
                try:
                    threshold = resolve_threshold(metric_name, eval_prop.value, thresholds)
                except KeyError:
                    any_missing_threshold = True
                    continue
                decision = binarize_score(raw_score, threshold, higher_score_means_more_similar[metric_name])
                cell = cells[metric_name][true_prop.value][eval_prop.value]
                cell["total"] += 1
                if decision:
                    cell["fired"] += 1
                fired_by_property[eval_prop] = decision

            if not any_missing_threshold and fired_by_property.get(true_prop, False):
                exact_match = fired_by_property[true_prop] and not any(
                    fired for prop, fired in fired_by_property.items() if prop != true_prop
                )
                per_pair_patterns[metric_name][true_prop.value].append(exact_match)

    return cells, per_pair_patterns


def compute_detection_confusion(cells: Cells) -> dict[tuple[str, str], ConfusionCounts]:
    """Turn the sibling response counts into detection counts for each metric and property.
    Use the target-property cells for hits and misses.
    Use the other-property cells for false alarms and correct no-change decisions.
    """
    result: dict[tuple[str, str], ConfusionCounts] = {}
    for metric_name, by_true_property in cells.items():
        eval_properties = sorted({eval_prop for evals in by_true_property.values() for eval_prop in evals})
        for eval_prop in eval_properties:
            true_positive = false_negative = false_positive = true_negative = 0
            for true_prop, evals in by_true_property.items():
                cell = evals.get(eval_prop)
                if cell is None or cell["total"] == 0:
                    continue
                fired, total = cell["fired"], cell["total"]
                if true_prop == eval_prop:
                    true_positive += fired
                    false_negative += total - fired
                else:
                    false_positive += fired
                    true_negative += total - fired
            result[(metric_name, eval_prop)] = ConfusionCounts(
                true_positive=true_positive,
                true_negative=true_negative,
                false_positive=false_positive,
                false_negative=false_negative,
            )
    return result


@dataclass(frozen=True)
class AttributionReportRow:
    metric_name: str
    property: str
    detect_precision: float
    detect_recall: float
    detect_f1: float
    offdiagonal_fpr: float
    exact_attribution_rate: float
    n_pairs: int


def build_attribution_report(cells: Cells, per_pair_patterns: PerPairPatterns) -> list[AttributionReportRow]:
    """Report detection and attribution rates for each metric and property.
    Use the same sibling comparisons for both sets of results.
    """
    detection = compute_detection_confusion(cells)
    rows = []
    for metric_name in sorted(cells):
        for true_prop in sorted(cells[metric_name]):
            diagonal = cells[metric_name][true_prop].get(true_prop, {"fired": 0, "total": 0})
            n_pairs = diagonal["total"]

            counts = detection.get((metric_name, true_prop))
            precision = counts.precision if counts else float("nan")
            recall = counts.recall if counts else float("nan")
            f1 = counts.f1 if counts else float("nan")

            off_diagonal_rates = [
                cell["fired"] / cell["total"]
                for eval_prop, cell in cells[metric_name][true_prop].items()
                if eval_prop != true_prop and cell["total"] > 0
            ]
            mean_off_diagonal_fpr = (
                sum(off_diagonal_rates) / len(off_diagonal_rates) if off_diagonal_rates else float("nan")
            )

            patterns = per_pair_patterns[metric_name].get(true_prop, [])
            exact_attribution_rate = sum(patterns) / len(patterns) if patterns else float("nan")

            rows.append(
                AttributionReportRow(
                    metric_name=metric_name,
                    property=true_prop,
                    detect_precision=precision,
                    detect_recall=recall,
                    detect_f1=f1,
                    offdiagonal_fpr=mean_off_diagonal_fpr,
                    exact_attribution_rate=exact_attribution_rate,
                    n_pairs=n_pairs,
                )
            )
    return rows
