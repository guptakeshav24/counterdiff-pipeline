"""Run the pipeline: filter data, build pairs, and calculate metric scores.
Then set thresholds, label pairs as changed or preserved, and report results.
"""

from __future__ import annotations

import argparse
import logging
import os
import pickle
import time
from pathlib import Path

import yaml

from counterdiff.types import PairKind, Property

logger = logging.getLogger("counterdiff")


def _configure_logging(command_name: str, build_dir: str) -> None:
    """Write logs to the console and to the configured build_dir/logs folder.
    Keep a file so progress can be checked after the terminal closes.
    Include the time and process ID so parallel runs do not overwrite each other's logs.
    """
    log_dir = Path(build_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{command_name}_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.log"

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(formatter)

    logger.handlers = [console_handler, file_handler]
    logger.propagate = False  # Avoid duplicate messages from existing log handlers.
    logger.info(f"Logging to {log_path}")


def _substitute_model_placeholder(value, model: str):
    # Replace matching text in every nested config value.
    # This handles all paths, not just a fixed list of keys.
    if isinstance(value, str):
        return value.replace("{model}", model)
    if isinstance(value, dict):
        return {key: _substitute_model_placeholder(v, model) for key, v in value.items()}
    if isinstance(value, list):
        return [_substitute_model_placeholder(v, model) for v in value]
    return value


def _load_config(config_path: Path) -> dict:
    with open(config_path) as f:
        config = yaml.safe_load(f)
    # Replace "{model}" in paths with the chosen model name.
    # Switching models then keeps each model's outputs in its own folder.
    return _substitute_model_placeholder(config, config["editing_model"]["model"])


def _metric_classes() -> list[type]:
    from counterdiff.metrics.detector import DetectorGroundedMetric, SegmentationConsistencyMetric
    from counterdiff.metrics.embedding import CLIPSimilarityMetric, DINOSimilarityMetric
    from counterdiff.metrics.pixel import LPIPSMetric, SSIMMetric
    from counterdiff.metrics.structure import SAMScoreMetric
    from counterdiff.metrics.vlm_judge import VLMJudgeMetric, VLMQAJudgeMetric

    return [
        SSIMMetric,
        LPIPSMetric,
        CLIPSimilarityMetric,
        DINOSimilarityMetric,
        SAMScoreMetric,
        DetectorGroundedMetric,
        SegmentationConsistencyMetric,
        VLMJudgeMetric,
        VLMQAJudgeMetric,
    ]


def _metric_directions() -> dict[str, bool]:
    # Read the score direction from each metric class.
    # There is no need to load model weights just to get this setting.
    return {cls.name: cls.higher_score_means_more_similar for cls in _metric_classes()}


def _build_checkers() -> dict[Property, "Checker"]:
    from counterdiff.checkers.action_checker import ActionChecker
    from counterdiff.checkers.existence_checker import ExistenceChecker
    from counterdiff.checkers.location_checker import LocationChecker
    from counterdiff.checkers.replacement_checker import ReplacementChecker
    from counterdiff.checkers.viewpoint_checker import ViewpointChecker

    return {
        Property.EXISTENCE: ExistenceChecker(),
        Property.REPLACEMENT: ReplacementChecker(),
        Property.LOCATION: LocationChecker(),
        Property.VIEWPOINT: ViewpointChecker(),
        Property.ACTION: ActionChecker(),
    }


def _build_editing_model(config: dict) -> "EditingModel":
    model = config["editing_model"]["model"]
    output_dir = Path(config["editing_model"]["output_dir"])

    if model == "instruct_pix2pix":
        from counterdiff.editing_model.instruct_pix2pix import InstructPix2PixEditingModel

        return InstructPix2PixEditingModel(output_dir=output_dir)

    if model in ("qwen_image_edit_2509", "qwen_image_edit_2511"):
        from counterdiff.editing_model.qwen_image_edit import QWEN_2509, QWEN_2511, QwenImageEditModel

        model_name = QWEN_2509 if model == "qwen_image_edit_2509" else QWEN_2511
        return QwenImageEditModel(output_dir=output_dir, model_name=model_name)

    raise ValueError(
        f"Unknown editing_model.model: {model!r} "
        "(expected instruct_pix2pix, qwen_image_edit_2509, or qwen_image_edit_2511)"
    )


def cmd_filter_data(args: argparse.Namespace) -> None:
    from counterdiff.data.compbench_loader import load_compbench_train_split, rows_by_property

    config = _load_config(Path(args.config))
    _configure_logging("filter-data", config["build_dir"])
    logger.info(f"Reading {config['dataset']['table_path']}")
    rows = load_compbench_train_split(
        table_path=Path(config["dataset"]["table_path"]),
        image_root=Path(config["dataset"]["image_root"]),
    )
    output_path = Path(config["output"]["filtered_rows_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(rows, f)

    logger.info(f"Loaded {len(rows)} rows with a mapped property and a mask.")
    for prop, prop_rows in sorted(rows_by_property(rows).items()):
        logger.info(f"  {prop}: {len(prop_rows)}")
    logger.info(f"Wrote filtered rows to {output_path}")


def cmd_build_pairs(args: argparse.Namespace) -> None:
    from collections import Counter

    from counterdiff.pair_construction.reverse import build_reverse_pair, is_reversible
    from counterdiff.pair_construction.sibling import build_sibling_pair, group_rows_by_source_image
    from counterdiff.types import Property

    config = _load_config(Path(args.config))
    _configure_logging("build-pairs", config["build_dir"])
    with open(config["output"]["filtered_rows_path"], "rb") as f:
        rows = pickle.load(f)

    checkers = _build_checkers()
    editing_model = _build_editing_model(config)

    output_path = Path(config["output"]["pairs_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Build the progress filename from the output path.
    # Existing shard configs can then resume without adding another setting.
    progress_path = output_path.with_name(output_path.stem + "_progress.pkl")

    if output_path.exists():
        with open(output_path, "rb") as f:
            verified_pairs = pickle.load(f)
    else:
        verified_pairs = []

    if progress_path.exists():
        # A missing pair may mean the row failed or was never tried.
        # Track attempted rows separately so resuming does not repeat failed attempts.
        with open(progress_path, "rb") as f:
            progress = pickle.load(f)
        processed_sibling_row_ids: set[str] = progress["processed_sibling_row_ids"]
        processed_reverse_row_ids: set[str] = progress["processed_reverse_row_ids"]
        discard_reasons: Counter[str] = progress["discard_reasons"]
        logger.info(
            f"Resuming from {progress_path}: {len(processed_sibling_row_ids)} sibling row(s) and "
            f"{len(processed_reverse_row_ids)} reverse row(s) already processed, "
            f"{len(verified_pairs)} verified pair(s) already on disk"
        )
    else:
        processed_sibling_row_ids = set()
        processed_reverse_row_ids = set()
        discard_reasons = Counter()

    def checkpoint() -> None:
        # Save progress after each row.
        # A crash should not lose all the edits already completed.
        with open(output_path, "wb") as f:
            pickle.dump(verified_pairs, f)
        with open(progress_path, "wb") as f:
            pickle.dump(
                {
                    "processed_sibling_row_ids": processed_sibling_row_ids,
                    "processed_reverse_row_ids": processed_reverse_row_ids,
                    "discard_reasons": discard_reasons,
                },
                f,
            )

    # Save existing pairs when resuming, or an empty list for a fresh run.
    # Even a shard with no work needs an output file for the merge step.
    checkpoint()

    sibling_attempts = [
        (row, [p for p in Property if p not in {r.property for r in source_rows}])
        for source_rows in group_rows_by_source_image(rows).values()
        for row in source_rows
    ]
    sibling_attempts = [(row, others[0]) for row, others in sibling_attempts if others]
    sibling_attempts = [(row, prop) for row, prop in sibling_attempts if row.row_id not in processed_sibling_row_ids]
    logger.info(f"Building {len(sibling_attempts)} sibling attempts and checking {len(rows)} rows for reverse pairs")

    for i, (row, target_property) in enumerate(sibling_attempts, start=1):
        try:
            result = build_sibling_pair(row, target_property, editing_model, checkers)
            verified_pairs.extend(result.verified_pairs)
            discard_reasons.update(result.discard_reasons)
            discard_note = f", discarded: {dict(result.discard_reasons)}" if result.discard_reasons else ""
            logger.info(
                f"sibling {i}/{len(sibling_attempts)} row={row.row_id} target={target_property.value} "
                f"-> {len(result.verified_pairs)} verified pair(s){discard_note} "
                f"[{len(verified_pairs)} total so far]"
            )
        except Exception:
            logger.exception(f"sibling {i}/{len(sibling_attempts)} row={row.row_id} FAILED, skipping this row")
            discard_reasons[f"edit_a:error:{row.row_id}"] += 1
        processed_sibling_row_ids.add(row.row_id)
        if i % 10 == 0 or i == len(sibling_attempts):
            logger.info(f"  discard_reasons so far: {dict(discard_reasons)}")
        checkpoint()

    reversible_rows = [row for row in rows if is_reversible(row)]
    reversible_rows = [row for row in reversible_rows if row.row_id not in processed_reverse_row_ids]
    for i, row in enumerate(reversible_rows, start=1):
        try:
            reverse_result = build_reverse_pair(row, editing_model, {p.value: c for p, c in checkers.items()})
            verified_pairs.append(reverse_result.pair)
            logger.info(
                f"reverse {i}/{len(reversible_rows)} row={row.row_id} "
                f"-> {'recovered' if reverse_result.recovered else 'drifted'} "
                f"[{len(verified_pairs)} total so far]"
            )
        except Exception:
            logger.exception(f"reverse {i}/{len(reversible_rows)} row={row.row_id} FAILED, skipping this row")
            discard_reasons[f"reverse:error:{row.row_id}"] += 1
        processed_reverse_row_ids.add(row.row_id)
        if i % 10 == 0 or i == len(reversible_rows):
            logger.info(f"  discard_reasons so far: {dict(discard_reasons)}")
        checkpoint()

    logger.info(f"Wrote {len(verified_pairs)} verified pairs to {output_path}")
    logger.info(f"Discard reasons: {dict(discard_reasons)}")


def cmd_run_metrics(args: argparse.Namespace) -> None:
    """Calculate and save each metric's raw score for every pair.
    Set thresholds and assign changed or preserved labels in later steps.
    """
    from counterdiff.evaluation.calibration import ScoredPair
    from counterdiff.pair_construction.small_region_subset import split_by_region_size

    config = _load_config(Path(args.config))
    _configure_logging("run-metrics", config["build_dir"])
    with open(config["output"]["pairs_path"], "rb") as f:
        pairs = pickle.load(f)

    metrics = [cls() for cls in _metric_classes()]
    logger.info(f"Scoring {len(pairs)} pairs against {len(metrics)} metrics")

    scored_pairs_path = Path(config["output"]["scored_pairs_path"])
    scored_pairs_path.parent.mkdir(parents=True, exist_ok=True)

    # Find the small-region pairs once before scoring.
    # Their group depends on region size.
    small_region_pairs, _ = split_by_region_size(pairs, config["small_region_threshold"])
    small_region_ids = {id(pair) for pair in small_region_pairs}

    def checkpoint(scored: list[ScoredPair]) -> None:
        # Save scores during the run, not just at the end.
        # A crash then leaves the results saved at the last checkpoint.
        with open(scored_pairs_path, "wb") as f:
            pickle.dump(scored, f)

    def score_pair(pair) -> list[ScoredPair]:
        ground_truth = pair.checker_results[pair.property].changed
        is_small_region = id(pair) in small_region_ids
        scored = []
        for metric in metrics:
            try:
                raw_score = metric.score(pair.before_image, pair.after_image, instruction=pair.instruction)
            except Exception:
                logger.exception(
                    f"metric={metric.name} FAILED on row={pair.source_row_id}, skipping this metric for this pair"
                )
                continue
            scored.append(
                ScoredPair(
                    property=pair.property,
                    metric_name=metric.name,
                    raw_score=raw_score,
                    ground_truth_label=ground_truth,
                    is_small_region=is_small_region,
                )
            )
        return scored

    scored_pairs: list[ScoredPair] = []
    # Create the output file before scoring starts.
    # Leave a valid file even if there are no pairs or scoring stops early.
    checkpoint(scored_pairs)
    for i, pair in enumerate(pairs, start=1):
        scored_pairs.extend(score_pair(pair))
        logger.info(f"scored {i}/{len(pairs)} pairs (row={pair.source_row_id})")
        if i % 10 == 0 or i == len(pairs):
            checkpoint(scored_pairs)

    logger.info(f"Wrote {len(scored_pairs)} scored (pair, metric) results to {scored_pairs_path}")


def cmd_calibrate_thresholds(args: argparse.Namespace) -> None:
    """Set each metric's threshold using scores from checker-confirmed preserved pairs.
    Use the configured percentile rather than a fixed cutoff.
    """
    from counterdiff.evaluation.calibration import calibrate_thresholds

    config = _load_config(Path(args.config))
    _configure_logging("calibrate-thresholds", config["build_dir"])
    with open(config["output"]["scored_pairs_path"], "rb") as f:
        scored_pairs = pickle.load(f)

    percentile = config["threshold_calibration_percentile"]
    thresholds = calibrate_thresholds(scored_pairs, _metric_directions(), percentile=percentile)

    output_path = Path(config["output"]["calibrated_thresholds_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        yaml.safe_dump(thresholds, f)

    for metric_name, by_property in sorted(thresholds.items()):
        for property_value, threshold in sorted(by_property.items()):
            logger.info(f"{metric_name:22s} {property_value:12s} threshold={threshold:.4f}")
    logger.info(f"Wrote calibrated thresholds to {output_path}")


def cmd_binarize(args: argparse.Namespace) -> None:
    """Turn raw scores into changed or preserved labels using the saved thresholds.
    A property may have no threshold if no reverse pairs were preserved.
    Skip those scores and record the missing counts for the report.
    """
    from collections import Counter

    from counterdiff.evaluation.binarize import binarize_score, resolve_threshold
    from counterdiff.evaluation.confusion import LabeledPair

    config = _load_config(Path(args.config))
    _configure_logging("binarize", config["build_dir"])
    with open(config["output"]["scored_pairs_path"], "rb") as f:
        scored_pairs = pickle.load(f)
    with open(config["output"]["calibrated_thresholds_path"]) as f:
        thresholds = yaml.safe_load(f)

    higher_score_means_more_similar = _metric_directions()

    labeled_pairs = []
    small_region_labeled_pairs = []
    skipped: Counter[tuple[str, str]] = Counter()
    for scored_pair in scored_pairs:
        try:
            threshold = resolve_threshold(scored_pair.metric_name, scored_pair.property.value, thresholds)
        except KeyError:
            skipped[(scored_pair.metric_name, scored_pair.property.value)] += 1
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

    labeled_pairs_path = Path(config["output"]["labeled_pairs_path"])
    labeled_pairs_path.parent.mkdir(parents=True, exist_ok=True)
    with open(labeled_pairs_path, "wb") as f:
        pickle.dump(labeled_pairs, f)

    small_region_output_path = Path(config["output"]["small_region_labeled_pairs_path"])
    small_region_output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(small_region_output_path, "wb") as f:
        pickle.dump(small_region_labeled_pairs, f)

    skips_path = Path(config["output"]["binarize_skips_path"])
    skips_path.parent.mkdir(parents=True, exist_ok=True)
    with open(skips_path, "w") as f:
        yaml.safe_dump({f"{metric}/{prop}": count for (metric, prop), count in skipped.items()}, f)

    logger.info(f"Wrote {len(labeled_pairs)} labeled pairs to {labeled_pairs_path}")
    logger.info(f"Wrote {len(small_region_labeled_pairs)} small-region labeled pairs to {small_region_output_path}")
    if skipped:
        for (metric, prop), count in sorted(skipped.items()):
            logger.warning(f"Skipped {count} scored pair(s) for {metric}/{prop}: no calibrated threshold")
    logger.info(f"Wrote skip counts to {skips_path}")


def cmd_report(args: argparse.Namespace) -> None:
    from counterdiff.evaluation.confusion import compute_confusion_by_property_and_metric
    from counterdiff.evaluation.report import build_confusion_report, compare_small_region_recall_gap

    config = _load_config(Path(args.config))
    _configure_logging("report", config["build_dir"])
    with open(config["output"]["labeled_pairs_path"], "rb") as f:
        labeled_pairs = pickle.load(f)
    with open(config["output"]["small_region_labeled_pairs_path"], "rb") as f:
        small_region_labeled_pairs = pickle.load(f)

    skips_path = Path(config["output"]["binarize_skips_path"])
    skipped: dict[str, int] = {}
    if skips_path.exists():
        with open(skips_path) as f:
            skipped = yaml.safe_load(f) or {}

    main_confusion = compute_confusion_by_property_and_metric(labeled_pairs)
    small_region_confusion = compute_confusion_by_property_and_metric(small_region_labeled_pairs)

    for row in build_confusion_report(main_confusion):
        print(
            f"{row.property.value:12s} {row.metric_name:18s} "
            f"P={row.counts.precision:.3f} R={row.counts.recall:.3f} F1={row.counts.f1:.3f}"
        )

    if skipped:
        print(
            "\nMissing from the table above -- no calibrated threshold existed "
            "(zero reverse pairs recovered for that property, see cmd_binarize):"
        )
        for metric_and_property, count in sorted(skipped.items()):
            print(f"  {metric_and_property}: {count} scored pair(s) skipped")

    print("\nSmall-region recall gap (the main result):")
    for gap in compare_small_region_recall_gap(main_confusion, small_region_confusion):
        print(
            f"{gap.property.value:12s} {gap.metric_name:18s} "
            f"main_recall={gap.main_pool_recall:.3f} small_region_recall={gap.small_region_recall:.3f} "
            f"gap={gap.gap:+.3f}"
        )


def cmd_attribution_analysis(args: argparse.Namespace) -> None:
    """Report detection results and responses under other properties' thresholds.
    Use sibling pairs, which have checker results for all five properties.
    Apply the same metric score to each property's threshold.
    """
    import csv

    from counterdiff.evaluation.attribution import (
        build_attribution_matrix,
        build_attribution_report,
        load_complete_attribution_inputs,
    )

    config = _load_config(Path(args.config))
    _configure_logging("attribution-analysis", config["build_dir"])
    higher_score_means_more_similar = _metric_directions()
    pairs, scored_pairs, cohort_counts = load_complete_attribution_inputs(
        config, list(higher_score_means_more_similar), args.score_logs
    )
    with open(config["output"]["calibrated_thresholds_path"]) as f:
        thresholds = yaml.safe_load(f)

    n_sibling = sum(1 for p in pairs if p.kind == PairKind.SIBLING)
    for prop, count in cohort_counts.items():
        logger.info(
            "%s: %d available sibling pairs, %d excluded (metric failures), %d retained",
            prop, count["available"], count["excluded"], count["retained"],
        )
    logger.info(f"{n_sibling} complete sibling pairs retained for all metrics (reverse pairs excluded)")

    cells, per_pair_patterns = build_attribution_matrix(pairs, scored_pairs, thresholds, higher_score_means_more_similar)
    rows = build_attribution_report(cells, per_pair_patterns)

    print(f"{n_sibling} complete sibling pairs retained for all metrics (reverse pairs excluded)\n")
    header = (
        f"{'metric':25s} {'property':12s} {'precision':>9s} {'recall':>8s} {'f1':>8s}"
        f"   |  {'off-diag FPR':>13s} {'exact attrib':>13s} {'n':>5s}"
    )
    print(header)
    print(" " * 56 + "detect" + " " * 8 + "|  attribute")
    for row in rows:
        print(
            f"{row.metric_name:25s} {row.property:12s} {row.detect_precision:9.3f} {row.detect_recall:8.3f} "
            f"{row.detect_f1:8.3f}   |  {row.offdiagonal_fpr:13.3f} {row.exact_attribution_rate:13.3f} {row.n_pairs:5d}"
        )

    out_dir = Path(config["build_dir"]) / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    report_path = out_dir / "detection_and_attribution_report.csv"
    with open(report_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "metric", "property", "detect_precision", "detect_recall", "detect_f1",
                "attribution_offdiagonal_fpr", "attribution_exact_rate", "n_pairs",
                "available_sibling_pairs", "excluded_sibling_pairs", "retained_sibling_pairs",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row.metric_name, row.property, f"{row.detect_precision:.4f}", f"{row.detect_recall:.4f}",
                    f"{row.detect_f1:.4f}", f"{row.offdiagonal_fpr:.4f}", f"{row.exact_attribution_rate:.4f}",
                    row.n_pairs,
                    cohort_counts[row.property]["available"], cohort_counts[row.property]["excluded"],
                    cohort_counts[row.property]["retained"],
                ]
            )

    matrix_path = out_dir / "attribution_matrix.csv"
    with open(matrix_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "true_property", "evaluated_property", "n_pairs", "fired_rate", "is_diagonal"])
        for metric_name in sorted(cells):
            for true_prop in sorted(cells[metric_name]):
                for eval_prop in sorted(cells[metric_name][true_prop]):
                    cell = cells[metric_name][true_prop][eval_prop]
                    rate = cell["fired"] / cell["total"] if cell["total"] else float("nan")
                    writer.writerow(
                        [metric_name, true_prop, eval_prop, cell["total"], f"{rate:.4f}", true_prop == eval_prop]
                    )

    print(f"\nWrote {report_path}  (main report: detect + attribute, per metric/property)")
    print(f"Wrote {matrix_path}  (full property x property detail, every cell)")


def cmd_reverse_only_metrics(args: argparse.Namespace) -> None:
    """Apply saved thresholds to complete reverse comparisons.
    Report how well the metrics detect changes left after the round trip.
    """
    from counterdiff.evaluation.attribution import load_complete_scoring_inputs
    from counterdiff.evaluation.confusion import compute_confusion_by_property_and_metric
    from counterdiff.evaluation.report import build_reverse_only_labeled_pairs, write_reverse_only_report

    config = _load_config(Path(args.config))
    _configure_logging("reverse-only-metrics", config["build_dir"])
    with open(config["output"]["calibrated_thresholds_path"]) as f:
        thresholds = yaml.safe_load(f)

    higher_score_means_more_similar = _metric_directions()
    metrics = list(higher_score_means_more_similar)
    pairs, scored_pairs, counts = load_complete_scoring_inputs(
        config, metrics, args.score_logs, pair_kind=PairKind.REVERSE,
    )
    print("Reverse comparisons (pairs with any failed metric are excluded for all metrics):")
    for prop in Property:
        c = counts[prop.value]
        print(
            f"{prop.value:12s} available={c['available']} "
            f"excluded={c['excluded']} retained={c['retained']}"
        )
    print(
        f"Total: available={sum(c['available'] for c in counts.values())} "
        f"excluded={sum(c['excluded'] for c in counts.values())} retained={len(pairs)}\n"
        "Changed = checker-confirmed residual drift; unchanged = checker-recovered.\n"
        "Existing thresholds are reused; this is not held-out validation.\n"
        "Undefined rates are blank in the CSV and '-' below."
    )

    reverse_labeled_pairs, skipped_no_threshold = build_reverse_only_labeled_pairs(
        pairs, scored_pairs, thresholds, higher_score_means_more_similar
    )
    for (prop, metric), n in sorted(skipped_no_threshold.items(), key=lambda item: (item[0][0].value, item[0][1])):
        print(f"WARNING: {prop.value}/{metric}: {n} comparisons skipped (no calibrated threshold)")

    confusion = compute_confusion_by_property_and_metric(reverse_labeled_pairs)
    out_path = Path(config["build_dir"]) / "outputs" / "reverse_only_metrics.csv"
    write_reverse_only_report(confusion, counts, metrics, thresholds, skipped_no_threshold, out_path)
    print(f"\nWrote {out_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="counterdiff")
    parser.add_argument("--config", default="configs/default.yaml")
    subparsers = parser.add_subparsers(required=True)

    subparsers.add_parser("filter-data").set_defaults(func=cmd_filter_data)
    subparsers.add_parser("build-pairs").set_defaults(func=cmd_build_pairs)
    subparsers.add_parser("run-metrics").set_defaults(func=cmd_run_metrics)
    subparsers.add_parser("calibrate-thresholds").set_defaults(func=cmd_calibrate_thresholds)
    subparsers.add_parser("binarize").set_defaults(func=cmd_binarize)
    subparsers.add_parser("report").set_defaults(func=cmd_report)
    attribution_parser = subparsers.add_parser("attribution-analysis")
    attribution_parser.add_argument(
        "--score-logs", nargs="+", type=Path, required=True,
        help="Complete metric-run logs or grep map; validate shards and exclude pairs with any metric failure",
    )
    attribution_parser.set_defaults(func=cmd_attribution_analysis)
    reverse_parser = subparsers.add_parser("reverse-only-metrics")
    reverse_parser.add_argument(
        "--score-logs", nargs="+", type=Path, required=True,
        help="Complete metric-run logs or grep map; validate shards and exclude pairs with any metric failure",
    )
    reverse_parser.set_defaults(func=cmd_reverse_only_metrics)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
