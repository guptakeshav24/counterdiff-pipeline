import csv
import math
import pickle
import runpy
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from counterdiff.evaluation.attribution import (
    build_attribution_matrix,
    load_complete_attribution_inputs,
)
from counterdiff.evaluation.calibration import ScoredPair
from counterdiff.evaluation.confusion import (
    LabeledPair,
    compute_confusion,
    compute_confusion_by_property_and_metric,
)
from counterdiff.types import CheckerResult, Pair, PairKind, Property


def test_compute_confusion_hand_computed():
    labels = [
        (True, True),
        (True, True),
        (False, False),
        (True, False),
        (False, True),
        (False, True),
    ]
    counts = compute_confusion(labels)

    assert counts.true_positive == 2
    assert counts.true_negative == 1
    assert counts.false_positive == 1
    assert counts.false_negative == 2

    assert counts.precision == 2 / 3
    assert counts.recall == 2 / 4
    assert counts.f1 == 2 * (2 / 3 * 1 / 2) / (2 / 3 + 1 / 2)


def test_compute_confusion_empty_is_all_zero():
    counts = compute_confusion([])
    assert counts.precision == 0.0
    assert counts.recall == 0.0
    assert counts.f1 == 0.0


def test_compute_confusion_by_property_and_metric_groups_correctly():
    labeled_pairs = [
        LabeledPair(Property.EXISTENCE, "ssim", metric_label=True, ground_truth_label=True),
        LabeledPair(Property.EXISTENCE, "ssim", metric_label=False, ground_truth_label=True),
        LabeledPair(Property.EXISTENCE, "clip_similarity", metric_label=True, ground_truth_label=True),
        LabeledPair(Property.LOCATION, "ssim", metric_label=False, ground_truth_label=False),
    ]

    grouped = compute_confusion_by_property_and_metric(labeled_pairs)

    assert grouped[(Property.EXISTENCE, "ssim")].true_positive == 1
    assert grouped[(Property.EXISTENCE, "ssim")].false_negative == 1
    assert grouped[(Property.EXISTENCE, "clip_similarity")].true_positive == 1
    assert grouped[(Property.LOCATION, "ssim")].true_negative == 1
    assert len(grouped) == 3


def _scoring_run(tmp_path, *, reverse=False):
    metrics = ["ssim", "lpips", "clip_similarity", "dino_similarity"]
    properties = [Property.EXISTENCE, Property.ACTION, Property.EXISTENCE, Property.EXISTENCE, Property.ACTION]
    pairs = [
        Pair(
            kind=PairKind.REVERSE if i in ({0, 2, 3, 4} if reverse else {3}) else PairKind.SIBLING,
            property=prop,
            source_image=Path("source.png"),
            before_image=Path("source.png"),
            after_image=Path(f"after_{i}.png"),
            instruction=f"edit {i}",
            source_row_id="shared_row",
            checker_results={
                p: CheckerResult(p, changed=p == prop and i != 3 and not (reverse and i == 4), confidence=1.0)
                for p in Property
            },
            changed_region_area_ratio=0.05,
        )
        for i, prop in enumerate(properties)
    ]
    failures = {2: {"lpips"}, 3: set(metrics)}
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    pairs_path, scored_path = outputs / "pairs.pkl", outputs / "scored_pairs.pkl"
    pairs_path.write_bytes(pickle.dumps(pairs))
    lines, shards = [], []
    for gpu in range(2):
        indices = list(range(gpu, len(pairs), 2))
        shard_dir = outputs / f"run-metrics_gpu{gpu}"
        shard_dir.mkdir()
        shard_scores_path = shard_dir / "scored_pairs.pkl"
        (shard_dir / "pairs.pkl").write_bytes(pickle.dumps([pairs[i] for i in indices]))
        prefix = f"{tmp_path}/run-metrics_gpu{gpu}.log:"
        lines.append(f"{prefix}[INFO] Scoring {len(indices)} pairs against {len(metrics)} metrics\n")
        scores = []
        for position, i in enumerate(indices, start=1):
            for m, metric in enumerate(metrics):
                if metric in failures.get(i, set()):
                    lines.append(
                        f"{prefix}[ERROR] metric={metric} FAILED on row=shared_row, skipping this metric for this pair\n"
                    )
                else:
                    scores.append(ScoredPair(
                        property=pairs[i].property, metric_name=metric, raw_score=0.1 * (i + 1) + 0.01 * m,
                        ground_truth_label=pairs[i].checker_results[pairs[i].property].changed,
                        is_small_region=True,
                    ))
            lines.append(f"{prefix}[INFO] scored {position}/{len(indices)} pairs (row=shared_row)\n")
        lines.append(
            f"{prefix}[INFO] Wrote {len(scores)} scored (pair, metric) results to {shard_scores_path}\n"
        )
        shard_scores_path.write_bytes(pickle.dumps(scores))
        shards.append(scores)
    merged_scores = shards[1] + shards[0]
    scored_path.write_bytes(pickle.dumps(merged_scores))
    log_path = tmp_path / "scoring_map.log"
    log_path.write_text("".join(lines))
    config = {
        "build_dir": str(tmp_path),
        "editing_model": {"model": "test"},
        "small_region_threshold": 0.1,
        "output": {"pairs_path": str(pairs_path), "scored_pairs_path": str(scored_path)},
    }
    return config, metrics, pairs, merged_scores, log_path


@pytest.fixture
def attribution_run(tmp_path):
    return _scoring_run(tmp_path)


def test_attribution_excludes_entire_failed_pairs_and_restores_shard_order(attribution_run):
    config, metrics, original_pairs, _, log_path = attribution_run
    before = {path: path.read_bytes() for path in log_path.parent.rglob("*.pkl")}
    pairs, scores, counts = load_complete_attribution_inputs(config, metrics, [log_path])

    assert pairs == [original_pairs[i] for i in [0, 1, 4]]
    assert len(scores) == len(pairs) * len(metrics)
    assert [score.raw_score for score in scores if score.metric_name == "ssim"] == [0.1, 0.2, 0.5]
    assert counts["existence"] == {"available": 2, "excluded": 1, "retained": 1}
    assert counts["action"] == {"available": 2, "excluded": 0, "retained": 2}
    assert counts["location"] == {"available": 0, "excluded": 0, "retained": 0}
    thresholds = {metric: {prop.value: 0.45 for prop in Property} for metric in metrics}
    cells, _ = build_attribution_matrix(pairs, scores, thresholds, dict.fromkeys(metrics, True))
    assert all(cells[metric]["existence"]["existence"]["total"] == 1 for metric in metrics)
    assert all(cells[metric]["action"]["action"]["total"] == 2 for metric in metrics)
    assert {path: path.read_bytes() for path in before} == before


@pytest.mark.parametrize("problem", ["truncated_log", "unknown_metric", "changed_score", "wrong_metric_order"])
def test_attribution_refuses_unverifiable_alignment(attribution_run, problem):
    config, metrics, _, merged_scores, log_path = attribution_run
    if problem == "truncated_log":
        log_path.write_text("\n".join(log_path.read_text().splitlines()[:-1]))
    elif problem == "unknown_metric":
        log_path.write_text(log_path.read_text().replace("metric=lpips FAILED", "metric=unknown FAILED"))
    elif problem == "changed_score":
        merged_scores[0] = replace(merged_scores[0], raw_score=0.987)
        Path(config["output"]["scored_pairs_path"]).write_bytes(pickle.dumps(merged_scores))
    else:
        metrics = list(reversed(metrics))
    with pytest.raises(ValueError):
        load_complete_attribution_inputs(config, metrics, [log_path])


def test_attribution_cli_and_graphs_use_the_same_clean_subset(attribution_run, monkeypatch):
    from counterdiff import pipeline

    config, metrics, _, merged_scores, log_path = attribution_run
    root = Path(config["build_dir"])
    outputs = root / "outputs"
    thresholds = {metric: {prop.value: 0.45 for prop in Property} for metric in metrics}
    thresholds_path = outputs / "calibrated_thresholds.yaml"
    thresholds_path.write_text(yaml.safe_dump(thresholds))
    labels = [
        LabeledPair(score.property, score.metric_name, score.raw_score < 0.45, score.ground_truth_label)
        for score in merged_scores
    ]
    config["output"].update({
        "calibrated_thresholds_path": str(thresholds_path),
        "labeled_pairs_path": str(outputs / "labeled_pairs.pkl"),
        "small_region_labeled_pairs_path": str(outputs / "small_region_labeled_pairs.pkl"),
    })
    for key in ["labeled_pairs_path", "small_region_labeled_pairs_path"]:
        Path(config["output"][key]).write_bytes(pickle.dumps(labels))
    config_path = root / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    originals = {
        path: path.read_bytes() for path in [*outputs.rglob("*.pkl"), thresholds_path]
    }
    monkeypatch.setattr(pipeline, "_metric_directions", lambda: dict.fromkeys(metrics, True))
    args = pipeline.build_parser().parse_args([
        "--config", str(config_path), "attribution-analysis", "--score-logs", str(log_path),
    ])
    args.func(args)
    with open(outputs / "detection_and_attribution_report.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(metrics) * 2
    assert all(row["excluded_sibling_pairs"] == "1" for row in rows if row["property"] == "existence")
    assert all(row["n_pairs"] == "1" for row in rows if row["property"] == "existence")
    assert all(row["n_pairs"] == "2" for row in rows if row["property"] == "action")

    script = Path(__file__).resolve().parents[1] / "scripts" / "visualize_report.py"
    visualization = runpy.run_path(str(script))
    plotted_cells, plotted_rows = [], []
    original_heatmap = visualization["plot_attribution_heatmap"]
    original_rates = visualization["plot_attribution_rates"]

    def heatmap(cells, *args, **kwargs):
        plotted_cells.append(cells)
        original_heatmap(cells, *args, **kwargs)

    def rates(report_rows, *args, **kwargs):
        plotted_rows.extend(report_rows)
        original_rates(report_rows, *args, **kwargs)

    visualization["main"].__globals__["plot_attribution_heatmap"] = heatmap
    visualization["main"].__globals__["plot_attribution_rates"] = rates
    monkeypatch.setattr(sys, "argv", [str(script), "--config", str(config_path)])
    visualization["main"]()
    assert all(cells["ssim"]["existence"]["existence"]["total"] == 1 for cells in plotted_cells)
    assert all(row.n_pairs == 1 for row in plotted_rows if row.property == "existence")
    for stem in ["attribution_heatmap", "attribution_rates"]:
        for part in [1, 2]:
            assert (outputs / "figures" / f"{stem}_{part}.png").read_bytes().startswith(b"\x89PNG")
    assert {path: path.read_bytes() for path in originals} == originals


@pytest.mark.parametrize("missing_threshold", [False, True])
@pytest.mark.parametrize("entry_point", ["reverse_only_metrics.py", "run_evaluation.py"])
def test_reverse_only_cli_aligns_shards_excludes_failures_and_preserves_inputs(
    tmp_path, monkeypatch, capsys, missing_threshold, entry_point
):
    from counterdiff import pipeline

    config, metrics, _, _, log_path = _scoring_run(tmp_path, reverse=True)
    outputs = tmp_path / "outputs"
    thresholds = {metric: {prop.value: 0.3 for prop in Property} for metric in metrics}
    if missing_threshold:
        del thresholds["ssim"]["action"]
    thresholds_path = outputs / "calibrated_thresholds.yaml"
    thresholds_path.write_text(yaml.safe_dump(thresholds))
    config["output"]["calibrated_thresholds_path"] = str(thresholds_path)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    originals = {path: path.read_bytes() for path in [*outputs.rglob("*.pkl"), thresholds_path, log_path]}
    script = Path(__file__).resolve().parents[1] / "scripts" / entry_point
    directions = {metric: metric != "lpips" for metric in metrics}
    monkeypatch.setattr(pipeline, "_metric_directions", lambda: directions)
    command = ["reverse-only-metrics"] if entry_point == "run_evaluation.py" else []
    monkeypatch.setattr(sys, "argv", [
        str(script), "--config", str(config_path), *command, "--score-logs", str(log_path),
    ])
    runpy.run_path(str(script), run_name="__main__")

    with open(outputs / "reverse_only_metrics.csv") as f:
        rows = {(row["property"], row["metric"]): row for row in csv.DictReader(f)}
    assert len(rows) == 2 * len(metrics)
    for metric in metrics:
        existence = rows[("existence", metric)]
        assert existence["available_reverse_pairs"] == "3"
        assert existence["excluded_reverse_pairs"] == "2"
        assert existence["retained_reverse_pairs"] == existence["n_reverse_pairs"] == "1"
        assert existence["n_drift"] == "1"
        assert existence["n_recovered"] == "0"
        assert existence["tp"] == ("0" if metric == "lpips" else "1")
        assert existence["fn"] == ("1" if metric == "lpips" else "0")
        assert existence["recall"] == ("0.0000" if metric == "lpips" else "1.0000")
        assert existence["precision"] == ("" if metric == "lpips" else "1.0000")
        action = rows[("action", metric)]
        assert action["available_reverse_pairs"] == action["retained_reverse_pairs"] == "1"
        assert action["excluded_reverse_pairs"] == "0"
        assert action["recall"] == ""
        if missing_threshold and metric == "ssim":
            assert action["n_reverse_pairs"] == "0"
            assert action["skipped_no_threshold"] == "1"
            assert action["threshold"] == action["precision"] == action["f1"] == ""
        else:
            assert action["n_reverse_pairs"] == action["n_recovered"] == "1"
            assert action["n_drift"] == "0"
            assert action["tn"] == ("0" if metric == "lpips" else "1")
            assert action["fp"] == ("1" if metric == "lpips" else "0")
            assert action["f1"] == ("0.0000" if metric == "lpips" else "")
    output = capsys.readouterr().out
    assert "Total: available=4 excluded=2 retained=2" in output
    assert "not held-out validation" in output
    if missing_threshold:
        assert "WARNING: action/ssim: 1 comparisons skipped" in output
    assert {path: path.read_bytes() for path in originals} == originals


def test_reverse_only_cli_rejects_unverifiable_logs_before_writing(attribution_run, monkeypatch):
    from counterdiff import pipeline

    config, metrics, _, _, log_path = attribution_run
    root = Path(config["build_dir"])
    thresholds_path = root / "thresholds.yaml"
    thresholds_path.write_text(yaml.safe_dump({metric: {} for metric in metrics}))
    config["output"]["calibrated_thresholds_path"] = str(thresholds_path)
    config_path = root / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    log_path.write_text("\n".join(log_path.read_text().splitlines()[:-1]))
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_evaluation.py"
    monkeypatch.setattr(pipeline, "_metric_directions", lambda: dict.fromkeys(metrics, True))
    monkeypatch.setattr(sys, "argv", [
        str(script), "--config", str(config_path), "reverse-only-metrics", "--score-logs", str(log_path),
    ])
    with pytest.raises(ValueError, match="incomplete scoring log"):
        runpy.run_path(str(script), run_name="__main__")
    assert not (root / "outputs" / "reverse_only_metrics.csv").exists()


def test_reverse_only_graphs_use_saved_rates_and_keep_undefined_distinct_from_zero(tmp_path, monkeypatch):
    from counterdiff import pipeline

    config, metrics, _, scores, log_path = _scoring_run(tmp_path, reverse=True)
    outputs = tmp_path / "outputs"
    directions = {metric: metric != "lpips" for metric in metrics}
    monkeypatch.setattr(pipeline, "_metric_directions", lambda: directions)
    thresholds_path = outputs / "calibrated_thresholds.yaml"
    thresholds_path.write_text(yaml.safe_dump({metric: {p.value: 0.3 for p in Property} for metric in metrics}))
    config["output"]["calibrated_thresholds_path"] = str(thresholds_path)
    labels = [
        LabeledPair(
            score.property, score.metric_name,
            score.raw_score < 0.3 if directions[score.metric_name] else score.raw_score > 0.3,
            score.ground_truth_label,
        )
        for score in scores
    ]
    for key in ["labeled_pairs_path", "small_region_labeled_pairs_path"]:
        config["output"][key] = str(outputs / f"{key}.pkl")
        Path(config["output"][key]).write_bytes(pickle.dumps(labels))
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    args = pipeline.build_parser().parse_args([
        "--config", str(config_path), "reverse-only-metrics", "--score-logs", str(log_path),
    ])
    args.func(args)
    report_path = outputs / "reverse_only_metrics.csv"
    with open(report_path) as f:
        expected_rows = list(csv.DictReader(f))
    originals = {path: path.read_bytes() for path in [*outputs.rglob("*.pkl"), report_path, thresholds_path]}
    script = Path(__file__).resolve().parents[1] / "scripts" / "visualize_report.py"
    visualization = runpy.run_path(str(script))
    original_plot = visualization["plot_reverse_only_metrics"]
    original_close = visualization["plt"].close
    plotted_metrics, heights, annotations = [], [], []

    def close(fig):
        for ax in fig.axes:
            heights.extend(patch.get_height() for patch in ax.patches)
            annotations.extend(text.get_text() for text in ax.texts)
        original_close(fig)

    def plot(rows, metric_group, *args, **kwargs):
        assert rows == expected_rows
        plotted_metrics.extend(metric_group)
        with monkeypatch.context() as context:
            context.setattr(visualization["plt"], "close", close)
            original_plot(rows, metric_group, *args, **kwargs)

    visualization["main"].__globals__["plot_reverse_only_metrics"] = plot
    monkeypatch.setattr(sys, "argv", [str(script), "--config", str(config_path)])
    visualization["main"]()

    assert set(plotted_metrics) == set(metrics)
    assert any(math.isnan(height) for height in heights)
    assert 0.0 in heights and 1.0 in heights
    assert "N/A" in annotations
    for part in [1, 2]:
        path = outputs / "figures" / f"reverse_only_precision_recall_f1_{part}.png"
        assert path.read_bytes().startswith(b"\x89PNG")
    assert {path: path.read_bytes() for path in originals} == originals
