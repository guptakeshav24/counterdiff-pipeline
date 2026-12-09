# CounterDiff

Nine preservation metrics across existence, replacement, location, viewpoint,
and action. Siblings compare each edit with the original; reverse pairs compare
the original with an edit-and-undo result. Checkers supply model-based labels.

Metrics: SSIM, LPIPS, CLIP, DINO, SAMScore, detector-grounded,
segmentation consistency, VLM judge, and VLM QA judge.

## Setup

Python 3.10+, CUDA, and ~58 GB of disk for Qwen-Image-Edit-2511 weights.

```bash
nohup python3 -m venv .venv > venv.out 2>&1 &
wait "$!" && echo "Environment ready."
```

After success:

```bash
source .venv/bin/activate
nohup python -m pip install -r requirements.txt > install.out 2>&1 &
```

After installation:

```bash
export OPENAI_API_KEY="your-openai-key"
export HF_TOKEN="your-hugging-face-token"
export PYTHONPYCACHEPREFIX="$PWD/.pycache"
```

[Hugging Face token](https://huggingface.co/settings/tokens), if needed.
Never commit credentials. OpenAI calls cost money and upload images/text.

Use `qwen_image_edit_2511` as `editing_model.model` in `configs/default.yaml`:

```bash
CONFIG=configs/default.yaml
BUILD=build/qwen_image_edit_2511
```

Adjust config paths; match `BUILD` to `build_dir` with `{model}` resolved.

## Run

Run from the repo root, one step at a time. Between dependent jobs:

```bash
wait "$!" && echo "Finished successfully."
```

Continue only on success; after SSH reconnects, check logs instead.

### Data preparation and EDA

```bash
nohup python scripts/download_compbench.py --output-dir data_full > download.out 2>&1 &
```

After download, run preprocessing and EDA:

```bash
nohup python scripts/preprocess_and_eda.py --data-dir data_full > preprocess.out 2>&1 &
```

EDA report: `scripts/eda_results.md`.

Use these CSV/image paths in the config: `data_full/compbench_train_filtered.csv`,
`data_full/compbench_images`.

### Evaluation

```bash
nohup python scripts/run_pair_construction.py --config "$CONFIG" filter-data > filter-data.out 2>&1 &
```

```bash
CUDA_VISIBLE_DEVICES=0 nohup python scripts/run_pair_construction.py --config "$CONFIG" build-pairs > build-pairs.out 2>&1 &
```

```bash
CUDA_VISIBLE_DEVICES=0 nohup python scripts/run_evaluation.py --config "$CONFIG" run-metrics > run-metrics.out 2>&1 &
```

```bash
nohup python scripts/run_evaluation.py --config "$CONFIG" calibrate-thresholds > calibrate-thresholds.out 2>&1 &
```

```bash
nohup python scripts/run_evaluation.py --config "$CONFIG" binarize > binarize.out 2>&1 &
```

```bash
nohup python scripts/run_evaluation.py --config "$CONFIG" report > report.out 2>&1 &
```

Logs: `tail -f run-metrics.out` and `$BUILD/logs/`. Keep images and scoring logs.
**Pair construction resumes; metric scoring restarts and overwrites scores.**

## Other commands

<details>
<summary>Two-GPU pair construction</summary>

After `filter-data`:

```bash
nohup python scripts/shard_for_multi_gpu.py --config "$CONFIG" --num-gpus 2 --stage build-pairs > shard-build-pairs.out 2>&1 &
```

After sharding, from one terminal:

```bash
CUDA_VISIBLE_DEVICES=0 nohup python scripts/run_pair_construction.py --config "$BUILD/shard_configs/build-pairs_gpu0.yaml" build-pairs > build-pairs-gpu0.out 2>&1 &
PID0=$!
CUDA_VISIBLE_DEVICES=1 nohup python scripts/run_pair_construction.py --config "$BUILD/shard_configs/build-pairs_gpu1.yaml" build-pairs > build-pairs-gpu1.out 2>&1 &
PID1=$!
wait "$PID0" && wait "$PID1" && echo "Both shards finished successfully."
```

Merge only on success:

```bash
nohup python scripts/merge_shard_pairs.py --config "$CONFIG" --stage build-pairs --shard-configs "$BUILD/shard_configs/build-pairs_gpu0.yaml" "$BUILD/shard_configs/build-pairs_gpu1.yaml" > merge-build-pairs.out 2>&1 &
```

Then score. Sharding can change sibling targets; each GPU loads a full model.

</details>

<details>
<summary>Two-GPU scoring</summary>

Instead of single-GPU scoring:

```bash
nohup python scripts/shard_for_multi_gpu.py --config "$CONFIG" --num-gpus 2 --stage run-metrics > shard-run-metrics.out 2>&1 &
```

After sharding:

```bash
CUDA_VISIBLE_DEVICES=0 nohup python scripts/run_evaluation.py --config "$BUILD/shard_configs/run-metrics_gpu0.yaml" run-metrics > run-metrics-gpu0.out 2>&1 &
PID0=$!
CUDA_VISIBLE_DEVICES=1 nohup python scripts/run_evaluation.py --config "$BUILD/shard_configs/run-metrics_gpu1.yaml" run-metrics > run-metrics-gpu1.out 2>&1 &
PID1=$!
wait "$PID0" && wait "$PID1" && echo "Both shards finished successfully."
```

Merge only on success:

```bash
nohup python scripts/merge_shard_pairs.py --config "$CONFIG" --stage run-metrics --shard-configs "$BUILD/shard_configs/run-metrics_gpu0.yaml" "$BUILD/shard_configs/run-metrics_gpu1.yaml" > merge-run-metrics.out 2>&1 &
```

Continue at `calibrate-thresholds`. Keep shards/logs; merge does not verify completion.

</details>

<details>
<summary>Analysis and figures</summary>

```bash
nohup python scripts/dump_raw_counts.py "$CONFIG" > raw-counts.out 2>&1 &
```

```bash
nohup python scripts/run_evaluation.py --config "$CONFIG" attribution-analysis --score-logs run-metrics.out > attribution.out 2>&1 &
```

```bash
nohup python scripts/run_evaluation.py --config "$CONFIG" reverse-only-metrics --score-logs run-metrics.out > reverse-only.out 2>&1 &
```

For shards, pass `run-metrics-gpu0.out run-metrics-gpu1.out`.
Analyses require complete logs/all nine scores. Exact attribution = target-only
responses / target detections; thresholds are linked. Reverse-only is not held-out.

```bash
nohup python scripts/metric_threshold_sensitivity.py "$CONFIG" 1,2,5,10,20 > threshold-sensitivity.out 2>&1 &
```

After reports:

```bash
nohup python scripts/visualize_report.py --config "$CONFIG" > figures.out 2>&1 &
```

Reports/figures: `$BUILD/outputs/`.

</details>

<details>
<summary>Trials and debugging</summary>

Select rows after `filter-data`:

```bash
nohup python scripts/make_test_subset.py --config "$CONFIG" --test-config configs/test_config.yaml --n 5 --properties action,viewpoint > test-subset.out 2>&1 &
```

Continue with the test config; do not rerun `filter-data`.

Debug one row (different target property; paid calls):

```bash
nohup python scripts/debug_sibling_row.py --config "$CONFIG" --row-id ROW_ID --target-property replacement > debug-sibling.out 2>&1 &
```

`--sample` limits printed paths, not scoring:

```bash
nohup python scripts/analyze_reverse_drift.py "$CONFIG" --properties action,viewpoint --sample 10 > reverse-drift.out 2>&1 &
```

Optional raw-CSV masks:

```bash
nohup python scripts/generate_missing_masks.py --data-dir data_full > missing-masks.out 2>&1 &
```

Detection cutoff (`0.013`):

```bash
nohup python scripts/calibrate_detection_threshold.py "$CONFIG" 1000 > detection-threshold.out 2>&1 &
```

Inspect p1, not default p5. Prints only; repeat with 300+ rows and BLIP `large`.
Alternative reverse entry point: `scripts/reverse_only_metrics.py`.

</details>

## Code and tests

Start at `src/counterdiff/pipeline.py` and `types.py`.

```bash
nohup python -m pytest > tests.out 2>&1 &
```
