# CounterDiff Pipeline

CounterDiff checks how well image-editing scores notice unwanted changes.
For example, if an instruction asks a person to wave, does the rest of the
photo stay the same? Can a score notice what changed?

The project uses CompBench photos and edit instructions. It builds new
edits, checks what changed, and tests **nine metrics across five properties**.
A metric is a method that gives an image pair a score.

## What we check

| Property | Meaning | Example |
|---|---|---|
| Existence | An object is added or removed. | Add a dog. |
| Replacement | One kind of object replaces another. | Replace a lamp with a plant. |
| Location | An object moves within the scene. | Move the car to the left. |
| Viewpoint | The camera view or framing changes. | Show the scene from the side. |
| Action | A subject's action or pose changes. | Make the person wave. |

CompBench tasks map to these properties as follows: `add` and `remove`
map to existence; `replace`, `location`, `view`, and `action` map to the
other four. The pipeline leaves out `implicit_reasoning`, `multi_object_add`,
and `multi_object_remove`.

## How the project works

```text
Download CompBench
        |
Prepare data and fill missing masks
        |
filter-data -> build-pairs -> run-metrics
                                  |
                      calibrate-thresholds
                                  |
                              binarize
                                  |
                               report
                                  |
                 Extra analysis, tables, and figures
```

### 1. Prepare the data

The download script saves the dataset as a CSV table and image files.
A **mask** marks the part of a photo that an edit affects.

The preparation script fills missing masks where possible. For location
and action, OWL-ViT finds the subject and SAM marks its shape. For viewpoint,
the mask covers the whole photo because a camera change affects the frame.
Rows still missing a mask are left out.

### 2. Build two types of comparison

**Sibling edits** start from the same original photo:

```text
             -> Edit A: change one property
Original photo
             -> Edit B: change another property
```

Edit A uses the dataset's instruction. A language model writes edit B's
instruction. Both edits use our chosen image editor, not CompBench's saved
edited photo. Each stored comparison is **original versus one edited photo**,
not edit A versus edit B. One accepted construction produces two comparisons.

All five checkers run on both edits. Both edits must change their intended
property and pass the other checks. There are a few allowed overlaps:
existence and replacement may trigger each other; viewpoint may trigger
location or replacement because camera movement changes boxes and appearance.
The reverse of that viewpoint exception is not allowed.

**Reverse edits** try to undo an edit:

```text
Original -> Apply edit -> Apply undo instruction -> Final photo
```

Compare the final photo with the original. The target property's checker
marks it as **recovered** or **still changed**. Both outcomes are kept.
Only that property's checker runs for a reverse comparison.

### 3. Check what really changed

Checkers provide the reference labels **before the nine metrics are scored**.
These are model-based labels, not human-verified answers.

| Property | Checker |
|---|---|
| Existence | OWL-ViT checks whether the object is present before and after. |
| Replacement | OWL-ViT finds the region; CLIP compares its appearance. |
| Location | Compare the overlap of the object's before and after boxes. |
| Viewpoint | Ask GPT-4o whether the view changed. |
| Action | Ask GPT-4o whether the action or pose changed. |

### 4. Calculate the nine scores

| Group | Metrics | What they compare |
|---|---|---|
| Pixels and appearance | SSIM, LPIPS | Image details and visual appearance. |
| Whole-image features | CLIP similarity, DINO similarity | Features that describe each photo. |
| Local structure | SAMScore | Features at matching image locations. |
| Detected objects | Detector-grounded, segmentation consistency | Object boxes or SAM masks. |
| Model answers | VLM judge, VLM QA judge | One overall preservation rating, or several yes/no answers. |

BLIP generates object labels from the original photo for the two
detector-based metrics. The edit instruction can add another subject label.
Both photos are searched using the same labels. Caption and detection
results are cached in memory to avoid repeating work.

Most scores compare the whole image. The detector-based scores compare
detected objects, and the model judges use their own prompts. A mask is
used to measure edit size; it is not automatically used to hide the edited
region from every metric.

### 5. Turn scores into changed or preserved

Each metric gets a separate threshold, or cutoff score, for each property. Thresholds come
from scores on pairs the checkers marked as preserved. In the current
construction rules, these preserved examples come from recovered reverse pairs.

The default calibration setting is `5.0`:

- For similarity scores, choose a cutoff near the lowest 5% of preserved scores.
- For LPIPS, where lower means more similar, choose one near the highest 5%.

The threshold then turns each score into **changed** or **preserved**.
If there are no preserved scores for a metric and property, there is no
threshold. The pipeline skips those labels and records the counts.

### 6. Report the results

The main report gives precision, recall, and F1 for each metric and property.
**Recall** tells us how many real changes the metric found. **Precision**
tells us how often its change warnings were right. **F1** combines the two.

A small edited region covers **less than 5%** of the photo by default.
The report compares recall on these pairs with recall on the full pool.
The full pool includes the small-region pairs; it is not a separate
large-region-only group. Pairs with unknown edit size stay in the full pool
but not the small-region group.

## Code layout

```text
configs/                 Dataset paths, output paths, and model settings
data/                    Small example dataset
scripts/                 Commands for running and inspecting the project
src/counterdiff/
  data/                  Read rows and map tasks to properties
  editing_model/         InstructPix2Pix and Qwen image editors
  checkers/              Reference checks for the five properties
  llm/                   OpenAI client and edit-instruction writers
  pair_construction/     Sibling pairs, reverse pairs, and region sizes
  metrics/               The nine preservation metrics
  evaluation/            Thresholds, labels, reports, and attribution
  vqa/                   Extra question-generation helpers
  pipeline.py            Connect the stages
  types.py               Shared data classes
tests/                   Tests for the project
```

The helpers in `vqa/` are not called by the six main pipeline stages.
Their question writer and validator use separate calls to the same OpenAI
model, not two independent models.

## Setup

Run commands from the repository root. Use Python 3.10 or newer.

```bash
nohup python3 -m venv .venv > venv.out 2>&1 &
wait "$!" && echo "Environment created successfully."
```

After the success message appears, activate the environment and install packages:

```bash
source .venv/bin/activate
nohup python -m pip install -r requirements.txt > install.out 2>&1 &
```

Wait for installation to finish successfully before running the project.
The requirements include the spaCy English model. Model weights download
when first needed, so the first run needs internet access and extra disk space.
On a CUDA machine, use a PyTorch build that supports the machine's GPU and driver.

Set your own OpenAI key before building pairs or running all nine metrics:

```bash
export OPENAI_API_KEY="your-key-here"
```

Do not put real keys or tokens in code, config files, or Git. GPT-4o is the default
OpenAI model. These calls cost money and send the supplied photos and text
to OpenAI, so use only data you are allowed to send.

For Hugging Face model downloads that need sign-in, create a token with
read access at [Hugging Face tokens](https://huggingface.co/settings/tokens).
Set it in the same terminal before running the project:

```bash
export HF_TOKEN="your-hugging-face-token"
```

The model-loading libraries use this token automatically. Public models
can often download without one. For restricted models, your Hugging Face
account must also have permission to use them.

The image editor is selected in the config:

| Setting | Model | Hardware note |
|---|---|---|
| `instruct_pix2pix` | InstructPix2Pix | Smaller model; useful for a local trial. |
| `qwen_image_edit_2509` | Qwen-Image-Edit-2509 | Large model; use a suitable GPU machine. |
| `qwen_image_edit_2511` | Qwen-Image-Edit-2511 | Model used for the main research run on Sensei. |

Qwen weights need roughly 58 GB of disk space, plus enough memory to run.
This disk size is not a GPU-memory requirement or guarantee. Qwen requires
a CUDA GPU; it does not support Apple Silicon or CPU in this project.
InstructPix2Pix and the GPU-capable metrics choose CUDA, then Apple Silicon,
then CPU, unless given a device explicitly.

### Choose the config

Use one config throughout a run. The commands below use these two shell variables
to keep paths short:

```bash
CONFIG=configs/default.yaml
BUILD=build/instruct_pix2pix
```

`configs/default.yaml` starts with the small dataset in `data/` and
InstructPix2Pix. The example dataset is useful for checking the setup, not
for research conclusions.

For the existing Sensei setup, use:

```bash
CONFIG=configs/config.yaml
BUILD=/sensei-fs-3/users/kegupta/counterdiff-pipeline/qwen_image_edit_2511/build
```

That config uses absolute paths for the full dataset and Qwen-Image-Edit-2511.
Change those paths if using another machine.

`BUILD` must match the config's `build_dir`, with `{model}` replaced by
the selected model name. The program reads paths from the config; `BUILD`
is just a shortcut for the shell commands below. Set these variables again
in each new terminal. Relative config paths are read from the current directory.

### Run jobs in the background

The job commands below use `nohup`, a log file, and `&`. They run in the
background and can keep going after an SSH disconnect.
Shell settings (`source`, `export`, and variable assignments) stay in the
current shell. Log watching and quick diagnostic checks also stay in the
foreground so you can read their output.

**Run dependent steps one at a time.** After starting a job, use this in
the same terminal before starting its next step:

```bash
wait "$!" && echo "Finished successfully."
```

`$!` means the last background job. Run the wait command before launching
another job. Continue only when the success message appears. If it does
not, read that job's `.out` file. The two-GPU examples save both job IDs
and wait for both instead.

After an SSH disconnect, the new shell cannot wait for the old shell's
jobs. Check their logs for completion and errors before continuing.

## Prepare the full dataset

Skip this section when using the small example in `data/`.
The full train split has 2,905 rows before filtering.

```bash
nohup python scripts/download_compbench.py --output-dir data_full > download.out 2>&1 &
```

After the download finishes successfully:

```bash
nohup python scripts/preprocess_and_eda.py --data-dir data_full > preprocess.out 2>&1 &
```

Set these values in your chosen config:

```yaml
dataset:
  table_path: data_full/compbench_train_filtered.csv
  image_root: data_full/compbench_images
```

For Sensei, use its dataset directory in both commands instead of `data_full`;
the paths must match `configs/config.yaml`.

The preparation step writes:

- `compbench_train_filtered.csv`: supported rows with usable masks.
- Mask images inside `compbench_images/`.
- `scripts/eda_results.md`: dataset counts and a preparation summary.

Do not run the standalone mask script as an extra required step.
`preprocess_and_eda.py` already fills missing masks before writing the filtered CSV.

## Run the six stages on one GPU

Run each command only after the previous one finishes successfully.
Use the wait command above between steps.

1. Filter the rows:

```bash
nohup python scripts/run_pair_construction.py --config "$CONFIG" filter-data > filter-data.out 2>&1 &
```

2. Build the image pairs:

```bash
CUDA_VISIBLE_DEVICES=0 nohup python scripts/run_pair_construction.py --config "$CONFIG" build-pairs > build-pairs.out 2>&1 &
```

3. Calculate the scores:

```bash
CUDA_VISIBLE_DEVICES=0 nohup python scripts/run_evaluation.py --config "$CONFIG" run-metrics > run-metrics.out 2>&1 &
```

4. Set the thresholds:

```bash
nohup python scripts/run_evaluation.py --config "$CONFIG" calibrate-thresholds > calibrate-thresholds.out 2>&1 &
```

5. Label the scores:

```bash
nohup python scripts/run_evaluation.py --config "$CONFIG" binarize > binarize.out 2>&1 &
```

6. Make the report:

```bash
nohup python scripts/run_evaluation.py --config "$CONFIG" report > report.out 2>&1 &
```

`CUDA_VISIBLE_DEVICES=0` selects GPU 0. For a local InstructPix2Pix trial on
a Mac or CPU-only machine, leave that part out. Qwen still requires CUDA.

The scoring command saves its console output to `run-metrics.out`.
Keep this file: later analysis uses it to match scores to pairs.
To watch scoring from the same terminal:

```bash
tail -f run-metrics.out
```

Press Ctrl+C to stop watching; this does not stop the background scoring
process. Log watching stays in the foreground so you can read the output.

### Long runs and restarting

The commands above already use `nohup`. Do not start a second copy of the
same stage against the same output paths. `nohup` handles terminal
disconnects, not machine shutdowns.

Pipeline stages also write timestamped logs under `$BUILD/logs/`.
Inspect these logs for errors; an output file alone does not prove a run
finished, because files are created before all work is done.

`build-pairs` saves pairs and `pairs_progress.pkl` after each attempted row.
Rerunning the same command resumes from that record. Rows already marked
as attempted, including failed rows, are not retried automatically.
Keep the pair file, progress file, and generated images together.

`run-metrics` saves scores every ten pairs, but **does not resume**.
Rerunning it starts again and overwrites its score file. Save old scores
and logs before doing that. Edit images are reused when the editor finds
the same cached filename; this does not cache OpenAI replies.

## Optional: use two GPUs

A **shard** is one part of the input. Each GPU runs a separate process on
its own shard. This speeds up work; it does not split a single large model
across GPUs. Start both jobs in the background from the same terminal.
The `&` leaves the terminal free, and `nohup` lets the jobs keep running
if SSH disconnects.

### Build pairs on two GPUs

Sibling targets are chosen from the rows in each shard. If rows sharing
one source image land in different shards, targets can differ from a
single-process run.

First filter the data, unless it is already done:

```bash
nohup python scripts/run_pair_construction.py --config "$CONFIG" filter-data > filter-data.out 2>&1 &
```

After filtering finishes, create the shard configs:

```bash
nohup python scripts/shard_for_multi_gpu.py --config "$CONFIG" --num-gpus 2 --stage build-pairs > shard-build-pairs.out 2>&1 &
```

After shard creation finishes, start both jobs, then wait for them:

```bash
CUDA_VISIBLE_DEVICES=0 nohup python scripts/run_pair_construction.py --config "$BUILD/shard_configs/build-pairs_gpu0.yaml" build-pairs > build-pairs-gpu0.out 2>&1 &
PID0=$!
CUDA_VISIBLE_DEVICES=1 nohup python scripts/run_pair_construction.py --config "$BUILD/shard_configs/build-pairs_gpu1.yaml" build-pairs > build-pairs-gpu1.out 2>&1 &
PID1=$!
wait "$PID0" && wait "$PID1" && echo "Both shards finished successfully."
```

Merge their pair files **only if the success message appears**.
If a job fails, check its `.out` file before continuing.

```bash
nohup python scripts/merge_shard_pairs.py --config "$CONFIG" --stage build-pairs --shard-configs "$BUILD/shard_configs/build-pairs_gpu0.yaml" "$BUILD/shard_configs/build-pairs_gpu1.yaml" > merge-build-pairs.out 2>&1 &
```

**After merging finishes, you can score all pairs on one GPU.** Run the `run-metrics`
command from the single-GPU section, then calibrate, binarize, and report.
Merging pair files does not calculate metric scores.

### Score pairs on two GPUs instead

Use this route only if you want to split scoring too. It replaces the
single-GPU `run-metrics` command.

```bash
nohup python scripts/shard_for_multi_gpu.py --config "$CONFIG" --num-gpus 2 --stage run-metrics > shard-run-metrics.out 2>&1 &
```

After shard creation finishes, start both scoring jobs in the same terminal:

```bash
CUDA_VISIBLE_DEVICES=0 nohup python scripts/run_evaluation.py --config "$BUILD/shard_configs/run-metrics_gpu0.yaml" run-metrics > run-metrics-gpu0.out 2>&1 &
PID0=$!
CUDA_VISIBLE_DEVICES=1 nohup python scripts/run_evaluation.py --config "$BUILD/shard_configs/run-metrics_gpu1.yaml" run-metrics > run-metrics-gpu1.out 2>&1 &
PID1=$!
wait "$PID0" && wait "$PID1" && echo "Both shards finished successfully."
```

After the success message appears:

```bash
nohup python scripts/merge_shard_pairs.py --config "$CONFIG" --stage run-metrics --shard-configs "$BUILD/shard_configs/run-metrics_gpu0.yaml" "$BUILD/shard_configs/run-metrics_gpu1.yaml" > merge-run-metrics.out 2>&1 &
```

Wait for merging to finish, then run steps 4-6 from the single-GPU section,
one at a time. Do not run `run-metrics` again after merging its results.

Keep the shard files, generated images, and the matching completed scoring
logs. The merge script joins files; it does not prove each shard completed
or remove duplicates. Do not merge a partial run.
`wait` works in the terminal that launched the jobs. If SSH disconnects,
check both completed logs after reconnecting before merging.

## Extra analysis and figures

Run these after the six main stages. They read saved results unless noted.

### Raw counts and reverse recovery

```bash
nohup python scripts/dump_raw_counts.py "$CONFIG" > raw-counts.out 2>&1 &
```

The log shows hits, misses, false alarms, and correct no-change decisions.
It also shows the fraction of reverse edits the **checker** marked as
recovered. Recovery is not a metric's prediction.

### Sibling attribution

```bash
nohup python scripts/run_evaluation.py --config "$CONFIG" attribution-analysis --score-logs run-metrics.out > attribution.out 2>&1 &
```

For scoring done on two GPUs, pass both logs instead:

```bash
nohup python scripts/run_evaluation.py --config "$CONFIG" attribution-analysis --score-logs run-metrics-gpu0.out run-metrics-gpu1.out > attribution.out 2>&1 &
```

For each sibling comparison, the analysis takes one metric's score and
compares it with that metric's five property thresholds. It does **not**
compare CLIP's score with the other eight metrics.

The report counts target detections and responses under other properties'
thresholds. Its `attribution_exact_rate` is:

```text
target-only responses / target detections
```

It is a rate among detected targets, not all comparisons. It is undefined
when no target was detected. One score and five cutoffs give linked decisions:
crossing one cutoff may also cross another. These are not five separate
answers about what the photo shows.
Also, allowed checker overlaps mean an off-target response is not always
a true attribution error. Treat these results as threshold-response
analysis, not proof that a metric understands every property.

### Reverse-only metric results

```bash
nohup python scripts/run_evaluation.py --config "$CONFIG" reverse-only-metrics --score-logs run-metrics.out > reverse-only.out 2>&1 &
```

For two-GPU scoring:

```bash
nohup python scripts/run_evaluation.py --config "$CONFIG" reverse-only-metrics --score-logs run-metrics-gpu0.out run-metrics-gpu1.out > reverse-only.out 2>&1 &
```

This tests whether metrics find changes left after the undo step. It reuses
the saved thresholds; it is not a separate held-out test.

Both analyses keep only comparisons where **all nine metrics succeeded**,
so every metric uses the same retained set. The normal main report instead
keeps each metric's successful scores, so its counts can differ.

Use logs from the exact scoring runs that produced the saved scores.
Include every scoring shard once. Do not pass all old logs from a directory.
The timestamped `run-metrics_*.log` files also work. A previously saved
`attribution_scoring_map.log` can be used if it contains the full required
scoring records and their `.log` filename prefixes.

### Threshold sensitivity

```bash
nohup python scripts/metric_threshold_sensitivity.py "$CONFIG" 1,2,5,10,20 > threshold-sensitivity.out 2>&1 &
```

This recalculates results at several calibration percentiles in memory.
It does not overwrite the saved thresholds or change which regions count
as small. The saved scores are reused; the metrics do not run again.

### Make figures and a CSV table

```bash
nohup python scripts/visualize_report.py --config "$CONFIG" > figures.out 2>&1 &
```

Files go to `$BUILD/outputs/figures/`. They include precision/recall/F1,
small-region recall gaps, reverse recovery, and threshold sensitivity.
Attribution and reverse-only metric figures are added when their CSV
reports exist. Wait for those reports to finish before starting this job.
Rerun it if you generate more reports later.

## Smaller trials and debugging

### Download fewer rows

For up to five rows from each supported task:

```bash
nohup python scripts/download_compbench.py --output-dir data_trial --per-task-limit 5 > download-trial.out 2>&1 &
```

After the trial download finishes:

```bash
nohup python scripts/preprocess_and_eda.py --data-dir data_trial > preprocess-trial.out 2>&1 &
```

Point a separate config at `data_trial/compbench_train_filtered.csv` and
`data_trial/compbench_images`. Do not replace a full run's input or outputs
with trial data. `--limit 30` is also available, but takes the first rows;
it may cover only one task because the dataset is grouped by task.

### Try a few rows from an existing filtered dataset

Run `filter-data` first, then:

```bash
nohup python scripts/make_test_subset.py --config "$CONFIG" --test-config configs/test_config.yaml --n 5 --properties action,viewpoint > test-subset.out 2>&1 &
```

After the subset is ready:

```bash
nohup python scripts/run_pair_construction.py --config configs/test_config.yaml build-pairs > build-pairs-test.out 2>&1 &
```

The helper takes the first matching rows, not a random sample. It uses
`build_test` for results but shares the main editor's generated-image cache.
Run later stages with `configs/test_config.yaml` too. **Do not run
`filter-data` on that test config afterward**, because it would replace
the small selection with the full filtered dataset.

### Inspect one sibling construction

Replace `ROW_ID` with a row ID from the selected filtered dataset.
Choose a target property different from that row's own property.

```bash
nohup python scripts/debug_sibling_row.py --config "$CONFIG" --row-id ROW_ID --target-property replacement > debug-sibling.out 2>&1 &
```

This runs the real editor, instruction writer, and checkers. It can create
images and make paid API calls. It does not update `pairs.pkl`.

### Look into reverse drift

```bash
nohup python scripts/analyze_reverse_drift.py "$CONFIG" --properties action,viewpoint --sample 10 > reverse-drift.out 2>&1 &
```

This scores reverse comparisons again using SSIM, LPIPS, CLIP, and DINO,
then compares the drifted and recovered groups. `--sample 10` limits only
the printed image paths, **not** the number of comparisons scored.
Leave out `--properties` to examine all five properties.

### Fill masks in the raw CSV

```bash
nohup python scripts/generate_missing_masks.py --data-dir data_full > missing-masks.out 2>&1 &
```

This optional tool updates `compbench_train.csv` in place. Use it only when
you want mask paths saved in the raw CSV. The normal preparation command
already handles masks for the pipeline's filtered CSV.

### Check the detection confidence threshold

This is different from the five metric/property thresholds. It controls
which OWL-ViT matches `detect_all` returns. The current default is `0.013`.
A low threshold reduces empty before-image detections, which would cause
the detector-based metrics to skip that comparison.

```bash
nohup python scripts/calibrate_detection_threshold.py "$CONFIG" 1000 > detection-threshold.out 2>&1 &
```

The script writes score percentiles to the log; it does **not** update the code.
Use at least 300 rows when available and repeat the run: BLIP samples
captions, so results vary. Recheck after changes to captioning or subject
extraction. Keep BLIP's `Salesforce/blip-image-captioning-large` checkpoint;
the smaller checkpoint previously failed on object names such as giraffe.

**Important:** this script currently takes its recommended percentile from
`threshold_calibration_percentile`, which is normally 5. The detection
cutoff was chosen using the **1st percentile**, not the normal metric
calibration setting. Inspect the printed `p1` result. If you want its
recommendation to use p1, copy the config, set that copy's percentile to
`1.0`, and pass the copy only to this script. Do not change the main
evaluation setting just to recalibrate detection.

`scripts/reverse_only_metrics.py` is also available as a compatibility
entry point with `--config` and `--score-logs`; prefer the
`run_evaluation.py reverse-only-metrics` command above.

## Output files

Paths come from the config. With the local default, they look like:

```text
build/instruct_pix2pix/
  logs/
  shard_configs/                  Created only when using shards
  outputs/
    filtered_rows.pkl
    pairs.pkl
    pairs_progress.pkl
    generated_edits/
    scored_pairs.pkl
    calibrated_thresholds.yaml
    labeled_pairs.pkl
    small_region_labeled_pairs.pkl
    binarize_skips.yaml
    detection_and_attribution_report.csv
    attribution_matrix.csv
    reverse_only_metrics.csv
    figures/
```

| File | Meaning |
|---|---|
| `filtered_rows.pkl` | Dataset rows ready for pair construction. |
| `pairs.pkl` | Image paths, instructions, checker results, and edit sizes. |
| `pairs_progress.pkl` | Rows already attempted during pair construction. |
| `scored_pairs.pkl` | One entry per successful pair/metric score, up to nine per pair. |
| `calibrated_thresholds.yaml` | A threshold for each available metric/property combination. |
| `labeled_pairs.pkl` | Scores turned into changed or preserved labels for the main pool. |
| `small_region_labeled_pairs.pkl` | Labels for the small-region subset. |
| `binarize_skips.yaml` | Counts skipped because a threshold was missing. |
| Attribution and reverse CSVs | Extra reports created by their analysis commands. |

Shard outputs live in `outputs/build-pairs_gpuN/` or
`outputs/run-metrics_gpuN/`. Merging does not move generated images, so keep
the image folders referenced by the merged pairs. Only load pickle files
you trust; they can execute code when opened.

## Checks and common problems

Run the test suite:

```bash
nohup python -m pytest > tests.out 2>&1 &
```

Tests cover data mapping, score thresholds, counting, masks, and mocked
checker or construction behavior. They are not a full GPU or paid-API run.
There is currently no CI workflow; run checks locally.

To keep Python bytecode caches in one place under the current directory:

```bash
export PYTHONPYCACHEPREFIX="$PWD/.pycache"
```

Set it before starting Python. Without an exported variable, use
`python -X pycache_prefix="$PWD/.pycache" ...` for one command, or
`python -B ...` to stop that command from writing bytecode. Existing cache
folders are not removed automatically.

| Problem | What to check |
|---|---|
| Missing API key or API errors | Set `OPENAI_API_KEY`; check model access, quota, and the logged error. |
| Missing spaCy English model | Check the requirements installation. If the model is missing, run `python -m spacy download en_core_web_sm`. |
| CUDA is not being used | Check `python -c "import torch; print(torch.cuda.is_available())"` and `nvidia-smi` on the GPU machine. |
| `Python.h` missing during CUDA/Triton compilation | Install development headers matching the Python version, such as `python3.10-dev` on Ubuntu for Python 3.10. This is a machine setup issue. |
| GPU runs out of memory | Check other GPU jobs and use a model that fits. Sharding does not reduce one model's memory needs. |
| A metric is skipped | Read the matching `metric=... FAILED` log entry. A failed score is not a preserved result. |
| A property is missing from the report | Check `binarize_skips.yaml`; it may have no preserved examples for threshold calibration. |
| Attribution rejects the logs | Supply complete logs matching the saved pair and score files, with no missing or repeated runs. |

## Limits to keep in mind

Checker answers can be wrong, and some checkers share models with the
metrics. They are not independent human ground truth. Failed mask detection
and strict sibling acceptance also change which examples reach evaluation.

Different comparisons can share the same source photo, so they are not all
independent examples. A high rate from a small group is weak evidence.
Report counts alongside rates, especially for properties with few retained
comparisons.

BLIP captions, generated instructions, edits, and model answers can vary
between runs. Keep the config, logs, images, scores, and thresholds from
each run together. Back up results before rerunning a stage that overwrites
them, and do not treat reused calibration data as held-out validation.
