# Local-only pipeline migration specification

## 1. Purpose and authority

This document is the implementation specification for converting
`darizae/ANIMAL-SPOT-alpaca` from its current Slurm/HPC-oriented workflow into a
complete local workflow.

The coding agent implementing this specification must:

- make every pipeline stage runnable on one local workstation without Slurm,
  SSH, a login node, a scheduler, or a cluster filesystem;
- preserve the scientific behavior, parameter defaults, input formats, output
  formats, naming schemes, and model/RF behavior unless this specification
  explicitly requires a correction;
- support CPU execution as a first-class path and use a local CUDA GPU or Apple
  MPS device when requested and available;
- keep both individual stages and one end-to-end command available;
- fail early with actionable messages when an input, dependency, model, or
  prior-stage output is missing;
- update all user-facing documentation and examples so that they describe only
  the local workflow.

This specification was written against repository commit `c732afd` on
`master`. Re-audit the affected files before implementation if the branch has
advanced.

### 1.1 Non-negotiable removal requirement

The finished repository must contain no active HPC execution path. Remove all
code and generated artifacts related to:

- Slurm directives and job arrays;
- `sbatch`, `squeue`, scheduler submission, and queue watching;
- partitions, accounts, constraints, node counts, wall times, and scheduler GPU
  resource strings;
- cluster upload over SSH/rsync;
- GWDG/KISSKI hostnames and `/projects/...` or `/mnt/vast-...` defaults;
- environment variables whose only purpose is scheduler configuration;
- `.batch` and `.sbatch` generation.

Historical wording may remain in this specification's current-state audit, but
not in executable code, examples, the README, generated files, or the final
user guide.

### 1.2 Behavior that must not change

Do not redesign the scientific pipeline during this migration. Preserve:

- corpus filename parsing and `corpus_index.json` schema;
- configured dataset strategies, seeds, quality filters, split fractions, and
  noise-per-hum ratios;
- ANIMAL-SPOT model architecture and audio preprocessing;
- training defaults in the current generated training template;
- benchmark variant semantics (`sequence_len`, `hop`, and `threshold`);
- prediction log format consumed by `EVALUATION/start_evaluation.py`;
- Raven selection-table columns and selection-merging behavior;
- `evaluation/index.json` and `postrf/index.json` entry schemas;
- RF feature definitions, feature names, probability thresholding, and bundled
  RF model behavior;
- cutout naming and audio boundaries;
- the existing `TRAINING/` and `BENCHMARK/` run hierarchy, except for replacing
  scheduler job folders with local logs and state.

Refactoring is encouraged where it removes duplicated orchestration or makes
errors observable, but the resulting scientific outputs must remain equivalent.

## 2. Current-state audit

The current pipeline has useful stage implementations, but orchestration is
split between the Makefile, Python factories, shell launchers, generated Slurm
scripts, and hard-coded paths.

| Stage | Current implementation | Scientific output to preserve | Current local/HPC problem |
| --- | --- | --- | --- |
| Corpus indexing | `data_preprocessing/build_alpaca_index.py` | `corpus_index.json` | Runnable locally already, but only exposed through an `.env`-dependent Make target |
| Dataset preparation | `data_preprocessing/prepare_dataset.py` | `dataset_*`, split CSVs, `variant_index.json`, selection tables | Runnable locally; the implementation contains a duplicated output-directory reset block |
| Dataset counts | `data_preprocessing/count_dataset_files.py` | Console summary | Runnable locally |
| Training config generation | `tools/training_factory.py` | One `alpaca_server.cfg` per dataset | Also generates a Slurm array and reads cluster defaults |
| Training | `TRAINING/start_training.py`, `ANIMAL-SPOT/main.py` | Checkpoints, logs, summaries, `ANIMAL-SPOT.pk` | Make submits the generated array; CPU-only Linux incorrectly selects MPS |
| Benchmark config generation | `tools/benchmark_factory.py` | `predict.cfg` and `eval.cfg` per model/variant | Also generates per-model arrays and a scheduler launcher |
| Prediction | `PREDICTION/start_prediction.py`, `ANIMAL-SPOT/predict.py` | `*_predict_output.log` files | Make launches scheduler arrays; device support is CUDA-or-CPU only |
| Evaluation | `EVALUATION/start_evaluation.py`, `tools/build_pred_index.py` | Raven annotations and `evaluation/index.json` | Factory generates CPU scheduler arrays; a separate shell script already runs sequentially locally |
| RF filtering | `tools/rf_factory.py`, `RANDOM_FOREST/rf_infer.py` | RF features, filtered annotations, `postrf/index.json` | Factory has a cluster fallback path and generates scheduler arrays |
| Cutouts | `tools/cutouts_factory.py`, `tools/extract_hums.py` | WAV cutouts | Factory always prepares a scheduler array and Make immediately submits it |
| Metrics | Makefile and `tools/compare_rf_vs_cnn.py` | Aggregate/per-tape CSVs | `make metrics` calls a nonexistent `tools/evaluate_benchmark.py`; the existing comparison script only counts predictions |
| Data transfer | Makefile and `data_preprocessing/upload_datasets.sh` | None | Entirely cluster-specific and unnecessary locally |

The implementation must also resolve these concrete inconsistencies:

- The docs advertise `make rf-run`, but the Makefile implements `rf-filter`.
- `.PHONY` mentions `rf-run`, `upload-training`, and `upload-benchmark`, which
  are not implemented.
- `make metrics` references a file that is not in the repository.
- The README claims a metrics notebook exists, but no such notebook is tracked.
- `tools/train_variants.json` embeds cluster source, data, run, and Slurm
  configuration.
- `tools/rf_factory.py` falls back to a cluster repository path.
- A tracked generated training config contains cluster paths.
- The example configs contain one developer's absolute macOS paths.
- `TRAINING/start_training.py` and `PREDICTION/start_prediction.py` assemble a
  shell command string and call `os.system`, so quoting is unsafe and child
  failures are not propagated reliably.
- The current `.env` example sets `TRAINING_DATA_ROOT` inconsistently with what
  `training_factory.py` expects: it must be the corpus directory containing
  `dataset_*`, not the parent `data/` directory.
- `ANIMAL-SPOT/main.py` selects `mps` whenever CUDA is unavailable, including on
  Linux hosts that have neither backend.
- `ANIMAL-SPOT/predict.py` does not use Apple MPS and loads models without an
  explicit `map_location`.
- `ANIMAL-SPOT/predict.py` builds an output name with
  `filename.split(".")[0]`. Alpaca clip names such as
  `tape.wav_0_900.wav` therefore collapse to `tape`, so multiple clips from one
  recording can overwrite each other's prediction logs and lose the clip
  identity required by metrics.
- Factories can produce empty launchers instead of failing when no configs or
  models are discovered.
- `docs/new_PIPELINE.md` is empty and should not remain as a competing guide.

## 3. Target user experience

The Python CLI is the canonical cross-platform interface. The Makefile is a
thin convenience layer for Linux and macOS and must call the same Python CLI.

The complete local happy path must be:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env

python tools/pipeline.py doctor
python tools/pipeline.py all
```

The equivalent convenience path must be:

```bash
make doctor
make pipeline
```

On native Windows, document:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python tools\pipeline.py doctor
python tools\pipeline.py all
```

`make pipeline` / `pipeline.py all` must run, in order:

1. preflight checks;
2. training-corpus index creation if missing;
3. deterministic training-dataset preparation if missing or explicitly forced;
4. training config generation;
5. local training for every discovered dataset variant;
6. benchmark-corpus index creation if missing;
7. prediction/evaluation config generation for every trained model and
   benchmark variant;
8. local prediction;
9. local evaluation and prediction-index creation;
10. RF config generation and local RF filtering;
11. aggregate and per-tape metrics.

Cutouts are intentionally not part of the default `all` command because they
can consume substantial disk space and are not required for metrics. Provide
`--with-cutouts` and `WITH_CUTOUTS=1` to include them.

The end-to-end command must be resumable. A completed, validated task with an
unchanged config must be skipped; `--force` / `FORCE=1` must rerun it.

## 4. Target architecture

Use one orchestration module for discovery, dependency checks, execution,
logging, status, and resume logic. Factories should generate scientific config
files only. They must not generate executable launch scripts.

```mermaid
flowchart TD
    A["Local corpora"] --> B["Index and prepare"]
    B --> C["Generate training configs"]
    C --> D["Train locally"]
    D --> E["Generate benchmark configs"]
    E --> F["Predict locally"]
    F --> G["Evaluate and index"]
    G --> H["RF filter"]
    G --> I["Metrics"]
    H --> I
    G --> J["Optional cutouts"]
    H --> J
```

### 4.1 New shared modules

Create:

- `tools/pipeline.py`: CLI, stage graph, task discovery, task execution,
  logging, state, resume, status, and the `all` command.
- `tools/pipeline_config.py`: repository-root discovery, `.env` parsing,
  configuration precedence, path resolution, device choice, and validation.
- `tools/evaluate_benchmark.py`: the missing event-level metrics
  implementation.

Small helpers may be split into additional modules if that improves testing,
but do not introduce a workflow framework.

### 4.2 Process model

Run each training, prediction, evaluation, RF, and cutout task as a child
process using:

- `sys.executable`, never a hard-coded `.venv/bin/python`;
- an argument list, never `shell=True` or a constructed command string;
- repository root as the child working directory;
- a copy of the resolved local environment;
- a dedicated combined stdout/stderr log;
- a checked return code.

The parent must stop scheduling new work after the first failure by default,
wait for already-running children, print a failure summary, and exit nonzero.
Offer `--keep-going` for independent task batches.

### 4.3 Local parallelism

Expose `--jobs N` and `JOBS=N`. Default to `1` for safety and reproducibility.

- Training defaults to one task at a time.
- CUDA and MPS prediction defaults to one task at a time to avoid accelerator
  memory contention.
- Evaluation, RF, and cutout tasks may use the requested local worker count.
- Reject values below 1.
- If more than one accelerator task is requested on a single selected device,
  print a clear warning. Do not pretend scheduler-style GPU allocation exists.
- Keep ANIMAL-SPOT's `num_workers` setting separate from pipeline task
  parallelism.

Use `concurrent.futures` or an equivalently small standard-library
implementation. Do not add Celery, Dask, Ray, or another scheduler.

### 4.4 Local state and logs

Store local orchestration artifacts under:

```text
TRAINING/
  pipeline_logs/
  pipeline_state/

BENCHMARK/
  pipeline_logs/
    prediction/
    evaluation/
    rf/
    cutouts/
  pipeline_state/
    prediction/
    evaluation/
    rf/
    cutouts/
```

Use filesystem-safe task IDs such as
`v1_clipwise_balanced_nph_2--len400_hop050_th90`.

Each task state JSON must include:

```json
{
  "schema_version": 1,
  "stage": "prediction",
  "task_id": "model--variant",
  "status": "running|succeeded|failed",
  "config_path": "/absolute/path/to/config.cfg",
  "config_sha256": "hex digest",
  "command": ["python", "..."],
  "started_at": "UTC ISO-8601",
  "finished_at": "UTC ISO-8601 or null",
  "return_code": 0,
  "log_path": "/absolute/path/to/log",
  "outputs": ["/absolute/path/to/output"]
}
```

Write state atomically through a temporary sibling followed by
`Path.replace()`. Mark the task `running` before launch and `succeeded` only
after both the process and output validator succeed. A stale `running` state
from an interrupted process is not success.

Resume skipping requires all of:

- prior status is `succeeded`;
- current config digest matches;
- the stage output validator passes.

`--force` bypasses the skip check. Do not delete prior scientific outputs
automatically; overwrite only files that the invoked stage normally owns.

## 5. Supported local platforms and devices

Support Python 3.11 on:

- Linux with CPU or CUDA;
- macOS with CPU or Apple MPS;
- Windows with CPU or CUDA through the canonical Python CLI.

The Makefile is not required on native Windows.

Add `--device {auto,cpu,cuda,mps}` to both `ANIMAL-SPOT/main.py` and
`ANIMAL-SPOT/predict.py`.

Resolution rules:

1. `cpu` always selects `torch.device("cpu")`.
2. `cuda` requires `torch.cuda.is_available()` or exits before work begins.
3. `mps` requires
   `hasattr(torch.backends, "mps") and torch.backends.mps.is_available()` or
   exits before work begins.
4. `auto` selects CUDA, then MPS, then CPU.

Keep `--no_cuda` as a deprecated direct-script compatibility alias for one
release, mapping it to CPU when `--device` is not supplied. Generated configs
and all new docs must use `device=...`, not `no_cuda=...`.

Additional required device fixes:

- use `model.to(device)` and `input.to(device)` in both training and
  prediction;
- use `torch.load(..., map_location=device)` for non-JIT prediction and
  `map_location=device` for JIT loading;
- enable DataLoader `pin_memory` only for CUDA;
- log the requested and resolved device;
- ensure saved final models remain CPU-portable as they are now;
- exercise CPU, CUDA selection failure, and mocked MPS selection in tests.

Do not silently fall back when the user explicitly requests an unavailable
device.

## 6. Configuration contract

### 6.1 Precedence

Resolve configuration in this order, highest priority first:

1. CLI argument;
2. process environment / Make variable;
3. repository-root `.env`;
4. repository-local default.

`REPO_ROOT` is always derived from `tools/pipeline_config.py` and must not be a
required user setting.

The `.env` parser must:

- ignore blank lines and comments;
- accept optional single or double quotes;
- split only on the first `=`;
- expand `$VAR` and `${VAR}`;
- resolve relative paths against the repository root;
- not execute shell code;
- not overwrite explicit process-environment values.

Do not require a new third-party dotenv dependency.

### 6.2 `.env.example`

Add a tracked `.env.example` containing only local defaults:

```dotenv
DATA_ROOT=data
TRAINING_CORPUS=training_corpus_v1
BENCHMARK_CORPUS=benchmark_corpus_v1
TRAINING_DATA_ROOT=data/training_corpus_v1
TRAINING_ROOT=TRAINING/runs
BENCHMARK_ROOT=BENCHMARK
SRC_DIR=ANIMAL-SPOT
RF_MODEL=RANDOM_FOREST/models/rf_actually_with_logits_neg1.pkl

DEVICE=auto
JOBS=1
NUM_WORKERS=0

RF_THRESHOLD=0.40
RF_NFFT=2048
RF_HOP=1024
RF_NMFCC=13
INCLUDE_DELTAS=1
```

`BENCHMARK_CORPUS_BASE` may remain as a supported override for compatibility,
but its local default is `DATA_ROOT`.

No scheduler variables may remain.

### 6.3 Training and benchmark JSON

Keep `tools/train_variants.json`, but remove all path and scheduler fields.
It should contain only training/scientific defaults used to fill generated
configs. Paths come from the shared configuration layer.

Preserve the current defaults:

- sequence length: `400` ms;
- FFT: `2048`;
- FFT hop: `1024`;
- sample rate: `48000`;
- 40 maximum epochs;
- evaluation every 2 epochs;
- batch size 16;
- learning rate `1e-5`;
- ResNet-18;
- 2 classes;
- frequency range 0–4000 Hz;
- the remaining values in the current `TEMPLATE_CFG`.

Keep `tools/benchmark_variants.json` as the source of benchmark combinations.
Validate every item:

- `seq_len > 0`;
- `hop > 0`;
- `hop <= seq_len`;
- `0 <= threshold <= 1`;
- generated tags are unique.

## 7. Canonical command and Make target contract

Implement the following commands. Every Make target must delegate to the
matching Python command and propagate its exit code.

| User operation | Python CLI | Make target |
| --- | --- | --- |
| Show help | `python tools/pipeline.py --help` | `make help` |
| Preflight | `python tools/pipeline.py doctor` | `make doctor` |
| Show resolved config | `python tools/pipeline.py config` | `make env-print` |
| Index a corpus | `python tools/pipeline.py data-index --corpus NAME` | `make data-index CORPUS=NAME` |
| Prepare training datasets | `python tools/pipeline.py data-prepare --corpus NAME` | `make data-prepare CORPUS=NAME` |
| Count dataset files | `python tools/pipeline.py data-count` | `make data-count` |
| Generate training configs | `python tools/pipeline.py training-configs` | `make training-configs` |
| Run all training configs | `python tools/pipeline.py training-run` | `make training-run` |
| Generate and run training | `python tools/pipeline.py train` | `make train` |
| Generate benchmark configs | `python tools/pipeline.py benchmark-configs` | `make benchmark-configs` |
| Run prediction configs | `python tools/pipeline.py prediction-run` | `make prediction-run` |
| Run evaluation and indexes | `python tools/pipeline.py evaluation-run` | `make eval-run` |
| Generate RF configs | `python tools/pipeline.py rf-configs` | `make rf-configs` |
| Run RF configs | `python tools/pipeline.py rf-run` | `make rf-run` |
| Extract cutouts | `python tools/pipeline.py cutouts --stage postrf` | `make cutouts` |
| Build metrics | `python tools/pipeline.py metrics` | `make metrics` |
| Run core end to end | `python tools/pipeline.py all` | `make pipeline` |
| Inspect task state | `python tools/pipeline.py status` | `make status` |

Support these existing variable-style overrides in the Make wrappers:

- `CORPUS`;
- `PREDICT_IN`;
- `DEVICE`;
- `JOBS`;
- `MAX_CONC` as a deprecated alias of `JOBS` for one release;
- `STAGE`;
- `FORCE`;
- `DRYRUN`, `KEEP_CHECKPOINTS`, `KEEP_JOBLOGS`, and `TB_WIPE` for cleanup.

Do not keep `training-submit`, `gpu-predict`, `eval-batches`, `rf-batches`,
`rf-filter`, `watch`, `upload`, or `upload-all`. Their semantics are
scheduler/cluster-specific. Document the migration mapping in the README.

`env-check` may remain as a compatibility alias of `doctor`, but it must no
longer require `.env`; local defaults are valid.

## 8. Stage specifications

### 8.1 Doctor / preflight

`doctor` is read-only except that it may create and remove a small temporary
file inside an already-configured output directory to verify write access.

It must report and validate:

- Python version is 3.11;
- the process is using the intended virtual environment, with a warning rather
  than a hard failure if not;
- required Python packages import and their versions;
- `soundfile` can query its libsndfile version;
- repository, data, training, benchmark, source, and RF-model paths after
  resolution;
- requested and resolved PyTorch device;
- a small tensor can be allocated on the resolved device;
- training and benchmark corpus directories exist;
- expected corpus subdirectories are present;
- configured output roots are writable;
- the bundled RF model exists, loads, exposes `predict_proba`, has class `1`,
  and expects the features produced by `rf_infer.py`;
- any discovered training datasets have `train.csv`, `val.csv`, and
  `test.csv`;
- any discovered model artifacts are readable;
- free disk space is printed for the data/output filesystem.

Use an error summary at the end rather than aborting at the first failed check.
Exit 0 only when all required checks pass. Optional accelerator unavailability
is not an error when `DEVICE=auto` resolves to CPU.

### 8.2 Local data placement and corpus indexing

Delete the remote upload workflow. Users place or copy their data directly
under `DATA_ROOT`.

Expected layout:

```text
data/
  training_corpus_v1/
    raw_recordings/              # optional when all references can use clips
    labelled_recordings/
      <raw-name>.wav_<clip-start>_<clip-end>.wav
    segmented/
      <clip-name>.wav_<hum-start>_<hum-end>Q<quality>.wav
  benchmark_corpus_v1/
    raw_recordings/              # optional
    labelled_recordings/
    segmented/
```

`data-index` must call the existing indexer in-process or through a checked
child process and preserve its output schema. It must:

- default to the configured training corpus only when the caller omits
  `--corpus`;
- accept an absolute corpus path as an advanced alternative;
- print the exact output file;
- validate the resulting JSON has `meta`, `distribution`, and `entries`;
- fail if referenced clip or hum files are missing.

The current indexer may rename known malformed filenames. The final guide must
state this clearly before the command is shown. Do not add unrelated filename
normalization rules.

### 8.3 Dataset preparation

`data-prepare` must preserve all currently configured strategy behavior and
outputs.

Required corrections:

- remove the duplicated `out_dir` deletion/creation block;
- validate every active strategy before deleting or writing any dataset;
- ensure the source index and all referenced audio are valid before replacing
  a prior `dataset_*` directory;
- build into a temporary sibling directory and perform a recoverable
  same-filesystem swap only after success: rename the old directory to a
  temporary backup, rename the completed new directory into place, restore the
  backup if the second rename fails, then remove the backup;
- keep deterministic ordering wherever filesystem enumeration currently makes
  it unstable;
- retain optional `--generate-spectrograms`;
- keep split CSVs as one filename per row with no header;
- validate that all three split CSVs exist and every referenced WAV exists;
- retain `variant_index.json`, selection tables, and the current noise-overlap
  report.

Do not change split fractions, seed use, quality filtering, or noise mining in
this migration.

### 8.4 Training config generation

Refactor `tools/training_factory.py` so it only creates:

```text
TRAINING/cfg/<variant>/alpaca_server.cfg
```

For every sorted `dataset_*` directory under `TRAINING_DATA_ROOT`:

- retain the current variant naming
  `v<1-based-index>_<dataset-name-without-dataset_>`;
- generate absolute normalized local paths;
- write run outputs under
  `TRAINING_ROOT/models/<variant>/{models,checkpoints,logs,summaries}`;
- use the configured device;
- use configured `NUM_WORKERS`;
- validate each dataset's split CSVs;
- write files atomically;
- remove stale generated config directories that no longer correspond to a
  dataset only when `--prune` is explicitly supplied.

Do not create `TRAINING/jobs/`, job logs, or a launcher.

The tracked
`TRAINING/cfg/v1_clipwise_balanced_nph_2/alpaca_server.cfg` is a stale generated
artifact. Delete it from version control and ignore generated `TRAINING/cfg/`
contents.

### 8.5 Local training

`training-run` must discover sorted
`TRAINING/cfg/*/alpaca_server.cfg` files and run each through
`TRAINING/start_training.py`.

Before each task:

- validate config syntax;
- validate data and split files;
- create configured output directories;
- validate that the selected device is usable;
- reject an empty task list.

Completion validation requires a nonempty:

```text
TRAINING_ROOT/models/<variant>/models/ANIMAL-SPOT.pk
```

Keep `start_from_scratch=true` as the generated scientific default. Add
`--resume-training` / `RESUME_TRAINING=1`, which must generate or temporarily
apply `start_from_scratch=false` so the existing checkpoint path is used. Do
not claim task-state resume can recover an interrupted training task unless
checkpoint resume is enabled.

Refactor `TRAINING/start_training.py` to:

- use the shared key/value config parser;
- preserve true-as-flag and false-as-omitted semantics;
- invoke `ANIMAL-SPOT/main.py` with `sys.executable` and an argument list;
- use `subprocess.run(..., check=True)`;
- support spaces in every path;
- return the child exit code;
- avoid duplicate logger handlers on repeated in-process tests.

### 8.6 Benchmark config generation

Refactor `tools/benchmark_factory.py` so it creates only:

```text
BENCHMARK/cfg/<model>/<variant>/predict.cfg
BENCHMARK/cfg/<model>/<variant>/eval.cfg
BENCHMARK/runs/<model>/<variant>/prediction/
BENCHMARK/runs/<model>/<variant>/evaluation/
```

Preserve model discovery under either:

```text
TRAINING_ROOT/models/<variant>/
TRAINING_ROOT/runs/models/<variant>/
```

Prefer, in order:

1. `models/ANIMAL-SPOT.pk`;
2. another sorted `models/*.pk`;
3. a sorted `models/*.pt` or `models/*.pth`;
4. the newest checkpoint artifact.

Print the chosen model artifact for every variant. Fail if no model is found;
do not write an empty benchmark tree.

Prediction input resolution:

- `--predict-in` / `PREDICT_IN` wins;
- relative paths resolve from repository root;
- otherwise use
  `DATA_ROOT/BENCHMARK_CORPUS/labelled_recordings`;
- validate the input exists and contains at least one top-level `.wav`, because
  current prediction is non-recursive;
- validate that each input WAV produces a unique `Path(filename).stem`;
- preserve one model × benchmark-variant run per config.

Generated `predict.cfg` must preserve current settings except that it uses the
configured request, such as `device=auto`, instead of `no_cuda=false`. Device
resolution happens at execution time so regenerated configs remain portable
between local machines.

Generated `eval.cfg` must preserve the current prediction directory, annotation
directory, threshold, and `noise_in_anno=false`.

Do not create `BENCHMARK/jobs/` or any launcher.

### 8.7 Local prediction

`prediction-run` must discover sorted `predict.cfg` files and execute
`PREDICTION/start_prediction.py` once per config.

Refactor `PREDICTION/start_prediction.py` with the same safe config parsing,
argument-list subprocess, checked return code, path quoting, and logger fixes as
the training wrapper.

Refactor `ANIMAL-SPOT/predict.py` for the device contract in section 5.
Additionally:

- sort input WAV names for deterministic processing;
- validate sequence length and hop are positive;
- reject an empty input directory;
- create log/output directories before constructing loggers;
- keep prediction log text compatible with the evaluator;
- derive output basenames with `Path(file_name).stem`, not
  `file_name.split(".")[0]`, so `tape.wav_0_900.wav` becomes
  `tape.wav_0_900_predict_output.log` and remains uniquely traceable;
- close the per-file logger reliably even when an exception occurs;
- remove the unused `subprocess` import from the wrapper.

For a directory input, task completion requires exactly one readable
`*_predict_output.log` per top-level input WAV. The validator may tolerate
additional visualization files but not missing prediction logs.

### 8.8 Local evaluation and prediction indexing

Do not retain an evaluation batch-generation phase.

`evaluation-run` must, for every sorted `eval.cfg`:

1. run `EVALUATION/start_evaluation.py <eval.cfg>`;
2. derive the exact run root from the config hierarchy without string
   substitution tricks;
3. run `tools/build_pred_index.py <run-root>`;
4. validate annotations and index.

Refactor `EVALUATION/start_evaluation.py` only where required for robustness:

- use `pathlib.Path`;
- process prediction logs in sorted order;
- fail clearly on an empty prediction directory;
- parse config lines on the first `=`;
- keep current thresholding, interval merge, weighted CNN-logit aggregation,
  Raven columns, and noise omission behavior unchanged;
- use context managers for all files;
- propagate failures.

`tools/build_pred_index.py` must retain the current entry fields:

```json
{
  "uid": 1,
  "pred_path": "evaluation/annotations/example.annotation.result.txt",
  "tape": "example.wav",
  "start_s": 0.1,
  "end_s": 0.5,
  "dur_s": 0.4
}
```

Required index improvements:

- sort annotation paths;
- validate headers and intervals;
- write atomically;
- print the actual `evaluation/index.json` path;
- use timezone-aware UTC timestamps;
- reject malformed rows rather than silently producing partial success.

Completion requires:

- one annotation result per prediction log;
- `evaluation/index.json`;
- `meta.n_preds == len(entries)`;
- every entry has `end_s > start_s`;
- every `pred_path` exists.

Delete `tools/eval_factory.py` and `tools/run_evaluation.sh` after their useful
local behavior is covered by `pipeline.py`.

### 8.9 RF config generation and filtering

Refactor `tools/rf_factory.py` so it only writes one `rf.cfg` beside each
`eval.cfg`.

Use the exact configured RF model, defaulting to:

```text
RANDOM_FOREST/models/rf_actually_with_logits_neg1.pkl
```

Do not select a model based on file modification time. Reproducibility requires
an explicit path.

Preserve current RF defaults:

- threshold `0.40`;
- `n_fft=2048`;
- `hop=1024`;
- `n_mfcc=13`;
- deltas enabled.

For every config:

- derive the run root from model and variant;
- derive the audio directory from `predict.cfg`;
- require completed `evaluation/index.json` and annotation files before
  execution, although config generation itself may happen earlier;
- validate the RF model and expected feature columns;
- create no batch or launcher files.

`rf-run` executes sorted `rf.cfg` files through
`RANDOM_FOREST/rf_infer.py`.

Preserve:

- Raven robust features;
- MFCC means and standard deviations, including first/second deltas;
- optional `cnn_logit_mean`;
- alignment to `rf.feature_names_in_`;
- `predict_proba(... )[:, 1]`;
- current annotation and index schemas;
- feature CSVs for inspection.

Required robustness:

- validate selection-table row count equals feature row count and RF
  probability count;
- reject non-finite required model features instead of silently passing them to
  scikit-learn;
- write each table/index atomically;
- use timezone-aware UTC timestamps;
- report kept/total counts;
- do not suppress model-version incompatibility during `doctor`;
- document that joblib/pickle models must be trusted.

Completion requires `postrf/index.json`, all referenced annotations, and
`meta.n_entries == len(entries)`.

### 8.10 Local cutout extraction

Refactor `tools/cutouts_factory.py` into local task discovery/execution or fold
that behavior into `pipeline.py`. It must not use Jinja templates, generate
launchers, or call the shell.

Support:

```bash
python tools/pipeline.py cutouts --stage postrf
python tools/pipeline.py cutouts --stage evaluation
```

Preserve `tools/extract_hums.py` resolution and naming behavior.

For each run:

- select the stage index;
- resolve the audio root from `rf.cfg` or `predict.cfg`;
- validate every interval before writing;
- keep frame-accurate `soundfile` reads;
- create output under `<stage>/cutouts`;
- skip only a validated unchanged task;
- fail the task if any indexed source WAV cannot be resolved.

Completion requires one cutout per index entry and a readable nonempty WAV for
each expected deterministic output filename. An index with zero entries is a
valid completed task and must produce an empty cutout directory.

### 8.11 Metrics

Implement `tools/evaluate_benchmark.py`; do not leave the Make target pointing
to missing code.

CLI:

```bash
python tools/evaluate_benchmark.py \
  --gt data/benchmark_corpus_v1/corpus_index.json \
  --runs BENCHMARK/runs \
  --iou 0.40 \
  --layer both \
  --out BENCHMARK/metrics.csv \
  --per-tape-out BENCHMARK/metrics_per_tape.csv
```

Supported layers are `cnn`, `rf`, and `both`, mapping to
`evaluation/index.json` and `postrf/index.json`.

Ground-truth mapping:

- group corpus entries by `Path(entry["clip_path"]).name`;
- use `clip_start_s` and `clip_end_s` for predictions made over
  `labelled_recordings`;
- validate that prediction `tape` names resolve to a ground-truth group;
- report unmatched/unknown tape names as errors, not as zero-ground-truth
  negatives.

Event matching:

- interval IoU is
  `intersection_duration / union_duration`;
- candidates require IoU greater than or equal to `--iou`;
- produce a deterministic one-to-one matching that maximizes total IoU
  (Hungarian assignment via the existing SciPy dependency is preferred);
- count matched pairs as TP, unmatched predictions as FP, and unmatched ground
  truth as FN;
- handle empty prediction and empty ground-truth groups without division
  errors;
- use zero for precision/recall/F1 when its denominator is zero and include raw
  counts so the interpretation is explicit.

Aggregate CSV columns:

```text
model,variant,layer,iou_threshold,n_tapes,n_gt,n_pred,tp,fp,fn,precision,recall,f1,mean_matched_iou
```

Per-tape CSV columns:

```text
model,variant,layer,tape,iou_threshold,n_gt,n_pred,tp,fp,fn,precision,recall,f1,mean_matched_iou
```

Sort rows by model, variant, layer, then tape. Write atomically. Include both
CNN and RF rows when RF output exists; if RF is requested but absent, fail
unless `--allow-missing-rf` is explicitly supplied.

Keep `tools/compare_rf_vs_cnn.py` only if it is renamed/documented as a
prediction-count diagnostic and tested. It must not be presented as scientific
performance metrics.

### 8.12 Status and cleanup

`status` must summarize local task state, not a scheduler queue. Show:

- task counts by stage and status;
- failed task IDs and their log paths;
- currently marked-running tasks;
- latest training/prediction/evaluation/RF logs;
- missing expected outputs for state entries marked succeeded.

Retain cleanup functionality with existing safety controls, but update paths to
the actual local layout.

- `DRYRUN=1` prints exact paths and performs no deletion.
- Refuse to clean an empty path, repository root, home directory, filesystem
  root, or a path outside the resolved training/benchmark roots.
- `clean-benchmark` removes generated benchmark configs, runs, local logs, and
  local state.
- training cleanup continues to support logs, old job-log-equivalent pipeline
  logs, summaries, checkpoints, cache, bytecode, and empty directories.
- Rename `KEEP_JOBLOGS` in new docs to `KEEP_PIPELINE_LOGS`; accept the old
  variable as a temporary alias.
- Print what was removed.

## 9. Final local directory contract

```text
ANIMAL-SPOT-alpaca/
  .env.example
  Makefile
  requirements.txt
  requirements-dev.txt
  data/
    training_corpus_v1/
      corpus_index.json
      dataset_<strategy>/
        train.csv
        val.csv
        test.csv
        variant_index.json
        selection_tables/
    benchmark_corpus_v1/
      corpus_index.json
      labelled_recordings/
      segmented/
  TRAINING/
    cfg/
      <model-variant>/alpaca_server.cfg
    runs/
      models/
        <model-variant>/
          models/ANIMAL-SPOT.pk
          checkpoints/
          logs/
          summaries/
      cache/
    pipeline_logs/
    pipeline_state/
  BENCHMARK/
    cfg/
      <model-variant>/<benchmark-variant>/
        predict.cfg
        eval.cfg
        rf.cfg
    runs/
      <model-variant>/<benchmark-variant>/
        prediction/
          logs/
          output/
        evaluation/
          annotations/
          index.json
          cutouts/
        postrf/
          annotations/
          features_py/
          index.json
          cutouts/
    pipeline_logs/
    pipeline_state/
    metrics.csv
    metrics_per_tape.csv
```

Generated configs, runs, state, logs, metrics, data, and cutouts should be
gitignored. Source templates, code, tests, `.env.example`, and documentation
remain tracked.

## 10. Dependency and installation requirements

Keep runtime versions reproducible. The bundled RF model was serialized with
scikit-learn 1.6.1, so retain `scikit-learn==1.6.1` unless the model is
deliberately re-exported and parity-tested.

Audit `requirements.txt` against actual imports and:

- keep runtime packages only;
- remove Jinja2 if no remaining source uses it after batch-template removal;
- retain compatible PyTorch and torchvision pins;
- add no scheduler or SSH dependencies;
- add `requirements-dev.txt` with at least `pytest` and any test-only tooling;
- document CPU, CUDA, and MPS installation considerations without requiring a
  GPU;
- document libsndfile as the only likely native audio dependency when a wheel
  does not bundle it.

`doctor` is the authoritative verification after installation.

Do not add Docker as the only supported execution method. A container may be a
future optional addition, but direct local Python execution must work.

## 11. File-by-file implementation plan

| Path | Required action |
| --- | --- |
| `Makefile` | Rewrite as thin local CLI wrappers; remove upload, scheduler submission, queue, batch-generation variables, and hard-coded paths; retain safe cleanup |
| `.env.example` | Add local defaults from section 6 |
| `.gitignore` | Ignore generated configs/runs/logs/state/metrics while retaining source and examples |
| `requirements.txt` | Audit runtime dependencies and preserve RF compatibility |
| `requirements-dev.txt` | Add test dependencies |
| `tools/pipeline_config.py` | Add shared local config, path, env, and device handling |
| `tools/pipeline.py` | Add canonical orchestration, task execution, state, logs, resume, status, and `all` |
| `tools/training_factory.py` | Remove Slurm generation; generate validated training configs only |
| `tools/train_variants.json` | Remove all paths and Slurm fields; keep scientific defaults |
| `tools/benchmark_factory.py` | Remove duplicate import/default assignment and all batch generation; keep model/config discovery |
| `tools/eval_factory.py` | Delete after local orchestration covers evaluation |
| `tools/run_evaluation.sh` | Delete after local orchestration covers its behavior |
| `tools/rf_factory.py` | Remove cluster fallback and batch generation; use explicit local RF model |
| `tools/cutouts_factory.py` | Replace submission behavior with local discovery/execution, or remove after folding into pipeline CLI |
| `tools/evaluate_benchmark.py` | Add deterministic event metrics implementation |
| `tools/compare_rf_vs_cnn.py` | Clarify as count diagnostic or remove |
| `TRAINING/start_training.py` | Safe config parsing and checked list-based subprocess |
| `PREDICTION/start_prediction.py` | Safe config parsing and checked list-based subprocess |
| `ANIMAL-SPOT/main.py` | Correct `auto/cpu/cuda/mps` device handling and CUDA-only pinning |
| `ANIMAL-SPOT/predict.py` | Add full device handling, map-location, deterministic files, validation, reliable closure |
| `EVALUATION/start_evaluation.py` | Deterministic robust file/config handling without changing scoring semantics |
| `RANDOM_FOREST/rf_infer.py` | Add validation/atomic writes while preserving features and model behavior |
| `tools/build_pred_index.py` | Deterministic validated atomic index generation |
| `tools/extract_hums.py` | Preserve algorithm; add output validation hooks as needed |
| `data_preprocessing/prepare_dataset.py` | Remove duplicate destructive block; validate before atomic replacement |
| `data_preprocessing/upload_datasets.sh` | Delete |
| `TRAINING/cfg/v1_clipwise_balanced_nph_2/alpaca_server.cfg` | Delete tracked generated cluster config |
| `TRAINING/example_training_config.cfg` | Replace personal paths/device flag with portable documented placeholders |
| `PREDICTION/example_pred_config.cfg` | Replace personal paths/device flag with portable documented placeholders |
| `EVALUATION/example_eval_config.cfg` | Replace personal paths with portable documented placeholders |
| `docs/new_PIPELINE.md` | Delete empty competing file |
| `README.md` | Replace HPC quick start with local quick start, target migration table, device/setup notes, and link here |
| `docs/PIPELINE.md` | After implementation, retain the detailed user guide plus a clearly marked maintainer/acceptance appendix; remove “future tense” where work is complete |
| `tests/` | Add unit and integration coverage from section 12 |

## 12. Test plan

### 12.1 Unit tests

Add tests for:

- `.env` parsing, precedence, quoting, expansion, relative paths, and paths
  containing spaces;
- device resolution for CPU, unavailable explicit CUDA/MPS, automatic CUDA,
  automatic MPS, and CPU fallback;
- training dataset discovery and stable variant numbering;
- model artifact discovery priority;
- benchmark variant validation and unique tags;
- key/value config conversion to argument lists;
- task state atomic writes and resume decisions;
- nonzero child exit propagation;
- prediction/evaluation/RF/cutout task discovery and sorted ordering;
- annotation parsing and `evaluation/index.json` schema;
- WAV resolution rules;
- IoU calculation, one-to-one matching, empty cases, and metric aggregation;
- RF feature alignment against the bundled model's
  `feature_names_in_` (90 features in the current artifact);
- cleanup path guards.

### 12.2 Integration smoke test

Create a generated temporary fixture rather than committing a large audio
corpus. It must contain enough small WAVs and annotations to exercise:

1. corpus index creation;
2. one dataset strategy;
3. one-epoch CPU training with tiny settings;
4. model artifact discovery;
5. one benchmark prediction config;
6. prediction on at least one WAV;
7. evaluation and index creation;
8. RF filtering with the bundled model;
9. evaluation and post-RF cutouts;
10. CNN and RF metric rows.

The fixture may override training hyperparameters for speed, but production
defaults must remain unchanged.

Mark genuinely slow tests, but keep a fast orchestration integration test in
the default suite.

### 12.3 Golden/parity tests

Before refactoring the scientific scripts, capture small-fixture outputs from
the current implementation. After refactoring, compare:

- generated training config values;
- generated prediction/evaluation config values;
- prediction log records within numeric tolerance;
- evaluation selection intervals and CNN-logit means;
- evaluation index entries, excluding generated timestamp;
- RF feature column names and numeric values within tolerance;
- RF kept selections and probabilities within tolerance;
- cutout sample rate, frame count, and samples;
- metrics against hand-calculated intervals.

Path changes, timestamps, and log formatting outside the evaluator's consumed
records may differ. Scientific results may not.

## 13. Acceptance criteria

The migration is complete only when all criteria below pass.

### 13.1 Static removal

Outside this specification and test fixtures explicitly checking rejection,
the following audit returns no matches:

```bash
git grep -nEi \
  'slurm|sbatch|squeue|#SBATCH|glogin|kisski|/projects/extern|/mnt/vast|SLURM_' \
  -- \
  ':!docs/PIPELINE.md'
```

There are no generated `.batch` or `.sbatch` files and no code that creates
them.

### 13.2 CLI and Make behavior

- `python tools/pipeline.py --help` exits 0.
- `make help` lists only implemented local targets.
- `python tools/pipeline.py config` works without `.env` and shows local
  defaults.
- `python tools/pipeline.py doctor --device cpu` passes on a correctly
  installed CPU-only machine with valid local data.
- Every Make target propagates a child failure.
- Paths containing spaces work.
- An empty model/config/task discovery is a clear nonzero failure.
- `status` is entirely local.

### 13.3 End-to-end behavior

On the synthetic CPU fixture:

```bash
python tools/pipeline.py all --device cpu --jobs 1
```

exits 0 and produces:

- a valid training corpus index;
- a prepared dataset with all split CSVs;
- a trained `ANIMAL-SPOT.pk`;
- benchmark prediction logs;
- Raven evaluation annotations;
- `evaluation/index.json`;
- RF feature CSVs and annotations;
- `postrf/index.json`;
- aggregate and per-tape metrics.

Running the same command again skips validated unchanged tasks. Running with
`--force` executes them again.

Running with `--with-cutouts` additionally creates the expected cutouts.

### 13.4 Tests and documentation

- The default test suite passes on CPU.
- Device-selection tests pass without requiring physical CUDA/MPS hardware.
- README commands match implemented targets exactly.
- Example configs contain no user-specific or cluster-specific paths.
- The only detailed pipeline guide is `docs/PIPELINE.md`.
- Every generated artifact in the guide matches the implemented directory
  contract.
- The guide states expected runtime differences: CPU training/prediction may be
  much slower than accelerator execution, but remain supported and correct.

## 14. Implementation sequence

Implement in this order so that the repository remains testable:

1. Add tests that capture current scientific outputs on a tiny fixture.
2. Add shared config/device helpers and their unit tests.
3. Fix CPU/CUDA/MPS behavior in training and prediction.
4. Refactor the two config launchers to checked subprocesses.
5. Strip scheduler generation from training and benchmark factories.
6. Add local orchestration, logs, state, and stage validators.
7. Convert evaluation, RF, and cutout discovery to local execution.
8. Implement the missing metrics tool.
9. Rewrite Make targets and cleanup guards.
10. Remove cluster-only scripts, stale generated files, and old variables.
11. Update dependencies, example configs, `.env.example`, `.gitignore`, and
    README.
12. Run unit, integration, parity, static-removal, and end-to-end acceptance
    checks.

Do not declare completion after merely making the Makefile invoke commands
sequentially. Completion requires scheduler code removal, correct CPU/device
behavior, the missing metrics implementation, resumable local orchestration,
tests, and documentation parity.

## 15. Migration map for existing users

The final README must include this mapping:

| Previous command | Local replacement |
| --- | --- |
| `make training-configs` | unchanged; now generates configs only |
| `make training-submit` | `make training-run` |
| `make train` | unchanged; now generates and runs locally |
| `make benchmark-configs` | unchanged; now generates configs only |
| `make gpu-predict` | `make prediction-run DEVICE=auto` |
| `make eval-batches` | removed; no generation phase is needed |
| `make eval-run` | unchanged; now evaluates and indexes locally |
| `make rf-batches` | `make rf-configs` |
| `make rf-filter` or documented `make rf-run` | `make rf-run` |
| `make cutouts` | unchanged; now executes locally |
| `make metrics` | unchanged; now calls the implemented metrics tool |
| `make watch` | `make status` |
| `make upload ...` | copy/move data directly into local `DATA_ROOT` |

The final documentation must not imply that a GPU is required. It should state
that CUDA or MPS can improve speed, while CPU execution is the portable
baseline.
