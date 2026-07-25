# Local Pipeline Guide

## Overview

`tools/pipeline.py` is the canonical interface for the repository. It runs every stage locally, writes task logs and task state, and skips validated unchanged stage tasks unless `--force` is supplied.

The Makefile is only a thin wrapper around the same CLI.

## Installation

Linux and macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
cp .env.example .env
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
```

`doctor` is the first command to run after installation.

The tracked example configs in `TRAINING/`, `PREDICTION/`, and `EVALUATION/`, plus the generated configs under `TRAINING/cfg/` and `BENCHMARK/cfg/`, keep inline explanatory comments for every setting. Read those config files directly when you need parameter-level guidance.

## Devices

Every stage supports `--device {auto,cpu,cuda,mps}` through the shared configuration layer.

- `cpu` always uses CPU.
- `cuda` requires `torch.cuda.is_available()`.
- `mps` requires Apple Metal Performance Shaders.
- `auto` prefers CUDA, then MPS, then CPU.

CPU execution is supported end to end. It is usually much slower than CUDA or MPS training and prediction, but it remains the portable baseline.

## Data Placement

Before building a corpus index, note that `data_preprocessing/build_alpaca_index.py` may rename a small set of known malformed filenames in-place so the index stays consistent.

Expected local layout:

```text
data/
  training_corpus_v1/
    raw_recordings/            # optional
    labelled_recordings/
      <raw-name>.wav_<clip-start>_<clip-end>.wav
    segmented/
      <clip-name>.wav_<hum-start>_<hum-end>Q<quality>.wav
  benchmark_corpus_v1/
    raw_recordings/            # optional
    labelled_recordings/
    segmented/
```

The default `.env.example` resolves:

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

`TRAINING_DATA_ROOT` must resolve to the training corpus directory that will contain `dataset_*`.

## Commands

CLI commands:

```bash
python tools/pipeline.py doctor
python tools/pipeline.py config
python tools/pipeline.py data-index --corpus training_corpus_v1
python tools/pipeline.py data-prepare --corpus training_corpus_v1
python tools/pipeline.py data-count
python tools/pipeline.py training-configs
python tools/pipeline.py training-run
python tools/pipeline.py train
python tools/pipeline.py benchmark-configs
python tools/pipeline.py prediction-run
python tools/pipeline.py evaluation-run
python tools/pipeline.py rf-configs
python tools/pipeline.py rf-run
python tools/pipeline.py cutouts --stage cnn
python tools/pipeline.py cutouts --stage rf --concat
python tools/pipeline.py metrics
python tools/pipeline.py status
python tools/pipeline.py all
```

Matching Make targets:

```bash
make doctor
make env-print
make data-index CORPUS=training_corpus_v1
make data-prepare CORPUS=training_corpus_v1
make data-count
make training-configs
make training-run
make train
make benchmark-configs
make prediction-run
make eval-run
make rf-configs
make rf-run
make cutouts STAGE=cnn
make cutouts STAGE=rf CONCAT=1
make metrics
make status
make pipeline
```

Useful overrides:

```bash
python tools/pipeline.py all --device cpu --jobs 1
python tools/pipeline.py all --force
python tools/pipeline.py all --with-cutouts
make cutouts STAGE=cnn CONCAT=1
python tools/pipeline.py cutouts --stage cnn --concat --concat-gap-ms 250
python tools/pipeline.py benchmark-configs --predict-in /absolute/path/to/wavs
python tools/pipeline.py training-run --resume-training
```

## End-To-End Flow

`python tools/pipeline.py all` runs:

1. `doctor`
2. training corpus indexing if needed
3. training dataset preparation if needed
4. training config generation
5. local training tasks
6. benchmark corpus indexing if needed
7. benchmark config generation
8. local prediction tasks
9. local evaluation tasks and prediction indexing
10. RF config generation and RF filtering tasks
11. metrics

`all` skips validated unchanged task-based stages by default. `--force` reruns them.

Cutouts are optional because they can consume substantial disk space. `python tools/pipeline.py cutouts --stage cnn` exports cutouts from the model inference selections before RF filtering, `python tools/pipeline.py cutouts --stage rf` exports post-RF cutouts, and `python tools/pipeline.py all --with-cutouts` runs both cutout stages after metrics.

`--concat` adds a concatenated bundle under `<stage>/cutouts/exports/`. That bundle contains:

- `cutouts_concatenated.wav`
- `cutouts_concatenated.json`
- `cutouts_concatenated.raven.tsv`

The JSON sidecar maps each concatenated segment back to its source tape and original time bounds. The Raven TSV uses the concatenated timeline so you can inspect or annotate the stitched export directly. `--concat-gap-ms` controls the silence inserted between consecutive segments.

## Task Logs And State

Training task artifacts:

```text
TRAINING/
  pipeline_logs/
  pipeline_state/
```

Benchmark task artifacts:

```text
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

Each task state JSON records:

- stage
- task ID
- config path
- config SHA-256
- executed command
- start and finish timestamps
- return code
- log path
- expected outputs

`python tools/pipeline.py status` summarizes local task state and reports failed or stale tasks.

## Output Layout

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
            exports/
        postrf/
          annotations/
          features_py/
          index.json
          cutouts/
            exports/
    pipeline_logs/
    pipeline_state/
    metrics.csv
    metrics_per_tape.csv
```

Generated configs, runs, logs, state, metrics, cutouts, and data outputs are gitignored.

## Make Migration Map

| Previous command | Local replacement |
| --- | --- |
| `make training-configs` | unchanged; now generates configs only |
| `make training-submit` | `make training-run` |
| `make train` | unchanged; now generates and runs locally |
| `make benchmark-configs` | unchanged; now generates configs only |
| `make gpu-predict` | `make prediction-run DEVICE=auto` |
| `make eval-batches` | removed |
| `make eval-run` | unchanged; now evaluates and indexes locally |
| `make rf-batches` | `make rf-configs` |
| `make rf-filter` or documented `make rf-run` | `make rf-run` |
| `make cutouts` | unchanged; now executes locally |
| `make metrics` | unchanged; now calls the implemented metrics tool |
| `make watch` | `make status` |
| `make upload ...` | copy or move data directly into local `DATA_ROOT` |

## Maintainer Appendix

- `tools/pipeline.py` is the orchestration entrypoint.
- `tools/pipeline_config.py` owns repo-root discovery, `.env` parsing, configuration precedence, and device resolution.
- `tools/training_factory.py`, `tools/benchmark_factory.py`, and `tools/rf_factory.py` generate scientific configs only.
- `tools/evaluate_benchmark.py` computes event-level CNN and RF metrics with one-to-one IoU matching.
- The bundled RF model is a trusted local artifact serialized with scikit-learn `1.6.1`.
