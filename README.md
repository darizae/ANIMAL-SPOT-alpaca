# ANIMAL-SPOT-alpaca

Local ANIMAL-SPOT pipeline for alpaca-hum training, benchmarking, RF filtering, cutouts, and metrics.

## Quick Start

Before building a corpus index, note that `data_preprocessing/build_alpaca_index.py` may rename a small set of known malformed filenames in-place so the index stays consistent.

Linux and macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
cp .env.example .env

python tools/pipeline.py doctor
python tools/pipeline.py all
```

Make convenience wrappers:

```bash
make doctor
make pipeline
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
python tools\pipeline.py doctor
python tools\pipeline.py all
```

CPU is the portable baseline. `DEVICE=auto` prefers CUDA, then Apple MPS, then CPU. CUDA or MPS improve speed when available but are optional.

The tracked example configs in `TRAINING/`, `PREDICTION/`, and `EVALUATION/`, and the generated configs under `TRAINING/cfg/` and `BENCHMARK/cfg/`, include inline explanatory comments for every setting. Use them as the primary reference when adjusting stage parameters.

## Data Layout

Put corpora directly under `DATA_ROOT`:

```text
data/
  training_corpus_v1/
    raw_recordings/            # optional
    labelled_recordings/
    segmented/
  benchmark_corpus_v1/
    raw_recordings/            # optional
    labelled_recordings/
    segmented/
```

The default local settings live in `.env.example`. `TRAINING_DATA_ROOT` must point at the corpus directory that contains `dataset_*`.

## Commands

Primary CLI:

```bash
python tools/pipeline.py --help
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

`all` runs:

1. `doctor`
2. training corpus index
3. training dataset preparation
4. training config generation
5. local training
6. benchmark corpus index
7. benchmark config generation
8. local prediction
9. local evaluation and prediction indexing
10. RF config generation and local RF filtering
11. metrics

Cutouts are excluded by default because they can consume substantial disk space. Add `--with-cutouts` or `WITH_CUTOUTS=1` if you want both CNN-stage and post-RF cutouts generated during `all`. For explicit exports, `python tools/pipeline.py cutouts --stage cnn` creates per-event cutouts from model inference selections, `--stage rf` creates post-RF cutouts, and `--concat` adds a concatenated bundle under `<stage>/cutouts/exports/` with:

- `<basename>.wav`
- `<basename>.json`
- `<basename>.raven.tsv`

## Make Target Map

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

## Notes

- `doctor` is the authoritative install check.
- Generated configs, runs, logs, state, metrics, cutouts, and data outputs are ignored by git.
- The detailed local workflow and directory contract are in [docs/PIPELINE.md](docs/PIPELINE.md).
