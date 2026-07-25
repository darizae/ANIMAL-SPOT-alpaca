#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.pipeline_config import (
    atomic_write_text,
    load_pipeline_config,
    resolve_repo_path,
    validate_benchmark_variants,
)


PREDICT_TEMPLATE = textwrap.dedent(
    """\
    ######################################################################
    # ANIMAL-SPOT PREDICTION CONFIG FILE
    # Generated locally by tools/benchmark_factory.py.
    # Inline comments explain every setting so the generated file remains
    # readable and reusable.
    ######################################################################

    ################
    ### src_dir = Directory containing the ANIMAL-SPOT source tree.
    ################
    src_dir={src_dir}

    ################
    ### debug = Enable detailed prediction logging.
    ################
    debug=true

    ################
    ### model_path = Trained model or checkpoint used for inference.
    ################
    model_path={model_path}

    ################
    ### log_dir = Directory for prediction runner logs.
    ################
    log_dir={prediction_log_dir}

    ################
    ### output_dir = Directory for per-file *_predict_output.log files.
    ################
    output_dir={prediction_output_dir}

    ################
    ### sequence_len = Sliding-window inference context in seconds.
    ################
    sequence_len={sequence_len}

    ################
    ### hop = Sliding-window stride in seconds.
    ################
    hop={hop}

    ################
    ### threshold = Probability threshold for classifying a window as target.
    ################
    threshold={threshold}

    ################
    ### batch_size = Number of windows processed together. This stays at 1 by default.
    ################
    batch_size=1

    ################
    ### num_workers = DataLoader worker processes for prediction.
    ################
    num_workers=1

    ################
    ### device = Requested execution device. auto prefers CUDA, then MPS, then CPU.
    ################
    device={device}

    ################
    ### visualize = Export spectrogram visualizations when true.
    ################
    visualize=false

    ################
    ### jit_load = Load the model via torch.jit when true.
    ################
    jit_load=false

    ################
    ### min_max_norm = Use the same normalization mode as training.
    ################
    min_max_norm=true

    ################
    ### latent_extract = Export hidden-layer features when true.
    ################
    latent_extract=false

    ################
    ### input_file = Single WAV file or a directory of top-level WAV files to predict.
    ################
    input_file={predict_in}
    """
)


EVAL_TEMPLATE = textwrap.dedent(
    """\
    ######################################################################
    # ANIMAL-SPOT EVALUATION CONFIG FILE
    # Generated locally by tools/benchmark_factory.py.
    ######################################################################

    ################
    ### prediction_dir = Directory containing *_predict_output.log files.
    ################
    prediction_dir={prediction_output_dir}

    ################
    ### output_dir = Directory for Raven annotation result tables.
    ################
    output_dir={evaluation_output_dir}

    ################
    ### threshold = Threshold applied when turning prediction windows into selections.
    ################
    threshold={threshold}

    ################
    ### noise_in_anno = Include noise segments in exported annotations when true.
    ################
    noise_in_anno=false
    """
)


def candidate_run_roots(training_root: Path) -> list[Path]:
    candidates: list[Path] = []
    if (training_root / "models").is_dir():
        candidates.append(training_root)
    if (training_root / "runs" / "models").is_dir():
        candidates.append(training_root / "runs")
    deduped: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved not in seen:
            seen.add(resolved)
            deduped.append(resolved)
    return deduped


def choose_model_artifact(variant_dir: Path) -> Path:
    models_dir = variant_dir / "models"
    checkpoints_dir = variant_dir / "checkpoints"
    preferred = models_dir / "ANIMAL-SPOT.pk"
    if preferred.is_file():
        return preferred.resolve()

    sorted_pk = sorted(path.resolve() for path in models_dir.glob("*.pk") if path.is_file())
    if sorted_pk:
        return sorted_pk[0]

    sorted_pt = sorted(
        path.resolve()
        for pattern in ("*.pt", "*.pth")
        for path in models_dir.glob(pattern)
        if path.is_file()
    )
    if sorted_pt:
        return sorted_pt[0]

    checkpoint_candidates = sorted(
        (
            path.resolve()
            for pattern in ("*.pt", "*.pth", "*.pk")
            for path in checkpoints_dir.glob(pattern)
            if path.is_file()
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if checkpoint_candidates:
        return checkpoint_candidates[0]

    raise FileNotFoundError(f"No model artifact found under {variant_dir}")


def discover_model_artifacts(training_root: Path) -> list[tuple[str, Path]]:
    discovered: list[tuple[str, Path]] = []
    for run_root in candidate_run_roots(training_root):
        models_root = run_root / "models"
        for variant_dir in sorted(path for path in models_root.iterdir() if path.is_dir()):
            discovered.append((variant_dir.name, choose_model_artifact(variant_dir)))
    if not discovered:
        raise RuntimeError(f"No trained model variants found under {training_root}")
    return discovered


def resolve_predict_input(
    *,
    predict_in: str | None,
    repo_root: Path,
    benchmark_corpus_root: Path,
) -> Path:
    if predict_in:
        resolved = resolve_repo_path(predict_in, repo_root)
    else:
        resolved = (benchmark_corpus_root / "labelled_recordings").resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Prediction input does not exist: {resolved}")
    if resolved.is_file():
        if resolved.suffix.lower() != ".wav":
            raise ValueError(f"Prediction input file must be a .wav file: {resolved}")
        return resolved

    wavs = sorted(path for path in resolved.iterdir() if path.is_file() and path.suffix.lower() == ".wav")
    if not wavs:
        raise RuntimeError(f"Prediction input directory contains no top-level .wav files: {resolved}")

    stems = [path.stem for path in wavs]
    duplicates = sorted(stem for stem in set(stems) if stems.count(stem) > 1)
    if duplicates:
        raise ValueError(
            "Prediction input must yield unique Path(filename).stem values. Duplicates: "
            + ", ".join(duplicates)
        )
    return resolved.resolve()


def load_variants(path: Path) -> list[dict[str, object]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON array")
    return validate_benchmark_variants(data)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-root", default=None, help="Path to TRAINING or TRAINING/runs root")
    parser.add_argument("--benchmark-root", default=None, help="Path to BENCHMARK root")
    parser.add_argument("--variants-json", default="tools/benchmark_variants.json")
    parser.add_argument("--src-dir", default=None, help="Override ANIMAL-SPOT source directory")
    parser.add_argument("--predict-in", default=None, help="Absolute or repo-relative path to input WAV directory")
    parser.add_argument("--device", default=None, choices=["auto", "cpu", "cuda", "mps"])
    args = parser.parse_args(argv)

    config = load_pipeline_config(overrides={"DEVICE": args.device} if args.device else None)
    training_root = resolve_repo_path(args.training_root, REPO_ROOT) if args.training_root else config.training_root
    benchmark_root = resolve_repo_path(args.benchmark_root, REPO_ROOT) if args.benchmark_root else config.benchmark_root
    src_dir = resolve_repo_path(args.src_dir, REPO_ROOT) if args.src_dir else config.src_dir
    variants = load_variants(resolve_repo_path(args.variants_json, REPO_ROOT))
    predict_in = resolve_predict_input(
        predict_in=args.predict_in or None,
        repo_root=REPO_ROOT,
        benchmark_corpus_root=config.benchmark_corpus_root,
    )

    model_artifacts = discover_model_artifacts(training_root)
    cfg_root = benchmark_root / "cfg"
    cfg_root.mkdir(parents=True, exist_ok=True)

    written_predict: list[Path] = []
    written_eval: list[Path] = []
    for model_name, model_path in model_artifacts:
        print(f"{model_name}: {model_path}")
        for variant in variants:
            tag = str(variant["tag"])
            run_root = benchmark_root / "runs" / model_name / tag
            cfg_dir = cfg_root / model_name / tag
            prediction_log_dir = run_root / "prediction" / "logs"
            prediction_output_dir = run_root / "prediction" / "output"
            evaluation_output_dir = run_root / "evaluation" / "annotations"
            for path in (
                prediction_log_dir,
                prediction_output_dir,
                evaluation_output_dir,
            ):
                path.mkdir(parents=True, exist_ok=True)

            predict_cfg = PREDICT_TEMPLATE.format(
                src_dir=src_dir.resolve(),
                model_path=model_path.resolve(),
                prediction_log_dir=prediction_log_dir.resolve(),
                prediction_output_dir=prediction_output_dir.resolve(),
                sequence_len=variant["seq_len"],
                hop=variant["hop"],
                threshold=variant["threshold"],
                device=config.device,
                predict_in=predict_in,
            )
            predict_cfg_path = cfg_dir / "predict.cfg"
            atomic_write_text(predict_cfg_path, predict_cfg)
            written_predict.append(predict_cfg_path)

            eval_cfg = EVAL_TEMPLATE.format(
                prediction_output_dir=prediction_output_dir.resolve(),
                evaluation_output_dir=evaluation_output_dir.resolve(),
                threshold=variant["threshold"],
            )
            eval_cfg_path = cfg_dir / "eval.cfg"
            atomic_write_text(eval_cfg_path, eval_cfg)
            written_eval.append(eval_cfg_path)

    print(f"Generated {len(written_predict)} prediction config file(s).")
    print(f"Generated {len(written_eval)} evaluation config file(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
