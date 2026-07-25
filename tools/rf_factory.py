#!/usr/bin/env python3
from __future__ import annotations

import argparse
import joblib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.pipeline_config import atomic_write_text, load_pipeline_config


def parse_key_value_config(path: Path) -> dict[str, str]:
    config: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        config[key.strip()] = value.strip()
    return config


def validate_rf_model(path: Path) -> None:
    model = joblib.load(path)
    if not hasattr(model, "predict_proba"):
        raise TypeError(f"RF model lacks predict_proba: {path}")
    if not hasattr(model, "classes_") or 1 not in set(model.classes_):
        raise ValueError(f"RF model must expose class 1: {path}")
    if not hasattr(model, "feature_names_in_"):
        raise ValueError(f"RF model lacks feature_names_in_: {path}")


def discover_eval_configs(cfg_root: Path) -> list[Path]:
    configs = sorted(cfg_root.glob("*/*/eval.cfg"))
    if not configs:
        raise RuntimeError(f"No eval.cfg files found under {cfg_root}")
    return configs


def infer_audio_dir(cfg_dir: Path) -> Path:
    predict_cfg = cfg_dir / "predict.cfg"
    if not predict_cfg.is_file():
        raise FileNotFoundError(f"Missing predict.cfg next to {cfg_dir}")
    config = parse_key_value_config(predict_cfg)
    if "input_file" not in config or not config["input_file"]:
        raise ValueError(f"{predict_cfg} lacks input_file")
    input_path = Path(config["input_file"]).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Prediction input does not exist: {input_path}")
    return input_path if input_path.is_dir() else input_path.parent


def render_rf_config(
    *,
    run_root: Path,
    audio_dir: Path,
    rf_model: Path,
    rf_threshold: float,
    n_fft: int,
    hop: int,
    n_mfcc: int,
    include_deltas: bool,
) -> str:
    return "\n".join(
        [
            "######################################################################",
            "# RANDOM FOREST POST-FILTER CONFIG FILE",
            "# Generated locally by tools/rf_factory.py.",
            "######################################################################",
            "",
            "################",
            "### run_root = Benchmark run directory containing evaluation outputs.",
            "################",
            f"run_root={run_root.resolve()}",
            "",
            "################",
            "### audio_dir = Directory used to resolve the original source WAVs.",
            "################",
            f"audio_dir={audio_dir.resolve()}",
            "",
            "################",
            "### rf_model_path = Trusted joblib/pickle RF model used for post-filtering.",
            "################",
            f"rf_model_path={rf_model.resolve()}",
            "",
            "################",
            "### rf_threshold = Probability threshold applied to RF predictions.",
            "################",
            f"rf_threshold={rf_threshold}",
            "",
            "################",
            "### n_fft = FFT window size used while computing RF audio features.",
            "################",
            f"n_fft={n_fft}",
            "",
            "################",
            "### hop = FFT hop length used while computing RF audio features.",
            "################",
            f"hop={hop}",
            "",
            "################",
            "### n_mfcc = Number of MFCC coefficients used for RF features.",
            "################",
            f"n_mfcc={n_mfcc}",
            "",
            "################",
            "### include_deltas = Include first and second MFCC deltas when true.",
            "################",
            f"include_deltas={'true' if include_deltas else 'false'}",
            "",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.parse_args(argv)

    config = load_pipeline_config()
    validate_rf_model(config.rf_model)

    cfg_root = config.benchmark_root / "cfg"
    written_paths: list[Path] = []
    for eval_cfg in discover_eval_configs(cfg_root):
        cfg_dir = eval_cfg.parent
        model_name = cfg_dir.parent.name
        variant_name = cfg_dir.name
        run_root = config.benchmark_root / "runs" / model_name / variant_name
        audio_dir = infer_audio_dir(cfg_dir)
        rf_cfg_path = cfg_dir / "rf.cfg"
        atomic_write_text(
            rf_cfg_path,
            render_rf_config(
                run_root=run_root,
                audio_dir=audio_dir,
                rf_model=config.rf_model,
                rf_threshold=config.rf_threshold,
                n_fft=config.rf_nfft,
                hop=config.rf_hop,
                n_mfcc=config.rf_nmfcc,
                include_deltas=config.include_deltas,
            ),
        )
        written_paths.append(rf_cfg_path)

    print(f"RF model: {config.rf_model}")
    print(f"Generated {len(written_paths)} RF config file(s).")
    for path in written_paths:
        print(path.relative_to(REPO_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
