from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.pipeline_config import atomic_write_json

sys.path.append(str(Path(__file__).resolve().parents[0]))
from audio_features import mfcc_summary, raven_robust_features


SEL_HEADER = [
    "Selection",
    "View",
    "Channel",
    "Begin time (s)",
    "End time (s)",
    "Low Freq (Hz)",
    "High Freq (Hz)",
    "CNN logit (mean)",
    "Sound type",
    "Comments",
]


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        handle.write(text)
        temp_path = Path(handle.name)
    temp_path.replace(path)


def atomic_write_dataframe(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temp_path = Path(handle.name)
    frame.to_csv(temp_path, index=False)
    temp_path.replace(path)


def parse_kv_cfg(path: Path) -> dict[str, str]:
    config: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        config[key.strip()] = value.strip()
    return config


def read_sel_table(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep="\t", dtype=str)
    if "CNN logit (mean)" not in frame.columns:
        frame["CNN logit (mean)"] = np.nan

    required = {"Selection", "Begin time (s)", "End time (s)", "Low Freq (Hz)", "High Freq (Hz)"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name} missing columns: {sorted(missing)}")

    for column in ["Begin time (s)", "End time (s)", "Low Freq (Hz)", "High Freq (Hz)"]:
        converted = pd.to_numeric(frame[column], errors="coerce")
        if converted.isna().any():
            raise ValueError(f"{path.name} has non-numeric values in {column}")
    return frame


def derive_wave_from_table_name(path: Path) -> str:
    stem = path.name.removesuffix(".annotation.result.txt")
    if stem.endswith("_predict_output.log"):
        return stem.removesuffix("_predict_output.log") + ".wav"
    if stem.endswith("_predict_output"):
        return stem.removesuffix("_predict_output") + ".wav"
    raise ValueError(f"Unexpected selection table filename: {path.name}")


def load_wave(audio_root: Path, wave_name: str) -> tuple[np.ndarray, int]:
    base = Path(wave_name).stem
    exact = audio_root / f"{base}.wav"
    if exact.exists():
        candidate = exact
    else:
        candidates = sorted(audio_root.glob(f"{base}.wav_*")) + sorted(audio_root.glob(f"{base}.WAV_*"))
        if not candidates:
            candidates = sorted(audio_root.glob(f"{base}*.wav")) + sorted(audio_root.glob(f"{base}*.WAV"))
        if not candidates:
            low = base.lower()
            candidates = [
                path for path in audio_root.iterdir()
                if path.is_file() and path.suffix.lower() == ".wav" and path.name.lower().startswith(low)
            ]
        if not candidates:
            raise FileNotFoundError(f"WAV not found for {wave_name} under {audio_root}")
        preferred = [path for path in candidates if path.name.lower().startswith(f"{base.lower()}.wav_")]
        candidate = sorted(preferred or candidates, key=lambda path: (len(path.name), path.name))[0]

    audio, sample_rate = sf.read(candidate, always_2d=False)
    if getattr(audio, "ndim", 1) > 1:
        audio = audio.mean(axis=1)
    return audio.astype(np.float32, copy=False), sample_rate


def align_features(frame: pd.DataFrame, model: object) -> pd.DataFrame:
    feature_frame = frame.drop(columns=[column for column in ["wave_file", "selection"] if column in frame.columns])
    if hasattr(model, "feature_names_in_"):
        for column in model.feature_names_in_:
            if column not in feature_frame.columns:
                feature_frame[column] = 0.0
        feature_frame = feature_frame[list(model.feature_names_in_)]
    return feature_frame


def validate_features(feature_frame: pd.DataFrame) -> None:
    numeric = feature_frame.apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy()).all():
        bad_columns = sorted(
            column for column in numeric.columns
            if not np.isfinite(numeric[column].to_numpy()).all()
        )
        raise ValueError(f"Non-finite RF feature values detected in columns: {bad_columns}")


def process_run(
    run_root: Path,
    audio_root: Path,
    rf_model_path: Path,
    rf_threshold: float,
    n_fft: int,
    hop: int,
    n_mfcc: int,
    include_deltas: bool = True,
) -> None:
    eval_annotations = run_root / "evaluation" / "annotations"
    if not eval_annotations.is_dir():
        raise FileNotFoundError(f"Evaluation annotations directory not found: {eval_annotations}")

    selection_tables = sorted(eval_annotations.glob("*.annotation.result.txt"))
    if not selection_tables:
        raise RuntimeError(f"No selection tables found in {eval_annotations}")

    model = joblib.load(rf_model_path)
    if not hasattr(model, "predict_proba"):
        raise TypeError(f"RF model lacks predict_proba: {rf_model_path}")

    postrf_root = run_root / "postrf"
    annotation_root = postrf_root / "annotations"
    feature_root = postrf_root / "features_py"
    annotation_root.mkdir(parents=True, exist_ok=True)
    feature_root.mkdir(parents=True, exist_ok=True)

    index_entries: list[dict[str, object]] = []
    uid = 1
    for selection_table in selection_tables:
        source_wave = derive_wave_from_table_name(selection_table)
        selection_frame = read_sel_table(selection_table)
        audio, sample_rate = load_wave(audio_root, source_wave)

        feature_rows: list[dict[str, object]] = []
        for _, row in selection_frame.iterrows():
            start_s = float(row["Begin time (s)"])
            end_s = float(row["End time (s)"])
            fmin = float(row.get("Low Freq (Hz)", 0.0))
            fmax_value = row.get("High Freq (Hz)", 0.0)
            fmax = float(fmax_value) if fmax_value not in {"", None} else None

            robust = raven_robust_features(
                audio,
                sample_rate,
                start_s,
                end_s,
                fmin=fmin,
                fmax=fmax,
                n_fft=n_fft,
                hop_length=hop,
            )
            mfcc = mfcc_summary(
                audio,
                sample_rate,
                start_s,
                end_s,
                n_mfcc=n_mfcc,
                n_fft=n_fft,
                hop_length=hop,
                include_deltas=include_deltas,
            )

            base = {
                "wave_file": source_wave,
                "selection": int(row["Selection"]),
            }
            cnn_value = row.get("CNN logit (mean)")
            if cnn_value is not None and not pd.isna(cnn_value) and str(cnn_value).strip() != "":
                base["cnn_logit_mean"] = float(cnn_value)
            feature_rows.append({**base, **robust, **mfcc})

        feature_frame = pd.DataFrame(feature_rows)
        if len(selection_frame) != len(feature_frame):
            raise ValueError(
                f"Selection / feature row mismatch for {selection_table.name}: "
                f"{len(selection_frame)} vs {len(feature_frame)}"
            )

        feature_path = feature_root / f"{selection_table.stem}.features_all.csv"
        atomic_write_dataframe(feature_path, feature_frame)

        aligned_features = align_features(feature_frame, model)
        validate_features(aligned_features)
        probabilities = model.predict_proba(aligned_features)[:, 1]
        if len(probabilities) != len(selection_frame):
            raise ValueError(
                f"Selection / probability row mismatch for {selection_table.name}: "
                f"{len(selection_frame)} vs {len(probabilities)}"
            )

        kept_mask = probabilities >= rf_threshold
        kept_frame = selection_frame.copy()
        kept_frame["RF prob"] = probabilities
        kept_frame = kept_frame[kept_mask]

        lines = ["\t".join(SEL_HEADER)]
        output_index = 1
        for frame_index, kept_row in kept_frame.iterrows():
            cnn_value = kept_row.get("CNN logit (mean)", np.nan)
            cnn_text = "" if pd.isna(cnn_value) else str(cnn_value)
            sound_type = kept_row.get("Sound type", "target")
            comment = f"rf_prob={kept_row['RF prob']:.6f}"
            lines.append(
                "\t".join(
                    [
                        str(output_index),
                        "Spectrogram_1",
                        "1",
                        str(kept_row["Begin time (s)"]),
                        str(kept_row["End time (s)"]),
                        str(kept_row.get("Low Freq (Hz)", 0)),
                        str(kept_row.get("High Freq (Hz)", 0)),
                        cnn_text,
                        str(sound_type),
                        comment,
                    ]
                )
            )
            index_entries.append(
                {
                    "uid": uid,
                    "pred_path": str((annotation_root / selection_table.name).relative_to(run_root)),
                    "tape": source_wave,
                    "start_s": float(kept_row["Begin time (s)"]),
                    "end_s": float(kept_row["End time (s)"]),
                    "dur_s": round(float(kept_row["End time (s)"]) - float(kept_row["Begin time (s)"]), 3),
                    "rf_prob": float(kept_row["RF prob"]),
                }
            )
            uid += 1
            output_index += 1

        output_table = annotation_root / selection_table.name
        atomic_write_text(output_table, "\n".join(lines) + "\n")
        print(f"[{selection_table.name}] kept {int(kept_mask.sum())}/{len(selection_frame)} at t={rf_threshold:.2f}")

    index_path = postrf_root / "index.json"
    atomic_write_json(
        index_path,
        {
            "meta": {
                "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
                "rf_model": str(rf_model_path),
                "features": "all",
                "rf_threshold": rf_threshold,
                "n_entries": len(index_entries),
                "stft": {"n_fft": n_fft, "hop": hop},
                "mfcc": {"n_mfcc": n_mfcc, "include_deltas": bool(include_deltas)},
            },
            "entries": index_entries,
        },
    )
    print(f"postrf index: {index_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("cfg", help="Path to rf.cfg")
    args = parser.parse_args(argv)

    config_path = Path(args.cfg).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"rf.cfg not found: {config_path}")
    config = parse_kv_cfg(config_path)
    process_run(
        run_root=Path(config["run_root"]).resolve(),
        audio_root=Path(config["audio_dir"]).resolve(),
        rf_model_path=Path(config["rf_model_path"]).resolve(),
        rf_threshold=float(config.get("rf_threshold", "0.4")),
        n_fft=int(config.get("n_fft", "2048")),
        hop=int(config.get("hop", "1024")),
        n_mfcc=int(config.get("n_mfcc", "13")),
        include_deltas=config.get("include_deltas", "true").lower() == "true",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
