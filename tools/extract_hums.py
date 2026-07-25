#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf


STAGE_ALIASES = {
    "cnn": "evaluation",
    "evaluation": "evaluation",
    "rf": "postrf",
    "postrf": "postrf",
}
DEFAULT_CONCAT_BASENAME = "cutouts_concatenated"
RAVEN_EXPORT_HEADER = [
    "Selection",
    "View",
    "Channel",
    "Begin time (s)",
    "End time (s)",
    "Low Freq (Hz)",
    "High Freq (Hz)",
    "Sound type",
    "Comments",
    "Source Tape",
    "Source Begin (s)",
    "Source End (s)",
    "Cutout File",
]


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        handle.write(text)
        temp_path = Path(handle.name)
    temp_path.replace(path)


def normalize_stage(stage: str) -> str:
    normalized = STAGE_ALIASES.get(stage.lower())
    if normalized is None:
        raise ValueError(f"invalid stage: {stage}")
    return normalized


def parse_kv_cfg(path: Path) -> dict[str, str]:
    kv = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        kv[key.strip()] = value.strip().strip('"')
    return kv


def require_dir(path: Path, what: str) -> Path:
    if not path.exists() or not path.is_dir():
        raise FileNotFoundError(f"{what} not found: {path}")
    return path


def require_file(path: Path, what: str) -> Path:
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"{what} not found: {path}")
    return path


def resolve_wave_path(audio_root: Path, wave_name: str) -> Path:
    base = Path(wave_name).stem
    exact = audio_root / f"{base}.wav"
    if exact.exists():
        return exact.resolve()

    candidates = sorted(audio_root.glob(f"{base}.wav_*")) + sorted(audio_root.glob(f"{base}.WAV_*"))
    if not candidates:
        candidates = sorted(audio_root.glob(f"{base}*.wav")) + sorted(audio_root.glob(f"{base}*.WAV"))
    if not candidates:
        raise FileNotFoundError(f"WAV not found for base={base} under {audio_root}")

    preferred = [path for path in candidates if path.name.lower().startswith(f"{base.lower()}.wav_")]
    return sorted(preferred or candidates, key=lambda path: (len(path.name), path.name))[0].resolve()


def discover_audio_root(run_root: Path) -> Path:
    bench_root = run_root.parents[2]
    model, variant = run_root.parents[1].name, run_root.name
    cfg_dir = bench_root / "cfg" / model / variant

    rf_cfg = cfg_dir / "rf.cfg"
    if rf_cfg.exists():
        kv = parse_kv_cfg(rf_cfg)
        if "audio_dir" not in kv:
            raise KeyError(f"{rf_cfg} lacks 'audio_dir='")
        return require_dir(Path(kv["audio_dir"]).expanduser().resolve(), "audio_dir")

    pred_cfg = cfg_dir / "predict.cfg"
    if pred_cfg.exists():
        kv = parse_kv_cfg(pred_cfg)
        if "input_file" not in kv or not kv["input_file"]:
            raise KeyError(f"{pred_cfg} lacks 'input_file='")
        src = Path(kv["input_file"]).expanduser().resolve()
        return require_dir(src if src.is_dir() else src.parent, "audio_dir (from predict.cfg)")

    raise FileNotFoundError(f"No rf.cfg or predict.cfg next to run at {cfg_dir}")


def load_index(run_root: Path, stage: str) -> list[dict]:
    normalized_stage = normalize_stage(stage)
    if normalized_stage == "postrf":
        index_path = require_file(run_root / "postrf" / "index.json", "post-RF index.json")
    else:
        index_path = require_file(run_root / "evaluation" / "index.json", "evaluation index.json")
    data = json.loads(index_path.read_text(encoding="utf-8"))
    if "entries" not in data or not isinstance(data["entries"], list):
        raise ValueError(f"malformed index: {index_path}")
    return data["entries"]


def read_cut_audio(src_path: Path, t0: float, t1: float) -> tuple[np.ndarray, int]:
    if not (t1 > t0):
        raise ValueError(f"non-positive duration: {t0}..{t1}")
    with sf.SoundFile(str(src_path), "r") as handle:
        sample_rate = handle.samplerate
        n_frames = len(handle)
        start_frame = max(0, int(round(t0 * sample_rate)))
        end_frame = min(n_frames, int(round(t1 * sample_rate)))
        if end_frame <= start_frame:
            raise ValueError(f"empty slice after clamp: {t0}..{t1} on {src_path.name}")
        handle.seek(start_frame)
        audio = handle.read(end_frame - start_frame, dtype="float32", always_2d=False)
    return audio, sample_rate


def write_audio(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, sample_rate, subtype="FLOAT")


def cutout_filename(tape: str, start_s: float, end_s: float, stage: str, rf_prob: float | None = None) -> str:
    stem = Path(tape).stem
    begin_ms = int(round(start_s * 1000))
    end_ms = int(round(end_s * 1000))
    suffix = ""
    if normalize_stage(stage) == "postrf" and rf_prob is not None:
        suffix = f"_rf{rf_prob:.3f}"
    return f"{stem}_{begin_ms}ms_{end_ms}ms{suffix}.wav"


def cutout_export_paths(run_root: Path, stage: str, concat: bool, concat_basename: str = DEFAULT_CONCAT_BASENAME) -> list[Path]:
    normalized_stage = normalize_stage(stage)
    entries = load_index(run_root, normalized_stage)
    cutout_dir = run_root / normalized_stage / "cutouts"
    expected = [
        cutout_dir / cutout_filename(
            entry["tape"],
            float(entry["start_s"]),
            float(entry["end_s"]),
            normalized_stage,
            float(entry["rf_prob"]) if normalized_stage == "postrf" and "rf_prob" in entry else None,
        )
        for entry in entries
    ]
    if concat:
        export_dir = cutout_dir / "exports"
        expected.extend(
            [
                export_dir / f"{concat_basename}.json",
                export_dir / f"{concat_basename}.raven.tsv",
            ]
        )
        if entries:
            expected.append(export_dir / f"{concat_basename}.wav")
    return expected


def _audio_to_2d(audio: np.ndarray) -> np.ndarray:
    return audio[:, None] if audio.ndim == 1 else audio


def export_concatenated_bundle(
    *,
    export_dir: Path,
    basename: str,
    stage: str,
    segments: list[dict[str, object]],
    gap_ms: int,
) -> list[Path]:
    export_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = export_dir / f"{basename}.json"
    tsv_path = export_dir / f"{basename}.raven.tsv"

    if not segments:
        manifest = {
            "schema_version": 1,
            "stage": normalize_stage(stage),
            "basename": basename,
            "sample_rate": None,
            "gap_ms": gap_ms,
            "n_segments": 0,
            "audio_path": None,
            "raven_tsv_path": str(tsv_path.relative_to(export_dir.parent)),
            "segments": [],
        }
        atomic_write_text(manifest_path, json.dumps(manifest, indent=2))
        with tsv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(RAVEN_EXPORT_HEADER)
        return [manifest_path, tsv_path]

    sample_rate = int(segments[0]["sample_rate"])
    channel_count = _audio_to_2d(segments[0]["audio"]).shape[1]
    gap_frames = int(round((gap_ms / 1000.0) * sample_rate))
    silence = np.zeros((gap_frames, channel_count), dtype=np.float32)

    concat_parts: list[np.ndarray] = []
    manifest_segments: list[dict[str, object]] = []
    current_frame = 0
    tsv_rows: list[list[object]] = [RAVEN_EXPORT_HEADER]
    for index, segment in enumerate(segments, start=1):
        audio = _audio_to_2d(segment["audio"])
        if int(segment["sample_rate"]) != sample_rate:
            raise ValueError(
                f"Cannot concatenate cutouts with mixed sample rates: {segment['sample_rate']} vs {sample_rate}"
            )
        if audio.shape[1] != channel_count:
            raise ValueError(
                f"Cannot concatenate cutouts with mixed channel counts: {audio.shape[1]} vs {channel_count}"
            )

        concat_start_s = round(current_frame / sample_rate, 3)
        concat_end_frame = current_frame + audio.shape[0]
        concat_end_s = round(concat_end_frame / sample_rate, 3)
        concat_parts.append(audio)

        rf_prob = segment.get("rf_prob")
        comments = f"source={segment['source_tape']}"
        if rf_prob is not None:
            comments += f"; rf_prob={float(rf_prob):.6f}"
        manifest_segment = {
            "selection": index,
            "concat_start_s": concat_start_s,
            "concat_end_s": concat_end_s,
            "duration_s": round(float(segment["end_s"]) - float(segment["start_s"]), 3),
            "source_tape": segment["source_tape"],
            "source_start_s": float(segment["start_s"]),
            "source_end_s": float(segment["end_s"]),
            "cutout_file": segment["cutout_path"].name,
        }
        if rf_prob is not None:
            manifest_segment["rf_prob"] = float(rf_prob)
        manifest_segments.append(manifest_segment)

        tsv_rows.append(
            [
                index,
                "Spectrogram_1",
                1,
                concat_start_s,
                concat_end_s,
                0,
                0,
                "target",
                comments,
                segment["source_tape"],
                round(float(segment["start_s"]), 3),
                round(float(segment["end_s"]), 3),
                segment["cutout_path"].name,
            ]
        )

        current_frame = concat_end_frame
        if gap_frames > 0 and index < len(segments):
            concat_parts.append(silence)
            current_frame += gap_frames

    concatenated = np.concatenate(concat_parts, axis=0)
    audio_path = export_dir / f"{basename}.wav"
    write_audio(audio_path, concatenated[:, 0] if channel_count == 1 else concatenated, sample_rate)

    manifest = {
        "schema_version": 1,
        "stage": normalize_stage(stage),
        "basename": basename,
        "sample_rate": sample_rate,
        "gap_ms": gap_ms,
        "n_segments": len(manifest_segments),
        "audio_path": str(audio_path.relative_to(export_dir.parent)),
        "raven_tsv_path": str(tsv_path.relative_to(export_dir.parent)),
        "segments": manifest_segments,
    }
    atomic_write_text(manifest_path, json.dumps(manifest, indent=2))
    with tsv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerows(tsv_rows)
    return [audio_path, manifest_path, tsv_path]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", type=Path, help="BENCHMARK/runs/<model>/<variant>")
    parser.add_argument("--stage", choices=sorted(STAGE_ALIASES), default="postrf")
    parser.add_argument("--audio-dir", type=Path, help="Override audio root (otherwise discovered from cfgs)")
    parser.add_argument("--out-root", type=Path, help="Override per-cutout output dir (default under run_root/<stage>/cutouts)")
    parser.add_argument("--concat", action="store_true", help="Also export one concatenated cutout bundle with JSON and Raven TSV sidecars.")
    parser.add_argument("--concat-gap-ms", type=int, default=250, help="Silence inserted between concatenated cutouts in milliseconds.")
    parser.add_argument("--concat-basename", default=DEFAULT_CONCAT_BASENAME, help="Basename for concatenated export files.")
    args = parser.parse_args(argv)

    if args.concat_gap_ms < 0:
        raise ValueError("concat-gap-ms must be >= 0")

    normalized_stage = normalize_stage(args.stage)
    run_root = args.run_root.resolve()
    require_dir(run_root, "run_root")
    entries = load_index(run_root, normalized_stage)

    audio_root = args.audio_dir.resolve() if args.audio_dir else discover_audio_root(run_root)
    cutout_root = args.out_root.resolve() if args.out_root else (run_root / normalized_stage / "cutouts")
    cutout_root.mkdir(parents=True, exist_ok=True)

    concat_segments: list[dict[str, object]] = []
    for entry in entries:
        tape = entry.get("tape")
        if not tape:
            raise KeyError("entry without 'tape'")
        start_s = float(entry["start_s"])
        end_s = float(entry["end_s"])
        rf_prob = float(entry["rf_prob"]) if normalized_stage == "postrf" and "rf_prob" in entry else None
        source_path = resolve_wave_path(audio_root, tape)
        audio, sample_rate = read_cut_audio(source_path, start_s, end_s)
        output_path = cutout_root / cutout_filename(tape, start_s, end_s, normalized_stage, rf_prob)
        write_audio(output_path, audio, sample_rate)

        if args.concat:
            concat_segments.append(
                {
                    "audio": audio,
                    "sample_rate": sample_rate,
                    "source_tape": tape,
                    "start_s": start_s,
                    "end_s": end_s,
                    "cutout_path": output_path,
                    "rf_prob": rf_prob,
                }
            )

    print(f"✓ wrote {len(entries)} cutouts → {cutout_root}")
    if args.concat:
        export_dir = cutout_root / "exports"
        export_paths = export_concatenated_bundle(
            export_dir=export_dir,
            basename=args.concat_basename,
            stage=normalized_stage,
            segments=concat_segments,
            gap_ms=args.concat_gap_ms,
        )
        print(f"✓ wrote concatenated cutout bundle → {export_dir}")
        for path in export_paths:
            print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
