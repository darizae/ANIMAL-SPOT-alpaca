#!/usr/bin/env python3
from __future__ import annotations

import csv
import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.pipeline_config import atomic_write_json


EXPECTED_HEADER = [
    "Selection",
    "View",
    "Channel",
    "Begin time (s)",
    "End time (s)",
    "Low Freq (Hz)",
    "High Freq (Hz)",
    "Sound type",
    "Comments",
    "CNN logit (mean)",
]


def parse_annotation(file_path: Path) -> list[tuple[float, float]]:
    with file_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"Annotation file is empty: {file_path}") from exc
        if header != EXPECTED_HEADER:
            raise ValueError(f"Unexpected annotation header in {file_path}: {header}")

        intervals: list[tuple[float, float]] = []
        for row_number, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != len(EXPECTED_HEADER):
                raise ValueError(f"Malformed row {row_number} in {file_path}: {row}")
            try:
                start_s = float(row[3])
                end_s = float(row[4])
            except ValueError as exc:
                raise ValueError(f"Non-numeric interval at row {row_number} in {file_path}") from exc
            if not end_s > start_s:
                raise ValueError(f"Invalid interval at row {row_number} in {file_path}: {start_s}..{end_s}")
            intervals.append((round(start_s, 3), round(end_s, 3)))
    return intervals


def tape_name_from_annotation(path: Path) -> str:
    stem = path.name.removesuffix(".annotation.result.txt")
    if not stem.endswith("_predict_output.log"):
        raise ValueError(f"Unexpected annotation filename: {path.name}")
    return stem.removesuffix("_predict_output.log") + ".wav"


def build_index(run_root: Path) -> dict[str, object]:
    evaluation_root = run_root / "evaluation"
    annotation_paths = sorted(evaluation_root.glob("annotations/*.annotation.result.txt"))
    if not annotation_paths:
        raise RuntimeError(f"No annotation result files found under {evaluation_root / 'annotations'}")

    entries: list[dict[str, object]] = []
    uid = itertools.count(1)
    for annotation_path in annotation_paths:
        for start_s, end_s in parse_annotation(annotation_path):
            rel_path = annotation_path.relative_to(run_root)
            entries.append(
                {
                    "uid": next(uid),
                    "pred_path": str(rel_path),
                    "tape": tape_name_from_annotation(annotation_path),
                    "start_s": start_s,
                    "end_s": end_s,
                    "dur_s": round(end_s - start_s, 3),
                }
            )

    return {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "n_preds": len(entries),
        },
        "entries": entries,
    }


def main(argv: list[str] | None = None) -> int:
    argv = argv or sys.argv[1:]
    if len(argv) != 1:
        raise SystemExit("need one arg: BENCHMARK/runs/<model>/<variant>")

    run_root = Path(argv[0]).resolve()
    if not run_root.is_dir():
        raise FileNotFoundError(f"Run root not found: {run_root}")

    index_data = build_index(run_root)
    index_path = run_root / "evaluation" / "index.json"
    atomic_write_json(index_path, index_data)
    print(index_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
