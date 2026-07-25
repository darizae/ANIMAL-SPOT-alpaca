#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from scipy.optimize import linear_sum_assignment


def atomic_write_rows(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False, newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        temp_path = Path(handle.name)
    temp_path.replace(path)


def interval_iou(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    intersection = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    if intersection <= 0:
        return 0.0
    union = max(a_end, b_end) - min(a_start, b_start)
    if union <= 0:
        return 0.0
    return intersection / union


def match_events(
    ground_truth: list[tuple[float, float]],
    predictions: list[tuple[float, float]],
    iou_threshold: float,
) -> tuple[int, int, int, float]:
    if not ground_truth and not predictions:
        return 0, 0, 0, 0.0
    if not ground_truth:
        return 0, len(predictions), 0, 0.0
    if not predictions:
        return 0, 0, len(ground_truth), 0.0

    size = max(len(ground_truth), len(predictions))
    weights = [[0.0 for _ in range(size)] for _ in range(size)]
    for gt_index, (gt_start, gt_end) in enumerate(ground_truth):
        for pred_index, (pred_start, pred_end) in enumerate(predictions):
            score = interval_iou(gt_start, gt_end, pred_start, pred_end)
            if score >= iou_threshold:
                weights[gt_index][pred_index] = score

    cost_matrix = [[-score for score in row] for row in weights]
    row_indices, col_indices = linear_sum_assignment(cost_matrix)

    matched_ious: list[float] = []
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    for row_index, col_index in zip(row_indices, col_indices):
        if row_index >= len(ground_truth) or col_index >= len(predictions):
            continue
        score = weights[row_index][col_index]
        if score >= iou_threshold:
            matched_ious.append(score)
            matched_gt.add(row_index)
            matched_pred.add(col_index)

    tp = len(matched_ious)
    fp = len(predictions) - tp
    fn = len(ground_truth) - tp
    mean_iou = sum(matched_ious) / tp if tp else 0.0
    return tp, fp, fn, mean_iou


def metrics_row(
    *,
    model: str,
    variant: str,
    layer: str,
    tape: str | None,
    iou_threshold: float,
    n_gt: int,
    n_pred: int,
    tp: int,
    fp: int,
    fn: int,
    mean_iou: float,
) -> dict[str, object]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    row: dict[str, object] = {
        "model": model,
        "variant": variant,
        "layer": layer,
        "iou_threshold": iou_threshold,
        "n_gt": n_gt,
        "n_pred": n_pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_matched_iou": mean_iou,
    }
    if tape is not None:
        row["tape"] = tape
    return row


def load_ground_truth(path: Path) -> dict[str, list[tuple[float, float]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    groups: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for entry in data["entries"]:
        tape = Path(entry["clip_path"]).name
        groups[tape].append((float(entry["clip_start_s"]), float(entry["clip_end_s"])))
    return {tape: sorted(intervals) for tape, intervals in groups.items()}


def load_prediction_index(path: Path) -> dict[str, list[tuple[float, float]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    groups: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for entry in data["entries"]:
        groups[str(entry["tape"])].append((float(entry["start_s"]), float(entry["end_s"])))
    return {tape: sorted(intervals) for tape, intervals in groups.items()}


def iter_run_variants(runs_root: Path) -> Iterable[tuple[str, str, Path]]:
    for model_dir in sorted(path for path in runs_root.iterdir() if path.is_dir()):
        for variant_dir in sorted(path for path in model_dir.iterdir() if path.is_dir()):
            yield model_dir.name, variant_dir.name, variant_dir


def evaluate_layer(
    *,
    model: str,
    variant: str,
    layer: str,
    prediction_index: Path,
    ground_truth: dict[str, list[tuple[float, float]]],
    iou_threshold: float,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    predicted = load_prediction_index(prediction_index)
    unknown_tapes = sorted(set(predicted) - set(ground_truth))
    if unknown_tapes:
        raise ValueError(
            f"{prediction_index} contains unknown tape names: " + ", ".join(unknown_tapes)
        )

    per_tape_rows: list[dict[str, object]] = []
    total_tp = total_fp = total_fn = total_gt = total_pred = 0
    matched_ious: list[float] = []
    all_tapes = sorted(set(ground_truth) | set(predicted))
    for tape in all_tapes:
        gt_intervals = ground_truth.get(tape, [])
        pred_intervals = predicted.get(tape, [])
        tp, fp, fn, mean_iou = match_events(gt_intervals, pred_intervals, iou_threshold)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_gt += len(gt_intervals)
        total_pred += len(pred_intervals)
        if tp:
            matched_ious.extend([mean_iou] * tp)
        per_tape_rows.append(
            metrics_row(
                model=model,
                variant=variant,
                layer=layer,
                tape=tape,
                iou_threshold=iou_threshold,
                n_gt=len(gt_intervals),
                n_pred=len(pred_intervals),
                tp=tp,
                fp=fp,
                fn=fn,
                mean_iou=mean_iou,
            )
        )

    aggregate = metrics_row(
        model=model,
        variant=variant,
        layer=layer,
        tape=None,
        iou_threshold=iou_threshold,
        n_gt=total_gt,
        n_pred=total_pred,
        tp=total_tp,
        fp=total_fp,
        fn=total_fn,
        mean_iou=(sum(matched_ious) / len(matched_ious) if matched_ious else 0.0),
    )
    aggregate["n_tapes"] = len(all_tapes)
    return aggregate, per_tape_rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--iou", required=True, type=float)
    parser.add_argument("--layer", required=True, choices=["cnn", "rf", "both"])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--per-tape-out", required=True, type=Path)
    parser.add_argument("--allow-missing-rf", action="store_true")
    args = parser.parse_args(argv)

    ground_truth = load_ground_truth(args.gt.resolve())
    aggregate_rows: list[dict[str, object]] = []
    per_tape_rows: list[dict[str, object]] = []
    runs_root = args.runs.resolve()
    if not runs_root.is_dir():
        raise FileNotFoundError(f"Runs root not found: {runs_root}")

    for model, variant, run_dir in iter_run_variants(runs_root):
        if args.layer in {"cnn", "both"}:
            cnn_index = run_dir / "evaluation" / "index.json"
            if not cnn_index.is_file():
                raise FileNotFoundError(f"Missing CNN evaluation index: {cnn_index}")
            aggregate, tapes = evaluate_layer(
                model=model,
                variant=variant,
                layer="cnn",
                prediction_index=cnn_index,
                ground_truth=ground_truth,
                iou_threshold=args.iou,
            )
            aggregate_rows.append(aggregate)
            per_tape_rows.extend(tapes)

        if args.layer in {"rf", "both"}:
            rf_index = run_dir / "postrf" / "index.json"
            if not rf_index.is_file():
                if args.allow_missing_rf:
                    continue
                raise FileNotFoundError(f"Missing RF evaluation index: {rf_index}")
            aggregate, tapes = evaluate_layer(
                model=model,
                variant=variant,
                layer="rf",
                prediction_index=rf_index,
                ground_truth=ground_truth,
                iou_threshold=args.iou,
            )
            aggregate_rows.append(aggregate)
            per_tape_rows.extend(tapes)

    aggregate_rows = sorted(aggregate_rows, key=lambda row: (row["model"], row["variant"], row["layer"]))
    per_tape_rows = sorted(per_tape_rows, key=lambda row: (row["model"], row["variant"], row["layer"], row["tape"]))

    aggregate_fieldnames = [
        "model",
        "variant",
        "layer",
        "iou_threshold",
        "n_tapes",
        "n_gt",
        "n_pred",
        "tp",
        "fp",
        "fn",
        "precision",
        "recall",
        "f1",
        "mean_matched_iou",
    ]
    per_tape_fieldnames = [
        "model",
        "variant",
        "layer",
        "tape",
        "iou_threshold",
        "n_gt",
        "n_pred",
        "tp",
        "fp",
        "fn",
        "precision",
        "recall",
        "f1",
        "mean_matched_iou",
    ]
    atomic_write_rows(args.out.resolve(), aggregate_fieldnames, aggregate_rows)
    atomic_write_rows(args.per_tape_out.resolve(), per_tape_fieldnames, per_tape_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
