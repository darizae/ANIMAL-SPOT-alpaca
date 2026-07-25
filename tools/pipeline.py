#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
import traceback
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.pipeline_config import (
    DeviceResolutionError,
    PipelineConfig,
    atomic_write_json,
    atomic_write_text,
    load_pipeline_config,
    parse_key_value_config,
    resolve_device,
    resolve_repo_path,
    sha256_path,
)


StateValidator = Callable[[], list[Path]]
CUTOUT_STAGE_ALIASES = {
    "cnn": "evaluation",
    "evaluation": "evaluation",
    "rf": "postrf",
    "postrf": "postrf",
}
DEFAULT_CONCAT_BASENAME = "cutouts_concatenated"


@dataclass
class Task:
    stage: str
    task_id: str
    config_path: Path
    command: list[str]
    log_path: Path
    state_path: Path
    validator: StateValidator
    cleanup_paths: list[Path] = field(default_factory=list)


@dataclass
class TaskResult:
    task: Task
    status: str
    return_code: int
    error: str | None = None
    outputs: list[Path] = field(default_factory=list)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def print_json(data: MappingLike) -> None:
    print(json.dumps(data, indent=2))


MappingLike = dict[str, Any]


def build_child_env(config: PipelineConfig) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "REPO_ROOT": str(config.repo_root),
            "DATA_ROOT": str(config.data_root),
            "TRAINING_CORPUS": config.training_corpus,
            "BENCHMARK_CORPUS": config.benchmark_corpus,
            "TRAINING_DATA_ROOT": str(config.training_data_root),
            "TRAINING_ROOT": str(config.training_root),
            "BENCHMARK_ROOT": str(config.benchmark_root),
            "SRC_DIR": str(config.src_dir),
            "RF_MODEL": str(config.rf_model),
            "DEVICE": config.device,
            "JOBS": str(config.jobs),
            "NUM_WORKERS": str(config.num_workers),
            "RF_THRESHOLD": str(config.rf_threshold),
            "RF_NFFT": str(config.rf_nfft),
            "RF_HOP": str(config.rf_hop),
            "RF_NMFCC": str(config.rf_nmfcc),
            "INCLUDE_DELTAS": "1" if config.include_deltas else "0",
        }
    )
    return env


def normalize_cutout_stage(stage: str) -> str:
    normalized = CUTOUT_STAGE_ALIASES.get(stage.lower())
    if normalized is None:
        raise ValueError(f"Unsupported cutout stage: {stage}")
    return normalized


def ensure_safe_task_id(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_", "."} else "_" for char in value)


def read_state(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_state(
    task: Task,
    *,
    status: str,
    command: list[str],
    return_code: int | None,
    finished_at: str | None,
    outputs: list[Path],
    started_at: str | None = None,
) -> None:
    atomic_write_json(
        task.state_path,
        {
            "schema_version": 1,
            "stage": task.stage,
            "task_id": task.task_id,
            "status": status,
            "config_path": str(task.config_path.resolve()),
            "config_sha256": sha256_path(task.config_path),
            "command": command,
            "started_at": started_at,
            "finished_at": finished_at,
            "return_code": return_code,
            "log_path": str(task.log_path.resolve()),
            "outputs": [str(path.resolve()) for path in outputs],
        },
    )


def should_skip_task(task: Task, force: bool) -> bool:
    if force:
        return False
    state = read_state(task.state_path)
    if not state:
        return False
    if state.get("status") != "succeeded":
        return False
    if state.get("config_sha256") != sha256_path(task.config_path):
        return False
    try:
        task.validator()
    except Exception:
        return False
    return True


def run_task(task: Task, *, force: bool, env: dict[str, str]) -> TaskResult:
    task.log_path.parent.mkdir(parents=True, exist_ok=True)
    task.state_path.parent.mkdir(parents=True, exist_ok=True)
    if should_skip_task(task, force):
        outputs = task.validator()
        return TaskResult(task=task, status="skipped", return_code=0, outputs=outputs)

    started_at = utc_now()
    write_state(
        task,
        status="running",
        command=task.command,
        return_code=None,
        finished_at=None,
        outputs=[],
        started_at=started_at,
    )

    outputs: list[Path] = []
    return_code = 0
    error: str | None = None
    with task.log_path.open("w", encoding="utf-8") as log_handle:
        log_handle.write(f"[{utc_now()}] stage={task.stage} task_id={task.task_id}\n")
        log_handle.write(f"command={task.command}\n\n")
        try:
            completed = subprocess.run(
                task.command,
                cwd=REPO_ROOT,
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                check=False,
            )
            return_code = completed.returncode
            if return_code == 0:
                outputs = task.validator()
            else:
                error = f"Process exited with code {return_code}"
        except Exception as exc:  # pragma: no cover - defensive
            return_code = 1
            error = str(exc)
            log_handle.write("\n")
            traceback.print_exc(file=log_handle)

    finished_at = utc_now()
    final_status = "succeeded" if return_code == 0 and error is None else "failed"
    write_state(
        task,
        status=final_status,
        command=task.command,
        return_code=return_code,
        finished_at=finished_at,
        outputs=outputs,
        started_at=started_at,
    )
    for cleanup_path in task.cleanup_paths:
        if cleanup_path.exists():
            cleanup_path.unlink()
    return TaskResult(task=task, status=final_status, return_code=return_code, error=error, outputs=outputs)


def execute_tasks(
    tasks: Sequence[Task],
    *,
    jobs: int,
    force: bool,
    keep_going: bool,
    env: dict[str, str],
) -> list[TaskResult]:
    if not tasks:
        raise RuntimeError("No tasks discovered.")

    results: list[TaskResult] = []
    stop_scheduling = False
    task_iter = iter(tasks)
    future_map: dict[Future[TaskResult], Task] = {}

    with ThreadPoolExecutor(max_workers=jobs) as executor:
        while len(future_map) < jobs:
            try:
                task = next(task_iter)
            except StopIteration:
                break
            future_map[executor.submit(run_task, task, force=force, env=env)] = task

        while future_map:
            done, _ = wait(list(future_map), return_when=FIRST_COMPLETED)
            for future in done:
                result = future.result()
                results.append(result)
                future_map.pop(future)
                if result.status == "failed" and not keep_going:
                    stop_scheduling = True

            while not stop_scheduling and len(future_map) < jobs:
                try:
                    task = next(task_iter)
                except StopIteration:
                    break
                future_map[executor.submit(run_task, task, force=force, env=env)] = task

    failed = [result for result in results if result.status == "failed"]
    if failed:
        print("Failed tasks:")
        for result in failed:
            print(f"  {result.task.stage}:{result.task.task_id} -> {result.task.log_path}")
    return results


def require_python_311(errors: list[str]) -> None:
    if sys.version_info[:2] != (3, 11):
        errors.append(f"Python 3.11 required, found {platform.python_version()}")


def nearest_existing_parent(path: Path) -> Path:
    current = path
    while not current.exists() and current != current.parent:
        current = current.parent
    return current


def doctor(config: PipelineConfig) -> int:
    errors: list[str] = []
    warnings: list[str] = []
    require_python_311(errors)

    if sys.prefix == sys.base_prefix:
        warnings.append("Virtual environment is not active.")

    packages = [line.strip() for line in (config.repo_root / "requirements.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    import_names = {
        "Pillow": "PIL",
        "scikit-learn": "sklearn",
    }
    package_versions: dict[str, str] = {}
    for requirement in packages:
        name = requirement.split("==", 1)[0]
        try:
            importlib.import_module(import_names.get(name, name.replace("-", "_")))
            package_versions[name] = metadata.version(name)
        except Exception as exc:
            errors.append(f"Package check failed for {name}: {exc}")

    try:
        import soundfile as sf

        package_versions["libsndfile"] = getattr(sf, "__libsndfile_version__", "unknown")
    except Exception as exc:
        errors.append(f"soundfile check failed: {exc}")

    try:
        import joblib

        model = joblib.load(config.rf_model)
        if not hasattr(model, "predict_proba"):
            errors.append(f"RF model lacks predict_proba: {config.rf_model}")
        if not hasattr(model, "classes_") or 1 not in set(model.classes_):
            errors.append(f"RF model must expose class 1: {config.rf_model}")
        if not hasattr(model, "feature_names_in_"):
            errors.append(f"RF model lacks feature_names_in_: {config.rf_model}")
    except Exception as exc:
        errors.append(f"RF model check failed: {exc}")

    try:
        import torch

        try:
            selection = resolve_device(config.device, torch_module=torch)
            tensor = torch.zeros(1, device=torch.device(selection.resolved))
            _ = tensor.item()
        except DeviceResolutionError as exc:
            errors.append(str(exc))
            selection = None
    except Exception as exc:
        errors.append(f"PyTorch check failed: {exc}")
        selection = None

    for label, path in [
        ("repo_root", config.repo_root),
        ("data_root", config.data_root),
        ("training_corpus_root", config.training_corpus_root),
        ("benchmark_corpus_root", config.benchmark_corpus_root),
        ("training_root", config.training_root),
        ("benchmark_root", config.benchmark_root),
        ("src_dir", config.src_dir),
        ("rf_model", config.rf_model),
    ]:
        if label == "training_root" or label == "benchmark_root":
            # report resolved path even if not created yet
            continue
        if not path.exists():
            errors.append(f"Missing path: {label} -> {path}")

    for corpus_root in [config.training_corpus_root, config.benchmark_corpus_root]:
        if not corpus_root.is_dir():
            continue
        for required in ["labelled_recordings", "segmented"]:
            if not (corpus_root / required).exists():
                errors.append(f"Missing corpus subdirectory: {corpus_root / required}")

    for output_root in [config.training_root, config.benchmark_root]:
        target_dir = output_root if output_root.exists() else nearest_existing_parent(output_root)
        try:
            probe = target_dir / ".doctor_write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
        except Exception as exc:
            errors.append(f"Write check failed for {output_root}: {exc}")

    if config.training_data_root.is_dir():
        dataset_dirs = sorted(
            path for path in config.training_data_root.iterdir()
            if path.is_dir() and path.name.startswith("dataset_")
        )
        for dataset_dir in dataset_dirs:
            for split_name in ["train.csv", "val.csv", "test.csv"]:
                if not (dataset_dir / split_name).is_file():
                    errors.append(f"Missing training split file: {dataset_dir / split_name}")

    models_root_candidates = [
        config.training_root / "models",
        config.training_root / "runs" / "models",
    ]
    for models_root in models_root_candidates:
        if not models_root.is_dir():
            continue
        for path in models_root.glob("**/*"):
            if path.is_file():
                try:
                    path.open("rb").close()
                except Exception as exc:
                    errors.append(f"Unreadable model artifact {path}: {exc}")

    disk_path = nearest_existing_parent(config.data_root)
    usage = shutil.disk_usage(disk_path)

    report = {
        "python": platform.python_version(),
        "venv_active": sys.prefix != sys.base_prefix,
        "packages": package_versions,
        "paths": config.as_dict(),
        "requested_device": config.device,
        "resolved_device": None if selection is None else selection.resolved,
        "disk_free_bytes": usage.free,
        "warnings": warnings,
        "errors": errors,
    }
    print_json(report)
    if errors:
        print("Error summary:")
        for error in errors:
            print(f"  - {error}")
        return 1
    return 0


def resolve_corpus_arg(config: PipelineConfig, corpus: str | None) -> Path:
    if corpus is None:
        return config.training_corpus_root
    corpus_path = Path(corpus)
    if corpus_path.is_absolute():
        return corpus_path.resolve()
    return (config.data_root / corpus).resolve()


def validate_corpus_index(corpus_root: Path) -> Path:
    index_path = corpus_root / "corpus_index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing corpus index: {index_path}")
    data = json.loads(index_path.read_text(encoding="utf-8"))
    for key in ("meta", "distribution", "entries"):
        if key not in data:
            raise ValueError(f"{index_path} missing key: {key}")
    missing_files: list[str] = []
    for entry in data["entries"]:
        for key in ("clip_path", "hum_path"):
            if key in entry and entry[key]:
                path = corpus_root / entry[key]
                if not path.exists():
                    missing_files.append(str(path))
    if missing_files:
        raise FileNotFoundError("Corpus index references missing files:\n" + "\n".join(sorted(set(missing_files))))
    return index_path


def run_command(command: list[str], env: dict[str, str]) -> int:
    completed = subprocess.run(command, cwd=REPO_ROOT, env=env, check=False)
    return completed.returncode


def validate_dataset_dirs(training_data_root: Path) -> list[Path]:
    dataset_dirs = sorted(
        path for path in training_data_root.iterdir()
        if path.is_dir() and path.name.startswith("dataset_")
    )
    if not dataset_dirs:
        raise RuntimeError(f"No dataset_* directories found under {training_data_root}")
    for dataset_dir in dataset_dirs:
        for split_name in ["train.csv", "val.csv", "test.csv"]:
            split_path = dataset_dir / split_name
            if not split_path.is_file():
                raise FileNotFoundError(f"Missing split file: {split_path}")
            for raw_line in split_path.read_text(encoding="utf-8").splitlines():
                filename = raw_line.strip()
                if filename and not (dataset_dir / filename).is_file():
                    raise FileNotFoundError(f"{split_path} references missing WAV file: {dataset_dir / filename}")
    return dataset_dirs


def prepare_resume_config(config_path: Path, task_id: str) -> Path:
    target_dir = REPO_ROOT / "TRAINING" / "pipeline_state" / "resume_overrides"
    target_dir.mkdir(parents=True, exist_ok=True)
    output_path = target_dir / f"{task_id}.cfg"
    lines: list[str] = []
    for raw_line in config_path.read_text(encoding="utf-8").splitlines():
        if raw_line.strip().startswith("start_from_scratch="):
            lines.append("start_from_scratch=false")
        else:
            lines.append(raw_line)
    atomic_write_text(output_path, "\n".join(lines) + "\n")
    return output_path


def validate_training_task(config_path: Path) -> list[Path]:
    config = parse_key_value_config(config_path)
    data_dir = Path(config["data_dir"]).resolve()
    validate_dataset_dirs(data_dir.parent)
    model_path = Path(config["model_dir"]).resolve() / "ANIMAL-SPOT.pk"
    if not model_path.is_file() or model_path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing trained model artifact: {model_path}")
    return [model_path]


def discover_training_tasks(config: PipelineConfig, *, resume_training: bool) -> list[Task]:
    cfg_paths = sorted((REPO_ROOT / "TRAINING" / "cfg").glob("*/alpaca_server.cfg"))
    if not cfg_paths:
        raise RuntimeError("No training configs found under TRAINING/cfg")
    tasks: list[Task] = []
    for cfg_path in cfg_paths:
        parse_key_value_config(cfg_path)
        task_id = ensure_safe_task_id(cfg_path.parent.name)
        run_config_path = prepare_resume_config(cfg_path, task_id) if resume_training else cfg_path
        tasks.append(
            Task(
                stage="training",
                task_id=task_id,
                config_path=cfg_path.resolve(),
                command=[sys.executable, str(REPO_ROOT / "TRAINING" / "start_training.py"), str(run_config_path)],
                log_path=REPO_ROOT / "TRAINING" / "pipeline_logs" / f"{task_id}.log",
                state_path=REPO_ROOT / "TRAINING" / "pipeline_state" / f"{task_id}.json",
                validator=lambda cfg_path=cfg_path.resolve(): validate_training_task(cfg_path),
                cleanup_paths=[run_config_path] if resume_training else [],
            )
        )
    return tasks


def parse_prediction_config(config_path: Path) -> dict[str, str]:
    config = parse_key_value_config(config_path)
    required = {"model_path", "output_dir", "input_file", "log_dir"}
    missing = required - set(config)
    if missing:
        raise ValueError(f"{config_path} missing keys: {sorted(missing)}")
    return config


def expected_prediction_logs(config_path: Path) -> list[Path]:
    config = parse_prediction_config(config_path)
    output_dir = Path(config["output_dir"]).resolve()
    input_path = Path(config["input_file"]).resolve()
    if input_path.is_dir():
        wav_paths = sorted(path for path in input_path.iterdir() if path.is_file() and path.suffix.lower() == ".wav")
    else:
        wav_paths = [input_path]
    if not wav_paths:
        raise RuntimeError(f"No prediction inputs found for {config_path}")
    expected = [output_dir / f"{path.stem}_predict_output.log" for path in wav_paths]
    for path in expected:
        if not path.is_file():
            raise FileNotFoundError(f"Missing prediction output log: {path}")
    return expected


def discover_prediction_tasks(config: PipelineConfig) -> tuple[list[Task], str | None]:
    cfg_paths = sorted((config.benchmark_root / "cfg").glob("*/*/predict.cfg"))
    if not cfg_paths:
        raise RuntimeError("No predict.cfg files found under BENCHMARK/cfg")
    tasks: list[Task] = []
    resolved_device: str | None = None
    try:
        import torch

        resolved_device = resolve_device(config.device, torch_module=torch).resolved
    except Exception:
        resolved_device = None
    for cfg_path in cfg_paths:
        parse_prediction_config(cfg_path)
        task_id = ensure_safe_task_id(f"{cfg_path.parent.parent.name}--{cfg_path.parent.name}")
        tasks.append(
            Task(
                stage="prediction",
                task_id=task_id,
                config_path=cfg_path.resolve(),
                command=[sys.executable, str(REPO_ROOT / "PREDICTION" / "start_prediction.py"), str(cfg_path.resolve())],
                log_path=config.benchmark_root / "pipeline_logs" / "prediction" / f"{task_id}.log",
                state_path=config.benchmark_root / "pipeline_state" / "prediction" / f"{task_id}.json",
                validator=lambda cfg_path=cfg_path.resolve(): expected_prediction_logs(cfg_path),
            )
        )
    return tasks, resolved_device


def run_evaluation_child(eval_cfg_path: Path, env: dict[str, str]) -> int:
    run_root = config_run_root_from_cfg(eval_cfg_path, load_pipeline_config())
    commands = [
        [sys.executable, str(REPO_ROOT / "EVALUATION" / "start_evaluation.py"), str(eval_cfg_path)],
        [sys.executable, str(REPO_ROOT / "tools" / "build_pred_index.py"), str(run_root)],
    ]
    for command in commands:
        completed = subprocess.run(command, cwd=REPO_ROOT, env=env, check=False)
        if completed.returncode != 0:
            return completed.returncode
    return 0


def config_run_root_from_cfg(eval_cfg_path: Path, config: PipelineConfig) -> Path:
    model_name = eval_cfg_path.parent.parent.name
    variant_name = eval_cfg_path.parent.name
    return config.benchmark_root / "runs" / model_name / variant_name


def validate_evaluation_task(eval_cfg_path: Path, config: PipelineConfig) -> list[Path]:
    run_root = config_run_root_from_cfg(eval_cfg_path, config)
    prediction_logs = sorted((run_root / "prediction" / "output").glob("*_predict_output.log"))
    if not prediction_logs:
        raise RuntimeError(f"No prediction logs found under {run_root / 'prediction' / 'output'}")
    annotation_paths = sorted((run_root / "evaluation" / "annotations").glob("*.annotation.result.txt"))
    if len(annotation_paths) != len(prediction_logs):
        raise ValueError(
            f"Expected one annotation per prediction log for {run_root}: "
            f"{len(annotation_paths)} vs {len(prediction_logs)}"
        )
    index_path = run_root / "evaluation" / "index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing evaluation index: {index_path}")
    data = json.loads(index_path.read_text(encoding="utf-8"))
    entries = data["entries"]
    if data["meta"]["n_preds"] != len(entries):
        raise ValueError(f"Invalid n_preds in {index_path}")
    for entry in entries:
        if not float(entry["end_s"]) > float(entry["start_s"]):
            raise ValueError(f"Invalid interval in {index_path}: {entry}")
        pred_path = run_root / entry["pred_path"]
        if not pred_path.is_file():
            raise FileNotFoundError(f"Missing annotation referenced by {index_path}: {pred_path}")
    return [index_path, *annotation_paths]


def discover_evaluation_tasks(config: PipelineConfig) -> list[Task]:
    cfg_paths = sorted((config.benchmark_root / "cfg").glob("*/*/eval.cfg"))
    if not cfg_paths:
        raise RuntimeError("No eval.cfg files found under BENCHMARK/cfg")
    tasks: list[Task] = []
    for cfg_path in cfg_paths:
        parse_key_value_config(cfg_path)
        task_id = ensure_safe_task_id(f"{cfg_path.parent.parent.name}--{cfg_path.parent.name}")
        tasks.append(
            Task(
                stage="evaluation",
                task_id=task_id,
                config_path=cfg_path.resolve(),
                command=[sys.executable, str(REPO_ROOT / "tools" / "pipeline.py"), "_run_evaluation_task", str(cfg_path.resolve())],
                log_path=config.benchmark_root / "pipeline_logs" / "evaluation" / f"{task_id}.log",
                state_path=config.benchmark_root / "pipeline_state" / "evaluation" / f"{task_id}.json",
                validator=lambda cfg_path=cfg_path.resolve(), config=config: validate_evaluation_task(cfg_path, config),
            )
        )
    return tasks


def validate_rf_task(rf_cfg_path: Path, config: PipelineConfig) -> list[Path]:
    cfg = parse_key_value_config(rf_cfg_path)
    run_root = Path(cfg["run_root"]).resolve()
    index_path = run_root / "postrf" / "index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing post-RF index: {index_path}")
    data = json.loads(index_path.read_text(encoding="utf-8"))
    entries = data["entries"]
    if data["meta"]["n_entries"] != len(entries):
        raise ValueError(f"Invalid n_entries in {index_path}")
    paths = [index_path]
    for entry in entries:
        pred_path = run_root / entry["pred_path"]
        if not pred_path.is_file():
            raise FileNotFoundError(f"Missing post-RF annotation: {pred_path}")
        paths.append(pred_path)
    return paths


def discover_rf_tasks(config: PipelineConfig) -> list[Task]:
    cfg_paths = sorted((config.benchmark_root / "cfg").glob("*/*/rf.cfg"))
    if not cfg_paths:
        raise RuntimeError("No rf.cfg files found under BENCHMARK/cfg")
    tasks: list[Task] = []
    for cfg_path in cfg_paths:
        parse_key_value_config(cfg_path)
        task_id = ensure_safe_task_id(f"{cfg_path.parent.parent.name}--{cfg_path.parent.name}")
        tasks.append(
            Task(
                stage="rf",
                task_id=task_id,
                config_path=cfg_path.resolve(),
                command=[sys.executable, str(REPO_ROOT / "RANDOM_FOREST" / "rf_infer.py"), str(cfg_path.resolve())],
                log_path=config.benchmark_root / "pipeline_logs" / "rf" / f"{task_id}.log",
                state_path=config.benchmark_root / "pipeline_state" / "rf" / f"{task_id}.json",
                validator=lambda cfg_path=cfg_path.resolve(), config=config: validate_rf_task(cfg_path, config),
            )
        )
    return tasks


def expected_cutout_paths(
    run_root: Path,
    stage: str,
    *,
    concat: bool = False,
    concat_basename: str = DEFAULT_CONCAT_BASENAME,
) -> list[Path]:
    normalized_stage = normalize_cutout_stage(stage)
    index_path = run_root / normalized_stage / "index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing {normalized_stage} index: {index_path}")
    data = json.loads(index_path.read_text(encoding="utf-8"))
    cutout_dir = run_root / normalized_stage / "cutouts"
    expected: list[Path] = []
    for entry in data["entries"]:
        stem = Path(entry["tape"]).stem
        beg_ms = int(round(float(entry["start_s"]) * 1000))
        end_ms = int(round(float(entry["end_s"]) * 1000))
        suffix = ""
        if normalized_stage == "postrf" and "rf_prob" in entry:
            suffix = f"_rf{float(entry['rf_prob']):.3f}"
        expected.append(cutout_dir / f"{stem}_{beg_ms}ms_{end_ms}ms{suffix}.wav")
    if concat:
        export_dir = cutout_dir / "exports"
        expected.extend(
            [
                export_dir / f"{concat_basename}.json",
                export_dir / f"{concat_basename}.raven.tsv",
            ]
        )
        if data["entries"]:
            expected.append(export_dir / f"{concat_basename}.wav")
    if not expected:
        return []
    for path in expected:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing cutout: {path}")
    return expected


def discover_cutout_tasks(
    config: PipelineConfig,
    stage: str,
    *,
    concat: bool = False,
    concat_gap_ms: int = 250,
    concat_basename: str = DEFAULT_CONCAT_BASENAME,
) -> list[Task]:
    normalized_stage = normalize_cutout_stage(stage)
    cfg_paths = sorted((config.benchmark_root / "cfg").glob("*/*/predict.cfg"))
    tasks: list[Task] = []
    for cfg_path in cfg_paths:
        task_id = ensure_safe_task_id(f"{cfg_path.parent.parent.name}--{cfg_path.parent.name}")
        run_root = config.benchmark_root / "runs" / cfg_path.parent.parent.name / cfg_path.parent.name
        index_path = run_root / normalized_stage / "index.json"
        if not index_path.is_file():
            continue
        task_suffix = normalized_stage
        if concat:
            task_suffix += f"--concat-{concat_basename}-{concat_gap_ms}ms"
        command = [
            sys.executable,
            str(REPO_ROOT / "tools" / "extract_hums.py"),
            str(run_root),
            "--stage",
            normalized_stage,
        ]
        if concat:
            command.extend(
                [
                    "--concat",
                    "--concat-gap-ms",
                    str(concat_gap_ms),
                    "--concat-basename",
                    concat_basename,
                ]
            )
        tasks.append(
            Task(
                stage="cutouts",
                task_id=f"{task_id}--{task_suffix}",
                config_path=index_path.resolve(),
                command=command,
                log_path=config.benchmark_root / "pipeline_logs" / "cutouts" / f"{task_id}--{task_suffix}.log",
                state_path=config.benchmark_root / "pipeline_state" / "cutouts" / f"{task_id}--{task_suffix}.json",
                validator=lambda run_root=run_root.resolve(), stage=normalized_stage, concat=concat, concat_basename=concat_basename: expected_cutout_paths(
                    run_root,
                    stage,
                    concat=concat,
                    concat_basename=concat_basename,
                ),
            )
        )
    if not tasks:
        raise RuntimeError(f"No cutout tasks discovered for stage={normalized_stage}")
    return tasks


def run_training_configs(config: PipelineConfig, env: dict[str, str], prune: bool = False) -> int:
    command = [sys.executable, str(REPO_ROOT / "tools" / "training_factory.py")]
    if prune:
        command.append("--prune")
    return run_command(command, env)


def run_benchmark_configs(config: PipelineConfig, env: dict[str, str], predict_in: str | None) -> int:
    command = [sys.executable, str(REPO_ROOT / "tools" / "benchmark_factory.py")]
    if predict_in:
        command.extend(["--predict-in", predict_in])
    if config.device:
        command.extend(["--device", config.device])
    return run_command(command, env)


def run_rf_configs(config: PipelineConfig, env: dict[str, str]) -> int:
    return run_command([sys.executable, str(REPO_ROOT / "tools" / "rf_factory.py")], env)


def run_metrics(config: PipelineConfig, env: dict[str, str]) -> int:
    return run_command(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "evaluate_benchmark.py"),
            "--gt",
            str(config.benchmark_corpus_root / "corpus_index.json"),
            "--runs",
            str(config.benchmark_root / "runs"),
            "--iou",
            "0.40",
            "--layer",
            "both",
            "--out",
            str(config.benchmark_root / "metrics.csv"),
            "--per-tape-out",
            str(config.benchmark_root / "metrics_per_tape.csv"),
        ],
        env,
    )


def print_status(config: PipelineConfig) -> int:
    state_paths = sorted((REPO_ROOT / "TRAINING" / "pipeline_state").glob("*.json"))
    state_paths += sorted((config.benchmark_root / "pipeline_state").glob("*/*.json"))
    counts: dict[tuple[str, str], int] = {}
    failed: list[dict[str, Any]] = []
    running: list[dict[str, Any]] = []
    missing_outputs: list[tuple[str, str]] = []
    for path in state_paths:
        state = read_state(path)
        if not state:
            continue
        key = (state["stage"], state["status"])
        counts[key] = counts.get(key, 0) + 1
        if state["status"] == "failed":
            failed.append(state)
        if state["status"] == "running":
            running.append(state)
        if state["status"] == "succeeded":
            for output in state.get("outputs", []):
                if not Path(output).exists():
                    missing_outputs.append((state["task_id"], output))

    print("Task counts:")
    for (stage, status), count in sorted(counts.items()):
        print(f"  {stage}:{status} -> {count}")
    if failed:
        print("Failed tasks:")
        for state in failed:
            print(f"  {state['stage']}:{state['task_id']} -> {state['log_path']}")
    if running:
        print("Running tasks:")
        for state in running:
            print(f"  {state['stage']}:{state['task_id']} -> {state['log_path']}")
    if missing_outputs:
        print("Succeeded states with missing outputs:")
        for task_id, output in missing_outputs:
            print(f"  {task_id} -> {output}")

    latest_logs = [
        REPO_ROOT / "TRAINING" / "pipeline_logs",
        config.benchmark_root / "pipeline_logs" / "prediction",
        config.benchmark_root / "pipeline_logs" / "evaluation",
        config.benchmark_root / "pipeline_logs" / "rf",
        config.benchmark_root / "pipeline_logs" / "cutouts",
    ]
    print("Latest logs:")
    for log_dir in latest_logs:
        if not log_dir.is_dir():
            continue
        logs = sorted(log_dir.glob("*.log"), key=lambda path: path.stat().st_mtime, reverse=True)
        if logs:
            print(f"  {log_dir}: {logs[0]}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default=None)
        subparser.add_argument("--jobs", type=int, default=None)
        subparser.add_argument("--force", action="store_true")
        subparser.add_argument("--keep-going", action="store_true")

    add_common(subparsers.add_parser("doctor"))
    add_common(subparsers.add_parser("config"))

    data_index = subparsers.add_parser("data-index")
    add_common(data_index)
    data_index.add_argument("--corpus", default=None)

    data_prepare = subparsers.add_parser("data-prepare")
    add_common(data_prepare)
    data_prepare.add_argument("--corpus", default=None)
    data_prepare.add_argument("--generate-spectrograms", action="store_true")

    add_common(subparsers.add_parser("data-count"))

    training_configs = subparsers.add_parser("training-configs")
    add_common(training_configs)
    training_configs.add_argument("--prune", action="store_true")

    training_run = subparsers.add_parser("training-run")
    add_common(training_run)
    training_run.add_argument("--resume-training", action="store_true")

    train = subparsers.add_parser("train")
    add_common(train)
    train.add_argument("--resume-training", action="store_true")
    train.add_argument("--prune", action="store_true")

    benchmark_configs = subparsers.add_parser("benchmark-configs")
    add_common(benchmark_configs)
    benchmark_configs.add_argument("--predict-in", default=None)

    add_common(subparsers.add_parser("prediction-run"))
    add_common(subparsers.add_parser("evaluation-run"))
    add_common(subparsers.add_parser("rf-configs"))
    add_common(subparsers.add_parser("rf-run"))

    cutouts = subparsers.add_parser("cutouts")
    add_common(cutouts)
    cutouts.add_argument("--stage", choices=sorted(CUTOUT_STAGE_ALIASES), default="postrf")
    cutouts.add_argument("--concat", action="store_true")
    cutouts.add_argument("--concat-gap-ms", type=int, default=250)
    cutouts.add_argument("--concat-basename", default=DEFAULT_CONCAT_BASENAME)

    add_common(subparsers.add_parser("metrics"))
    add_common(subparsers.add_parser("status"))

    all_parser = subparsers.add_parser("all")
    add_common(all_parser)
    all_parser.add_argument("--with-cutouts", action="store_true")
    all_parser.add_argument("--concat-cutouts", action="store_true")
    all_parser.add_argument("--concat-gap-ms", type=int, default=250)
    all_parser.add_argument("--concat-basename", default=DEFAULT_CONCAT_BASENAME)
    all_parser.add_argument("--predict-in", default=None)
    all_parser.add_argument("--resume-training", action="store_true")
    all_parser.add_argument("--prune", action="store_true")

    return parser.parse_args(argv)


def build_config_from_args(args: argparse.Namespace) -> PipelineConfig:
    overrides: dict[str, Any] = {}
    if getattr(args, "device", None):
        overrides["DEVICE"] = args.device
    if getattr(args, "jobs", None) is not None:
        overrides["JOBS"] = args.jobs
    return load_pipeline_config(overrides=overrides or None)


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    if raw_argv and raw_argv[0] == "_run_evaluation_task":
        if len(raw_argv) != 2:
            raise SystemExit("_run_evaluation_task requires one eval.cfg argument")
        config = load_pipeline_config()
        env = build_child_env(config)
        return run_evaluation_child(Path(raw_argv[1]).resolve(), env)

    args = parse_args(raw_argv)

    config = build_config_from_args(args)
    env = build_child_env(config)
    jobs = config.jobs
    if jobs < 1:
        raise ValueError("jobs must be >= 1")

    if args.command == "doctor":
        return doctor(config)
    if args.command == "config":
        print_json(config.as_dict())
        return 0
    if args.command == "data-index":
        corpus_root = resolve_corpus_arg(config, args.corpus)
        command = [sys.executable, str(REPO_ROOT / "data_preprocessing" / "build_alpaca_index.py"), str(corpus_root)]
        if run_command(command, env) != 0:
            return 1
        print(validate_corpus_index(corpus_root))
        return 0
    if args.command == "data-prepare":
        corpus_root = resolve_corpus_arg(config, args.corpus)
        command = [sys.executable, str(REPO_ROOT / "data_preprocessing" / "prepare_dataset.py"), str(corpus_root)]
        if args.generate_spectrograms:
            command.append("--generate_spectrograms")
        returncode = run_command(command, env)
        if returncode != 0:
            return returncode
        validate_dataset_dirs(corpus_root)
        return 0
    if args.command == "data-count":
        return run_command([sys.executable, str(REPO_ROOT / "data_preprocessing" / "count_dataset_files.py")], env)
    if args.command == "training-configs":
        return run_training_configs(config, env, prune=args.prune)
    if args.command == "training-run":
        tasks = discover_training_tasks(config, resume_training=args.resume_training)
        results = execute_tasks(tasks, jobs=jobs, force=args.force, keep_going=args.keep_going, env=env)
        return 0 if all(result.status != "failed" for result in results) else 1
    if args.command == "train":
        if run_training_configs(config, env, prune=args.prune) != 0:
            return 1
        tasks = discover_training_tasks(config, resume_training=args.resume_training)
        results = execute_tasks(tasks, jobs=jobs, force=args.force, keep_going=args.keep_going, env=env)
        return 0 if all(result.status != "failed" for result in results) else 1
    if args.command == "benchmark-configs":
        return run_benchmark_configs(config, env, predict_in=args.predict_in)
    if args.command == "prediction-run":
        tasks, resolved_device = discover_prediction_tasks(config)
        if resolved_device in {"cuda", "mps"} and jobs > 1:
            print(f"Warning: running {jobs} prediction tasks on one {resolved_device} device may exhaust memory.")
        results = execute_tasks(tasks, jobs=jobs, force=args.force, keep_going=args.keep_going, env=env)
        return 0 if all(result.status != "failed" for result in results) else 1
    if args.command == "evaluation-run":
        tasks = discover_evaluation_tasks(config)
        results = execute_tasks(tasks, jobs=jobs, force=args.force, keep_going=args.keep_going, env=env)
        return 0 if all(result.status != "failed" for result in results) else 1
    if args.command == "rf-configs":
        return run_rf_configs(config, env)
    if args.command == "rf-run":
        tasks = discover_rf_tasks(config)
        results = execute_tasks(tasks, jobs=jobs, force=args.force, keep_going=args.keep_going, env=env)
        return 0 if all(result.status != "failed" for result in results) else 1
    if args.command == "cutouts":
        tasks = discover_cutout_tasks(
            config,
            args.stage,
            concat=args.concat,
            concat_gap_ms=args.concat_gap_ms,
            concat_basename=args.concat_basename,
        )
        results = execute_tasks(tasks, jobs=jobs, force=args.force, keep_going=args.keep_going, env=env)
        return 0 if all(result.status != "failed" for result in results) else 1
    if args.command == "metrics":
        return run_metrics(config, env)
    if args.command == "status":
        return print_status(config)
    if args.command == "all":
        if doctor(config) != 0:
            return 1
        if args.force or not (config.training_corpus_root / "corpus_index.json").is_file():
            if run_command([sys.executable, str(REPO_ROOT / "data_preprocessing" / "build_alpaca_index.py"), str(config.training_corpus_root)], env) != 0:
                return 1
            validate_corpus_index(config.training_corpus_root)
        if args.force or not (config.training_data_root.is_dir() and any(config.training_data_root.glob("dataset_*"))):
            command = [sys.executable, str(REPO_ROOT / "data_preprocessing" / "prepare_dataset.py"), str(config.training_corpus_root)]
            if run_command(command, env) != 0:
                return 1
            validate_dataset_dirs(config.training_data_root)
        if run_training_configs(config, env, prune=args.prune) != 0:
            return 1
        training_results = execute_tasks(
            discover_training_tasks(config, resume_training=args.resume_training),
            jobs=jobs,
            force=args.force,
            keep_going=args.keep_going,
            env=env,
        )
        if any(result.status == "failed" for result in training_results):
            return 1
        if args.force or not (config.benchmark_corpus_root / "corpus_index.json").is_file():
            if run_command([sys.executable, str(REPO_ROOT / "data_preprocessing" / "build_alpaca_index.py"), str(config.benchmark_corpus_root)], env) != 0:
                return 1
            validate_corpus_index(config.benchmark_corpus_root)
        if run_benchmark_configs(config, env, predict_in=args.predict_in) != 0:
            return 1
        prediction_tasks, resolved_device = discover_prediction_tasks(config)
        if resolved_device in {"cuda", "mps"} and jobs > 1:
            print(f"Warning: running {jobs} prediction tasks on one {resolved_device} device may exhaust memory.")
        prediction_results = execute_tasks(
            prediction_tasks,
            jobs=jobs,
            force=args.force,
            keep_going=args.keep_going,
            env=env,
        )
        if any(result.status == "failed" for result in prediction_results):
            return 1
        evaluation_results = execute_tasks(
            discover_evaluation_tasks(config),
            jobs=jobs,
            force=args.force,
            keep_going=args.keep_going,
            env=env,
        )
        if any(result.status == "failed" for result in evaluation_results):
            return 1
        if run_rf_configs(config, env) != 0:
            return 1
        rf_results = execute_tasks(
            discover_rf_tasks(config),
            jobs=jobs,
            force=args.force,
            keep_going=args.keep_going,
            env=env,
        )
        if any(result.status == "failed" for result in rf_results):
            return 1
        if run_metrics(config, env) != 0:
            return 1
        if args.with_cutouts:
            for stage in ("evaluation", "postrf"):
                cutout_results = execute_tasks(
                    discover_cutout_tasks(
                        config,
                        stage,
                        concat=args.concat_cutouts,
                        concat_gap_ms=args.concat_gap_ms,
                        concat_basename=args.concat_basename,
                    ),
                    jobs=jobs,
                    force=args.force,
                    keep_going=args.keep_going,
                    env=env,
                )
                if any(result.status == "failed" for result in cutout_results):
                    return 1
        return 0

    raise SystemExit(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
