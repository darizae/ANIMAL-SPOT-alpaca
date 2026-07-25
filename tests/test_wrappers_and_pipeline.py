from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from PREDICTION.start_prediction import run_prediction
from TRAINING.start_training import run_training
from tools.pipeline import Task, should_skip_task, write_state


def test_run_training_propagates_child_failure(tmp_path, monkeypatch):
    cfg = tmp_path / "train.cfg"
    cfg.write_text("src_dir=/tmp/src\ndebug=true\n", encoding="utf-8")

    def fake_run(*args, **kwargs):
        raise subprocess.CalledProcessError(returncode=7, cmd=args[0])

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert run_training(cfg) == 7


def test_run_prediction_builds_safe_arg_list(tmp_path, monkeypatch):
    cfg = tmp_path / "predict.cfg"
    cfg.write_text("src_dir=/tmp/src\npath=/tmp/with spaces\ndebug=true\n", encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert run_prediction(cfg) == 0
    assert captured["command"] == [
        sys.executable,
        "-W",
        "ignore::UserWarning",
        "/tmp/src/predict.py",
        "--path",
        "/tmp/with spaces",
        "--debug",
    ]


def test_should_skip_task_requires_matching_state_and_validator(tmp_path):
    config_path = tmp_path / "task.cfg"
    config_path.write_text("value=1\n", encoding="utf-8")
    output_path = tmp_path / "output.txt"
    output_path.write_text("ok", encoding="utf-8")

    task = Task(
        stage="prediction",
        task_id="task-1",
        config_path=config_path,
        command=["python", "worker.py"],
        log_path=tmp_path / "task.log",
        state_path=tmp_path / "task.json",
        validator=lambda: [output_path],
    )
    write_state(
        task,
        status="succeeded",
        command=task.command,
        return_code=0,
        finished_at="2026-07-25T12:00:00Z",
        outputs=[output_path],
        started_at="2026-07-25T11:59:00Z",
    )
    assert should_skip_task(task, force=False) is True

    config_path.write_text("value=2\n", encoding="utf-8")
    assert should_skip_task(task, force=False) is False
