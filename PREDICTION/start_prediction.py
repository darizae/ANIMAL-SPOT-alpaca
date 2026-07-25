#!/usr/bin/env python3

"""
Module: start_prediction.py
Authors: Christian Bergler
Institution: Friedrich-Alexander-University Erlangen-Nuremberg, Department of Computer Science, Pattern Recognition Lab
Last Access: 27.12.2022
"""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.pipeline_config import config_to_argv, parse_key_value_config


LOG_LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
}


def build_logger(name: str, log_level: str) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.handlers.clear()
    logger.propagate = False
    level = LOG_LEVELS.get(log_level.lower(), logging.DEBUG)
    logger.setLevel(level)
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(level)
    stream_handler.setFormatter(
        logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    )
    logger.addHandler(stream_handler)
    return logger


def run_prediction(config_path: Path, log_level: str = "debug") -> int:
    logger = build_logger("prediction animal-spot", log_level)
    config_data = parse_key_value_config(config_path)
    logger.info("Config Data: %s", dict(config_data))

    if "src_dir" not in config_data:
        raise KeyError(f"{config_path} lacks src_dir")

    src_dir = Path(config_data["src_dir"])
    command = [
        sys.executable,
        "-W",
        "ignore::UserWarning",
        str(src_dir / "predict.py"),
        *config_to_argv(config_data, skip_keys={"src_dir"}),
    ]
    logger.info("Prediction Command: %s", command)
    logger.info("Start Prediction!!!")
    try:
        subprocess.run(command, cwd=REPO_ROOT, check=True)
    except subprocess.CalledProcessError as exc:
        logger.error("Prediction failed with exit code %s", exc.returncode)
        return exc.returncode
    return 0


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        raise SystemExit(
            "Invalid Number of Cmd Parameter. Only one argument -> path of config file"
        )
    return run_prediction(Path(argv[1]).resolve())


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
