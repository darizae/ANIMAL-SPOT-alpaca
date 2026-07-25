from __future__ import annotations

from types import SimpleNamespace

import pytest

from tools.pipeline_config import (
    DeviceResolutionError,
    config_to_argv,
    load_pipeline_config,
    parse_dotenv,
    parse_key_value_config,
    resolve_device,
)


def make_fake_torch(*, cuda: bool, mps: bool):
    return SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
    )


def test_dotenv_parsing_and_precedence(tmp_path, monkeypatch):
    repo_root = tmp_path / "repo root"
    repo_root.mkdir()
    (repo_root / ".env").write_text(
        "\n".join(
            [
                "# comment",
                "DATA_ROOT='data root'",
                "TRAINING_CORPUS=training corpus",
                "TRAINING_DATA_ROOT=$DATA_ROOT/${TRAINING_CORPUS}",
                "DEVICE=auto",
                "SRC_DIR=ANIMAL-SPOT",
            ]
        ),
        encoding="utf-8",
    )

    parsed = parse_dotenv(repo_root / ".env", repo_root_path=repo_root, base_env={})
    assert parsed["DATA_ROOT"] == "data root"
    assert parsed["TRAINING_DATA_ROOT"] == "data root/training corpus"

    monkeypatch.setenv("DEVICE", "cpu")
    config = load_pipeline_config(
        overrides={"DEVICE": "mps"},
        environ={"DEVICE": "cpu"},
        repo_root_path=repo_root,
    )
    assert config.device == "mps"
    assert config.data_root == repo_root / "data root"
    assert config.training_data_root == repo_root / "data root" / "training corpus"


def test_resolve_device_modes():
    assert resolve_device("cpu", torch_module=make_fake_torch(cuda=False, mps=False)).resolved == "cpu"
    assert resolve_device("auto", torch_module=make_fake_torch(cuda=True, mps=True)).resolved == "cuda"
    assert resolve_device("auto", torch_module=make_fake_torch(cuda=False, mps=True)).resolved == "mps"
    assert resolve_device("auto", torch_module=make_fake_torch(cuda=False, mps=False)).resolved == "cpu"

    with pytest.raises(DeviceResolutionError):
        resolve_device("cuda", torch_module=make_fake_torch(cuda=False, mps=False))
    with pytest.raises(DeviceResolutionError):
        resolve_device("mps", torch_module=make_fake_torch(cuda=False, mps=False))


def test_parse_key_value_config_and_argv(tmp_path):
    config_path = tmp_path / "example.cfg"
    config_path.write_text(
        "\n".join(
            [
                "debug=true",
                "device=auto",
                "unused=false",
                "path=/tmp/with spaces",
            ]
        ),
        encoding="utf-8",
    )

    parsed = parse_key_value_config(config_path)
    assert parsed == {"debug": "", "device": "auto", "path": "/tmp/with spaces"}
    assert config_to_argv(parsed) == ["--debug", "--device", "auto", "--path", "/tmp/with spaces"]
