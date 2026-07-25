from __future__ import annotations

from pathlib import Path

import pytest

from tools.benchmark_factory import choose_model_artifact, resolve_predict_input
from tools.pipeline_config import validate_benchmark_variants


def touch(path: Path, *, mtime: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(path.name, encoding="utf-8")
    path.touch()
    path.chmod(0o644)
    path.stat()
    import os

    os.utime(path, (mtime, mtime))


def test_choose_model_artifact_priority(tmp_path):
    variant_dir = tmp_path / "models" / "v1_example"
    touch(variant_dir / "checkpoints" / "checkpoint_latest.pt", mtime=20)
    touch(variant_dir / "models" / "other_model.pk", mtime=10)
    touch(variant_dir / "models" / "ANIMAL-SPOT.pk", mtime=5)
    assert choose_model_artifact(variant_dir).name == "ANIMAL-SPOT.pk"

    (variant_dir / "models" / "ANIMAL-SPOT.pk").unlink()
    assert choose_model_artifact(variant_dir).name == "other_model.pk"

    (variant_dir / "models" / "other_model.pk").unlink()
    touch(variant_dir / "models" / "exported_model.pt", mtime=15)
    assert choose_model_artifact(variant_dir).name == "exported_model.pt"

    (variant_dir / "models" / "exported_model.pt").unlink()
    assert choose_model_artifact(variant_dir).name == "checkpoint_latest.pt"


def test_resolve_predict_input_validates_top_level_wavs(tmp_path):
    repo_root = tmp_path / "repo"
    corpus_root = repo_root / "data" / "benchmark_corpus_v1"
    labelled = corpus_root / "labelled_recordings"
    labelled.mkdir(parents=True)
    (labelled / "clip_a.wav").write_bytes(b"wav")
    resolved = resolve_predict_input(
        predict_in=None,
        repo_root=repo_root,
        benchmark_corpus_root=corpus_root,
    )
    assert resolved == labelled.resolve()

    empty = repo_root / "empty"
    empty.mkdir()
    with pytest.raises(RuntimeError):
        resolve_predict_input(
            predict_in=str(empty),
            repo_root=repo_root,
            benchmark_corpus_root=corpus_root,
        )


def test_validate_benchmark_variants_rejects_duplicate_tags():
    with pytest.raises(ValueError):
        validate_benchmark_variants(
            [
                {"seq_len": 0.4, "hop": 0.05, "threshold": 0.9},
                {"seq_len": 0.4, "hop": 0.05, "threshold": 0.9},
            ]
        )
