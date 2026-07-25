from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from tools.benchmark_factory import EVAL_TEMPLATE, PREDICT_TEMPLATE
from tools.extract_hums import main as extract_hums_main
from tools.rf_factory import render_rf_config
from tools.training_factory import render_training_config


def test_generated_configs_keep_inline_explanations(tmp_path):
    training_cfg = render_training_config(
        dataset_dir=tmp_path / "dataset_example",
        variant="v1_example",
        defaults={
            "max_train_epochs": 40,
            "epochs_per_eval": 2,
            "batch_size": 16,
            "lr": 1e-5,
            "beta1": 0.5,
            "lr_patience_epochs": 8,
            "lr_decay_factor": 0.5,
            "early_stopping_patience_epochs": 10,
            "sequence_len": 400,
            "freq_compression": "linear",
            "n_freq_bins": 128,
            "n_fft": 2048,
            "hop_length": 1024,
            "sr": 48000,
            "resnet": 18,
            "conv_kernel_size": 7,
            "num_classes": 2,
            "max_pool": 2,
            "fmin": 0,
            "fmax": 4000,
        },
        device="auto",
        num_workers=0,
        training_root=tmp_path / "TRAINING" / "runs",
        src_dir=tmp_path / "ANIMAL-SPOT",
    )
    assert "Inline comments explain every setting" in training_cfg
    assert "### device = Requested execution device" in training_cfg

    predict_cfg = PREDICT_TEMPLATE.format(
        src_dir="/tmp/src",
        model_path="/tmp/model.pk",
        prediction_log_dir="/tmp/logs",
        prediction_output_dir="/tmp/output",
        sequence_len=0.4,
        hop=0.05,
        threshold=0.9,
        device="auto",
        predict_in="/tmp/input",
    )
    assert "ANIMAL-SPOT PREDICTION CONFIG FILE" in predict_cfg
    assert "### input_file = Single WAV file or a directory" in predict_cfg

    eval_cfg = EVAL_TEMPLATE.format(
        prediction_output_dir="/tmp/output",
        evaluation_output_dir="/tmp/eval",
        threshold=0.9,
    )
    assert "ANIMAL-SPOT EVALUATION CONFIG FILE" in eval_cfg
    assert "### noise_in_anno" in eval_cfg

    rf_cfg = render_rf_config(
        run_root=tmp_path / "BENCHMARK" / "runs" / "v1" / "len400",
        audio_dir=tmp_path / "audio",
        rf_model=tmp_path / "model.pkl",
        rf_threshold=0.4,
        n_fft=2048,
        hop=1024,
        n_mfcc=13,
        include_deltas=True,
    )
    assert "RANDOM FOREST POST-FILTER CONFIG FILE" in rf_cfg
    assert "### rf_model_path = Trusted joblib/pickle RF model" in rf_cfg


def test_cutouts_concat_export_writes_bundle(tmp_path):
    run_root = tmp_path / "BENCHMARK" / "runs" / "model_a" / "len400_hop050_th90"
    audio_root = tmp_path / "audio"
    audio_root.mkdir(parents=True)
    audio_path = audio_root / "clip_a.wav_0_900.wav"
    samples = np.linspace(-0.5, 0.5, 4800, dtype=np.float32)
    sf.write(audio_path, samples, 48000)

    evaluation_dir = run_root / "evaluation"
    evaluation_dir.mkdir(parents=True)
    index_path = evaluation_dir / "index.json"
    index_path.write_text(
        json.dumps(
            {
                "meta": {"n_preds": 1},
                "entries": [
                    {
                        "uid": 1,
                        "pred_path": "evaluation/annotations/clip_a.annotation.result.txt",
                        "tape": "clip_a.wav_0_900.wav",
                        "start_s": 0.0,
                        "end_s": 0.05,
                        "dur_s": 0.05,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    assert extract_hums_main(
        [
            str(run_root),
            "--stage",
            "cnn",
            "--audio-dir",
            str(audio_root),
            "--concat",
            "--concat-gap-ms",
            "100",
        ]
    ) == 0

    cutout_dir = run_root / "evaluation" / "cutouts"
    per_event = cutout_dir / "clip_a.wav_0_900_0ms_50ms.wav"
    bundle_wav = cutout_dir / "exports" / "cutouts_concatenated.wav"
    bundle_json = cutout_dir / "exports" / "cutouts_concatenated.json"
    bundle_tsv = cutout_dir / "exports" / "cutouts_concatenated.raven.tsv"

    assert per_event.is_file()
    assert bundle_wav.is_file()
    assert bundle_json.is_file()
    assert bundle_tsv.is_file()

    manifest = json.loads(bundle_json.read_text(encoding="utf-8"))
    assert manifest["stage"] == "evaluation"
    assert manifest["gap_ms"] == 100
    assert manifest["n_segments"] == 1
    assert manifest["segments"][0]["source_tape"] == "clip_a.wav_0_900.wav"
    assert "Cutout File" in bundle_tsv.read_text(encoding="utf-8")
