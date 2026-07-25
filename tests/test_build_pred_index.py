from __future__ import annotations

from pathlib import Path

from tools.build_pred_index import build_index


def test_build_index_from_annotations(tmp_path):
    run_root = tmp_path / "BENCHMARK" / "runs" / "model_a" / "len400_hop050_th90"
    annotation_dir = run_root / "evaluation" / "annotations"
    annotation_dir.mkdir(parents=True)
    annotation_path = annotation_dir / "clip.wav_0_900_predict_output.log.annotation.result.txt"
    annotation_path.write_text(
        "\n".join(
            [
                "Selection\tView\tChannel\tBegin time (s)\tEnd time (s)\tLow Freq (Hz)\tHigh Freq (Hz)\tSound type\tComments\tCNN logit (mean)",
                "1\tSpectrogram_1\t1\t0.1\t0.5\t0\t4000\ttarget\t\t0.2",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    index = build_index(run_root)
    assert index["meta"]["n_preds"] == 1
    assert index["entries"][0]["pred_path"] == "evaluation/annotations/clip.wav_0_900_predict_output.log.annotation.result.txt"
    assert index["entries"][0]["tape"] == "clip.wav_0_900.wav"
    assert index["entries"][0]["dur_s"] == 0.4
