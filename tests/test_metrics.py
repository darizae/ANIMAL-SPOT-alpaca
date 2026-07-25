from __future__ import annotations

from tools.evaluate_benchmark import interval_iou, match_events


def test_interval_iou():
    assert interval_iou(0.0, 1.0, 0.0, 1.0) == 1.0
    assert interval_iou(0.0, 1.0, 1.0, 2.0) == 0.0
    assert round(interval_iou(0.0, 2.0, 1.0, 3.0), 3) == 0.333


def test_match_events_handles_empty_and_one_to_one_matching():
    assert match_events([], [], 0.4) == (0, 0, 0, 0.0)
    assert match_events([], [(0.0, 1.0)], 0.4) == (0, 1, 0, 0.0)
    assert match_events([(0.0, 1.0)], [], 0.4) == (0, 0, 1, 0.0)

    tp, fp, fn, mean_iou = match_events(
        [(0.0, 1.0), (1.0, 2.0)],
        [(0.0, 2.0)],
        0.5,
    )
    assert (tp, fp, fn) == (1, 0, 1)
    assert mean_iou == 0.5
