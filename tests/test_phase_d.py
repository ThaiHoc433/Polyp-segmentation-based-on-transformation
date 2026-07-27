import numpy as np

from core.phase_d import Metrics, compute_metrics, classify_failure, summarize


def test_compute_metrics_perfect_overlap():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:6, 2:6] = 255
    m = compute_metrics(mask, mask)
    assert m.dice == 1.0
    assert m.iou == 1.0
    assert m.precision == 1.0
    assert m.recall == 1.0


def test_compute_metrics_no_overlap():
    pred = np.zeros((10, 10), dtype=np.uint8)
    pred[0:3, 0:3] = 255
    gt = np.zeros((10, 10), dtype=np.uint8)
    gt[7:10, 7:10] = 255
    m = compute_metrics(pred, gt)
    assert m.dice == 0.0
    assert m.precision == 0.0
    assert m.recall == 0.0


def test_compute_metrics_known_values():
    pred = np.zeros((10, 10), dtype=np.uint8)
    pred[0:4, 0:4] = 255
    gt = np.zeros((10, 10), dtype=np.uint8)
    gt[0:2, 0:2] = 255
    m = compute_metrics(pred, gt)
    assert abs(m.recall - 1.0) < 1e-6
    assert abs(m.precision - 4 / 16) < 1e-6
    assert abs(m.dice - (2 * 4) / (16 + 4)) < 1e-6


def test_classify_failure_rules():
    assert classify_failure(Metrics(0.02, 0.01, 0.1, 0.1, 0.9)) == "Miss hoàn toàn"
    assert classify_failure(Metrics(0.4, 0.3, 0.8, 0.3, 0.9)) == "Under-segmentation"
    assert classify_failure(Metrics(0.4, 0.3, 0.3, 0.8, 0.9)) == "Over-segmentation"
    assert classify_failure(Metrics(0.3, 0.2, 0.55, 0.55, 0.9)) == "Biên mờ / contrast thấp"
    assert classify_failure(Metrics(0.9, 0.8, 0.9, 0.9, 0.99)) == "OK"


def test_summarize_stats():
    metrics_list = [
        Metrics(0.8, 0.6, 0.9, 0.8, 0.9),
        Metrics(0.4, 0.3, 0.4, 0.5, 0.8),
    ]
    stats = summarize(metrics_list)
    assert stats["n"] == 2
    assert abs(stats["dice_mean"] - 0.6) < 1e-6
    assert stats["pct_dice_above_50"] == 50.0
