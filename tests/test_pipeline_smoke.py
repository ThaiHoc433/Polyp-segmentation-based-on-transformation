from pathlib import Path

import cv2
import numpy as np
import pytest

from core import run_pipeline, prepare_gt
from core.config import PipelineConfig
from core.phase_d import compute_metrics

IMAGES_DIR = Path("raw/kvasir-seg/images")
MASKS_DIR = Path("raw/kvasir-seg/masks")


def _first_image_id():
    if not IMAGES_DIR.exists():
        return None
    ids = sorted(p.stem for p in IMAGES_DIR.glob("*.jpg"))
    return ids[0] if ids else None


_IMAGE_ID = _first_image_id()


@pytest.mark.skipif(_IMAGE_ID is None, reason="raw/kvasir-seg chưa có sẵn cục bộ")
def test_run_pipeline_smoke_on_real_image():
    img = cv2.imread(str(IMAGES_DIR / f"{_IMAGE_ID}.jpg"))
    gt_raw = cv2.imread(str(MASKS_DIR / f"{_IMAGE_ID}.jpg"), cv2.IMREAD_GRAYSCALE)
    assert img is not None and gt_raw is not None

    cfg = PipelineConfig()
    result = run_pipeline(img, cfg)
    assert result.final_mask.shape == (256, 256)
    assert set(np.unique(result.final_mask)).issubset({0, 255})

    gt = prepare_gt(gt_raw, cfg.resize_to)
    m = compute_metrics(result.final_mask, gt)
    assert 0.0 <= m.dice <= 1.0
