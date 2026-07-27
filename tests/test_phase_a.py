import numpy as np

from core.config import PipelineConfig
from core.phase_a import (
    resize_image, remove_specular, clahe_on_L, build_roi_mask, run_phase_a,
)


def _synthetic_image():
    rng = np.random.default_rng(0)
    img = rng.integers(40, 180, size=(300, 400, 3), dtype=np.uint8)
    img[50:80, 50:80] = 250
    return img


def test_resize_image_shape():
    out = resize_image(_synthetic_image(), (256, 256))
    assert out.shape == (256, 256, 3)
    assert out.dtype == np.uint8


def test_remove_specular_reduces_bright_pixels():
    img = resize_image(_synthetic_image(), (256, 256))
    despeckled, spec_mask = remove_specular(img, thresh=240)
    assert despeckled.shape == img.shape
    assert spec_mask.shape == img.shape[:2]
    assert set(np.unique(spec_mask)).issubset({0, 255})
    n_before = int(np.sum(img.max(axis=2) >= 240))
    n_after = int(np.sum(despeckled.max(axis=2) >= 240))
    assert n_after <= n_before


def test_clahe_on_L_preserves_shape_and_dtype():
    img = resize_image(_synthetic_image(), (256, 256))
    out = clahe_on_L(img, clip=2.0)
    assert out.shape == img.shape
    assert out.dtype == np.uint8


def test_build_roi_mask_binary():
    img = resize_image(_synthetic_image(), (256, 256))
    roi = build_roi_mask(img, dark_thresh=25)
    assert roi.shape == (256, 256)
    assert set(np.unique(roi)).issubset({0, 255})


def test_run_phase_a_outputs():
    cfg = PipelineConfig()
    result = run_phase_a(_synthetic_image(), cfg)
    assert result.color.shape == (256, 256, 3)
    assert result.gray.shape == (256, 256)
    assert result.gray_float.dtype == np.float32
    assert result.gray_float.min() >= 0.0 and result.gray_float.max() <= 1.0
    assert result.despeckled_gray_float.shape == (256, 256)
    assert 0.0 <= result.specular_ratio <= 1.0
    assert 0.0 <= result.roi_coverage <= 1.0
