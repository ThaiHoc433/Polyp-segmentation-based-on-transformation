import cv2
import numpy as np

from core.phase_b import otsu_in_roi, clean_morphology, keep_largest_component, fill_holes


def _blob_image():
    rng = np.random.default_rng(1)
    noise = rng.integers(-5, 6, size=(256, 256))
    gray = np.clip(60 + noise, 0, 255).astype(np.uint8)
    cv2.circle(gray, (128, 128), 40, 200, -1)
    cv2.circle(gray, (20, 20), 1, 200, -1)
    roi = np.full((256, 256), 255, dtype=np.uint8)
    return gray, roi


def test_otsu_in_roi_recovers_bright_blob():
    gray, roi = _blob_image()
    mask, threshold = otsu_in_roi(gray, roi, invert=False)
    assert mask.shape == gray.shape
    assert 60 <= threshold < 200
    assert mask[128, 128] == 255
    assert mask[10, 10] == 0


def test_otsu_in_roi_invert_flips_polarity():
    gray, roi = _blob_image()
    mask, _ = otsu_in_roi(gray, roi, invert=True)
    assert mask[128, 128] == 0
    assert mask[10, 10] == 255


def test_clean_morphology_removes_small_noise():
    gray, roi = _blob_image()
    mask, _ = otsu_in_roi(gray, roi, invert=False)
    cleaned = clean_morphology(mask, open_k=3, close_k=3)
    assert cleaned[20, 20] == 0
    assert cleaned[128, 128] == 255


def test_keep_largest_component_drops_small_blob():
    gray, roi = _blob_image()
    mask, _ = otsu_in_roi(gray, roi, invert=False)
    largest = keep_largest_component(mask)
    n_labels, _ = cv2.connectedComponents(largest)
    assert n_labels == 2
    assert largest[128, 128] == 255
    assert largest[20, 20] == 0


def test_fill_holes_fills_interior_gap():
    mask = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(mask, (50, 50), 30, 255, -1)
    cv2.circle(mask, (50, 50), 5, 0, -1)
    filled = fill_holes(mask)
    assert filled[50, 50] == 255
