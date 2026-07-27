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


from core.config import PipelineConfig
from core.phase_b import (
    generate_markers, apply_watershed, slic_majority_vote, extract_contours, run_phase_b,
)


def _color_blob():
    color = np.full((256, 256, 3), 60, dtype=np.uint8)
    cv2.circle(color, (128, 128), 50, (30, 30, 200), -1)
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    roi = np.full((256, 256), 255, dtype=np.uint8)
    return color, gray, roi


def test_generate_markers_no_overlap_between_sure_fg_and_unknown():
    gray, roi = _blob_image()
    mask, _ = otsu_in_roi(gray, roi, invert=False)
    mask = fill_holes(keep_largest_component(clean_morphology(mask)))
    energy_map = np.zeros((256, 256), dtype=np.float32)
    sure_fg, sure_bg, unknown, markers = generate_markers(mask, energy_map, fg_ratio=0.4)
    assert not ((sure_fg > 0) & (unknown > 0)).any()
    assert markers.shape == gray.shape


def test_apply_watershed_returns_binary_mask():
    color, gray, roi = _color_blob()
    mask, _ = otsu_in_roi(gray, roi, invert=False)
    mask = fill_holes(keep_largest_component(clean_morphology(mask)))
    energy_map = np.zeros((256, 256), dtype=np.float32)
    _, _, _, markers = generate_markers(mask, energy_map, fg_ratio=0.4)
    ws_mask = apply_watershed(color, markers)
    assert ws_mask.shape == gray.shape
    assert set(np.unique(ws_mask)).issubset({0, 255})
    assert ws_mask[128, 128] == 255


def test_slic_majority_vote_covers_foreground_region():
    color, gray, roi = _color_blob()
    energy_map = np.zeros((256, 256), dtype=np.float32)
    ws_mask = np.zeros((256, 256), dtype=np.uint8)
    ws_mask[100:156, 100:156] = 255
    final_mask, segments = slic_majority_vote(color, energy_map, ws_mask, n_segments=100,
                                               compactness=10.0, energy_weight=0.3, vote_threshold=0.5)
    assert final_mask.shape == gray.shape
    assert segments.shape == gray.shape
    assert final_mask[128, 128] == 255


def test_extract_contours_finds_one_contour():
    mask = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(mask, (50, 50), 30, 255, -1)
    contours = extract_contours(mask)
    assert len(contours) == 1


def test_run_phase_b_end_to_end():
    color, gray, roi = _color_blob()
    energy_map = np.zeros((256, 256), dtype=np.float32)
    cfg = PipelineConfig()
    result = run_phase_b(color, gray, roi, energy_map, cfg)
    assert result.final_mask.shape == (256, 256)
    assert result.n_objects >= 0
    assert 0.0 <= result.area_ratio <= 1.0
