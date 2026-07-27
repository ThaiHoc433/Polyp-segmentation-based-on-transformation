from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage
from skimage.segmentation import slic


def otsu_in_roi(gray_u8: np.ndarray, roi: np.ndarray, invert: bool = False):
    roi_bool = roi > 0
    values = gray_u8[roi_bool].reshape(-1, 1)
    if values.size == 0:
        return np.zeros_like(gray_u8), 0.0
    threshold, _ = cv2.threshold(values, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    _, full_mask = cv2.threshold(gray_u8, threshold, 255, flag)
    full_mask[~roi_bool] = 0
    return full_mask, float(threshold)


def clean_morphology(mask: np.ndarray, open_k: int = 2, close_k: int = 3) -> np.ndarray:
    open_kernel = np.ones((open_k, open_k), np.uint8)
    close_kernel = np.ones((close_k, close_k), np.uint8)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, close_kernel)


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n_labels <= 1:
        return mask
    h, w = mask.shape
    center = np.array([w / 2, h / 2])
    best_label, best_score = 0, -1.0
    for label in range(1, n_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        dist = np.linalg.norm(centroids[label] - center)
        score = area / (1.0 + dist)
        if score > best_score:
            best_score, best_label = score, label
    return np.where(labels == best_label, 255, 0).astype(np.uint8)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    filled = ndimage.binary_fill_holes(mask > 0)
    return filled.astype(np.uint8) * 255


def generate_markers(mask: np.ndarray, energy_map: np.ndarray | None, fg_ratio: float = 0.4):
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    if energy_map is not None:
        dist = dist * (1.0 - 0.5 * energy_map)
    max_dist = dist.max()
    if max_dist <= 1e-8:
        sure_fg = np.zeros_like(mask)
    else:
        sure_fg = np.where(dist > fg_ratio * max_dist, 255, 0).astype(np.uint8)
    sure_bg = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=3)
    unknown = cv2.subtract(sure_bg, sure_fg)

    _, labels = cv2.connectedComponents(sure_fg)
    markers = labels + 1
    markers[unknown > 0] = 0
    return sure_fg, sure_bg, unknown, markers


def apply_watershed(color_bgr: np.ndarray, markers: np.ndarray) -> np.ndarray:
    markers_ws = markers.copy().astype(np.int32)
    cv2.watershed(color_bgr, markers_ws)
    return np.where(markers_ws > 1, 255, 0).astype(np.uint8)


def slic_majority_vote(color_bgr: np.ndarray, energy_map: np.ndarray, watershed_mask: np.ndarray,
                        n_segments: int = 100, compactness: float = 10.0,
                        energy_weight: float = 0.3, vote_threshold: float = 0.5):
    lab = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_norm = lab / np.array([100.0, 255.0, 255.0], dtype=np.float32)
    energy_channel = (energy_map * energy_weight).astype(np.float32)[..., None]
    features = np.concatenate([lab_norm, energy_channel], axis=-1)

    segments = slic(features, n_segments=n_segments, compactness=compactness,
                     channel_axis=-1, start_label=1)

    final_mask = np.zeros_like(watershed_mask)
    ws_bool = watershed_mask > 0
    for seg_id in np.unique(segments):
        seg_pixels = segments == seg_id
        if np.mean(ws_bool[seg_pixels]) > vote_threshold:
            final_mask[seg_pixels] = 255
    return final_mask, segments


def extract_contours(mask: np.ndarray) -> list:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return list(contours)


@dataclass
class PhaseBResult:
    otsu_mask: np.ndarray
    otsu_threshold: float
    morph_mask: np.ndarray
    largest_mask: np.ndarray
    filled_mask: np.ndarray
    sure_fg: np.ndarray
    sure_bg: np.ndarray
    watershed_mask: np.ndarray
    final_mask: np.ndarray
    slic_segments: np.ndarray
    contours: list
    n_objects: int
    area_ratio: float


def run_phase_b(color, gray, roi, energy_map, cfg) -> PhaseBResult:
    otsu_mask, otsu_threshold = otsu_in_roi(gray, roi, cfg.otsu_invert)
    morph_mask = clean_morphology(otsu_mask, cfg.morph_open_kernel, cfg.morph_close_kernel)
    largest_mask = keep_largest_component(morph_mask)
    filled_mask = fill_holes(largest_mask)
    sure_fg, sure_bg, _, markers = generate_markers(filled_mask, energy_map, cfg.watershed_fg_ratio)
    watershed_mask = apply_watershed(color, markers)
    final_mask, slic_segments = slic_majority_vote(
        color, energy_map, watershed_mask,
        cfg.slic_n_segments, cfg.slic_compactness, cfg.slic_energy_weight, cfg.slic_vote_threshold,
    )
    contours = extract_contours(final_mask)
    n_labels, _ = cv2.connectedComponents(final_mask)

    return PhaseBResult(
        otsu_mask=otsu_mask, otsu_threshold=otsu_threshold, morph_mask=morph_mask,
        largest_mask=largest_mask, filled_mask=filled_mask,
        sure_fg=sure_fg, sure_bg=sure_bg, watershed_mask=watershed_mask,
        final_mask=final_mask, slic_segments=slic_segments, contours=contours,
        n_objects=max(0, n_labels - 1), area_ratio=float(np.mean(final_mask > 0)),
    )
