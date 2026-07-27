import cv2
import numpy as np
from scipy import ndimage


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
