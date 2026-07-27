from dataclasses import dataclass

import cv2
import numpy as np

from core.config import PipelineConfig


def resize_image(img_bgr: np.ndarray, size: tuple[int, int] = (256, 256)) -> np.ndarray:
    return cv2.resize(img_bgr, size, interpolation=cv2.INTER_LINEAR)


def remove_specular(img_bgr: np.ndarray, thresh: int = 240) -> tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, spec_mask = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
    spec_mask = cv2.dilate(spec_mask, np.ones((3, 3), np.uint8), iterations=1)
    despeckled = cv2.inpaint(img_bgr, spec_mask, 5, cv2.INPAINT_TELEA)
    return despeckled, spec_mask


def bilateral_denoise(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.bilateralFilter(img_bgr, d=9, sigmaColor=75, sigmaSpace=75)


def clahe_on_L(img_bgr: np.ndarray, clip: float = 2.0) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_channel)
    merged = cv2.merge([l_eq, a_channel, b_channel])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def build_roi_mask(img_bgr: np.ndarray, dark_thresh: int = 25) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, bright = cv2.threshold(gray, dark_thresh, 255, cv2.THRESH_BINARY)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    if n_labels <= 1:
        return np.full(gray.shape, 255, dtype=np.uint8)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    roi = np.where(labels == largest, 255, 0).astype(np.uint8)
    return cv2.erode(roi, np.ones((5, 5), np.uint8), iterations=1)


@dataclass
class PhaseAResult:
    resized: np.ndarray
    despeckled: np.ndarray
    denoised: np.ndarray
    color: np.ndarray
    gray: np.ndarray
    gray_float: np.ndarray
    despeckled_gray_float: np.ndarray
    specular_mask: np.ndarray
    specular_ratio: float
    roi: np.ndarray
    roi_coverage: float


def run_phase_a(img_bgr: np.ndarray, cfg: PipelineConfig) -> PhaseAResult:
    resized = resize_image(img_bgr, cfg.resize_to)
    despeckled, specular_mask = remove_specular(resized, cfg.specular_thresh)
    denoised = bilateral_denoise(despeckled)
    color = clahe_on_L(denoised, cfg.clahe_clip)
    roi = build_roi_mask(color, cfg.roi_dark_thresh)

    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    gray_float = (gray.astype(np.float32) / 255.0).astype(np.float32)
    despeckled_gray = cv2.cvtColor(despeckled, cv2.COLOR_BGR2GRAY)
    despeckled_gray_float = (despeckled_gray.astype(np.float32) / 255.0).astype(np.float32)

    return PhaseAResult(
        resized=resized,
        despeckled=despeckled,
        denoised=denoised,
        color=color,
        gray=gray,
        gray_float=gray_float,
        despeckled_gray_float=despeckled_gray_float,
        specular_mask=specular_mask,
        specular_ratio=float(np.mean(specular_mask > 0)),
        roi=roi,
        roi_coverage=float(np.mean(roi > 0)),
    )
