from dataclasses import dataclass

import cv2
import numpy as np
import pywt

from core.config import PipelineConfig


def fft_analysis(gray_float: np.ndarray) -> np.ndarray:
    f = np.fft.fft2(gray_float)
    fshift = np.fft.fftshift(f)
    magnitude = 20 * np.log(np.abs(fshift) + 1e-8)
    return magnitude.astype(np.float32)


def _mad_sigma(detail_coeffs: np.ndarray) -> float:
    median = np.median(np.abs(detail_coeffs))
    return float(median / 0.6745)


def wavelet_denoise(gray_float: np.ndarray, wavelet: str = "db4", level: int = 3):
    coeffs = pywt.wavedec2(gray_float, wavelet=wavelet, level=level)
    approximation = coeffs[0]
    finest_diagonal_detail = coeffs[-1][2]
    sigma = _mad_sigma(finest_diagonal_detail)
    n = gray_float.size
    threshold = sigma * np.sqrt(2 * np.log(n))

    new_coeffs = [approximation]
    for cH, cV, cD in coeffs[1:]:
        new_coeffs.append((
            pywt.threshold(cH, threshold, mode="soft"),
            pywt.threshold(cV, threshold, mode="soft"),
            pywt.threshold(cD, threshold, mode="soft"),
        ))

    denoised = pywt.waverec2(new_coeffs, wavelet=wavelet)
    denoised = denoised[: gray_float.shape[0], : gray_float.shape[1]]
    denoised = np.clip(denoised, 0.0, 1.0).astype(np.float32)

    total_energy = float(sum(
        np.sum(cH ** 2) + np.sum(cV ** 2) + np.sum(cD ** 2)
        for cH, cV, cD in new_coeffs[1:]
    ))
    return denoised, total_energy, float(threshold), sigma


def compute_energy_map(gray_float: np.ndarray, wavelet: str = "db4", level: int = 3) -> np.ndarray:
    coeffs = pywt.wavedec2(gray_float, wavelet=wavelet, level=level)
    h, w = gray_float.shape
    energy = np.zeros((h, w), dtype=np.float32)
    for cH, cV, cD in coeffs[1:]:
        band_energy = np.sqrt(cH ** 2 + cV ** 2 + cD ** 2).astype(np.float32)
        band_energy = cv2.resize(band_energy, (w, h), interpolation=cv2.INTER_LINEAR)
        energy += band_energy
    energy -= energy.min()
    max_val = energy.max()
    if max_val > 1e-8:
        energy /= max_val
    return energy.astype(np.float32)


@dataclass
class PhaseCResult:
    fft_magnitude: np.ndarray
    denoised: np.ndarray
    sigma: float
    threshold: float
    total_energy: float
    energy_map: np.ndarray


def run_phase_c(despeckled_gray_float: np.ndarray, cfg: PipelineConfig) -> PhaseCResult:
    fft_magnitude = fft_analysis(despeckled_gray_float)
    denoised, total_energy, threshold, sigma = wavelet_denoise(
        despeckled_gray_float, cfg.wavelet_name, cfg.wavelet_level
    )
    energy_map = compute_energy_map(despeckled_gray_float, cfg.wavelet_name, cfg.wavelet_level)
    return PhaseCResult(
        fft_magnitude=fft_magnitude,
        denoised=denoised,
        sigma=sigma,
        threshold=threshold,
        total_energy=total_energy,
        energy_map=energy_map,
    )
