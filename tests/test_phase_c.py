import numpy as np

from core.config import PipelineConfig
from core.phase_c import fft_analysis, wavelet_denoise, compute_energy_map, run_phase_c


def _noisy_gray_float(seed=0, noise_std=0.2):
    rng = np.random.default_rng(seed)
    base = np.zeros((256, 256), dtype=np.float32)
    base[80:180, 80:180] = 0.8
    noise = rng.normal(0, noise_std, base.shape).astype(np.float32)
    return np.clip(base + noise, 0.0, 1.0).astype(np.float32)


def test_fft_analysis_shape():
    img = _noisy_gray_float()
    mag = fft_analysis(img)
    assert mag.shape == img.shape
    assert mag.dtype == np.float32


def test_wavelet_denoise_sigma_reflects_noise_level():
    noisy = _noisy_gray_float(noise_std=0.3)
    clean = _noisy_gray_float(noise_std=0.0)
    denoised_noisy, _, _, sigma_noisy = wavelet_denoise(noisy)
    _, _, _, sigma_clean = wavelet_denoise(clean)
    assert denoised_noisy.shape == noisy.shape
    assert sigma_noisy > sigma_clean


def test_compute_energy_map_range():
    img = _noisy_gray_float()
    energy = compute_energy_map(img)
    assert energy.shape == img.shape
    assert energy.min() >= 0.0
    assert energy.max() <= 1.0 + 1e-6


def test_run_phase_c_outputs():
    cfg = PipelineConfig()
    img = _noisy_gray_float()
    result = run_phase_c(img, cfg)
    assert result.energy_map.shape == img.shape
    assert result.denoised.shape == img.shape
    assert result.total_energy >= 0.0
