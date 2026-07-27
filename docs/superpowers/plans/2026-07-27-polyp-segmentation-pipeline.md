# Polyp Segmentation Pipeline (core/notebooks/frontend) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a from-scratch classical (non-deep-learning) polyp segmentation pipeline for Kvasir-SEG in `D:\TGMT_final`, organized as `core/notebooks/frontend`, with per-phase image export for reports and a Streamlit Cloud–deployable app.

**Architecture:** `core/` holds pure functions + dataclasses for phases A (preprocessing), C (FFT/wavelet, branches right after specular removal), B (segmentation, consumes energy map as a 4th SLIC channel), and D (metrics/failure taxonomy). `scripts/` orchestrate dataset split, parameter tuning, batch evaluation, and per-image report-image export, all built on `core.run_pipeline`. `frontend/app.py` (Streamlit) and `notebooks/01_pipeline_research.ipynb` both import `core` directly — no backend.

**Tech Stack:** Python 3.13, OpenCV 5.x (`opencv-python-headless` for deploy), NumPy 2.2+, SciPy 1.16+, scikit-image 0.26+ (SLIC), PyWavelets 1.9+ (DWT), Streamlit 1.56+, pandas, matplotlib, pytest.

## Global Constraints

- Python 3.13; library floors: `opencv-python-headless>=5.0`, `numpy>=2.2`, `scipy>=1.16`, `scikit-image>=0.26`, `PyWavelets>=1.9`, `streamlit>=1.56`, `pandas>=2.2`, `matplotlib>=3.10`, `pytest>=9.1` (matches globally installed versions — verified via `pip show`).
- No `backend/` directory — `core/notebooks/frontend` only, per user decision.
- All images resized to 256×256 throughout `core/` (matches `wavedec2(level=3)` requiring dims divisible by 2³).
- Phase C (`run_phase_c`) takes `PhaseAResult.despeckled_gray_float` (post specular-removal, pre-Bilateral/CLAHE) as input — NOT the final `gray_float` — so it branches from the same point as Bilateral+CLAHE, per the user-approved data-flow diagram.
- `slic_majority_vote` runs SLIC on a 4-channel stack: normalized LAB (3ch) + `energy_map * energy_weight` (1ch) — energy is a real SLIC feature channel, not just a watershed marker input.
- `raw/kvasir-seg/` is gitignored (dataset already present locally, not committed). `samples/` (2–3 curated images + masks) is committed for demo/tests/notebook.
- Streamlit UI uses `width="stretch"` (not the deprecated `use_container_width`), matching the fix already applied in the sibling `D:\TGMT` project.
- Every module/script docstring-free per house style (comments only for non-obvious WHY); UI/report text in Vietnamese, matching final.md's tone.
- Git identity for this repo: `ThaiHoc433` / `tienze1589@gmail.com` (set locally in Task 1, no global config changes).
- Never `git push` or create any Streamlit Cloud app automatically — Task 17/18 stop at "ready to push"; actual push/deploy is the user's action.

---

### Task 1: Project scaffolding

**Files:**
- Create: `.gitignore`, `requirements.txt`, `requirements-dev.txt`, `packages.txt`, `.streamlit/config.toml`, `pytest.ini`
- Create (empty package markers): `core/__init__.py`, `scripts/__init__.py`
- Create directories: `notebooks/`, `frontend/`, `tests/`, `samples/images/`, `samples/masks/`, `data/`

**Interfaces:**
- Produces: a working `pip install -r requirements-dev.txt` environment; `pytest.ini` pointing `pytest` at `tests/`; local git identity configured.

- [ ] **Step 1: Create directory structure and empty package markers**

```bash
cd /d/TGMT_final
mkdir -p core scripts tests notebooks frontend samples/images samples/masks data .streamlit
: > core/__init__.py
: > scripts/__init__.py
```

- [ ] **Step 2: Write `.gitignore`**

```
__pycache__/
*.pyc
.pytest_cache/
.venv/
raw/
outputs/
.ipynb_checkpoints/
```

- [ ] **Step 3: Write `requirements.txt`**

```
opencv-python-headless>=5.0
numpy>=2.2
scipy>=1.16
scikit-image>=0.26
PyWavelets>=1.9
streamlit>=1.56
pandas>=2.2
matplotlib>=3.10
```

- [ ] **Step 4: Write `requirements-dev.txt`**

```
-r requirements.txt
pytest>=9.1
jupyter>=1.0
ipykernel>=6.29
```

- [ ] **Step 5: Write `packages.txt`**

```
libgl1
libglib2.0-0
```

- [ ] **Step 6: Write `.streamlit/config.toml`**

```toml
[theme]
primaryColor = "#1a7f5a"
backgroundColor = "#ffffff"
secondaryBackgroundColor = "#f0f2f6"
textColor = "#262730"

[server]
maxUploadSize = 20
```

- [ ] **Step 7: Write `pytest.ini`**

```ini
[pytest]
testpaths = tests
```

- [ ] **Step 8: Set local git identity and install dependencies**

```bash
cd /d/TGMT_final
git config user.name "ThaiHoc433"
git config user.email "tienze1589@gmail.com"
python -m pip install -r requirements-dev.txt
```

- [ ] **Step 9: Commit**

```bash
git add .gitignore requirements.txt requirements-dev.txt packages.txt .streamlit/config.toml pytest.ini core/__init__.py scripts/__init__.py
git commit -m "chore: scaffold project structure, deps, and Streamlit/pytest config"
```

---

### Task 2: `core/config.py`

**Files:**
- Create: `core/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `PipelineConfig` dataclass with fields: `resize_to: tuple[int,int]`, `specular_thresh: int`, `clahe_clip: float`, `roi_dark_thresh: int`, `wavelet_name: str`, `wavelet_level: int`, `otsu_invert: bool`, `morph_open_kernel: int`, `morph_close_kernel: int`, `watershed_fg_ratio: float`, `slic_n_segments: int`, `slic_compactness: float`, `slic_energy_weight: float`, `slic_vote_threshold: float`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_config.py
from core.config import PipelineConfig


def test_default_values():
    cfg = PipelineConfig()
    assert cfg.resize_to == (256, 256)
    assert cfg.wavelet_level == 3
    assert 0.0 < cfg.watershed_fg_ratio < 1.0
    assert cfg.otsu_invert is False


def test_override():
    cfg = PipelineConfig(watershed_fg_ratio=0.5, otsu_invert=True)
    assert cfg.watershed_fg_ratio == 0.5
    assert cfg.otsu_invert is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'core.config'`

- [ ] **Step 3: Write `core/config.py`**

```python
from dataclasses import dataclass


@dataclass
class PipelineConfig:
    resize_to: tuple[int, int] = (256, 256)
    specular_thresh: int = 240
    clahe_clip: float = 2.0
    roi_dark_thresh: int = 25
    wavelet_name: str = "db4"
    wavelet_level: int = 3
    otsu_invert: bool = False
    morph_open_kernel: int = 2
    morph_close_kernel: int = 3
    watershed_fg_ratio: float = 0.4
    slic_n_segments: int = 100
    slic_compactness: float = 10.0
    slic_energy_weight: float = 0.3
    slic_vote_threshold: float = 0.5
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_config.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add core/config.py tests/test_config.py
git commit -m "feat: add PipelineConfig dataclass"
```

---

### Task 3: `core/phase_a.py` — Preprocessing

**Files:**
- Create: `core/phase_a.py`
- Test: `tests/test_phase_a.py`

**Interfaces:**
- Consumes: `PipelineConfig` (Task 2).
- Produces: `resize_image(img_bgr, size) -> np.ndarray`; `remove_specular(img_bgr, thresh) -> (despeckled, spec_mask)`; `bilateral_denoise(img_bgr) -> np.ndarray`; `clahe_on_L(img_bgr, clip) -> np.ndarray`; `build_roi_mask(img_bgr, dark_thresh) -> np.ndarray`; `PhaseAResult` dataclass with fields `resized, despeckled, denoised, color, gray, gray_float, despeckled_gray_float, specular_mask, specular_ratio, roi, roi_coverage`; `run_phase_a(img_bgr, cfg) -> PhaseAResult`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_phase_a.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_phase_a.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'core.phase_a'`

- [ ] **Step 3: Write `core/phase_a.py`**

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_phase_a.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: Commit**

```bash
git add core/phase_a.py tests/test_phase_a.py
git commit -m "feat: implement Phase A preprocessing pipeline"
```

---

### Task 4: `core/phase_c.py` — FFT / Wavelet (parallel branch)

**Files:**
- Create: `core/phase_c.py`
- Test: `tests/test_phase_c.py`

**Interfaces:**
- Consumes: `PipelineConfig` (Task 2); a `gray_float` array (from `PhaseAResult.despeckled_gray_float`, Task 3) as plain `np.ndarray` — this module does not import `core.phase_a`.
- Produces: `fft_analysis(gray_float) -> np.ndarray`; `wavelet_denoise(gray_float, wavelet, level) -> (denoised, total_energy, threshold, sigma)`; `compute_energy_map(gray_float, wavelet, level) -> np.ndarray`; `PhaseCResult` dataclass with fields `fft_magnitude, denoised, sigma, threshold, total_energy, energy_map`; `run_phase_c(despeckled_gray_float, cfg) -> PhaseCResult`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_phase_c.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_phase_c.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'core.phase_c'`

- [ ] **Step 3: Write `core/phase_c.py`**

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_phase_c.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add core/phase_c.py tests/test_phase_c.py
git commit -m "feat: implement Phase C FFT/wavelet parallel branch"
```

---

### Task 5: `core/phase_b.py` (part 1) — Otsu + morphological cleanup

**Files:**
- Create: `core/phase_b.py`
- Test: `tests/test_phase_b.py`

**Interfaces:**
- Produces: `otsu_in_roi(gray_u8, roi, invert=False) -> (mask, threshold)`; `clean_morphology(mask, open_k=2, close_k=3) -> mask`; `keep_largest_component(mask) -> mask` (center-weighted score `area / (1 + dist_to_center)`); `fill_holes(mask) -> mask`. These are consumed by Task 6.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_phase_b.py
import cv2
import numpy as np

from core.phase_b import otsu_in_roi, clean_morphology, keep_largest_component, fill_holes


def _blob_image():
    gray = np.full((256, 256), 60, dtype=np.uint8)
    cv2.circle(gray, (128, 128), 40, 200, -1)
    cv2.circle(gray, (20, 20), 3, 200, -1)
    roi = np.full((256, 256), 255, dtype=np.uint8)
    return gray, roi


def test_otsu_in_roi_recovers_bright_blob():
    gray, roi = _blob_image()
    mask, threshold = otsu_in_roi(gray, roi, invert=False)
    assert mask.shape == gray.shape
    assert 60 < threshold < 200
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_phase_b.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'core.phase_b'`

- [ ] **Step 3: Write `core/phase_b.py`**

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_phase_b.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: Commit**

```bash
git add core/phase_b.py tests/test_phase_b.py
git commit -m "feat: implement Phase B Otsu thresholding and morphological cleanup"
```

---

### Task 6: `core/phase_b.py` (part 2) — Markers, watershed, SLIC, contour, `run_phase_b`

**Files:**
- Modify: `core/phase_b.py` (append)
- Modify: `tests/test_phase_b.py` (append)

**Interfaces:**
- Consumes: `otsu_in_roi, clean_morphology, keep_largest_component, fill_holes` (Task 5); `PipelineConfig` (Task 2).
- Produces: `generate_markers(mask, energy_map, fg_ratio=0.4) -> (sure_fg, sure_bg, unknown, markers)`; `apply_watershed(color_bgr, markers) -> mask`; `slic_majority_vote(color_bgr, energy_map, watershed_mask, n_segments, compactness, energy_weight, vote_threshold) -> (final_mask, segments)`; `extract_contours(mask) -> list`; `PhaseBResult` dataclass (`otsu_mask, otsu_threshold, morph_mask, largest_mask, filled_mask, sure_fg, sure_bg, watershed_mask, final_mask, slic_segments, contours, n_objects, area_ratio`); `run_phase_b(color, gray, roi, energy_map, cfg) -> PhaseBResult` — consumed by Task 8 (`core/__init__.run_pipeline`).

- [ ] **Step 1: Write the failing test (append to `tests/test_phase_b.py`)**

```python
# append to tests/test_phase_b.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_phase_b.py -v`
Expected: FAIL with `ImportError: cannot import name 'generate_markers'`

- [ ] **Step 3: Append implementation to `core/phase_b.py`**

```python
# append to core/phase_b.py
from dataclasses import dataclass

from skimage.segmentation import slic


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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_phase_b.py -v`
Expected: PASS (10 passed)

- [ ] **Step 5: Commit**

```bash
git add core/phase_b.py tests/test_phase_b.py
git commit -m "feat: implement Phase B watershed, SLIC (with energy channel), and contour extraction"
```

---

### Task 7: `core/phase_d.py` — Evaluation & failure taxonomy

**Files:**
- Create: `core/phase_d.py`
- Test: `tests/test_phase_d.py`

**Interfaces:**
- Produces: `Metrics` dataclass (`dice, iou, precision, recall, specificity`, method `to_dict()`); `compute_metrics(pred_mask, gt_mask) -> Metrics`; `classify_failure(m: Metrics) -> str`; `summarize(list[Metrics]) -> dict`; `FAILURE_HINTS: dict[str, str]`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_phase_d.py
from core.phase_d import Metrics, compute_metrics, classify_failure, summarize
import numpy as np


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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_phase_d.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'core.phase_d'`

- [ ] **Step 3: Write `core/phase_d.py`**

```python
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class Metrics:
    dice: float
    iou: float
    precision: float
    recall: float
    specificity: float

    def to_dict(self) -> dict:
        return asdict(self)


def compute_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> Metrics:
    pred = pred_mask > 0
    gt = gt_mask > 0

    tp = int(np.sum(pred & gt))
    fp = int(np.sum(pred & ~gt))
    fn = int(np.sum(~pred & gt))
    tn = int(np.sum(~pred & ~gt))

    dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    union = tp + fp + fn
    iou = tp / union if union > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return Metrics(dice=dice, iou=iou, precision=precision, recall=recall, specificity=specificity)


FAILURE_HINTS = {
    "OK": "Kết quả tốt, không có dấu hiệu lỗi rõ rệt.",
    "Over-segmentation": "Precision thấp — mask lẫn nhiều vùng không phải polyp (niêm mạc sáng, specular residue).",
    "Under-segmentation": "Recall thấp — pipeline bỏ sót phần lớn polyp thật, thường do độ tương phản polyp/nền thấp.",
    "Miss hoàn toàn": "Otsu không tách được polyp khỏi nền — thường do polyp phẳng, cùng tông màu niêm mạc. "
                      "Đây là giới hạn cố hữu của ngưỡng toàn cục.",
    "Biên mờ / contrast thấp": "Dice trung bình, Precision/Recall không quá thấp — biên polyp bị mờ khiến Otsu "
                               "phân mảnh trước khi lọc.",
}


def classify_failure(m: Metrics) -> str:
    if m.dice < 0.05:
        return "Miss hoàn toàn"
    if m.recall < 0.5 and m.precision >= 0.5:
        return "Under-segmentation"
    if m.precision < 0.5 and m.recall >= 0.5:
        return "Over-segmentation"
    if m.dice < 0.5:
        return "Biên mờ / contrast thấp"
    return "OK"


def summarize(metrics_list: list) -> dict:
    if not metrics_list:
        return {}
    dices = np.array([m.dice for m in metrics_list])
    ious = np.array([m.iou for m in metrics_list])
    precisions = np.array([m.precision for m in metrics_list])
    recalls = np.array([m.recall for m in metrics_list])
    return {
        "n": len(metrics_list),
        "dice_mean": float(dices.mean()),
        "dice_median": float(np.median(dices)),
        "dice_std": float(dices.std()),
        "iou_mean": float(ious.mean()),
        "precision_mean": float(precisions.mean()),
        "recall_mean": float(recalls.mean()),
        "pct_dice_above_50": float(np.mean(dices >= 0.5) * 100),
        "pct_fail_below_10": float(np.mean(dices < 0.10) * 100),
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_phase_d.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: Commit**

```bash
git add core/phase_d.py tests/test_phase_d.py
git commit -m "feat: implement Phase D metrics and failure taxonomy"
```

---

### Task 8: `core/__init__.py` — `run_pipeline` orchestrator + `prepare_gt`

**Files:**
- Modify: `core/__init__.py`
- Test: `tests/test_pipeline_smoke.py`

**Interfaces:**
- Consumes: `run_phase_a`/`PhaseAResult` (Task 3), `run_phase_c`/`PhaseCResult` (Task 4), `run_phase_b`/`PhaseBResult` (Task 6), `compute_metrics`/`classify_failure`/`summarize`/`Metrics`/`FAILURE_HINTS` (Task 7).
- Produces: `PipelineResult` dataclass (`phase_a, phase_c, phase_b, final_mask`); `run_pipeline(img_bgr, cfg=None) -> PipelineResult`; `prepare_gt(gt_gray, size=(256,256)) -> np.ndarray` — consumed by `scripts/*` (Tasks 11–13) and `frontend/app.py` (Task 15).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_pipeline_smoke.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_pipeline_smoke.py -v`
Expected: FAIL with `ImportError: cannot import name 'run_pipeline' from 'core'`

- [ ] **Step 3: Write `core/__init__.py`**

```python
from dataclasses import dataclass

import cv2
import numpy as np

from core.config import PipelineConfig
from core.phase_a import PhaseAResult, run_phase_a
from core.phase_b import PhaseBResult, run_phase_b
from core.phase_c import PhaseCResult, run_phase_c
from core.phase_d import FAILURE_HINTS, Metrics, classify_failure, compute_metrics, summarize

__all__ = [
    "PipelineConfig", "PipelineResult", "run_pipeline", "prepare_gt",
    "PhaseAResult", "PhaseBResult", "PhaseCResult",
    "Metrics", "compute_metrics", "classify_failure", "summarize", "FAILURE_HINTS",
]


@dataclass
class PipelineResult:
    phase_a: PhaseAResult
    phase_c: PhaseCResult
    phase_b: PhaseBResult
    final_mask: np.ndarray


def run_pipeline(img_bgr: np.ndarray, cfg: PipelineConfig | None = None) -> PipelineResult:
    if cfg is None:
        cfg = PipelineConfig()
    phase_a = run_phase_a(img_bgr, cfg)
    phase_c = run_phase_c(phase_a.despeckled_gray_float, cfg)
    phase_b = run_phase_b(phase_a.color, phase_a.gray, phase_a.roi, phase_c.energy_map, cfg)
    return PipelineResult(phase_a=phase_a, phase_c=phase_c, phase_b=phase_b, final_mask=phase_b.final_mask)


def prepare_gt(gt_gray: np.ndarray, size: tuple[int, int] = (256, 256)) -> np.ndarray:
    resized = cv2.resize(gt_gray, size, interpolation=cv2.INTER_NEAREST)
    _, binary = cv2.threshold(resized, 127, 255, cv2.THRESH_BINARY)
    return binary
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_pipeline_smoke.py -v`
Expected: PASS (1 passed), or `1 skipped` if `raw/kvasir-seg` isn't present — both acceptable, but on this machine it IS present, so it must PASS.

- [ ] **Step 5: Run the full test suite so far**

Run: `python -m pytest -v`
Expected: All tests from Tasks 2–8 pass (28 passed).

- [ ] **Step 6: Commit**

```bash
git add core/__init__.py tests/test_pipeline_smoke.py
git commit -m "feat: add run_pipeline orchestrator and prepare_gt helper"
```

---

### Task 9: `core/reporting.py` — shared image-saving helpers

**Files:**
- Create: `core/reporting.py`
- Test: `tests/test_reporting.py`

**Interfaces:**
- Produces: `save_step(img, path: Path, title: str, cmap: str | None = None) -> None`; `make_montage(images_titles: list[tuple[np.ndarray, str]], path: Path, cmaps: list[str | None] | None = None) -> None` — consumed by `scripts/export_report_images.py` (Task 13) and `notebooks/01_pipeline_research.ipynb` (Task 14).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_reporting.py
import numpy as np

from core.reporting import save_step, make_montage


def test_save_step_creates_file(tmp_path):
    img = np.zeros((50, 50, 3), dtype=np.uint8)
    out_path = tmp_path / "sub" / "step.png"
    save_step(img, out_path, "Test step")
    assert out_path.exists()


def test_save_step_handles_grayscale_cmap(tmp_path):
    img = np.random.randint(0, 255, (50, 50), dtype=np.uint8)
    out_path = tmp_path / "gray.png"
    save_step(img, out_path, "Gray", cmap="gray")
    assert out_path.exists()


def test_make_montage_creates_file(tmp_path):
    img1 = np.zeros((50, 50, 3), dtype=np.uint8)
    img2 = np.full((50, 50), 128, dtype=np.uint8)
    out_path = tmp_path / "montage.png"
    make_montage([(img1, "A"), (img2, "B")], out_path, cmaps=[None, "gray"])
    assert out_path.exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_reporting.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'core.reporting'`

- [ ] **Step 3: Write `core/reporting.py`**

```python
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _to_bgr_uint8(img: np.ndarray) -> np.ndarray:
    if img.dtype != np.uint8:
        arr = img.astype(np.float32)
        if arr.max() <= 1.0 + 1e-6:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    else:
        arr = img
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    return arr


def save_step(img: np.ndarray, path: Path, title: str, cmap: str | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4, 4))
    if cmap is not None:
        ax.imshow(img, cmap=cmap)
    else:
        ax.imshow(cv2.cvtColor(_to_bgr_uint8(img), cv2.COLOR_BGR2RGB))
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def make_montage(images_titles: list, path: Path, cmaps: list | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(images_titles)
    if cmaps is None:
        cmaps = [None] * n
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, (img, title), cmap in zip(axes, images_titles, cmaps):
        if cmap is not None:
            ax.imshow(img, cmap=cmap)
        else:
            ax.imshow(cv2.cvtColor(_to_bgr_uint8(img), cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_reporting.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add core/reporting.py tests/test_reporting.py
git commit -m "feat: add shared report-image saving helpers"
```

---

### Task 10: `scripts/split_dataset.py` — generate `data/splits.json`

**Files:**
- Create: `scripts/split_dataset.py`

**Interfaces:**
- Produces: `data/splits.json` with keys `train`/`val`/`test` (lists of image-id strings, 70/15/15, seed 42) — consumed by Tasks 11–12.

- [ ] **Step 1: Write `scripts/split_dataset.py`**

```python
import json
import random
from pathlib import Path

RAW_IMAGES = Path("raw/kvasir-seg/images")
OUT_PATH = Path("data/splits.json")
SEED = 42
TRAIN_RATIO, VAL_RATIO = 0.70, 0.15


def main():
    ids = sorted(p.stem for p in RAW_IMAGES.glob("*.jpg"))
    rng = random.Random(SEED)
    rng.shuffle(ids)

    n = len(ids)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    splits = {
        "train": sorted(ids[:n_train]),
        "val": sorted(ids[n_train:n_train + n_val]),
        "test": sorted(ids[n_train + n_val:]),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    print(f"train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the script**

Run: `python -m scripts.split_dataset`
Expected: prints `train=700 val=150 test=150` (or similar 70/15/15 counts for however many images are in `raw/kvasir-seg/images`) and creates `data/splits.json`.

- [ ] **Step 3: Verify the output**

Run: `python -c "import json; d=json.load(open('data/splits.json')); print(len(d['train']), len(d['val']), len(d['test'])); assert set(d['train']) & set(d['val']) == set(); assert set(d['train']) & set(d['test']) == set()"`
Expected: prints the three counts, no assertion error (no overlap between splits).

- [ ] **Step 4: Commit**

```bash
git add scripts/split_dataset.py data/splits.json
git commit -m "feat: add dataset split script and generate train/val/test split"
```

---

### Task 11: `scripts/tune_on_train.py` — empirical Otsu polarity + grid-search tuning

**Files:**
- Create: `scripts/tune_on_train.py`

**Interfaces:**
- Consumes: `data/splits.json` (Task 10), `core.run_pipeline`/`prepare_gt`/`compute_metrics` (Tasks 3–8).
- Produces: `outputs/best_params.json` with keys `otsu_invert, watershed_fg_ratio, slic_energy_weight, val_dice` — consumed by Task 12 (`run_batch.py`).

- [ ] **Step 1: Write `scripts/tune_on_train.py`**

```python
import json
import random
from pathlib import Path

import cv2
import numpy as np

from core import compute_metrics, prepare_gt, run_pipeline
from core.config import PipelineConfig

IMAGES_DIR = Path("raw/kvasir-seg/images")
MASKS_DIR = Path("raw/kvasir-seg/masks")
SPLITS_PATH = Path("data/splits.json")
OUT_PATH = Path("outputs/best_params.json")

TRAIN_SUBSAMPLE = 60
POLARITY_SAMPLE = 60


def _load(image_id: str):
    img = cv2.imread(str(IMAGES_DIR / f"{image_id}.jpg"))
    gt_raw = cv2.imread(str(MASKS_DIR / f"{image_id}.jpg"), cv2.IMREAD_GRAYSCALE)
    return img, gt_raw


def detect_otsu_polarity(train_ids: list) -> bool:
    rng = random.Random(7)
    sample = rng.sample(train_ids, min(POLARITY_SAMPLE, len(train_ids)))
    brighter_votes, counted = 0, 0
    for image_id in sample:
        img, gt_raw = _load(image_id)
        if img is None or gt_raw is None:
            continue
        resized = cv2.resize(img, (256, 256))
        gt = prepare_gt(gt_raw, (256, 256))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        polyp_pixels, bg_pixels = gray[gt > 0], gray[gt == 0]
        if polyp_pixels.size == 0 or bg_pixels.size == 0:
            continue
        counted += 1
        if polyp_pixels.mean() > bg_pixels.mean():
            brighter_votes += 1
    invert = counted > 0 and (brighter_votes / counted) < 0.5
    print(f"Polyp sáng hơn nền ở {brighter_votes}/{counted} ảnh -> otsu_invert={invert}")
    return invert


def evaluate_params(ids: list, cfg: PipelineConfig) -> float:
    dices = []
    for image_id in ids:
        img, gt_raw = _load(image_id)
        if img is None or gt_raw is None:
            continue
        result = run_pipeline(img, cfg)
        gt = prepare_gt(gt_raw, cfg.resize_to)
        dices.append(compute_metrics(result.final_mask, gt).dice)
    return float(np.mean(dices)) if dices else 0.0


def main():
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    train_ids, val_ids = splits["train"], splits["val"]

    otsu_invert = detect_otsu_polarity(train_ids)

    rng = random.Random(13)
    train_sub = rng.sample(train_ids, min(TRAIN_SUBSAMPLE, len(train_ids)))

    best_score, best_params = -1.0, None
    for fg_ratio in (0.3, 0.4, 0.5):
        for energy_weight in (0.0, 0.3, 0.6):
            cfg = PipelineConfig(otsu_invert=otsu_invert, watershed_fg_ratio=fg_ratio,
                                  slic_energy_weight=energy_weight)
            score = evaluate_params(train_sub, cfg)
            print(f"fg_ratio={fg_ratio} energy_weight={energy_weight} -> Dice(train_sub)={score:.4f}")
            if score > best_score:
                best_score, best_params = score, cfg

    val_score = evaluate_params(val_ids, best_params)
    print(f"Best: fg_ratio={best_params.watershed_fg_ratio} energy_weight={best_params.slic_energy_weight}")
    print(f"Dice trên val (toàn bộ, {len(val_ids)} ảnh) = {val_score:.4f}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({
        "otsu_invert": best_params.otsu_invert,
        "watershed_fg_ratio": best_params.watershed_fg_ratio,
        "slic_energy_weight": best_params.slic_energy_weight,
        "val_dice": val_score,
    }, indent=2), encoding="utf-8")
    print(f"Đã ghi {OUT_PATH}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the script (this runs the pipeline ~600+ times; expect several minutes)**

Run: `python -m scripts.tune_on_train`
Expected: prints the polarity detection line, 9 grid lines, the best combo, the val Dice, and writes `outputs/best_params.json`.

- [ ] **Step 3: Verify the output**

Run: `python -c "import json; d=json.load(open('outputs/best_params.json')); print(d); assert 'otsu_invert' in d and 'watershed_fg_ratio' in d and 'slic_energy_weight' in d"`
Expected: prints the dict, no assertion error.

- [ ] **Step 4: Commit**

```bash
git add scripts/tune_on_train.py
git commit -m "feat: add parameter tuning script (Otsu polarity + grid-search)"
```

(`outputs/best_params.json` is gitignored via `outputs/` — it is regenerated by re-running this script; `run_batch.py` in Task 12 reads it from disk.)

---

### Task 12: `scripts/run_batch.py` — batch evaluation on a split

**Files:**
- Create: `scripts/run_batch.py`

**Interfaces:**
- Consumes: `data/splits.json` (Task 10), `outputs/best_params.json` (Task 11), `core.run_pipeline`/`prepare_gt`/`compute_metrics`/`classify_failure`/`summarize`/`Metrics` (Tasks 3–8).
- Produces: `outputs/metrics.csv` (per-image rows: `id, dice, iou, precision, recall, specificity, failure_class`), `outputs/report.md` (aggregate stats).

- [ ] **Step 1: Write `scripts/run_batch.py`**

```python
import json
import sys
from pathlib import Path

import cv2
import pandas as pd

from core import classify_failure, compute_metrics, prepare_gt, run_pipeline, summarize
from core.config import PipelineConfig
from core.phase_d import Metrics

IMAGES_DIR = Path("raw/kvasir-seg/images")
MASKS_DIR = Path("raw/kvasir-seg/masks")
SPLITS_PATH = Path("data/splits.json")
BEST_PARAMS_PATH = Path("outputs/best_params.json")
OUT_DIR = Path("outputs")


def load_config() -> PipelineConfig:
    if BEST_PARAMS_PATH.exists():
        params = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))
        return PipelineConfig(
            otsu_invert=params["otsu_invert"],
            watershed_fg_ratio=params["watershed_fg_ratio"],
            slic_energy_weight=params["slic_energy_weight"],
        )
    return PipelineConfig()


def main():
    split_name = sys.argv[1] if len(sys.argv) > 1 else "test"
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    ids = splits[split_name]
    cfg = load_config()

    rows = []
    for image_id in ids:
        img = cv2.imread(str(IMAGES_DIR / f"{image_id}.jpg"))
        gt_raw = cv2.imread(str(MASKS_DIR / f"{image_id}.jpg"), cv2.IMREAD_GRAYSCALE)
        if img is None or gt_raw is None:
            continue
        result = run_pipeline(img, cfg)
        gt = prepare_gt(gt_raw, cfg.resize_to)
        m = compute_metrics(result.final_mask, gt)
        rows.append({"id": image_id, **m.to_dict(), "failure_class": classify_failure(m)})

    df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "metrics.csv", index=False)

    metrics_list = [
        Metrics(row["dice"], row["iou"], row["precision"], row["recall"], row["specificity"])
        for row in rows
    ]
    stats = summarize(metrics_list)

    report_lines = [
        f"# Báo cáo đánh giá — split: {split_name}",
        "",
        f"Số ảnh: {stats.get('n', 0)}",
        "",
        "| Metric | Mean | Median | Std |",
        "|---|---|---|---|",
        f"| Dice | {stats.get('dice_mean', 0):.4f} | {stats.get('dice_median', 0):.4f} | {stats.get('dice_std', 0):.4f} |",
        f"| IoU | {stats.get('iou_mean', 0):.4f} | - | - |",
        f"| Precision | {stats.get('precision_mean', 0):.4f} | - | - |",
        f"| Recall | {stats.get('recall_mean', 0):.4f} | - | - |",
        "",
        f"% ảnh Dice >= 0.5: {stats.get('pct_dice_above_50', 0):.1f}%",
        f"% ảnh Dice < 0.10 (fail nặng): {stats.get('pct_fail_below_10', 0):.1f}%",
    ]
    (OUT_DIR / "report.md").write_text("\n".join(report_lines), encoding="utf-8")
    print("\n".join(report_lines))


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the script on the test split**

Run: `python -m scripts.run_batch test`
Expected: prints the Markdown report to stdout, creates `outputs/metrics.csv` (one row per test image) and `outputs/report.md`.

- [ ] **Step 3: Verify the output**

Run: `python -c "import pandas as pd; df = pd.read_csv('outputs/metrics.csv'); print(df.shape); assert df['dice'].between(0,1).all()"`
Expected: prints `(150, 7)` (or however many test images), no assertion error.

- [ ] **Step 4: Commit**

```bash
git add scripts/run_batch.py
git commit -m "feat: add batch evaluation script producing metrics.csv and report.md"
```

---

### Task 13: `scripts/export_report_images.py` — per-image report export + curate `samples/`

**Files:**
- Create: `scripts/export_report_images.py`
- Create: `samples/images/*.jpg`, `samples/masks/*.jpg` (2 curated images, copied from `raw/`)

**Interfaces:**
- Consumes: `core.run_pipeline`/`prepare_gt`/`compute_metrics`/`classify_failure` (Tasks 3–8), `core.reporting.save_step`/`make_montage` (Task 9).
- Produces (per invocation): `outputs/<image_id>/phase_a/*.png`, `phase_c/*.png`, `phase_b/*.png`, `phase_d/*.png`, `montage_phase_a.png`, `montage_phase_c.png`, `montage_phase_b.png`, `montage_overview.png`.

- [ ] **Step 1: Write `scripts/export_report_images.py`**

```python
import sys
from pathlib import Path

import cv2
import numpy as np

from core import classify_failure, compute_metrics, prepare_gt, run_pipeline
from core.config import PipelineConfig
from core.reporting import make_montage, save_step

IMAGES_DIR = Path("raw/kvasir-seg/images")
MASKS_DIR = Path("raw/kvasir-seg/masks")
OUT_DIR = Path("outputs")


def _resolve_image_path(arg: str) -> Path:
    p = Path(arg)
    if p.exists():
        return p
    candidate = IMAGES_DIR / f"{arg}.jpg"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Không tìm thấy ảnh: {arg}")


def main():
    if len(sys.argv) < 2:
        print("Dùng: python -m scripts.export_report_images <image_id hoặc path> [--gt <path>]")
        sys.exit(1)

    image_arg = sys.argv[1]
    gt_arg = sys.argv[sys.argv.index("--gt") + 1] if "--gt" in sys.argv else None

    image_path = _resolve_image_path(image_arg)
    image_id = image_path.stem
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Không đọc được ảnh: {image_path}")

    gt_path = Path(gt_arg) if gt_arg else MASKS_DIR / f"{image_id}.jpg"
    gt_raw = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE) if gt_path.exists() else None

    cfg = PipelineConfig()
    result = run_pipeline(img, cfg)
    a, c, b = result.phase_a, result.phase_c, result.phase_b

    out_dir = OUT_DIR / image_id
    a_dir, c_dir, b_dir, d_dir = (out_dir / p for p in ("phase_a", "phase_c", "phase_b", "phase_d"))

    save_step(a.resized, a_dir / "01_resized.png", "1. Resized 256x256")
    save_step(a.specular_mask, a_dir / "02_specular_mask.png",
              f"2. Specular mask ({a.specular_ratio * 100:.1f}%)", cmap="gray")
    save_step(a.despeckled, a_dir / "03_despeckled.png", "3. Specular removed")
    save_step(a.denoised, a_dir / "04_bilateral.png", "4. Bilateral filter")
    save_step(a.color, a_dir / "05_clahe.png", "5. CLAHE (kênh L)")
    save_step(a.roi, a_dir / "06_roi.png", f"6. ROI mask ({a.roi_coverage * 100:.1f}%)", cmap="gray")

    save_step(c.fft_magnitude, c_dir / "01_fft_magnitude.png", "1. FFT magnitude (log)", cmap="viridis")
    save_step(c.denoised, c_dir / "02_wavelet_denoised.png", "2. Wavelet denoised", cmap="gray")
    save_step(c.energy_map, c_dir / "03_energy_map.png", "3. Energy map", cmap="hot")

    save_step(b.otsu_mask, b_dir / "01_otsu.png", f"1. Otsu (thr={b.otsu_threshold:.0f})", cmap="gray")
    save_step(b.morph_mask, b_dir / "02_morphology.png", "2. Morphology open+close", cmap="gray")
    save_step(b.largest_mask, b_dir / "03_largest_cc.png", "3. Largest component", cmap="gray")
    save_step(b.filled_mask, b_dir / "04_filled_holes.png", "4. Fill holes", cmap="gray")
    save_step(b.watershed_mask, b_dir / "05_watershed.png", "5. Watershed", cmap="gray")
    save_step(b.final_mask, b_dir / "06_final_slic.png", f"6. SLIC vote ({b.n_objects} vùng)", cmap="gray")

    overlay = a.color.copy()
    cv2.drawContours(overlay, b.contours, -1, (0, 255, 0), 2)
    save_step(overlay, b_dir / "07_contour_overlay.png", "7. Contour overlay")

    make_montage(
        [(a.resized, "Resized"), (a.despeckled, "Despeckled"), (a.denoised, "Bilateral"),
         (a.color, "CLAHE"), (a.roi, "ROI")],
        out_dir / "montage_phase_a.png", cmaps=[None, None, None, None, "gray"],
    )
    make_montage(
        [(c.fft_magnitude, "FFT"), (c.denoised, "Wavelet denoised"), (c.energy_map, "Energy map")],
        out_dir / "montage_phase_c.png", cmaps=["viridis", "gray", "hot"],
    )
    make_montage(
        [(b.otsu_mask, "Otsu"), (b.morph_mask, "Morphology"), (b.largest_mask, "Largest CC"),
         (b.filled_mask, "Fill holes"), (b.watershed_mask, "Watershed"), (b.final_mask, "SLIC final")],
        out_dir / "montage_phase_b.png", cmaps=["gray"] * 6,
    )

    if gt_raw is not None:
        gt = prepare_gt(gt_raw, cfg.resize_to)
        m = compute_metrics(b.final_mask, gt)
        label = classify_failure(m)

        diff = np.zeros((*b.final_mask.shape, 3), dtype=np.uint8)
        pred_bool, gt_bool = b.final_mask > 0, gt > 0
        diff[pred_bool & gt_bool] = (0, 255, 0)
        diff[pred_bool & ~gt_bool] = (0, 0, 255)
        diff[~pred_bool & gt_bool] = (255, 0, 0)
        save_step(diff, d_dir / "overlay_tp_fp_fn.png",
                  f"TP=xanh la FP=do FN=xanh duong | Dice={m.dice:.3f} ({label})")

        print(f"Dice={m.dice:.4f} IoU={m.iou:.4f} Precision={m.precision:.4f} Recall={m.recall:.4f}")
        print(f"Phân loại: {label}")

    make_montage(
        [(a.resized, "Input"), (a.color, "Phase A"), (c.energy_map, "Phase C energy"),
         (b.final_mask, "Phase B mask"), (overlay, "Contour")],
        out_dir / "montage_overview.png", cmaps=[None, None, "hot", "gray", None],
    )

    print(f"Đã lưu ảnh báo cáo vào {out_dir}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Pick an "easy" and a "hard" sample from `outputs/metrics.csv` (produced in Task 12) and export report images for both**

```bash
python -c "
import pandas as pd
df = pd.read_csv('outputs/metrics.csv')
print('easy:', df.loc[df['dice'].idxmax(), 'id'], df['dice'].max())
print('hard:', df.loc[df['dice'].idxmin(), 'id'], df['dice'].min())
"
```

Note the two printed ids as `<EASY_ID>` and `<HARD_ID>`, then run:

```bash
python -m scripts.export_report_images <EASY_ID>
python -m scripts.export_report_images <HARD_ID>
```

Expected: both commands print Dice/IoU/Precision/Recall + phân loại, and `outputs/<EASY_ID>/` and `outputs/<HARD_ID>/` each contain `phase_a/`, `phase_b/`, `phase_c/`, `phase_d/`, and 4 montage PNGs.

- [ ] **Step 3: Curate `samples/` from these two images**

```bash
cp raw/kvasir-seg/images/<EASY_ID>.jpg samples/images/
cp raw/kvasir-seg/masks/<EASY_ID>.jpg samples/masks/
cp raw/kvasir-seg/images/<HARD_ID>.jpg samples/images/
cp raw/kvasir-seg/masks/<HARD_ID>.jpg samples/masks/
```

- [ ] **Step 4: Verify**

Run: `ls samples/images samples/masks`
Expected: 2 files in each directory, matching `<EASY_ID>.jpg`/`<HARD_ID>.jpg`.

- [ ] **Step 5: Commit**

```bash
git add scripts/export_report_images.py samples/images samples/masks
git commit -m "feat: add report-image export script and curate easy/hard demo samples"
```

---

### Task 14: `notebooks/01_pipeline_research.ipynb`

**Files:**
- Create: `notebooks/01_pipeline_research.ipynb`

**Interfaces:**
- Consumes: `core.run_pipeline` (Task 8), `core.reporting.save_step`/`make_montage` (Task 9), images from `samples/` (Task 13).

- [ ] **Step 1: Write the notebook JSON**

Create `notebooks/01_pipeline_research.ipynb` with cells (markdown + code) that mirror `final.md`'s demo scripts, adapted to this project's API — one cell per phase, each printing shapes/ranges and displaying images inline with matplotlib, plus a final cell calling `core.reporting.save_step`/`make_montage` to write into `outputs/<id>/...` (same layout as Task 13's script, so the notebook is for interactive exploration while the script is the reproducible generator). Use this structure (as actual notebook JSON, not a description):

```json
{
 "cells": [
  {"cell_type": "markdown", "metadata": {}, "source": ["# Polyp Segmentation — Nghiên cứu pipeline theo từng phase\n", "\n", "Notebook này chạy từng phase A/C/B/D trên 1 ảnh mẫu và hiển thị kết quả trung gian."]},
  {"cell_type": "code", "execution_count": null, "metadata": {}, "outputs": [], "source": [
    "import sys, pathlib\n",
    "sys.path.insert(0, str(pathlib.Path.cwd().parent if pathlib.Path.cwd().name == 'notebooks' else pathlib.Path.cwd()))\n",
    "import cv2\n",
    "import matplotlib.pyplot as plt\n",
    "import core\n",
    "from core.config import PipelineConfig\n",
    "\n",
    "SAMPLES = pathlib.Path('..') / 'samples'\n",
    "image_id = sorted(p.stem for p in (SAMPLES / 'images').glob('*.jpg'))[0]\n",
    "img = cv2.imread(str(SAMPLES / 'images' / f'{image_id}.jpg'))\n",
    "gt_raw = cv2.imread(str(SAMPLES / 'masks' / f'{image_id}.jpg'), cv2.IMREAD_GRAYSCALE)\n",
    "print('image_id:', image_id, 'shape:', img.shape)"
  ]},
  {"cell_type": "markdown", "metadata": {}, "source": ["## Phase A — Preprocessing"]},
  {"cell_type": "code", "execution_count": null, "metadata": {}, "outputs": [], "source": [
    "cfg = PipelineConfig()\n",
    "a = core.run_phase_a(img, cfg) if hasattr(core, 'run_phase_a') else __import__('core.phase_a', fromlist=['run_phase_a']).run_phase_a(img, cfg)\n",
    "print('resized:', a.resized.shape)\n",
    "print('specular_ratio: %.3f roi_coverage: %.3f' % (a.specular_ratio, a.roi_coverage))\n",
    "fig, axes = plt.subplots(1, 4, figsize=(16, 4))\n",
    "for ax, (im, title) in zip(axes, [(a.resized, 'Resized'), (a.despeckled, 'Despeckled'), (a.denoised, 'Bilateral'), (a.color, 'CLAHE')]):\n",
    "    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_title(title); ax.axis('off')\n",
    "plt.show()"
  ]},
  {"cell_type": "markdown", "metadata": {}, "source": ["## Phase C — FFT / Wavelet (nhánh song song, input là ảnh sau specular removal)"]},
  {"cell_type": "code", "execution_count": null, "metadata": {}, "outputs": [], "source": [
    "from core.phase_c import run_phase_c\n",
    "c = run_phase_c(a.despeckled_gray_float, cfg)\n",
    "print('sigma=%.5f threshold=%.5f total_energy=%.1f' % (c.sigma, c.threshold, c.total_energy))\n",
    "fig, axes = plt.subplots(1, 3, figsize=(12, 4))\n",
    "axes[0].imshow(c.fft_magnitude, cmap='viridis'); axes[0].set_title('FFT magnitude'); axes[0].axis('off')\n",
    "axes[1].imshow(c.denoised, cmap='gray'); axes[1].set_title('Wavelet denoised'); axes[1].axis('off')\n",
    "axes[2].imshow(c.energy_map, cmap='hot'); axes[2].set_title('Energy map'); axes[2].axis('off')\n",
    "plt.show()"
  ]},
  {"cell_type": "markdown", "metadata": {}, "source": ["## Phase B — Segmentation"]},
  {"cell_type": "code", "execution_count": null, "metadata": {}, "outputs": [], "source": [
    "from core.phase_b import run_phase_b\n",
    "b = run_phase_b(a.color, a.gray, a.roi, c.energy_map, cfg)\n",
    "print('otsu_threshold=%.0f n_objects=%d area_ratio=%.3f' % (b.otsu_threshold, b.n_objects, b.area_ratio))\n",
    "fig, axes = plt.subplots(1, 6, figsize=(24, 4))\n",
    "steps = [(b.otsu_mask, 'Otsu'), (b.morph_mask, 'Morphology'), (b.largest_mask, 'Largest CC'), (b.filled_mask, 'Fill holes'), (b.watershed_mask, 'Watershed'), (b.final_mask, 'SLIC final')]\n",
    "for ax, (im, title) in zip(axes, steps):\n",
    "    ax.imshow(im, cmap='gray'); ax.set_title(title); ax.axis('off')\n",
    "plt.show()"
  ]},
  {"cell_type": "markdown", "metadata": {}, "source": ["## Phase D — Đánh giá"]},
  {"cell_type": "code", "execution_count": null, "metadata": {}, "outputs": [], "source": [
    "gt = core.prepare_gt(gt_raw, cfg.resize_to)\n",
    "m = core.compute_metrics(b.final_mask, gt)\n",
    "label = core.classify_failure(m)\n",
    "print(m.to_dict())\n",
    "print('Phân loại:', label, '-', core.FAILURE_HINTS[label])"
  ]},
  {"cell_type": "markdown", "metadata": {}, "source": ["## Xuất ảnh báo cáo đầy đủ (giống `scripts/export_report_images.py`)"]},
  {"cell_type": "code", "execution_count": null, "metadata": {}, "outputs": [], "source": [
    "from core.reporting import save_step, make_montage\n",
    "out_dir = pathlib.Path('..') / 'outputs' / f'{image_id}_notebook'\n",
    "make_montage([(a.resized, 'Input'), (a.color, 'Phase A'), (c.energy_map, 'Phase C energy'), (b.final_mask, 'Phase B mask')],\n",
    "             out_dir / 'montage_overview.png', cmaps=[None, None, 'hot', 'gray'])\n",
    "print('Đã lưu vào', out_dir)"
  ]}
 ],
 "metadata": {
  "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
  "language_info": {"name": "python", "version": "3.13"}
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
```

(The `hasattr(core, 'run_phase_a')` fallback line in the Phase A cell is defensive against `core/__init__.py` not re-exporting `run_phase_a` — since Task 8's `__init__.py` does NOT re-export `run_phase_a` directly (only `PhaseAResult`), replace that line with the direct import shown below before saving — use this exact line instead:)

```python
"from core.phase_a import run_phase_a\n",
"a = run_phase_a(img, cfg)\n",
```

- [ ] **Step 2: Verify the notebook runs top-to-bottom without errors**

Run: `python -m jupyter nbconvert --to notebook --execute notebooks/01_pipeline_research.ipynb --output executed_check.ipynb --output-dir notebooks`
Expected: exits 0, creates `notebooks/executed_check.ipynb`. Delete the check file after confirming: `rm notebooks/executed_check.ipynb`.

- [ ] **Step 3: Commit**

```bash
git add notebooks/01_pipeline_research.ipynb
git commit -m "docs: add interactive research notebook covering all phases"
```

---

### Task 15: `frontend/app.py` — Streamlit app

**Files:**
- Create: `frontend/app.py`

**Interfaces:**
- Consumes: `core.run_pipeline`, `core.prepare_gt`, `core.compute_metrics`, `core.classify_failure`, `core.FAILURE_HINTS`, `core.config.PipelineConfig` (Tasks 2–8); reads `samples/images/*.jpg` + `samples/masks/*.jpg` (Task 13) and `outputs/metrics.csv` (Task 12) if present.

- [ ] **Step 1: Write `frontend/app.py`**

```python
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from core import classify_failure, compute_metrics, prepare_gt, run_pipeline, FAILURE_HINTS
from core.config import PipelineConfig

ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "samples"
OUTPUTS_DIR = ROOT / "outputs"

st.set_page_config(page_title="Polyp Segmentation Pipeline", layout="wide")
st.title("Polyp Segmentation Pipeline (xử lý ảnh cổ điển)")


def _to_rgb(img: np.ndarray) -> np.ndarray:
    if img.dtype != np.uint8:
        arr = img.astype(np.float32)
        arr = arr * 255.0 if arr.max() <= 1.0 + 1e-6 else arr
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    else:
        arr = img
    if arr.ndim == 2:
        return arr
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def _normalize_float(img: np.ndarray) -> np.ndarray:
    arr = img.astype(np.float32)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-8:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def _list_samples() -> list:
    images_dir = SAMPLES_DIR / "images"
    if not images_dir.exists():
        return []
    return sorted(p.stem for p in images_dir.glob("*.jpg"))


def _load_from_sample(sample_id: str):
    img = cv2.imread(str(SAMPLES_DIR / "images" / f"{sample_id}.jpg"))
    gt_path = SAMPLES_DIR / "masks" / f"{sample_id}.jpg"
    gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE) if gt_path.exists() else None
    return img, gt


def _load_from_upload(data: bytes):
    arr = np.frombuffer(data, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR), None


with st.sidebar:
    st.header("Đầu vào")
    samples = _list_samples()
    choice = st.selectbox("Ảnh mẫu", ["(upload ảnh riêng)"] + samples)
    uploaded = st.file_uploader("Hoặc upload ảnh", type=["jpg", "jpeg", "png"])

    st.header("Tham số Phase B")
    fg_ratio = st.slider("watershed_fg_ratio", 0.1, 0.7, 0.4, 0.05)
    energy_weight = st.slider("slic_energy_weight", 0.0, 1.0, 0.3, 0.1)
    otsu_invert = st.checkbox("Otsu invert (polyp tối hơn nền)", value=False)

if uploaded is not None:
    img, gt_raw = _load_from_upload(uploaded.read())
elif choice != "(upload ảnh riêng)":
    img, gt_raw = _load_from_sample(choice)
else:
    img, gt_raw = None, None

if img is None:
    st.info("Chọn ảnh mẫu ở thanh bên hoặc upload ảnh để bắt đầu.")
    st.stop()

cfg = PipelineConfig(watershed_fg_ratio=fg_ratio, slic_energy_weight=energy_weight, otsu_invert=otsu_invert)
result = run_pipeline(img, cfg)
a, c, b = result.phase_a, result.phase_c, result.phase_b

tab1, tab2, tab3, tab4 = st.tabs(["Ảnh gốc", "Phase A + C", "Phase B", "Phase D — Đánh giá"])

with tab1:
    col1, col2 = st.columns(2)
    col1.image(_to_rgb(img), caption=f"Input gốc {img.shape}", width="stretch")
    col2.image(_to_rgb(a.resized), caption="Resized 256x256", width="stretch")

with tab2:
    st.subheader("Phase A — Preprocessing")
    cols = st.columns(4)
    cols[0].image(a.specular_mask, caption=f"Specular mask ({a.specular_ratio * 100:.1f}%)", width="stretch")
    cols[1].image(_to_rgb(a.despeckled), caption="Specular removed", width="stretch")
    cols[2].image(_to_rgb(a.denoised), caption="Bilateral filter", width="stretch")
    cols[3].image(_to_rgb(a.color), caption="CLAHE (kênh L)", width="stretch")
    st.image(a.roi, caption=f"ROI mask ({a.roi_coverage * 100:.1f}%)", width="stretch")

    st.subheader("Phase C — FFT / Wavelet (song song, input sau specular removal)")
    cols2 = st.columns(3)
    cols2[0].image(_normalize_float(c.fft_magnitude), caption="FFT magnitude (log, chuẩn hoá)", width="stretch")
    cols2[1].image(c.denoised, caption="Wavelet denoised", width="stretch", clamp=True)
    cols2[2].image(c.energy_map, caption="Energy map", width="stretch", clamp=True)
    st.caption(f"sigma={c.sigma:.5f}  threshold={c.threshold:.5f}  total_energy={c.total_energy:.1f}")

with tab3:
    st.subheader("Phase B — Segmentation")
    cols = st.columns(3)
    cols[0].image(b.otsu_mask, caption=f"Otsu (thr={b.otsu_threshold:.0f})", width="stretch")
    cols[1].image(b.morph_mask, caption="Morphology open+close", width="stretch")
    cols[2].image(b.largest_mask, caption="Largest component", width="stretch")
    cols3 = st.columns(3)
    cols3[0].image(b.filled_mask, caption="Fill holes", width="stretch")
    cols3[1].image(b.watershed_mask, caption="Watershed", width="stretch")
    cols3[2].image(b.final_mask, caption=f"SLIC vote ({b.n_objects} vùng, {b.area_ratio * 100:.1f}%)", width="stretch")

    overlay = a.color.copy()
    cv2.drawContours(overlay, b.contours, -1, (0, 255, 0), 2)
    st.image(_to_rgb(overlay), caption="Contour overlay lên ảnh gốc", width="stretch")

with tab4:
    st.subheader("Phase D — Đánh giá ảnh hiện tại")
    if gt_raw is not None:
        gt = prepare_gt(gt_raw, cfg.resize_to)
        m = compute_metrics(b.final_mask, gt)
        label = classify_failure(m)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Dice", f"{m.dice:.4f}")
        c2.metric("IoU", f"{m.iou:.4f}")
        c3.metric("Precision", f"{m.precision:.4f}")
        c4.metric("Recall", f"{m.recall:.4f}")
        st.write(f"**Phân loại:** {label} — {FAILURE_HINTS[label]}")

        diff = np.zeros((*b.final_mask.shape, 3), dtype=np.uint8)
        pred_bool, gt_bool = b.final_mask > 0, gt > 0
        diff[pred_bool & gt_bool] = (0, 255, 0)
        diff[pred_bool & ~gt_bool] = (0, 0, 255)
        diff[~pred_bool & gt_bool] = (255, 0, 0)
        st.image(diff, caption="TP=xanh lá  FP=đỏ  FN=xanh dương", width="stretch")
    else:
        st.info("Ảnh này không có ground-truth mask (upload tự do) — không tính được metric.")

    st.subheader("Tổng hợp trên tập test (nếu đã chạy scripts/run_batch.py)")
    metrics_csv = OUTPUTS_DIR / "metrics.csv"
    if metrics_csv.exists():
        df = pd.read_csv(metrics_csv)
        st.dataframe(df.describe())
        st.bar_chart(df.set_index("id")["dice"])
    else:
        st.caption("Chưa có outputs/metrics.csv — chạy `python -m scripts.run_batch test` trước.")
```

- [ ] **Step 2: Run the app locally and smoke-check it renders**

Run (background, then curl the root page): `python -m streamlit run frontend/app.py --server.headless true --server.port 8600 &` then `curl -s -o /dev/null -w "%{http_code}\n" http://localhost:8600` (retry a few times over ~10s while Streamlit starts), then stop the process.
Expected: HTTP `200`. Then kill the streamlit process (`pkill -f "streamlit run frontend/app.py"` or the platform equivalent).

- [ ] **Step 3: Commit**

```bash
git add frontend/app.py
git commit -m "feat: add Streamlit frontend with 4-tab phase visualization"
```

---

### Task 16: `streamlit_app.py` root entrypoint + deploy files review

**Files:**
- Create: `streamlit_app.py`

**Interfaces:**
- Consumes: `frontend/app.py` (Task 15) via `runpy`.

- [ ] **Step 1: Write `streamlit_app.py`**

```python
import os
import runpy

runpy.run_path(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend", "app.py"),
    run_name="__main__",
)
```

- [ ] **Step 2: Run the app via the root entrypoint to confirm it behaves identically to Task 15**

Run: `python -m streamlit run streamlit_app.py --server.headless true --server.port 8601 &` then `curl -s -o /dev/null -w "%{http_code}\n" http://localhost:8601`, then stop the process.
Expected: HTTP `200`.

- [ ] **Step 3: Verify `packages.txt` and `requirements.txt` are deploy-ready**

Run: `cat packages.txt requirements.txt`
Expected: `packages.txt` has `libgl1` and `libglib2.0-0`; `requirements.txt` has `opencv-python-headless` (not `opencv-python`) plus the other 6 deploy deps — both were written in Task 1, this step just confirms nothing drifted.

- [ ] **Step 4: Commit**

```bash
git add streamlit_app.py
git commit -m "feat: add Streamlit Cloud entrypoint (runpy loads frontend/app.py)"
```

---

### Task 17: `README.md` — final documentation with real measured results

**Files:**
- Create: `README.md`

**Interfaces:**
- Consumes: actual numbers from `outputs/report.md` (Task 12) — this task must read that file and paste its real Dice/IoU/Precision/Recall into the README, not placeholder numbers.

- [ ] **Step 1: Read the real results**

Run: `cat outputs/report.md`

- [ ] **Step 2: Write `README.md`**, substituting `<DICE_MEAN>`, `<IOU_MEAN>`, `<PRECISION_MEAN>`, `<RECALL_MEAN>`, `<N_TEST>` below with the exact values just read from `outputs/report.md`:

```markdown
# Polyp Segmentation Pipeline (Kvasir-SEG) — xử lý ảnh cổ điển

Pipeline segmentation polyp bằng xử lý ảnh cổ điển (không deep learning), 4 phase:
Preprocessing (A) → FFT/Wavelet song song (C) → Segmentation (B) → Evaluation (D).
Cấu trúc `core/ notebooks/ frontend/` — xem `docs/superpowers/specs/` để biết thiết kế chi tiết.

## Cài đặt

```bash
pip install -r requirements-dev.txt
```

## Chạy end-to-end

```bash
# 1. Chia train/val/test (70/15/15, seed cố định)
python -m scripts.split_dataset

# 2. Tune tham số (đo polarity Otsu thực nghiệm + grid-search fg_ratio/energy_weight)
python -m scripts.tune_on_train

# 3. Đánh giá trên tập test (dùng tham số đã tune)
python -m scripts.run_batch test

# 4. Xuất ảnh từng bước cho báo cáo (ảnh lẻ có nhãn + montage)
python -m scripts.export_report_images <image_id>

# 5. Mở app demo tương tác
streamlit run frontend/app.py
```

## Kết quả đo được trên tập test (<N_TEST> ảnh)

| Metric | Mean |
|---|---|
| Dice | <DICE_MEAN> |
| IoU | <IOU_MEAN> |
| Precision | <PRECISION_MEAN> |
| Recall | <RECALL_MEAN> |

Precision thấp hơn Recall → pipeline có xu hướng **over-segment** (Otsu toàn cục không phân biệt
được niêm mạc sáng tự nhiên với polyp thật) — xem `docs/superpowers/specs/` mục "Ghi chú số liệu".

## Output sinh ra ở `outputs/`

- `best_params.json` — tham số tốt nhất từ `tune_on_train.py`.
- `metrics.csv` — Dice/IoU/Precision/Recall + nhãn lỗi cho từng ảnh test.
- `report.md` — thống kê tổng hợp.
- `<image_id>/phase_a/`, `phase_b/`, `phase_c/`, `phase_d/` — ảnh từng bước có nhãn (từ `export_report_images.py`).
- `<image_id>/montage_*.png` — ảnh ghép lưới tổng quan mỗi phase, dùng trực tiếp trong báo cáo.

## Deploy lên Streamlit Community Cloud

1. Push repo này lên GitHub (public, hoặc cấp quyền private cho Streamlit).
2. Vào https://share.streamlit.io → **New app** → chọn repo, branch `main`, main file path `streamlit_app.py`.
3. Streamlit Cloud cài `requirements.txt` (pip) + `packages.txt` (apt: `libgl1`, `libglib2.0-0`) tự động.
4. URL dạng `https://<tên-app>.streamlit.app`, tự rebuild mỗi lần `git push` lên `main`.

`raw/kvasir-seg/` (dataset đầy đủ) không được commit — `samples/` (2 ảnh mẫu) đủ để app chạy demo
trên Cloud mà không cần toàn bộ dataset.

## Chạy test

```bash
python -m pytest -v
```
```

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: add README with real measured results and run instructions"
```

---

### Task 18: Final verification pass

**Files:** none (verification only)

**Interfaces:** none

- [ ] **Step 1: Run the full test suite**

Run: `python -m pytest -v`
Expected: all tests pass (Tasks 2–9's tests plus the smoke test — no skips on this machine since `raw/kvasir-seg` is present).

- [ ] **Step 2: Confirm `git status` is clean and `raw/`/`outputs/` are correctly ignored**

Run: `git status --short` then `git check-ignore -v raw outputs`
Expected: `git status --short` shows nothing uncommitted (or only expected leftovers you then commit); `git check-ignore -v` confirms both `raw` and `outputs` are ignored by the `.gitignore` rules from Task 1.

- [ ] **Step 3: Confirm the repo is ready to push (do NOT push)**

Run: `git log --oneline` and `git remote -v`
Expected: a clean linear history from Task 1 through Task 17; `git remote -v` prints nothing (no remote configured yet) — report this to the user so they can create the GitHub repo and push themselves, per the "never push automatically" constraint.

- [ ] **Step 4: Summarize final measured results for the user**

Run: `cat outputs/report.md`

Report this content back to the user as the final message for this plan — it is the real, freshly-measured Dice/IoU/Precision/Recall on the test split, which is what goes in their report alongside the exported phase images.
