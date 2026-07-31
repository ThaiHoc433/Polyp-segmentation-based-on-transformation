# 04 — Phase C: FFT chẩn đoán & Wavelet Denoise (`core/phase_c.py`)

## Mục tiêu

Viết `core/phase_c.py`: phân tích phổ tần số ảnh (FFT) để chẩn đoán mức nhiễu, khử nhiễu bằng
biến đổi Wavelet rời rạc (DWT) theo phương pháp VisuShrink, và tính **energy map** — bản đồ "vùng
nào của ảnh còn nhiều chi tiết tần số cao" dùng làm feature phụ cho Phase B (chương 05).

## Vấn đề cần giải quyết

Bilateral filter ở Phase A làm mượt nhiễu nhưng không cho biết **mức độ nhiễu định lượng** của
ảnh. Có hai nhu cầu tách biệt:

1. **Chẩn đoán**: ảnh có nhiều nhiễu tần số cao hay không (mục đích giáo dục/debug — không đưa
   magnitude FFT vào pipeline chính).
2. **Định lượng "độ bất định" từng vùng ảnh**: vùng biên polyp, vùng texture niêm mạc phức tạp
   thường có năng lượng chi tiết cao hơn vùng nền phẳng. `energy_map` được dùng ở chương 05 theo
   hai cách: (a) giảm trọng số marker watershed ở vùng năng lượng cao, và (b) làm **kênh thứ 4**
   cho SLIC bên cạnh 3 kênh màu LAB.

**Vì sao Phase C nhận `despeckled_gray_float` (ngay sau specular removal) chứ không nhận
`gray_float` (đã CLAHE)?** Đây là quyết định thiết kế quan trọng nhất của chương này. Nếu Phase C
chạy trên ảnh đã CLAHE, "năng lượng chi tiết" đo được sẽ lẫn cả năng lượng do CLAHE khuếch đại
nhân tạo (CLAHE tăng tương phản cục bộ → tăng cả biên độ nhiễu cục bộ) — energy map lúc đó phản
ánh "CLAHE khuếch đại mạnh ở đâu" nhiều hơn là "ảnh gốc có chi tiết/nhiễu ở đâu". Để hai nhánh A và
C thực sự độc lập, phân tích những khía cạnh khác nhau của **cùng một** ảnh gốc, Phase C phải rẽ
nhánh **trước** Bilateral/CLAHE.

## Ý tưởng thuật toán

### 1. FFT 2D (chẩn đoán)

```
F = fft2(gray_float)
F_shifted = fftshift(F)          # đưa tần số 0 (DC) vào giữa ảnh phổ
magnitude = 20 * log(|F_shifted| + eps)
```

Vùng gần tâm ảnh phổ = tần số thấp (vùng đồng nhất, nền), vùng xa tâm = tần số cao (biên, chi tiết
nhỏ, nhiễu). Hàm này **chỉ để quan sát/chẩn đoán** — không tham số nào của pipeline chính phụ
thuộc vào nó.

**Giới hạn:** FFT toàn ảnh không định vị được "nhiễu tần số cao nằm ở đâu trong ảnh" — đó là lý do
cần Wavelet (có định vị không gian) cho phần tính energy map.

### 2. DWT + VisuShrink

`pywt.wavedec2`, wavelet `db4`, level 3, phân tách ảnh thành 1 ảnh xấp xỉ (`cA`) và 3 tập hệ số
chi tiết (`cH, cV, cD`) tại mỗi mức. **VisuShrink** (Donoho & Johnstone):

```
sigma = median(|cD_mức_mịn_nhất|) / 0.6745        # MAD — ước lượng độ lệch chuẩn nhiễu
threshold = sigma * sqrt(2 * log(n))              # n = tổng số pixel ảnh
new_cH, cV, cD = soft_threshold(cH, cV, cD, threshold)  # với MỌI mức
denoised = waverec2(cA, new_coeffs)
```

Dùng **median** (MAD) thay vì độ lệch chuẩn thông thường vì hệ số chi tiết là hỗn hợp nhiễu (đa
số, đối xứng quanh 0) và tín hiệu thật (biên polyp — thiểu số, giá trị lớn); `std` bị kéo lệch
mạnh bởi thiểu số giá trị lớn này, `median/0.6745` bền vững hơn. `soft_threshold` (khác
`hard_threshold`) còn **co** các hệ số còn lại về phía 0 — cho ảnh mượt hơn, ít artefact "ringing".

**Giới hạn:** VisuShrink là ngưỡng **toàn cục** — không thích nghi theo từng vùng ảnh; ở vùng
polyp có biên sắc thật, ngưỡng này vẫn có thể co bớt biên độ hệ số chi tiết, làm mờ biên nhẹ.

### 3. Energy map

```
energy = 0
với mỗi mức phân giải (level 1..3):
    band_energy = sqrt(cH² + cV² + cD²)      # năng lượng chi tiết per-pixel
    resize band_energy về 256×256
    energy += band_energy
chuẩn hoá energy về [0, 1]
```

Đây **không phải** bản đồ nhiễu thuần túy — nó cao ở cả vùng nhiễu **và** vùng biên/texture thật.
Chính vì tính chất "vùng không chắc chắn" này mà chương 05 dùng nó để **giảm độ tin cậy** của
marker watershed tại đó, không dùng để loại bỏ trực tiếp.

## Test trước (TDD)

Tạo file `tests/test_phase_c.py`:
```python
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

## Implementation

Tạo file `core/phase_c.py`:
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
        fft_magnitude=fft_magnitude, denoised=denoised,
        sigma=sigma, threshold=threshold, total_energy=total_energy, energy_map=energy_map,
    )
```

Lưu ý: `wavelet_denoise` và `compute_energy_map` cả hai gọi `pywt.wavedec2` trên cùng input — có
vẻ trùng lặp, nhưng hai hàm độc lập về API nên `run_phase_c` gọi riêng từng hàm, giữ mỗi hàm dễ
test độc lập.

## Chạy test rồi commit

```powershell
python -m pytest tests/test_phase_c.py -v
# 4 passed

git add core/phase_c.py tests/test_phase_c.py
git commit -m "feat: implement Phase C FFT diagnostics and wavelet denoise"
```

## Lỗi thường gặp

1. **Truyền `gray_float` (đã CLAHE) thay vì `despeckled_gray_float` vào `run_phase_c`** — hậu quả:
   energy map lẫn hiệu ứng khuếch đại của CLAHE, không còn phản ánh đặc tính ảnh gốc.
2. **Lấy `coeffs[-1][2]` khi hiểu nhầm cấu trúc `wavedec2`** — trả về
   `[cA, (cH1,cV1,cD1), ..., (cH3,cV3,cD3)]` với **mức 1 = thô nhất, mức cuối = mịn nhất**;
   `coeffs[-1]` đúng là mức mịn nhất, `[2]` đúng là `cD` (chéo).
3. **Quên resize `band_energy` về đúng kích thước ảnh gốc trước khi cộng dồn** — nếu resize sai
   thứ tự `(w, h)` thay vì `(h, w)` (OpenCV nhận `(width, height)`, ngược NumPy shape), energy map
   bị lật trục mà không báo lỗi.

## Kết nối sang chương tiếp theo

`PhaseCResult.energy_map` là input thứ 4 (cùng `color`, `gray`, `roi` từ Phase A) cho `run_phase_b`
ở chương 05.
