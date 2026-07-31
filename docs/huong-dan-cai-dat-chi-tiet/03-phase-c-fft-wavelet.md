# 03 — Phase C: FFT / Wavelet — nhánh song song (`src/frequency.py`)

## Vị trí trong workflow

```
Phase A ──┬──────────────────────────────► Phase B
          └──► [Phase C: FFT/Wavelet] ──► energy map ──┘
```

Phase C chạy **song song** với phần đầu của Phase B, chỉ tiêu thụ ảnh gray/float từ Phase A. Hợp
đồng (contract) duy nhất giữa Phase C và phần còn lại của pipeline là: trả về một ảnh gray đã khử
nhiễu và một "energy map" cùng shape. Phần FFT chỉ để chẩn đoán/hiển thị, không quay lại ảnh hưởng
luồng xử lý.

## Ba thành phần

1. **FFT log-magnitude spectrum** — phổ tần số dạng ảnh, để quan sát trực quan (hiển thị trong app).
2. **Tỉ lệ năng lượng tần số cao (`hf_energy_ratio`)** — một con số duy nhất, dùng chẩn đoán nhiễu.
3. **DWT db4 level-3 + VisuShrink** — khử nhiễu bằng wavelet, đồng thời sinh ra **energy map** để
   Phase B dùng làm tín hiệu bổ sung cho Otsu.

## Ý tưởng cốt lõi của VisuShrink

Phân rã ảnh thành các băng tần "chi tiết" (detail bands) bằng DWT (db4, level 3), giả định nhiễu nằm
ở các hệ số có biên độ nhỏ, rồi ép các hệ số đó về 0 (soft-thresholding) bằng ngưỡng phổ quát
VisuShrink: `σ√(2·ln N)`.

**Tại sao ước lượng `σ` bằng MAD (median absolute deviation) thay vì độ lệch chuẩn thông thường:**
độ lệch chuẩn bị "kéo lệch" mạnh bởi một vài hệ số biên độ lớn (thường là biên/cạnh thật của mô), dẫn
đến làm mờ ảnh quá tay. MAD bền vững hơn trước các giá trị ngoại lai này.

## Test trước (TDD)

Ta không thể so khớp giá trị pixel chính xác của biến đổi FFT/wavelet (phụ thuộc chi tiết implement
của thư viện) — nhưng **có thể** khẳng định các *thuộc tính* thật sự quan trọng: shape khớp, giá trị
nằm trong khoảng chuẩn hoá, và quan trọng nhất — khử nhiễu thực sự đưa ảnh về gần ảnh sạch gốc hơn.

Tạo file `tests/test_frequency.py`:
```python
import numpy as np

from src.frequency import compute_fft_magnitude, compute_hf_energy_ratio, wavelet_denoise


def test_compute_fft_magnitude_shape_and_range():
    gray = np.random.default_rng(2).random((64, 64)).astype(np.float32)
    mag = compute_fft_magnitude(gray)
    assert mag.shape == gray.shape
    assert mag.min() >= 0.0
    assert mag.max() <= 1.0 + 1e-6


def test_hf_energy_ratio_higher_for_noisy_image():
    size = 64
    smooth = np.zeros((size, size), dtype=np.float32)
    noisy = np.random.default_rng(1).random((size, size)).astype(np.float32)
    assert compute_hf_energy_ratio(noisy) > compute_hf_energy_ratio(smooth)


def test_wavelet_denoise_reduces_noise():
    size = 64
    clean = np.tile(np.linspace(0, 1, size), (size, 1)).astype(np.float32)
    noisy = np.clip(clean + np.random.default_rng(0).normal(0, 0.05, clean.shape), 0, 1).astype(np.float32)

    denoised, energy_map = wavelet_denoise(noisy)

    mse_noisy = np.mean((noisy - clean) ** 2)
    mse_denoised = np.mean((denoised - clean) ** 2)
    assert mse_denoised < mse_noisy
    assert energy_map.shape == clean.shape
    assert energy_map.min() >= 0.0
    assert energy_map.max() <= 1.0 + 1e-6
```

## Implementation

Tạo file `src/frequency.py`:
```python
import cv2
import numpy as np
import pywt


def compute_fft_magnitude(gray_float):
    """Log-magnitude spectrum, normalized to [0,1] — for noise diagnosis / display."""
    f = np.fft.fft2(gray_float)
    fshift = np.fft.fftshift(f)
    log_mag = np.log1p(np.abs(fshift))
    log_mag = log_mag / (log_mag.max() + 1e-8)
    return log_mag.astype(np.float32)


def compute_hf_energy_ratio(gray_float):
    """Fraction of spectral energy outside a low-frequency disk around the DC component."""
    f = np.fft.fft2(gray_float)
    fshift = np.fft.fftshift(f)
    magnitude = np.abs(fshift)
    h, w = magnitude.shape
    cy, cx = h // 2, w // 2
    radius = min(h, w) // 8
    y, x = np.ogrid[:h, :w]
    low_freq_disk = (x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2
    total_energy = magnitude.sum()
    if total_energy < 1e-8:
        return 0.0  # a perfectly flat image has no energy at all, not "all high-frequency"
    low_energy = magnitude[low_freq_disk].sum()
    return float(1.0 - low_energy / total_energy)


def _soft_threshold(coeff, thresh):
    return np.sign(coeff) * np.maximum(np.abs(coeff) - thresh, 0.0)


def wavelet_denoise(gray_float, wavelet="db4", level=3):
    """DWT db4 level-3 + VisuShrink soft-thresholding. Returns (denoised, energy_map)."""
    coeffs = pywt.wavedec2(gray_float, wavelet=wavelet, level=level)
    approx, details = coeffs[0], coeffs[1:]

    # VisuShrink universal threshold, sigma estimated from the finest diagonal detail via MAD
    _, _, finest_diagonal = details[-1]
    sigma = np.median(np.abs(finest_diagonal)) / 0.6745
    universal_thresh = sigma * np.sqrt(2 * np.log(gray_float.size))

    thresholded_details = []
    energy_accum = np.zeros(gray_float.shape, dtype=np.float32)
    for cH, cV, cD in details:
        cH_t = _soft_threshold(cH, universal_thresh)
        cV_t = _soft_threshold(cV, universal_thresh)
        cD_t = _soft_threshold(cD, universal_thresh)
        thresholded_details.append((cH_t, cV_t, cD_t))

        level_energy = (cH_t ** 2 + cV_t ** 2 + cD_t ** 2).astype(np.float32)
        energy_accum += cv2.resize(level_energy, (gray_float.shape[1], gray_float.shape[0]),
                                    interpolation=cv2.INTER_LINEAR)

    denoised = pywt.waverec2([approx] + thresholded_details, wavelet=wavelet)
    denoised = np.clip(denoised[:gray_float.shape[0], :gray_float.shape[1]], 0.0, 1.0).astype(np.float32)

    energy_map = energy_accum - energy_accum.min()
    max_val = energy_map.max()
    if max_val > 1e-8:
        energy_map = energy_map / max_val
    return denoised, energy_map.astype(np.float32)
```

## Bug thực tế đã gặp khi viết test (rất đáng học)

Test đầu tiên viết cho `compute_hf_energy_ratio` dùng một ảnh **toàn số 0** (`smooth`) làm baseline
"không nhiễu". Chạy test:

```
assert 0.9207841157913208 > 1.0   # FAIL
```

Nguyên nhân: công thức gốc là `1.0 - low_energy / (total_energy + 1e-8)`. Với ảnh toàn 0,
`total_energy = 0`, `low_energy = 0`, nên `low_energy/(0+eps) = 0`, kết quả `ratio = 1.0` — công thức
đang khẳng định "ảnh phẳng tuyệt đối = 100% năng lượng tần số cao", điều này **sai ngược**: ảnh
không có bất kỳ năng lượng nào, tần số cao hay thấp đều bằng 0.

**Sửa:** kiểm tra `total_energy` (chưa cộng epsilon) trước — nếu gần 0, trả về `0.0` ngay, không đi
vào phép chia. Đây là lý do vì sao dòng `if total_energy < 1e-8: return 0.0` xuất hiện trong code ở
trên. Bài học: **luôn viết test cho ca biên (edge case) trước khi tin tưởng một công thức**, kể cả
công thức trông "hiển nhiên đúng".

## Energy map dùng để làm gì ở Phase B

Energy map được xây từ **các hệ số đã bị soft-threshold**, không phải hệ số thô. Sau khi
threshold, các hệ số nhỏ (giống nhiễu) đã bị ép về 0, nên chỉ những pixel có texture/cạnh thật sự mới
đóng góp năng lượng khác 0 — đúng là tín hiệu "vùng này có texture khác biệt" mà ta muốn đưa vào Otsu
ở Phase B, thay vì chỉ đưa nhiễu tần số cao thô vào.

## Chạy test rồi commit

```powershell
python -m pytest tests/test_frequency.py -v
# 3 passed

git add src/frequency.py tests/test_frequency.py
git commit -m "feat: implement Phase C FFT/wavelet analysis"
```

Tiếp theo: `04-phase-b-segmentation.md`.
