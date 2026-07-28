# Bài 03 — Phase C: FFT chẩn đoán & Wavelet Denoise (`core/phase_c.py`)

## Mục tiêu bài học

Viết `core/phase_c.py`: phân tích phổ tần số ảnh (FFT) để chẩn đoán mức nhiễu, khử nhiễu bằng
biến đổi Wavelet rời rạc (DWT) theo phương pháp VisuShrink, và tính **energy map** — bản đồ
"vùng nào của ảnh còn nhiều chi tiết tần số cao" dùng làm feature phụ cho Phase B (Bài 04).

## Vấn đề cần giải quyết

Bilateral filter ở Phase A làm mượt nhiễu nhưng là bộ lọc không gian (spatial domain) — nó không
cho biết **mức độ nhiễu định lượng** của ảnh, và làm mượt đồng đều theo cường độ màu chứ không
theo tần số. Có hai nhu cầu tách biệt:

1. **Chẩn đoán**: ảnh có nhiều nhiễu tần số cao hay không, để hiểu đặc tính dữ liệu (mục đích
   giáo dục/debug — không đưa magnitude FFT vào pipeline chính).
2. **Định lượng "độ bất định" từng vùng ảnh**: vùng biên polyp, vùng texture niêm mạc phức tạp
   thường có năng lượng chi tiết (high-frequency energy) cao hơn vùng nền phẳng. Bản đồ năng
   lượng này (`energy_map`) sau đó được dùng ở Bài 04 theo hai cách: (a) giảm trọng số marker
   watershed ở vùng năng lượng cao (vùng không chắc chắn không nên bị gán cứng là "chắc chắn
   foreground"), và (b) làm **kênh thứ 4** cho SLIC bên cạnh 3 kênh màu LAB.

**Vì sao Phase C nhận `despeckled_gray_float` (ngay sau specular removal) chứ không nhận
`gray_float` (đã CLAHE)?** Đây là quyết định thiết kế quan trọng nhất của bài này. Nếu Phase C
chạy trên ảnh đã CLAHE, "năng lượng chi tiết" đo được sẽ lẫn cả năng lượng do CLAHE khuếch đại
nhân tạo (CLAHE tăng tương phản cục bộ → tăng cả biên độ nhiễu cục bộ, xem Bài 02) — energy map
lúc đó phản ánh "CLAHE khuếch đại mạnh ở đâu" nhiều hơn là "ảnh gốc có chi tiết/nhiễu ở đâu". Để
hai nhánh A và C thực sự độc lập, phân tích những khía cạnh khác nhau của **cùng một** ảnh gốc
(sau khi chỉ mới loại specular), Phase C phải rẽ nhánh **trước** Bilateral/CLAHE.

## Ý tưởng thuật toán

### 1. FFT 2D (chẩn đoán)

```
F = fft2(gray_float)
F_shifted = fftshift(F)          # đưa tần số 0 (DC) vào giữa ảnh phổ, dễ nhìn
magnitude = 20 * log(|F_shifted| + eps)
```

Phổ Fourier cho biết năng lượng phân bố theo tần số không gian: vùng gần tâm ảnh phổ = tần số
thấp (biến đổi chậm — vùng đồng nhất, nền), vùng xa tâm = tần số cao (biến đổi nhanh — biên, chi
tiết nhỏ, nhiễu). `log` để nén dải động rất lớn giữa thành phần DC (cực lớn) và các tần số cao
(rất nhỏ) về một thang có thể hiển thị được. Hàm này **chỉ để quan sát/chẩn đoán** trực quan (ảnh
`fft_magnitude` xuất ra ở Bài 06/07) — không tham số nào của pipeline chính phụ thuộc vào nó.

**Giới hạn:** FFT toàn ảnh cho thông tin tần số toàn cục, không định vị được "nhiễu tần số cao
nằm ở đâu trong ảnh" — đó là lý do cần một phép biến đổi có định vị không gian (Wavelet) cho phần
tính energy map, chứ không dùng trực tiếp FFT.

### 2. DWT + VisuShrink (Wavelet denoise)

Biến đổi Wavelet rời rạc (`pywt.wavedec2`, wavelet `db4`, level 3) phân tách ảnh thành:

- 1 ảnh xấp xỉ (approximation, `cA`) ở độ phân giải thô nhất — giữ thông tin tần số thấp.
- 3 tập hệ số chi tiết (`cH, cV, cD` — ngang/dọc/chéo) ở **mỗi** trong 3 mức phân giải — giữ
  thông tin tần số cao theo từng hướng, có định vị không gian (khác FFT).

**VisuShrink** là phương pháp ước lượng ngưỡng khử nhiễu chuẩn (Donoho & Johnstone):

```
sigma = median(|cD_mức_mịn_nhất|) / 0.6745        # ước lượng độ lệch chuẩn nhiễu bằng MAD
threshold = sigma * sqrt(2 * log(n))              # n = tổng số pixel ảnh
new_cH, cV, cD = soft_threshold(cH, cV, cD, threshold)  # với MỌI mức, không chỉ mức mịn nhất
denoised = waverec2(cA, new_coeffs)
```

Vì sao dùng **median** của hệ số chi tiết mịn nhất (`coeffs[-1][2]`, tức `cD` ở mức phân giải cao
nhất) để ước lượng sigma thay vì độ lệch chuẩn (std) thông thường: hệ số chi tiết là hỗn hợp của
nhiễu (chiếm đa số, phân bố đối xứng quanh 0) và tín hiệu thật (biên polyp — thiểu số, giá trị
lớn). `std` bị kéo lệch mạnh bởi các giá trị biên lớn này; `median/0.6745` (hệ số 0.6745 là phân
vị 75% của phân phối chuẩn) là ước lượng **bền vững** (robust), ít bị ảnh hưởng bởi thiểu số giá
trị lớn — đây là kỹ thuật MAD (Median Absolute Deviation).

`soft_threshold` (khác `hard_threshold`) không chỉ cắt hệ số nhỏ hơn ngưỡng về 0 mà còn **co**
(shrink) các hệ số còn lại về phía 0 một lượng bằng ngưỡng — cho ảnh khử nhiễu mượt hơn, ít
artefact dạng "ringing" hơn hard threshold.

**Giới hạn:** VisuShrink là ngưỡng **toàn cục** (một `threshold` áp dụng cho cả ảnh, mọi mức) —
không thích nghi theo từng vùng ảnh; ở vùng polyp có biên sắc thật sự, ngưỡng này vẫn có thể co
bớt biên độ hệ số chi tiết, làm mờ biên polyp nhẹ (cùng loại giới hạn với Bilateral filter ở Phase
A, nhưng ở miền tần số).

### 3. Energy map

```
energy = 0
với mỗi mức phân giải (level 1..3):
    band_energy = sqrt(cH² + cV² + cD²)      # năng lượng chi tiết hướng ngang+dọc+chéo, per-pixel
    resize band_energy về 256×256             # mỗi mức có kích thước nhỏ hơn ảnh gốc
    energy += band_energy
chuẩn hoá energy về [0, 1]                    # (energy - min) / (max - min)
```

Cộng dồn năng lượng chi tiết qua cả 3 mức cho ra một bản đồ "mức độ có-chi-tiết-tần-số-cao" tại
mỗi pixel, kích thước bằng ảnh gốc. Đây **không phải** bản đồ nhiễu thuần tuý — nó cao ở cả vùng
nhiễu **và** vùng biên/texture thật, vì cả hai đều có năng lượng tần số cao. Chính vì tính chất
"vùng không chắc chắn" (có thể là biên thật, có thể là nhiễu) này mà Bài 04 dùng nó để **giảm độ
tin cậy** của marker watershed tại đó, chứ không dùng để loại bỏ trực tiếp.

## Các bước implement

```python
# core/phase_c.py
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

Lưu ý: `wavelet_denoise` gọi `pywt.wavedec2` và `compute_energy_map` gọi lại `pywt.wavedec2` **lần
thứ hai** trên cùng input — có vẻ trùng lặp, nhưng hai hàm này độc lập về mặt API (`wavelet_denoise`
trả về ảnh + thống kê threshold, `compute_energy_map` chỉ trả bản đồ năng lượng) nên `run_phase_c`
gọi riêng từng hàm thay vì gộp logic, giữ mỗi hàm dễ test độc lập (đúng như `tests/test_phase_c.py`
kiểm tra riêng từng hàm).

## Chạy thử & kiểm tra input/output

Test dùng ảnh tổng hợp: 1 vùng "sáng" hình vuông cộng nhiễu Gaussian, so sánh hai mức nhiễu khác
nhau để xác nhận `sigma` phản ánh đúng mức nhiễu:

```bash
python -m pytest tests/test_phase_c.py -v
```

Kỳ vọng: **4 passed** (`fft_analysis` giữ đúng shape/dtype; `sigma` đo trên ảnh nhiễu nhiều >
`sigma` đo trên ảnh sạch; `energy_map` nằm trong [0, 1]; `run_phase_c` trả đủ trường).

Tự quan sát bằng ảnh thật:

```python
import cv2
from core.config import PipelineConfig
from core.phase_a import run_phase_a
from core.phase_c import run_phase_c

img = cv2.imread("samples/images/cju2z6ez69g4u0801qwt088lw.jpg")
cfg = PipelineConfig()
a = run_phase_a(img, cfg)
c = run_phase_c(a.despeckled_gray_float, cfg)
print("sigma:", c.sigma, "threshold:", c.threshold, "total_energy:", c.total_energy)

import numpy as np
heat = (c.energy_map * 255).astype("uint8")
cv2.imwrite("_debug_energy.png", cv2.applyColorMap(heat, cv2.COLORMAP_HOT))
```

Mở `_debug_energy.png`: vùng biên polyp / texture niêm mạc phải "nóng" hơn (giá trị cao) so với
vùng nền phẳng, đồng nhất.

## Lỗi thường gặp

1. **Truyền `gray_float` (đã CLAHE) thay vì `despeckled_gray_float` vào `run_phase_c`** — lỗi dễ
   gặp nhất khi tự code lại `core/__init__.py` (Bài "nối pipeline"): copy nhầm theo bản demo đơn
   giản hoá thay vì theo đúng data flow đã thống nhất ở Bài 00. Hậu quả: energy map lẫn hiệu ứng
   khuếch đại của CLAHE, không còn phản ánh đặc tính ảnh gốc.
2. **Lấy `coeffs[-1][2]` khi hiểu nhầm cấu trúc `wavedec2`** — `pywt.wavedec2` trả về
   `[cA, (cH1,cV1,cD1), (cH2,cV2,cD2), (cH3,cV3,cD3)]` với **mức 1 = thô nhất, mức cuối = mịn
   nhất** (ngược trực giác "level 3 = chi tiết nhất trong tưởng tượng ban đầu" nếu không đọc kỹ
   docs) — `coeffs[-1]` đúng là mức mịn nhất, `[2]` đúng là `cD` (chéo). Nhầm chỉ số này khiến
   `sigma` ước lượng sai mức nhiễu.
3. **Quên resize `band_energy` về đúng kích thước ảnh gốc trước khi cộng dồn** — mỗi mức DWT có
   kích thước khác nhau (giảm dần theo level); cộng trực tiếp các mảng khác shape sẽ báo lỗi
   broadcasting ngay lập tức (dễ phát hiện), nhưng nếu vô tình resize sai thứ tự `(w, h)` thay vì
   `(h, w)` cho `cv2.resize` (OpenCV nhận `(width, height)`, ngược thứ tự NumPy shape), energy map
   bị lật trục mà không báo lỗi — chỉ phát hiện được khi so ảnh trực quan.

## Kết nối sang bài tiếp theo

`PhaseCResult.energy_map` là input thứ 4 (cùng `color`, `gray`, `roi` từ Phase A) cho `run_phase_b`
ở Bài 04 — dùng để làm marker watershed thận trọng hơn và làm kênh thứ 4 cho SLIC.
