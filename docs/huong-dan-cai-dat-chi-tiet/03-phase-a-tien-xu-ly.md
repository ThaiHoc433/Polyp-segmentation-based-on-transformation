# 03 — Phase A: Tiền xử lý (`core/phase_a.py`)

## Mục tiêu

Viết `core/phase_a.py`: chuẩn hoá kích thước ảnh, loại bỏ đốm sáng phản chiếu (specular
reflection), khử nhiễu giữ biên, tăng tương phản cục bộ, và tính vùng quan tâm (ROI). Đây là bước
**đầu tiên** mà cả hai nhánh song song (Phase C ở chương 04, và phần còn lại của Phase B ở chương
05) đều phụ thuộc vào.

## Vấn đề cần giải quyết

Ảnh nội soi đại tràng có 4 đặc điểm gây khó cho mọi bước phân đoạn phía sau nếu không xử lý trước:

1. **Kích thước không đồng nhất** → cần resize về kích thước cố định để FFT/DWT (chương 04) hoạt
   động nhất quán.
2. **Đốm sáng phản chiếu (specular highlight)**: đèn nội soi chiếu vào bề mặt ướt tạo vùng bão hoà
   sáng gần như trắng tinh, không mang thông tin mô — nếu để nguyên, Otsu (chương 05) dễ nhầm các
   đốm này là polyp.
3. **Nhiễu hạt (speckle noise)** từ cảm biến camera — làm biên polyp gồ ghề, ảnh hưởng Watershed/
   SLIC.
4. **Tương phản kém, không đều** giữa các vùng của cùng một ảnh.

Ngoài ra viền ảnh nội soi thường là vùng tối do ống soi tạo bóng — cần **ROI mask** để giới hạn
Otsu chỉ tính ngưỡng trên vùng mô thật.

## Ý tưởng thuật toán

### 1. Resize 256×256

`INTER_LINEAR`. Chọn 256×256 vì chương 04 dùng `wavedec2(level=3)` — mỗi mức phân tích wavelet
giảm kích thước đi 2 lần, nên kích thước ảnh cần chia hết cho 2³ = 8; 256 vừa chia hết vừa là kích
thước phổ biến, đủ chi tiết để giữ polyp nhỏ.

### 2. Specular Reflection Removal

Đốm phản chiếu là vùng cường độ **bão hoà** (gần 255). Quy trình: ngưỡng gray ≥ 240 → dilate 3×3
(nới rộng biên để inpaint không để lại viền) → `cv2.inpaint` (thuật toán Telea, "vá" vùng specular
bằng nội suy màu từ pixel lân cận ngoài mask, dựa trên gradient xung quanh biên).

**Giới hạn:** ngưỡng `240` cố định — với ảnh over-exposed, ngưỡng này có thể đánh dấu nhầm cả vùng
mô sáng bình thường là specular.

### 3. Bilateral Filter

`d=9, sigmaColor=75, sigmaSpace=75` — làm mượt giống Gaussian nhưng **giữ biên**: trọng số làm
mượt giảm không chỉ theo khoảng cách không gian mà còn theo khoảng cách cường độ màu. Đây là lý do
dùng Bilateral thay vì Gaussian blur trước khi phân đoạn: Gaussian sẽ làm mờ luôn biên polyp.

**Giới hạn:** chi phí tính toán cao hơn Gaussian nhiều lần; với sigma lớn, biên rất mờ (contrast
thấp, polyp phẳng) vẫn có thể bị làm mượt quá tay.

### 4. CLAHE trên kênh L (LAB)

Chia ảnh thành ô lưới `tileGridSize=(8,8)`, cân bằng histogram **riêng từng ô**, `clipLimit=2.0`
giới hạn độ dốc tối đa của hàm biến đổi mỗi ô (ngăn khuếch đại nhiễu quá mức ở vùng đồng nhất). Chỉ
áp dụng trên kênh L (độ sáng), giữ nguyên A/B (màu sắc) — áp CLAHE trực tiếp lên B-G-R sẽ làm lệch
cân bằng màu.

**Giới hạn:** CLAHE tăng tương phản cục bộ nghĩa là tăng cả tương phản nhiễu cục bộ — đây là lý do
phải chạy Bilateral filter **trước** CLAHE, không phải sau.

### 5. ROI mask

Ngưỡng gray > `dark_thresh=25` (loại vùng quá tối = viền/bóng ống soi) → lấy connected component
lớn nhất → erode 5×5 (co viền ROI vào trong 1 chút, an toàn).

**Giới hạn:** ROI dựa hoàn toàn trên độ sáng — nếu polyp nằm sát viền tối, một phần polyp có thể bị
erode loại khỏi ROI.

## Test trước (TDD)

Tạo file `tests/test_phase_a.py`:
```python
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

Chạy `python -m pytest tests/test_phase_a.py -v` → phải **FAIL** (`core.phase_a` chưa tồn tại).

## Implementation

Tạo file `core/phase_a.py`:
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
        resized=resized, despeckled=despeckled, denoised=denoised, color=color,
        gray=gray, gray_float=gray_float, despeckled_gray_float=despeckled_gray_float,
        specular_mask=specular_mask, specular_ratio=float(np.mean(specular_mask > 0)),
        roi=roi, roi_coverage=float(np.mean(roi > 0)),
    )
```

**Điểm quan trọng nhất của `run_phase_a`**: nó trả về **hai** phiên bản grayscale-float khác nhau
— `gray_float` (sau CLAHE, dùng cho Otsu ở chương 05) và `despeckled_gray_float` (**ngay sau**
specular removal, **trước** Bilateral/CLAHE). `despeckled_gray_float` mới là input thật sự cho
Phase C ở chương 04 — xem giải thích chi tiết ở đó vì sao không dùng `gray_float`.

## Chạy test rồi commit

```powershell
python -m pytest tests/test_phase_a.py -v
# 5 passed

git add core/phase_a.py tests/test_phase_a.py
git commit -m "feat: implement Phase A preprocessing"
```

## Tự kiểm tra bằng ảnh thật (không chỉ tin test xanh)

```python
import cv2
from core.config import PipelineConfig
from core.phase_a import run_phase_a

img = cv2.imread("samples/images/cju15ptjtppz40988odsm9azx.jpg")
result = run_phase_a(img, PipelineConfig())
print("specular_ratio:", result.specular_ratio)
print("roi_coverage:", result.roi_coverage)
cv2.imwrite("_debug_color.png", result.color)
cv2.imwrite("_debug_roi.png", result.roi)
```

## Lỗi thường gặp

1. **Áp Bilateral filter lên ảnh grayscale thay vì ảnh màu BGR** — mất hết lợi thế "giữ biên theo
   màu sắc"; luôn truyền `despeckled` (ảnh màu).
2. **Nhầm trục khi threshold ROI**: `cv2.threshold` trả về tuple `(ret, dst)` — quên unpack khiến
   `bright` là tuple, lỗi ngay ở `connectedComponentsWithStats`.
3. **Quên ép kiểu `float32`** khi tính `gray_float` — viết `gray / 255.0` rồi ép kiểu sau chạy ở
   `float64` trước, tốn gấp đôi bộ nhớ không cần thiết khi nhân hàng loạt ở `run_batch.py`.

## Kết nối sang chương tiếp theo

`PhaseAResult.despeckled_gray_float` là input cho `run_phase_c` (chương 04). `PhaseAResult.color`,
`.gray`, `.roi` là 3 trong 4 input cho `run_phase_b` (chương 05) — input thứ 4 (`energy_map`) đến
từ Phase C.
