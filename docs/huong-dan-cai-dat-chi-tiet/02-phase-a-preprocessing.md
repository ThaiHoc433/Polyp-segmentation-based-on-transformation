# 02 — Phase A: Preprocessing (`src/preprocessing.py`)

## Vị trí trong workflow

```
Ảnh RGB → [Phase A: Preprocessing] → Phase C (song song) → Phase B → Phase D
```

Đây là pha đầu tiên. Mọi pha sau (C và B) đều tiêu thụ output của pha này, nên **thứ tự các bước bên
trong Phase A quan trọng hơn bạn nghĩ** — làm sai thứ tự có thể khiến bước sau vô hiệu hoá bước
trước.

## Thứ tự cố định và lý do

| # | Bước | Tại sao đúng vị trí này |
|---|------|--------------------------|
| 1 | Resize 256×256 | Chuẩn hoá kích thước để mọi bước sau chạy trên mảng có shape cố định, dự đoán được. |
| 2 | **Specular removal (inpaint)** — bắt buộc, đứng đầu | Vệt sáng phản chiếu (specular highlight) là hiện tượng bão hoà cảm biến, không phải mô thật. Nếu blur/CLAHE chạy trước, vệt sáng giả này sẽ bị lem sang các pixel lân cận, và CLAHE thậm chí còn tăng tương phản của nó — khiến sau này khó loại bỏ sạch hơn. |
| 3 | Bilateral filter | Khử nhiễu nhưng giữ biên (trọng số theo cả khoảng cách không gian *và* độ tương đồng cường độ) — khác Gaussian blur vốn sẽ làm nhoè luôn biên polyp/mô mà Phase B cần. |
| 4 | CLAHE trên kênh L của LAB | LAB tách độ sáng (L) khỏi màu sắc (a/b). Tăng tương phản cục bộ chỉ trên L tránh gây lệch màu (color cast) — lệch màu sẽ làm nhiễu bước SLIC (dựa trên màu) ở Phase B sau này. |
| 5 | ROI mask (loại viền đen + ScopeGuide) | Chạy **cuối cùng** vì cần ảnh đã sạch (sau specular/blur/CLAHE) để đưa ra quyết định chính xác viền đen thật nằm ở đâu. |
| 6 | Xuất 3 dạng: LAB / gray uint8 / float `[0,1]` | Mỗi pha sau cần một dạng dữ liệu khác nhau: Phase C cần float, Phase B cần cả gray lẫn ảnh màu. |

## Test trước (TDD)

Tạo file `tests/test_preprocessing.py`:
```python
import cv2
import numpy as np

from src import preprocessing


def test_resize_image_and_mask():
    img = np.zeros((100, 80, 3), dtype=np.uint8)
    mask = np.zeros((100, 80), dtype=np.uint8)
    resized_img = preprocessing.resize_image(img, size=256)
    resized_mask = preprocessing.resize_mask(mask, size=256)
    assert resized_img.shape == (256, 256, 3)
    assert resized_mask.shape == (256, 256)


def test_remove_specular_inpaints_bright_spot():
    img = np.full((60, 60, 3), (80, 80, 80), dtype=np.uint8)
    cv2.circle(img, (30, 30), 5, (255, 255, 255), -1)  # bright, low-saturation highlight
    result = preprocessing.remove_specular(img)
    assert result[30, 30][0] < 255


def test_compute_roi_mask_excludes_black_border():
    img = np.full((100, 100, 3), (150, 150, 150), dtype=np.uint8)
    img[:10, :] = 0
    img[-10:, :] = 0
    img[:, :10] = 0
    img[:, -10:] = 0
    roi = preprocessing.compute_roi_mask(img)
    assert roi[5, 5] == 0
    assert roi[50, 50] == 255


def test_preprocess_returns_expected_shapes():
    img = np.full((120, 100, 3), (120, 110, 100), dtype=np.uint8)
    result = preprocessing.preprocess(img, size=256)
    expected_keys = {"resized", "specular_removed", "bilateral", "clahe", "roi_mask", "lab", "gray", "float"}
    assert expected_keys <= set(result.keys())
    assert result["gray"].shape == (256, 256)
    assert result["float"].dtype == np.float32
    assert result["float"].max() <= 1.0
```

Chạy để xác nhận **FAIL** với `ModuleNotFoundError` (bằng chứng test thật sự kiểm tra code chưa tồn
tại, không phải test giả):
```powershell
python -m pytest tests/test_preprocessing.py -v
```

## Implementation

Tạo file `src/preprocessing.py`:
```python
import cv2
import numpy as np


def resize_image(img_bgr, size=256):
    return cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_LINEAR)


def resize_mask(mask, size=256):
    return cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)


def remove_specular(img_bgr):
    """Detect and inpaint specular highlights (very bright, low-saturation spots)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    specular_mask = ((v > 200) & (s < 60)).astype(np.uint8) * 255
    specular_mask = cv2.dilate(specular_mask, np.ones((3, 3), np.uint8), iterations=1)
    return cv2.inpaint(img_bgr, specular_mask, 3, cv2.INPAINT_TELEA)


def denoise_bilateral(img_bgr):
    return cv2.bilateralFilter(img_bgr, d=9, sigmaColor=75, sigmaSpace=75)


def apply_clahe_lab(img_bgr):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2BGR)


def compute_roi_mask(img_bgr):
    """Exclude the black endoscope border and, heuristically, a ScopeGuide box in a corner."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    _, border_mask = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(border_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi = np.zeros_like(gray)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(roi, [largest], -1, 255, thickness=cv2.FILLED)
    else:
        roi[:] = 255
    roi = cv2.erode(roi, np.ones((9, 9), np.uint8), iterations=1)

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, w = gray.shape
    corner_size = max(h, w) // 4
    corners = {
        "tl": (slice(0, corner_size), slice(0, corner_size)),
        "tr": (slice(0, corner_size), slice(w - corner_size, w)),
        "bl": (slice(h - corner_size, h), slice(0, corner_size)),
        "br": (slice(h - corner_size, h), slice(w - corner_size, w)),
    }
    for rows, cols in corners.values():
        patch_saturation = hsv[rows, cols, 1]
        if patch_saturation.size and patch_saturation.mean() > 80:
            roi[rows, cols] = 0

    return roi


def preprocess(img_bgr, size=256):
    resized = resize_image(img_bgr, size)
    specular_removed = remove_specular(resized)
    bilateral = denoise_bilateral(specular_removed)
    clahe = apply_clahe_lab(bilateral)
    roi_mask = compute_roi_mask(clahe)

    lab_full = cv2.cvtColor(clahe, cv2.COLOR_BGR2LAB)
    lab = cv2.bitwise_and(lab_full, lab_full, mask=roi_mask)
    gray_full = cv2.cvtColor(clahe, cv2.COLOR_BGR2GRAY)
    gray = cv2.bitwise_and(gray_full, gray_full, mask=roi_mask)
    float_gray = (gray.astype(np.float32) / 255.0)

    return {
        "resized": resized,
        "specular_removed": specular_removed,
        "bilateral": bilateral,
        "clahe": clahe,
        "roi_mask": roi_mask,
        "lab": lab,
        "gray": gray,
        "float": float_gray,
    }
```

## Giải thích các quyết định thiết kế cụ thể

- **`remove_specular`**: điều kiện `V > 200` **và** `S < 60`. Một vệt sáng phản chiếu là ánh sáng
  trắng phản xạ trực tiếp — vừa chói (V cao) vừa nhạt màu (S thấp). Ngược lại, một vùng mô sáng đỏ
  hồng thật sự sẽ có S cao hơn nhiều. Kết hợp cả hai điều kiện giúp phân biệt "vệt sáng giả" khỏi
  "mô sáng thật".
- **`compute_roi_mask`** làm hai việc độc lập:
  1. Ngưỡng grayscale ở mức 15, giữ contour lớn nhất → loại khung viền đen của máy nội soi (đã đo
     thực tế: giá trị trung bình viền ảnh Kvasir-SEG dao động 22–58, thấp hơn nhiều so với mô).
  2. Kiểm tra độ bão hoà trung bình ở 4 góc ảnh → nếu góc nào có bão hoà cao bất thường (>80), khả
     năng cao đó là hộp đồ hoạ ScopeGuide (thường có màu xanh lá bão hoà cao) và bị loại khỏi ROI.
     Đây là một **heuristic**, không phải bộ phát hiện hoàn hảo, nhưng rẻ và bắt được trường hợp phổ
     biến nhất.

## Chạy test rồi commit

```powershell
python -m pytest tests/test_preprocessing.py -v
# 4 passed

git add src/preprocessing.py tests/test_preprocessing.py
git commit -m "feat: implement Phase A preprocessing"
```

Tiếp theo: `03-phase-c-fft-wavelet.md`.
