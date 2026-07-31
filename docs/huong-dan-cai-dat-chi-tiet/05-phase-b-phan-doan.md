# 05 — Phase B: Phân đoạn (Otsu → Watershed → SLIC) (`core/phase_b.py`)

## Mục tiêu

Viết `core/phase_b.py` — nơi hai nhánh song song (Phase A và Phase C) hội tụ lại thành
`final_mask`: ngưỡng hoá Otsu trong ROI, dọn nhiễu hình thái học, sinh marker từ Distance
Transform (có trọng số bởi energy map), Watershed transform, rồi tinh chỉnh bằng SLIC superpixel
majority vote, cuối cùng trích biên. Đây là phase dài và nhiều bước nhất của pipeline.

## Vấn đề cần giải quyết

- **Otsu đơn thuần** giả định ảnh có 2 lớp cường độ tách biệt rõ rệt — thực tế niêm mạc bình
  thường cũng có vùng sáng tự nhiên, khiến Otsu dễ **over-segment**.
- Otsu cho ra mask **thô**: có lỗ hổng, có đốm nhiễu rời rạc — cần dọn dẹp hình thái học trước.
- **Watershed** cần marker tốt — marker sai (quá tự tin ở vùng không chắc chắn) sẽ lan sai.
- Ngay cả sau Watershed, biên vẫn bám theo nhiễu pixel-by-pixel — **SLIC superpixel** gộp pixel
  liền kề có đặc trưng tương tự, biểu quyết đa số, cho biên mượt hơn.

Chuỗi 8 bước (Otsu → Morphology → Keep-largest-CC → Fill-holes → Marker → Watershed → SLIC →
Contour) là một pipeline **tinh chỉnh dần dần**, mỗi bước sửa một loại lỗi cụ thể của bước trước.

## Ý tưởng thuật toán

### 1. Otsu trong ROI (`otsu_in_roi`)

Tính ngưỡng Otsu chỉ trên pixel **nằm trong ROI** (không tính cả ảnh — tránh bị lệch bởi viền
tối), áp ngưỡng đó lên toàn ảnh, zero-hoá phần ngoài ROI. Cờ `invert` (`BINARY` vs `BINARY_INV`)
quyết định polarity: polyp sáng hơn nền → `BINARY`; polyp tối hơn nền → `BINARY_INV`. Cờ này
**không đoán trước bằng mắt** mà được đo thực nghiệm trên ground-truth thật ở chương 07
(`tune_on_train.py`) — kết quả đo cho thấy polyp sáng hơn nền ở đa số ảnh, mặc định
`otsu_invert=False`.

**Giới hạn cố hữu (quan trọng nhất của toàn bộ pipeline):** Otsu là ngưỡng toàn cục hai lớp —
không phân biệt được "sáng vì là polyp" với "sáng vì là niêm mạc khoẻ mạnh phản chiếu ánh sáng
đèn". Đây chính là nguyên nhân gốc khiến Precision (0.384) thấp hơn nhiều Recall (0.6026) khi đo
trên dataset thật (chương 10) — không phải bug, là giới hạn lý thuyết của ngưỡng cường độ đơn lẻ.

### 2. Morphology: Open → Close (`clean_morphology`)

`MORPH_OPEN` (erode rồi dilate) loại đốm nhiễu nhỏ; `MORPH_CLOSE` (dilate rồi erode) lấp lỗ nhỏ
bên trong vùng lớn. Thứ tự **Open trước Close** có chủ đích: nếu Close trước, đốm nhiễu gần vùng
chính có thể bị "hàn dính" vào vùng chính trước khi kịp bị Open loại bỏ.

### 3. Keep-largest-component, ưu tiên gần tâm (`keep_largest_component`)

Polyp trong Kvasir-SEG thường nằm gần trung tâm khung hình (bác sĩ canh camera vào polyp khi
chụp). Thay vì chỉ chọn component diện tích lớn nhất tuyệt đối, dùng điểm số:

```
score = area / (1 + khoảng_cách_đến_tâm_ảnh)
```

Một component nhỏ hơn nhưng ở giữa ảnh có thể thắng component lớn hơn nhưng lệch góc — tận dụng
đúng đặc tính chụp ảnh của dataset này.

### 4. Fill holes (`fill_holes`)

`scipy.ndimage.binary_fill_holes` — cần thiết vì Distance Transform ở bước sau tính khoảng cách từ
mỗi pixel foreground đến biên gần nhất; một lỗ hổng bên trong sẽ tạo biên giả, làm sai lệch tâm
"chắc chắn foreground".

### 5. Marker generation từ Distance Transform, có trọng số energy (`generate_markers`)

```
dist = distanceTransform(mask, L2)              # khoảng cách Euclid tới biên gần nhất
dist = dist * (1 - 0.5 * energy_map)            # GIẢM khoảng cách ở vùng năng lượng cao
sure_fg = dist > fg_ratio * max(dist)           # vùng lõi, chắc chắn foreground
sure_bg = dilate(mask, 5×5, 3 lần)
unknown = sure_bg - sure_fg
markers = connectedComponents(sure_fg) + 1; markers[unknown] = 0
```

**Đây là điểm kết nối trực tiếp Phase C vào Phase B**: ở vùng ảnh có energy lớn (biên/texture phức
tạp, kém chắc chắn), khoảng cách bị chiết khấu tối đa 50%, khiến ngưỡng khó đạt hơn → marker
"chắc chắn foreground" co lại, tránh gán nhãn quá tự tin ở vùng nhập nhằng. `fg_ratio` (mặc định
0.4, tune ra 0.3 ở chương 07) điều khiển độ khắt khe — `fg_ratio` càng lớn, `sure_fg` càng co gọn
vào lõi, nhường nhiều không gian hơn cho watershed tự quyết ở biên.

**Giới hạn:** hệ số `0.5` (mức energy ảnh hưởng đến dist) là hằng số cố định, không tune.

### 6. Watershed transform (`apply_watershed`)

`cv2.watershed` coi ảnh như bản đồ địa hình, "đổ nước" từ mỗi marker, vùng nước từ hai marker khác
nhau gặp nhau tạo "đường phân thuỷ" = biên phân đoạn. Chạy trên ảnh màu (nhiều thông tin gradient
hơn grayscale) với `markers` đã sinh ở bước trên.

### 7. SLIC superpixel majority vote (`slic_majority_vote`)

```
features = concat(LAB_normalized[3 kênh], energy_map * energy_weight [1 kênh])   # 4 kênh
segments = slic(features, n_segments=100, compactness=10, channel_axis=-1)
với mỗi superpixel: nếu tỉ lệ pixel-trong-watershed-mask > vote_threshold(0.5) → gán cả superpixel = foreground
```

Đưa `energy_map` làm **kênh thứ 4** (không chỉ dùng cho watershed marker) nghĩa là SLIC sẽ nhóm
riêng vùng năng-lượng-cao (biên/texture) thành superpixel khác vùng năng-lượng-thấp xung quanh,
giúp superpixel "bám" biên polyp thực tế tốt hơn chỉ dùng màu.

**Giới hạn:** nếu `n_segments` quá nhỏ, mỗi superpixel quá lớn, biểu quyết đa số có thể "nuốt"
luôn một phần polyp nhỏ nằm cạnh vùng nền lớn hơn trong cùng 1 superpixel.

### 8. Contour extraction (`extract_contours`)

`cv2.findContours(RETR_EXTERNAL, CHAIN_APPROX_SIMPLE)` — chỉ để vẽ overlay/đếm số vùng, **không**
dùng để tinh chỉnh lại mask (mask cuối cùng là `final_mask` từ bước SLIC).

## Test trước (TDD)

Tạo file `tests/test_phase_b.py`:
```python
import cv2
import numpy as np

from core.phase_b import otsu_in_roi, clean_morphology, keep_largest_component, fill_holes


def _blob_image():
    rng = np.random.default_rng(1)
    noise = rng.integers(-5, 6, size=(256, 256))
    gray = np.clip(60 + noise, 0, 255).astype(np.uint8)
    cv2.circle(gray, (128, 128), 40, 200, -1)
    cv2.circle(gray, (20, 20), 1, 200, -1)
    roi = np.full((256, 256), 255, dtype=np.uint8)
    return gray, roi


def test_otsu_in_roi_recovers_bright_blob():
    gray, roi = _blob_image()
    mask, threshold = otsu_in_roi(gray, roi, invert=False)
    assert mask.shape == gray.shape
    assert 60 <= threshold < 200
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

Chạy phần 1 trước khi viết tiếp:
```powershell
python -m pytest tests/test_phase_b.py -v -k "otsu or morphology or largest or fill_holes"
```

## Implementation — Phần 1: Otsu và dọn dẹp hình thái học

Tạo file `core/phase_b.py`:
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

Chạy lại: `python -m pytest tests/test_phase_b.py -v -k "otsu or morphology or largest or fill_holes"`
→ **5 passed**.

## Test trước — Phần 2: Marker, Watershed, SLIC, contour

Thêm vào `tests/test_phase_b.py`:
```python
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

## Implementation — Phần 2

Thêm vào `core/phase_b.py`:
```python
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

## Chạy test rồi commit

```powershell
python -m pytest tests/test_phase_b.py -v
# 10 passed

git add core/phase_b.py tests/test_phase_b.py
git commit -m "feat: implement Phase B otsu, morphology, watershed, slic"
```

## Quan sát trực quan trên ảnh thật (nối A→C→B)

```python
import cv2
from core.config import PipelineConfig
from core.phase_a import run_phase_a
from core.phase_c import run_phase_c
from core.phase_b import run_phase_b

img = cv2.imread("samples/images/cju15ptjtppz40988odsm9azx.jpg")
cfg = PipelineConfig()
a = run_phase_a(img, cfg)
c = run_phase_c(a.despeckled_gray_float, cfg)
b = run_phase_b(a.color, a.gray, a.roi, c.energy_map, cfg)
print("otsu_threshold:", b.otsu_threshold, "n_objects:", b.n_objects, "area_ratio:", b.area_ratio)

overlay = a.color.copy()
cv2.drawContours(overlay, b.contours, -1, (0, 255, 0), 2)
cv2.imwrite("_debug_overlay.png", overlay)
```

Mở `_debug_overlay.png`: đường viền xanh lá phải bám quanh vùng polyp thật (ảnh mẫu
`cju15ptjtppz40988odsm9azx` là ca "dễ", Dice ≈ 0.91 khi đo full pipeline).

## Lỗi thường gặp

1. **Truyền `gray`/`color` (đã CLAHE) vào Otsu nhưng `despeckled_gray_float` vào Phase C, rồi
   tưởng đây là lỗi** — không phải lỗi: `run_phase_b` cố ý dùng bản đã CLAHE vì Otsu/Watershed/
   SLIC cần ảnh tăng tương phản; chỉ riêng Phase C cần bản gốc hơn.
2. **Quên `channel_axis=-1` khi gọi `skimage.segmentation.slic`** — bản `scikit-image` cũ dùng
   `multichannel=True`; thiếu tham số đúng khiến SLIC hiểu nhầm kênh energy là một ảnh riêng, lỗi
   shape ngay lập tức.
3. **Chuẩn hoá sai thang LAB**: kênh L nằm trong [0, 100] (không phải [0, 255] như A, B) — dùng
   sai divisor khiến kênh L có trọng số cao hơn thực tế trong khoảng cách đặc trưng của SLIC.
4. **`markers` bị tràn kiểu dữ liệu**: `cv2.watershed` yêu cầu `int32` — luôn `.astype(np.int32)`
   trước khi gọi.

## Kết nối sang chương tiếp theo

`PhaseBResult.final_mask` (256×256, nhị phân 0/255) là input trực tiếp cho Phase D (chương 06).
