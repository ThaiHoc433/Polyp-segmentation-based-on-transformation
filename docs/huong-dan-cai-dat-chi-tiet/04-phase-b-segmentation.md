# 04 — Phase B: Segmentation cổ điển (`src/segmentation.py`)

## Vị trí trong workflow

```
Phase A ──────────────┬──────────────────► [Phase B: Segmentation] ──► Binary mask
Phase C (energy map) ─┘
```

Đây là phần lõi của toàn bộ đồ án — bảy bước cổ điển nối tiếp nhau, **mỗi bước sửa một lỗi cụ thể**
mà bước trước để lại. Không có bước nào là dư thừa; bỏ một bước sẽ để lộ đúng loại lỗi bước đó được
thiết kế để sửa.

## Bảy bước và lý do tồn tại của từng bước

| # | Bước | Sửa lỗi gì |
|---|------|------------|
| 1 | **Otsu chỉ trên pixel ROI** (`THRESH_BINARY`, không `_INV`) | Nếu tính ngưỡng trên cả ảnh (kể cả viền đen đã loại), ngưỡng sẽ bị kéo lệch về phía "tối" vì các pixel viền gần như bằng 0. Giới hạn histogram chỉ trong ROI cho ngưỡng phân tách mô/polyp chính xác hơn. |
| 2 | **Morphology Open(2) rồi Close(3)** | Otsu một mình tạo nhiễu muối-tiêu (speckle). Open (erode→dilate) loại các đốm nhiễu nhỏ; Close (dilate→erode) sau đó vá lại các lỗ nhỏ *bên trong* vùng thật mà Open có thể đã tạo ra. |
| 3 | **Giữ connected component lớn nhất** | Sau morphology vẫn còn vài đốm dương tính giả rải rác; polyp (gần như luôn) là vùng liên thông lớn nhất. |
| 4 | **Fill holes** | Vệt sáng phản chiếu còn sót hoặc mạch máu trong polyp có thể để lại "đảo nền" giả bên trong mask đúng — vá lại lỗ đó. |
| 5 | **Watershed** (distance transform, `fg_ratio=0.4`) | Mask thuần theo cường độ có thể có biên gồ ghề/lấn/thiếu; watershed dùng distance transform để "mọc" marker ra tới biên thật, dựa trên gradient của ảnh màu — không chỉ dựa vào mask nhị phân. |
| 6 | **SLIC superpixel majority vote** | Ngay cả sau watershed, biên vẫn còn răng cưa ở mức pixel. Snap biên theo ranh giới superpixel (vốn bám theo biên màu thật) làm mượt biên mà không cần heuristic thủ công. |
| 7 | **Contour extraction** | Chỉ để vẽ overlay/hiển thị; mask đã là kết quả cuối sau bước 6. |

## Test trước (TDD) — bao gồm một test "phục hồi blob tổng hợp" chạy toàn bộ chuỗi 7 bước

**Tại sao dùng ảnh tổng hợp (synthetic) thay vì ảnh Kvasir thật để test toàn chuỗi:** test đơn vị
cho *thuật toán* chỉ nên fail khi thuật toán thật sự hỏng — không nên fail vì một tấm ảnh thật khó
(ánh sáng xấu, biên polyp mơ hồ). Một blob tổng hợp với ground-truth biết trước cho tín hiệu
pass/fail rõ ràng: "chuỗi 7 bước có giữ được một vùng tiền cảnh rõ ràng hay không". Còn Phase A/C có
đúng hay không đã có test riêng ở các chương trước.

Tạo file `tests/test_segmentation.py`:
```python
import cv2
import numpy as np

from src import segmentation


def _make_synthetic_blob(size=150, radius=40, bg_value=60, fg_value=200):
    gray = np.full((size, size), bg_value, dtype=np.uint8)
    center = (size // 2, size // 2)
    cv2.circle(gray, center, radius, fg_value, thickness=-1)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    true_mask = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(true_mask, center, radius, 255, thickness=-1)
    return gray.astype(np.float32) / 255.0, bgr, true_mask


def _iou(mask_a, mask_b):
    a, b = mask_a > 0, mask_b > 0
    union = np.logical_or(a, b).sum()
    return np.logical_and(a, b).sum() / union if union else 1.0


def test_keep_largest_component_removes_small_noise():
    mask = np.zeros((50, 50), dtype=np.uint8)
    cv2.rectangle(mask, (5, 5), (15, 15), 255, -1)    # small noise blob
    cv2.rectangle(mask, (20, 20), (45, 45), 255, -1)  # larger real blob
    result = segmentation.keep_largest_component(mask)
    assert result[10, 10] == 0
    assert result[30, 30] == 255


def test_fill_holes_fills_interior_hole():
    mask = np.zeros((50, 50), dtype=np.uint8)
    cv2.rectangle(mask, (10, 10), (40, 40), 255, -1)
    mask[20:30, 20:30] = 0  # punch a hole
    result = segmentation.fill_holes(mask)
    assert result[25, 25] == 255


def test_otsu_threshold_restricted_to_roi():
    fused = np.full((30, 30), 200, dtype=np.uint8)
    roi = np.zeros((30, 30), dtype=np.uint8)
    roi[10:20, 10:20] = 255
    result = segmentation.otsu_threshold(fused, roi)
    assert result[0, 0] == 0
    assert result[15, 15] in (0, 255)


def test_segment_recovers_synthetic_blob():
    gray_float, bgr, true_mask = _make_synthetic_blob()
    energy_map = np.zeros_like(gray_float)
    roi_mask = np.full(gray_float.shape, 255, dtype=np.uint8)
    params = {
        "alpha": 0.7, "otsu_bias": 0,
        "morph_open_ksize": 2, "morph_close_ksize": 3,
        "fg_ratio": 0.4, "slic_n_segments": 150, "slic_compactness": 10,
    }

    result = segmentation.segment(gray_float, energy_map, roi_mask, bgr, params)

    assert _iou(result["final_mask"], true_mask) > 0.85
```

## Implementation

Tạo file `src/segmentation.py`:
```python
import cv2
import numpy as np
from scipy import ndimage
from skimage.segmentation import slic


def fuse_gray_energy(gray_float, energy_map, alpha=0.7):
    fused = alpha * gray_float + (1 - alpha) * energy_map
    fused = fused - fused.min()
    max_val = fused.max()
    if max_val > 1e-8:
        fused = fused / max_val
    return (fused * 255).astype(np.uint8)


def otsu_threshold(fused_uint8, roi_mask, bias=0):
    """Otsu THRESH_BINARY, threshold computed only from ROI pixels."""
    roi_pixels = fused_uint8[roi_mask > 0]
    if roi_pixels.size == 0:
        return np.zeros_like(fused_uint8)
    thresh_val, _ = cv2.threshold(roi_pixels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh_val = float(np.clip(thresh_val + bias, 0, 255))
    _, mask = cv2.threshold(fused_uint8, thresh_val, 255, cv2.THRESH_BINARY)
    return cv2.bitwise_and(mask, mask, mask=roi_mask)


def apply_morphology(mask, open_ksize=2, close_ksize=3):
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((open_ksize, open_ksize), np.uint8))
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, np.ones((close_ksize, close_ksize), np.uint8))


def keep_largest_component(mask):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(mask)
    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return np.where(labels == largest_label, 255, 0).astype(np.uint8)


def fill_holes(mask):
    filled = ndimage.binary_fill_holes(mask > 0)
    return filled.astype(np.uint8) * 255


def watershed_refine(mask, img_bgr, fg_ratio=0.4):
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    max_dist = dist.max()
    if max_dist <= 1e-8:
        return mask

    _, sure_fg = cv2.threshold(dist, fg_ratio * max_dist, 255, 0)
    sure_fg = sure_fg.astype(np.uint8)
    sure_bg = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=3)
    unknown = cv2.subtract(sure_bg, sure_fg)

    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(img_bgr, markers)

    return np.where(markers > 1, 255, 0).astype(np.uint8)


def slic_majority_vote(mask, img_bgr, n_segments=150, compactness=10):
    segments = slic(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), n_segments=n_segments,
                     compactness=compactness, start_label=0, channel_axis=-1)
    binary = mask > 0
    refined = np.zeros_like(mask)
    for label in np.unique(segments):
        pixels = segments == label
        if binary[pixels].mean() > 0.5:
            refined[pixels] = 255
    return refined


def extract_contours(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours


def segment(gray_float, energy_map, roi_mask, img_bgr_color, params):
    fused = fuse_gray_energy(gray_float, energy_map, params["alpha"])
    otsu_mask = otsu_threshold(fused, roi_mask, params["otsu_bias"])
    morph_mask = apply_morphology(otsu_mask, params["morph_open_ksize"], params["morph_close_ksize"])
    largest_mask = keep_largest_component(morph_mask)
    filled_mask = fill_holes(largest_mask)
    watershed_mask = watershed_refine(filled_mask, img_bgr_color, params["fg_ratio"])
    final_mask = slic_majority_vote(watershed_mask, img_bgr_color,
                                     params["slic_n_segments"], params["slic_compactness"])
    contours = extract_contours(final_mask)

    return {
        "fused": fused, "otsu_mask": otsu_mask, "morph_mask": morph_mask,
        "largest_mask": largest_mask, "filled_mask": filled_mask,
        "watershed_mask": watershed_mask, "final_mask": final_mask,
        "contours": contours,
    }
```

`fuse_gray_energy` chính là nơi **energy map từ Phase C được kết hợp trực tiếp vào Otsu**, đúng theo
lựa chọn thiết kế: `fused = α·gray_denoised + (1-α)·energy_map`, mặc định `α=0.7` (thiên về cường độ
gray hơn năng lượng texture).

## Chạy test rồi commit

```powershell
python -m pytest tests/test_segmentation.py -v
# 4 passed — bao gồm test_segment_recovers_synthetic_blob (IoU > 0.85 trên blob tổng hợp)

git add src/segmentation.py tests/test_segmentation.py
git commit -m "feat: implement Phase B classical segmentation"
```

Tiếp theo: `05-phase-d-evaluation.md`.
