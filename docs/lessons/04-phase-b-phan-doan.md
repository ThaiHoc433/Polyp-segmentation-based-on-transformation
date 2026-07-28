# Bài 04 — Phase B: Phân đoạn (Otsu → Watershed → SLIC) (`core/phase_b.py`)

## Mục tiêu bài học

Viết `core/phase_b.py` — nơi hai nhánh song song (Phase A và Phase C) hội tụ lại thành
`final_mask`: ngưỡng hoá Otsu trong ROI, dọn nhiễu hình thái học, sinh marker từ Distance
Transform (có trọng số bởi energy map), Watershed transform, rồi tinh chỉnh bằng SLIC superpixel
majority vote, cuối cùng trích biên. Đây là phase dài và nhiều bước nhất của pipeline.

## Vấn đề cần giải quyết

Không có một thuật toán ngưỡng đơn lẻ nào tách được polyp khỏi nền một cách hoàn hảo, vì:

- **Otsu đơn thuần** (ngưỡng toàn cục theo histogram) giả định ảnh có 2 lớp cường độ tách biệt rõ
  rệt — thực tế niêm mạc đại tràng bình thường cũng có vùng sáng tự nhiên (do góc chiếu sáng),
  khiến Otsu dễ **over-segment** (lấy nhầm niêm mạc sáng làm polyp).
- Otsu cho ra mask **thô**: có lỗ hổng bên trong, có các đốm nhiễu rời rạc nhỏ xung quanh — cần
  dọn dẹp hình thái học trước khi coi mask này là "gợi ý vùng chắc chắn" cho bước sau.
- **Watershed** cần điểm khởi tạo (marker) tốt — nếu marker sai (quá tự tin ở vùng không chắc
  chắn), watershed sẽ lan tràn sai theo.
- Ngay cả sau Watershed, biên vẫn có thể bám theo nhiễu cục bộ pixel-by-pixel — **SLIC
  superpixel** gộp các pixel liền kề có đặc trưng màu tương tự thành từng "siêu điểm ảnh", rồi
  biểu quyết theo đa số xem cả nhóm đó thuộc polyp hay nền, cho biên mượt và ổn định hơn.

Chuỗi 7 bước này (Otsu → Morphology → Keep-largest-CC → Fill-holes → Marker → Watershed → SLIC →
Contour) là một pipeline **tinh chỉnh dần dần**, mỗi bước sửa một loại lỗi cụ thể của bước trước,
không có bước nào một mình giải quyết được toàn bộ bài toán.

## Ý tưởng thuật toán

### 1. Otsu trong ROI (`otsu_in_roi`)

Thay vì tính ngưỡng Otsu trên histogram **toàn ảnh** (bị lệch bởi các pixel ngoài ROI — viền tối,
overlay thiết bị), tính ngưỡng chỉ trên các pixel **nằm trong ROI** (`gray_u8[roi_bool]`), rồi áp
ngưỡng đó lên toàn ảnh và zero-hoá phần ngoài ROI. Cờ `invert` (BINARY vs BINARY_INV) quyết định
polarity: polyp sáng hơn nền → `BINARY`; polyp tối hơn nền → `BINARY_INV`. Cờ này **không đoán
trước bằng mắt** mà được đo thực nghiệm trên ground-truth thật ở Bài 06 (`tune_on_train.py`) —
kết quả đo trên dataset Kvasir-SEG cho thấy polyp sáng hơn nền ở đa số ảnh, nên mặc định
`otsu_invert=False`.

**Giới hạn cố hữu (quan trọng nhất của toàn bộ pipeline):** Otsu là ngưỡng toàn cục hai lớp —
không thể phân biệt "sáng vì là polyp" với "sáng vì là niêm mạc khoẻ mạnh phản chiếu ánh sáng
đèn". Đây chính là nguyên nhân gốc rễ khiến README báo cáo Precision (0.384) thấp hơn nhiều so
với Recall (0.6026): pipeline có xu hướng over-segment. Không phải bug — là giới hạn lý thuyết
của việc dùng một ngưỡng cường độ duy nhất cho bài toán mà ranh giới ngữ nghĩa (polyp/không-polyp)
không trùng khớp hoàn toàn với ranh giới cường độ sáng.

### 2. Morphology: Open → Close (`clean_morphology`)

`MORPH_OPEN` (erode rồi dilate) loại các đốm nhiễu nhỏ rời rạc (nhỏ hơn kernel) mà không co méo
vùng lớn. `MORPH_CLOSE` (dilate rồi erode) lấp các lỗ nhỏ/khe hở bên trong vùng lớn. Thứ tự
**Open trước Close** có chủ đích: nếu Close trước, các đốm nhiễu nhỏ gần vùng chính có thể bị
"hàn dính" vào vùng chính trước khi kịp bị Open loại bỏ.

### 3. Keep-largest-component, ưu tiên gần tâm (`keep_largest_component`)

Sau Otsu+Morphology có thể còn nhiều connected component tách biệt (nhiễu sót + vùng polyp thật).
Polyp trong Kvasir-SEG thường nằm gần trung tâm khung hình (do bác sĩ nội soi canh camera vào
polyp khi chụp). Thay vì chỉ chọn component có diện tích lớn nhất tuyệt đối, dùng điểm số kết hợp:

```
score = area / (1 + khoảng_cách_đến_tâm_ảnh)
```

Một component nhỏ hơn nhưng ở ngay giữa ảnh có thể thắng một component lớn hơn nhưng lệch góc —
tận dụng đúng đặc tính chụp ảnh của dataset này (không tổng quát cho ảnh y tế nói chung mà không
có quy ước khung hình tương tự).

### 4. Fill holes (`fill_holes`)

`scipy.ndimage.binary_fill_holes` lấp mọi lỗ hổng **hoàn toàn bị bao quanh** bởi vùng foreground
— cần thiết vì Distance Transform ở bước tiếp theo tính khoảng cách từ mỗi pixel foreground đến
biên gần nhất; một lỗ hổng bên trong (dù nhỏ) sẽ tạo biên giả bên trong vùng, làm sai lệch tâm
"chắc chắn foreground" mà Distance Transform tìm ra.

### 5. Marker generation từ Distance Transform, có trọng số energy (`generate_markers`)

```
dist = distanceTransform(mask, L2)              # khoảng cách Euclid tới biên gần nhất, tại mỗi pixel FG
dist = dist * (1 - 0.5 * energy_map)            # GIẢM khoảng cách ở vùng năng lượng cao (kém chắc chắn)
sure_fg = dist > fg_ratio * max(dist)           # vùng lõi, chắc chắn là foreground
sure_bg = dilate(mask, 5×5, 3 lần)              # nới rộng mask ra ngoài — phần ngoài chắc chắn background
unknown = sure_bg - sure_fg                     # vùng "chưa biết" — để watershed tự quyết
markers = connectedComponents(sure_fg) + 1; markers[unknown] = 0
```

Ý tưởng cốt lõi: Distance Transform cho biết pixel nào "nằm sâu trong" vùng foreground (xa biên)
— càng sâu càng chắc chắn không phải nhiễu biên. Nhân thêm `(1 - 0.5*energy_map)` là điểm **kết
nối trực tiếp Phase C vào Phase B**: ở vùng ảnh có energy (năng lượng chi tiết tần số cao) lớn —
nghĩa là vùng biên/texture phức tạp, kém chắc chắn hơn — khoảng cách bị chiết khấu tối đa 50%,
khiến ngưỡng `fg_ratio * max(dist)` khó đạt hơn tại đó → marker "chắc chắn foreground" co lại,
tránh gán nhãn quá tự tin ở vùng còn nhập nhằng. `fg_ratio` (mặc định 0.4, tune ra 0.3 ở Bài 06)
là tỉ lệ điều khiển độ "khắt khe" này — `fg_ratio` càng lớn, vùng sure_fg càng nhỏ và co gọn vào
lõi, nhường nhiều không gian hơn cho watershed tự quyết ở vùng biên.

**Giới hạn:** hệ số `0.5` (mức độ energy ảnh hưởng đến dist) là hằng số cố định, không tune —
một cách đơn giản hoá hợp lý nhưng có thể chưa tối ưu cho mọi loại ảnh.

### 6. Watershed transform (`apply_watershed`)

`cv2.watershed` coi ảnh như bản đồ địa hình (độ cao = gradient cường độ), "đổ nước" từ mỗi marker
đã đánh dấu, các vùng nước từ hai marker khác nhau gặp nhau tạo thành "đường phân thuỷ" (watershed
line) — chính là biên phân đoạn. Chạy trên `color` (ảnh màu LAB/BGR, nhiều thông tin gradient hơn
grayscale) với `markers` đã sinh ở bước trên. Kết quả: pixel có label > 1 là foreground.

### 7. SLIC superpixel majority vote (`slic_majority_vote`)

```
features = concat(LAB_normalized[3 kênh], energy_map * energy_weight [1 kênh])   # 4 kênh
segments = slic(features, n_segments=100, compactness=10, channel_axis=-1)
với mỗi superpixel: nếu tỉ lệ pixel-trong-watershed-mask > vote_threshold(0.5) → gán cả superpixel = foreground
```

SLIC nhóm các pixel liền kề có đặc trưng gần nhau (ở đây là 4 chiều: L, A, B chuẩn hoá + năng
lượng có trọng số) thành các vùng nhỏ gọn ("superpixel"), dùng khoảng cách kết hợp không gian +
đặc trưng (tham số `compactness` điều khiển độ ưu tiên hình dạng gọn/vuông vắn so với bám theo
đặc trưng màu). Đưa `energy_map` làm **kênh thứ 4** (không chỉ dùng nó cho watershed marker) nghĩa
là SLIC sẽ có xu hướng nhóm riêng các vùng năng-lượng-cao (biên/texture) thành superpixel khác với
vùng năng-lượng-thấp xung quanh, giúp superpixel "bám" theo biên polyp thực tế tốt hơn so với chỉ
dùng màu. Sau khi có superpixel, biểu quyết theo đa số dựa trên overlap với `watershed_mask`: nếu
hơn 50% pixel trong 1 superpixel đã được watershed gán foreground → cả superpixel thành
foreground — cách này làm mượt biên (loại các "răng cưa" từng-pixel-một của watershed thô) mà
không dịch chuyển biên ra xa vị trí thật quá nhiều (vì superpixel vốn nhỏ, bám sát đặc trưng cục
bộ).

**Giới hạn:** nếu `n_segments` quá nhỏ, mỗi superpixel quá lớn, biểu quyết đa số có thể "nuốt"
luôn một phần polyp nhỏ nằm cạnh vùng nền lớn hơn trong cùng 1 superpixel.

### 8. Contour extraction (`extract_contours`)

`cv2.findContours(RETR_EXTERNAL, CHAIN_APPROX_SIMPLE)` chỉ lấy biên ngoài cùng (không lấy lỗ bên
trong — đã fill holes từ trước) — dùng để vẽ overlay trực quan và đếm số vùng, **không** dùng để
tinh chỉnh lại mask (mask cuối cùng chính là `final_mask` từ bước SLIC).

## Các bước implement

Phần 1 — Otsu và dọn dẹp hình thái học:

```python
# core/phase_b.py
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

Kiểm tra ngay phần này trước khi viết tiếp (không đợi viết hết cả file mới chạy test lần đầu):

```bash
python -m pytest tests/test_phase_b.py -v -k "otsu or morphology or largest or fill_holes"
```

Kỳ vọng: **5 passed**.

Phần 2 — Marker, Watershed, SLIC, contour, `run_phase_b` (nối tất cả):

```python
# append vào core/phase_b.py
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

## Chạy thử & kiểm tra input/output

```bash
python -m pytest tests/test_phase_b.py -v
```

Kỳ vọng: **10 passed** (5 phần 1 + 5 phần 2: marker không giao nhau giữa sure_fg/unknown,
watershed trả mask nhị phân đúng {0,255}, SLIC phủ đúng vùng foreground tổng hợp, contour tìm
đúng 1 đường viền trên hình tròn đơn, `run_phase_b` chạy end-to-end không lỗi).

Quan sát trực quan trên ảnh thật (nối cả 3 phase A→C→B):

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

Mở `_debug_overlay.png`: đường viền xanh lá phải bám quanh vùng polyp thật trong ảnh mẫu (ảnh
`cju15ptjtppz40988odsm9azx` là ca "dễ" với Dice ≈ 0.91 khi đo full pipeline).

## Lỗi thường gặp

1. **Truyền `gray` (đã CLAHE) vào Otsu nhưng `despeckled_gray_float` vào Phase C, rồi tưởng đây
   là lỗi** — không phải lỗi: `run_phase_b` cố ý dùng `gray`/`color` (bản cuối, sau CLAHE) vì
   Otsu/Watershed/SLIC cần ảnh đã tăng tương phản; chỉ riêng Phase C cần bản gốc hơn (xem Bài 03).
   Đừng "sửa" cho hai nhánh dùng chung một biến vì tưởng nhầm là bug.
2. **Quên `channel_axis=-1` khi gọi `skimage.segmentation.slic`** — phiên bản `scikit-image` cũ
   dùng tham số `multichannel=True`; phiên bản mới (>=0.19) đổi thành `channel_axis`. Thiếu tham
   số này khiến SLIC hiểu nhầm kênh thứ 4 (energy) là một "ảnh" riêng trong batch thay vì một
   kênh đặc trưng, lỗi shape ngay lập tức.
3. **Chuẩn hoá sai thang LAB**: kênh L nằm trong [0, 100] (không phải [0, 255] như A, B) — dùng
   sai divisor `np.array([100.0, 255.0, 255.0])` (đảo thứ tự hoặc dùng 255 cho cả 3 kênh) khiến
   kênh L có trọng số cao hơn thực tế trong khoảng cách đặc trưng của SLIC, thiên vị phân đoạn
   theo độ sáng thay vì cân bằng cả sáng+màu.
4. **`markers` bị tràn kiểu dữ liệu**: `cv2.watershed` yêu cầu `markers` kiểu `int32`; nếu để
   nguyên kiểu `uint8`/`int64` từ `connectedComponents`, một số bản OpenCV báo lỗi assertion khó
   hiểu — luôn `.astype(np.int32)` trước khi gọi (đã làm trong `apply_watershed`, nhưng dễ quên
   nếu gọi hàm thấp cấp trực tiếp khi debug).

## Kết nối sang bài tiếp theo

`PhaseBResult.final_mask` (256×256, nhị phân 0/255) là input trực tiếp cho Phase D (Bài 05) —
nơi so sánh với ground-truth mask để tính Dice/IoU/Precision/Recall và phân loại lỗi.
