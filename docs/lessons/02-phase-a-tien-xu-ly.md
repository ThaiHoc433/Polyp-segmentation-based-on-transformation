# Bài 02 — Phase A: Tiền xử lý (`core/phase_a.py`)

## Mục tiêu bài học

Viết `core/phase_a.py`: chuẩn hoá kích thước ảnh, loại bỏ đốm sáng phản chiếu (specular
reflection), khử nhiễu giữ biên, tăng tương phản cục bộ, và tính vùng quan tâm (ROI). Đây là bước
**đầu tiên** mà cả hai nhánh song song (Phase C ở Bài 03, và phần còn lại của Phase B ở Bài 04)
đều phụ thuộc vào.

## Vấn đề cần giải quyết

Ảnh nội soi đại tràng có 4 đặc điểm gây khó cho mọi bước phân đoạn phía sau nếu không xử lý trước:

1. **Kích thước không đồng nhất** giữa các ảnh trong bộ dữ liệu → cần resize về một kích thước cố
   định để các phép biến đổi tần số (FFT, DWT ở Bài 03) hoạt động nhất quán.
2. **Đốm sáng phản chiếu (specular highlight)**: đèn nội soi chiếu vào bề mặt ướt (dịch nhầy) tạo
   ra các vùng bão hoà sáng gần như trắng tinh, không mang thông tin mô — nếu để nguyên, Otsu ở
   Bài 04 rất dễ nhầm các đốm này là polyp (đều là vùng sáng bất thường).
3. **Nhiễu hạt (speckle noise)** từ cảm biến camera y tế — làm biên polyp gồ ghề, ảnh hưởng đến
   Watershed/SLIC ở Bài 04.
4. **Tương phản kém, không đều** giữa các vùng của cùng một ảnh (do góc chiếu sáng) — polyp có
   thể "biến mất" về mặt cường độ sáng ở một góc ảnh dù nổi rõ ở góc khác.

Ngoài ra, không phải toàn bộ khung ảnh 256×256 đều là mô cần phân tích — viền ảnh nội soi thường
là vùng tối do ống soi tạo bóng, hoặc UI overlay của thiết bị. Cần một **ROI mask** để giới hạn
Otsu chỉ tính ngưỡng trên vùng mô thật.

## Ý tưởng thuật toán

### 1. Resize 256×256

`cv2.resize` với nội suy song tuyến tính (`INTER_LINEAR`). Chọn 256×256 vì Bài 03 dùng
`wavedec2(level=3)` — mỗi mức phân tích wavelet giảm kích thước đi 2 lần, nên kích thước ảnh cần
chia hết cho 2³ = 8; 256 vừa chia hết vừa là kích thước phổ biến, đủ chi tiết để giữ polyp nhỏ.

### 2. Specular Reflection Removal

Ý tưởng: đốm phản chiếu là vùng có cường độ **bão hoà** (gần 255 ở cả 3 kênh màu), khác nhiễu
sáng thông thường. Quy trình:

```
gray = cvtColor(img, GRAY)
spec_mask = threshold(gray, 240, 255, BINARY)   # pixel >= 240 → coi là specular
spec_mask = dilate(spec_mask, 3×3, 1 lần)       # nới rộng biên để inpaint không để lại viền
despeckled = inpaint(img, spec_mask, radius=5, INPAINT_TELEA)
```

`inpaint` (thuật toán Telea) "vá" lại vùng specular bằng cách nội suy màu từ các pixel lân cận
ngoài mask, dựa trên gradient ảnh xung quanh biên vùng cần vá — giống Photoshop content-aware
fill nhưng đơn giản và nhanh hơn. `dilate` trước khi inpaint để đảm bảo lấy hết viền chuyển tiếp
(anti-aliasing) quanh đốm sáng, chứ không chỉ lõi bão hoà.

**Giới hạn:** ngưỡng `240` là số cố định (không tự thích nghi theo từng ảnh) — với ảnh có độ sáng
tổng thể cao bất thường (over-exposed), ngưỡng này có thể đánh dấu nhầm cả vùng mô sáng bình
thường là specular, làm mất chi tiết thật khi inpaint.

### 3. Bilateral Filter

`cv2.bilateralFilter(d=9, sigmaColor=75, sigmaSpace=75)` — làm mượt ảnh giống Gaussian blur nhưng
**giữ biên**: trọng số làm mượt của một pixel giảm không chỉ theo khoảng cách không gian mà còn
theo khoảng cách cường độ màu — hai pixel gần nhau về vị trí nhưng khác màu nhiều (= khả năng nằm
hai bên một biên polyp) sẽ ít ảnh hưởng lẫn nhau. Đây là lý do dùng Bilateral thay vì Gaussian
blur đơn thuần trước khi phân đoạn: Gaussian sẽ làm mờ luôn cả biên polyp, còn Bilateral chỉ làm
mượt nhiễu hạt bên trong từng vùng đồng nhất.

**Giới hạn:** chi phí tính toán cao hơn Gaussian nhiều lần (không tuyến tính theo kích thước
kernel); với `sigmaColor/sigmaSpace=75` tương đối lớn, biên rất mờ (contrast thấp, polyp phẳng)
vẫn có thể bị làm mượt quá tay — góp phần vào nhóm lỗi "Biên mờ / contrast thấp" ở Phase D.

### 4. CLAHE trên kênh L (LAB)

CLAHE = Contrast Limited Adaptive Histogram Equalization. Khác cân bằng histogram toàn cục (áp
dụng một hàm biến đổi cho cả ảnh), CLAHE chia ảnh thành các ô lưới nhỏ (`tileGridSize=(8,8)`) và
cân bằng histogram **riêng từng ô**, sau đó nội suy giữa các ô để tránh giả artefact ở biên ô.
`clipLimit=2.0` giới hạn độ dốc tối đa của hàm biến đổi histogram mỗi ô — ngăn khuếch đại nhiễu
quá mức ở vùng gần như đồng nhất (clip rồi phân phối lại phần vượt ngưỡng).

Áp dụng CLAHE **chỉ trên kênh L của không gian màu LAB** (độ sáng), giữ nguyên kênh A/B (thông
tin màu sắc) — nếu áp dụng CLAHE trực tiếp lên từng kênh B-G-R sẽ làm lệch cân bằng màu, khiến
polyp đổi tông màu giả tạo (ảnh hưởng bước Otsu/SLIC dùng thông tin màu ở Bài 04).

**Giới hạn:** CLAHE tăng tương phản cục bộ nghĩa là tăng cả tương phản nhiễu cục bộ ở vùng đồng
nhất — đây là lý do phải chạy Bilateral filter **trước** CLAHE, không phải sau.

### 5. ROI mask

```
bright = threshold(gray, dark_thresh=25, 255, BINARY)   # loại vùng quá tối (viền/bóng ống soi)
lấy connected component lớn nhất trong "bright"
erode 5×5 để co viền ROI vào trong 1 chút (an toàn, tránh dính biên tối)
```

**Giới hạn:** ROI dựa hoàn toàn trên độ sáng — nếu polyp nằm sát viền tối của ảnh (rất gần ống
soi), một phần polyp có thể bị erode loại khỏi ROI, khiến Otsu ở Bài 04 không bao giờ thấy được
phần đó.

## Các bước implement

```python
# core/phase_a.py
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

**Điểm quan trọng nhất của `run_phase_a`**: nó trả về **hai** phiên bản grayscale-float khác
nhau — `gray_float` (sau CLAHE, dùng cho Otsu ở Bài 04) và `despeckled_gray_float` (**ngay sau**
specular removal, **trước** Bilateral/CLAHE). `despeckled_gray_float` mới là input thật sự cho
Phase C ở Bài 03 — xem giải thích chi tiết ở đó vì sao không dùng `gray_float`.

## Chạy thử & kiểm tra input/output

Test (`tests/test_phase_a.py`) dùng ảnh tổng hợp (nhiễu ngẫu nhiên + 1 vùng bão hoà sáng nhân
tạo) để không phụ thuộc dataset thật:

```bash
python -m pytest tests/test_phase_a.py -v
```

Kỳ vọng: **5 passed** — kiểm tra shape/dtype đúng ở từng hàm, `remove_specular` giảm số pixel
bão hoà, `roi`/`specular_mask` chỉ chứa giá trị {0, 255}, `gray_float` nằm trong [0, 1].

Tự kiểm tra bằng ảnh thật để "nhìn thấy" kết quả (không chỉ tin test xanh):

```python
import cv2
from core.config import PipelineConfig
from core.phase_a import run_phase_a

img = cv2.imread("samples/images/cju15ptjtppz40988odsm9azx.jpg")
result = run_phase_a(img, PipelineConfig())
print("specular_ratio:", result.specular_ratio)   # tỉ lệ % pixel bị coi là đốm sáng
print("roi_coverage:", result.roi_coverage)       # tỉ lệ % ảnh nằm trong ROI
cv2.imwrite("_debug_color.png", result.color)
cv2.imwrite("_debug_roi.png", result.roi)
```

Mở `_debug_color.png` và `_debug_roi.png` bằng mắt: ROI phải bao trọn vùng mô, loại viền tối; ảnh
`color` phải rõ nét hơn ảnh gốc, không còn đốm trắng loá.

## Lỗi thường gặp

1. **Áp Bilateral filter lên ảnh grayscale thay vì ảnh màu BGR** — `bilateralFilter` vẫn chạy
   được trên ảnh 1 kênh nhưng mất hết lợi thế "giữ biên theo màu sắc"; luôn truyền `despeckled`
   (ảnh màu) vào, không truyền `gray`.
2. **Nhầm trục khi threshold ROI**: `cv2.threshold` trả về tuple `(ret, dst)` — quên unpack
   (`bright = cv2.threshold(...)` thay vì `_, bright = cv2.threshold(...)`) khiến `bright` là
   tuple, code phía sau lỗi ngay ở `connectedComponentsWithStats`.
3. **Quên ép kiểu `float32`** khi tính `gray_float` — `gray.astype(np.float32) / 255.0` nếu viết
   ngược thành `gray / 255.0` rồi ép kiểu sau (`.astype(np.float32)`) thì phép chia đã chạy ở
   `float64` trước, kết quả số học giống nhau nhưng tốn gấp đôi bộ nhớ không cần thiết khi nhân
   với ảnh 256×256 hàng loạt trong `run_batch.py` (Bài 06).

## Kết nối sang bài tiếp theo

`PhaseAResult.despeckled_gray_float` là input cho `run_phase_c` (Bài 03). `PhaseAResult.color`,
`.gray`, `.roi` là 3 trong 4 input cho `run_phase_b` (Bài 04) — input thứ 4 (`energy_map`) đến từ
Phase C.
