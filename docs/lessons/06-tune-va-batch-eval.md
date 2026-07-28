# Bài 06 — Tune tham số & Batch Evaluation

## Mục tiêu bài học

Viết `core/reporting.py` (tiện ích lưu ảnh dùng chung) và 2 script: `scripts/tune_on_train.py`
(đo đặc tính dữ liệu + grid-search tham số) và `scripts/run_batch.py` (đánh giá hàng loạt trên một
split, ghi `metrics.csv`/`report.md`). Đây là bài đầu tiên bạn dùng `data/splits.json` (Bài 01) và
toàn bộ `run_pipeline` (Bài 02–05) cùng lúc.

## Vấn đề cần giải quyết

`PipelineConfig` (Bài 00) có các tham số không thể biết giá trị tốt trước khi thấy dữ liệu thật:
polarity Otsu (`otsu_invert`), `watershed_fg_ratio`, `slic_energy_weight`. Đoán bừa các giá trị
này (hoặc copy nguyên từ tài liệu tham khảo viết cho dataset khác) có thể sai lệch hoàn toàn — ví
dụ nếu đoán sai polarity Otsu, pipeline sẽ tách "nền" thay vì "polyp" một cách nhất quán trên toàn
bộ ảnh, Dice gần như bằng 0 ở mọi ảnh. Cần **đo thực nghiệm** trên chính dataset đang dùng, theo
đúng kỷ luật train/val/test đã thiết lập ở Bài 01 (không đụng test cho tới bước cuối).

## Ý tưởng thuật toán

### 1. Đo polarity Otsu thực nghiệm (`detect_otsu_polarity`)

Câu hỏi: "polyp sáng hơn hay tối hơn nền, trung bình?" — trả lời bằng cách lấy mẫu ngẫu nhiên 60
ảnh từ **train** (không phải test), dùng chính ground-truth mask để tách pixel polyp / pixel nền,
so trung bình cường độ xám giữa hai nhóm, rồi **bỏ phiếu đa số** qua 60 ảnh:

```
với mỗi ảnh mẫu:
    nếu mean(gray[polyp]) > mean(gray[nền]): phiếu "sáng hơn"
otsu_invert = (tỉ lệ phiếu "sáng hơn" < 50%)
```

Đây là lý do README ghi "đo thực nghiệm trên tập train xác nhận polyp sáng hơn nền ở 57/60 ảnh
mẫu → dùng THRESH_BINARY (không invert)" — con số 57/60 chính là kết quả hàm này in ra khi chạy
trên dataset thật, không phải giả định. **Vì sao dùng vote đa số qua nhiều ảnh thay vì một quy
tắc lý thuyết cố định:** đặc tính "polyp sáng hơn hay tối hơn nền" phụ thuộc thiết bị nội soi, ánh
sáng, và loại polyp — không có câu trả lời đúng phổ quát, phải đo trên chính dữ liệu sẽ dùng.

### 2. Grid-search trên subsample train, chọn theo Dice val (`evaluate_params`, `main`)

```
otsu_invert = detect_otsu_polarity(train_ids)          # cố định trước, không nằm trong lưới tìm kiếm
train_sub = sample 60 ảnh ngẫu nhiên từ train           # subsample để grid-search nhanh
với mỗi (fg_ratio, energy_weight) trong lưới {0.3,0.4,0.5} × {0.0,0.3,0.6}:
    chạy run_pipeline trên train_sub, tính Dice trung bình
chọn (fg_ratio, energy_weight) có Dice(train_sub) cao nhất
đo lại Dice trên TOÀN BỘ val (150 ảnh, không subsample) với tham số đã chọn → val_dice để báo cáo
ghi ra outputs/best_params.json
```

**Vì sao grid-search trên *subsample* train (60 ảnh) chứ không phải toàn bộ 700 ảnh train:**
`run_pipeline` không nhanh (nhiều bước OpenCV + SLIC + Watershed); chạy 9 tổ hợp tham số × 700 ảnh
train tốn thời gian không cần thiết cho một lưới tham số chỉ 3×3 = 9 điểm — 60 ảnh đủ để phân
biệt tổ hợp nào rõ ràng tốt hơn ở quy mô grid thô này. **Vì sao đo lại trên *toàn bộ* val (150
ảnh) sau khi đã chọn xong tham số:** subsample 60 ảnh dùng để *chọn*, nhưng con số Dice báo cáo đi
kèm tham số tốt nhất (`val_dice` trong `best_params.json`) phải đo trên tập val đầy đủ để đáng tin
cậy hơn — đây vẫn không phải con số cuối cùng công bố (đó là việc của `run_batch.py` trên test).

**Giới hạn cố hữu:** grid-search 3×3 = 9 tổ hợp là **rất thô** — không đảm bảo tìm được tối ưu
toàn cục, chỉ đảm bảo tốt hơn so với không tune gì. Không tune đồng thời các tham số Phase A (VD
`clahe_clip`, `specular_thresh`) — chỉ tune 2 tham số ảnh hưởng trực tiếp nhất đến ranh giới
foreground/background ở Phase B, để không gian tìm kiếm không nổ ra theo cấp số nhân.

### 3. Batch evaluation trên test (`run_batch.py`)

Script CLI nhận 1 tham số dòng lệnh (`train`/`val`/`test`, mặc định `test`), tải `best_params.json`
nếu có (nếu chưa tune, dùng `PipelineConfig()` mặc định), chạy `run_pipeline` + `compute_metrics` +
`classify_failure` cho mỗi ảnh trong split đó, ghi ra:

- `outputs/metrics.csv` — một dòng/ảnh: `id, dice, iou, precision, recall, specificity, failure_class`.
- `outputs/report.md` — bảng thống kê tổng hợp qua `summarize()`.

**Đây là bước duy nhất chạy trên `test` split** — con số Dice/IoU/Precision/Recall trong
`report.md` chính là con số công bố cuối cùng (0.4003/0.2900/0.3840/0.6026 trên máy đã đo), vì
`test` chưa từng được nhìn thấy trong bước tune tham số ở trên.

### 4. Xuất ảnh báo cáo từng bước (`export_report_images.py` + `core/reporting.py`)

`core/reporting.py` cung cấp 2 hàm dùng chung cho cả script CLI **và** notebook nghiên cứu (tránh
viết trùng logic lưu ảnh ở 2 nơi):

- `save_step(img, path, title, cmap=None)` — lưu 1 ảnh kèm tiêu đề chú thích, tự động chuyển
  BGR→RGB nếu là ảnh màu (`cmap=None`), hoặc dùng colormap chỉ định nếu là ảnh 1 kênh (heatmap
  energy, mask nhị phân...).
- `make_montage(images_titles, path, cmaps=None)` — ghép nhiều ảnh thành 1 hàng ngang, mỗi ảnh có
  tiêu đề riêng, dùng trực tiếp trong báo cáo/slide thay vì chèn từng ảnh rời.

`export_report_images.py` chạy full pipeline cho **1 ảnh cụ thể** (theo ID hoặc đường dẫn), gọi lại
`load_config` từ `run_batch.py` (dùng `best_params.json` nếu đã tune) để nhất quán tham số với báo
cáo tổng hợp, rồi lưu ảnh từng bước của cả 4 phase (`outputs/<id>/phase_a/`, `phase_b/`,
`phase_c/`, `phase_d/`) cộng 4 ảnh montage tổng quan.

## Các bước implement

`core/reporting.py`:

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


def save_step(img: np.ndarray, path, title: str, cmap: str | None = None) -> None:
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


def make_montage(images_titles: list, path, cmaps: list | None = None) -> None:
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

`matplotlib.use("Agg")` **phải đặt trước** `import matplotlib.pyplot` — bắt buộc dùng backend
không cần màn hình (Agg) vì script này chạy trong môi trường không có display (CI, Streamlit
Cloud); nếu để mặc định, matplotlib có thể chọn backend GUI và crash khi không tìm thấy display.

`scripts/tune_on_train.py` (rút gọn, xem file thật trong repo để copy chính xác):

```python
import json, random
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


def detect_otsu_polarity(train_ids: list) -> bool:
    rng = random.Random(7)
    sample = rng.sample(train_ids, min(POLARITY_SAMPLE, len(train_ids)))
    brighter_votes, counted = 0, 0
    for image_id in sample:
        img = cv2.imread(str(IMAGES_DIR / f"{image_id}.jpg"))
        gt_raw = cv2.imread(str(MASKS_DIR / f"{image_id}.jpg"), cv2.IMREAD_GRAYSCALE)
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
        img = cv2.imread(str(IMAGES_DIR / f"{image_id}.jpg"))
        gt_raw = cv2.imread(str(MASKS_DIR / f"{image_id}.jpg"), cv2.IMREAD_GRAYSCALE)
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


if __name__ == "__main__":
    main()
```

`scripts/run_batch.py` gọi `load_config()` (đọc `outputs/best_params.json` nếu có), lặp qua ID của
split được chọn, gọi `run_pipeline` + `compute_metrics` + `classify_failure`, ghi `metrics.csv`
bằng `pandas` và `report.md` bằng chuỗi Markdown dựng thủ công từ `summarize()` — xem file thật
`scripts/run_batch.py` trong repo, cấu trúc y hệt các script trước, không có kỹ thuật mới ngoài
những gì đã giải thích ở trên.

## Chạy thử & kiểm tra input/output

Yêu cầu `raw/kvasir-seg/` đầy đủ (Bài 00) và `data/splits.json` (Bài 01) đã có.

```bash
# 1. Tune (mất vài phút — chạy pipeline ~9 × 60 ảnh + 150 ảnh val)
python -m scripts.tune_on_train
```

Kỳ vọng in ra từng dòng grid-search, kết thúc bằng dòng dạng:

```
Polyp sáng hơn nền ở 57/60 ảnh -> otsu_invert=False
...
Best: fg_ratio=0.3 energy_weight=0.6
Dice trên val (toàn bộ, 150 ảnh) = 0.4085
Đã ghi outputs/best_params.json
```

(Số liệu chính xác có thể lệch chút ít nếu dataset tải về khác thứ tự/phiên bản, nhưng xu hướng
`otsu_invert=False` và Dice quanh 0.40 phải nhất quán.)

```bash
# 2. Đánh giá trên test (dùng tham số vừa tune)
python -m scripts.run_batch test
```

Kỳ vọng: tạo `outputs/metrics.csv` (150 dòng + header) và in `report.md` ra màn hình với Dice
mean quanh 0.40, `% ảnh Dice >= 0.5` quanh 39%.

```bash
# 3. Xuất ảnh báo cáo cho 1 ảnh cụ thể
python -m scripts.export_report_images cju15ptjtppz40988odsm9azx
```

Kỳ vọng: thư mục `outputs/cju15ptjtppz40988odsm9azx/` xuất hiện với `phase_a/01_resized.png` ...
`montage_overview.png`. Mở `montage_overview.png` để xem nhanh cả pipeline trên 1 ảnh.

```bash
python -m pytest tests/test_reporting.py -v
```

Kỳ vọng: **3 passed** (`save_step` tạo file kể cả khi thư mục cha chưa tồn tại; xử lý đúng ảnh
grayscale với `cmap`; `make_montage` tạo file ghép nhiều ảnh).

## Lỗi thường gặp

1. **Chạy `run_batch.py test` trước khi tune** — vẫn chạy được (dùng `PipelineConfig()` mặc định,
   `otsu_invert=False`, `fg_ratio=0.4`, `energy_weight=0.3`) nhưng Dice sẽ thấp hơn kết quả đã
   tune — đừng nhầm đây là bug, chỉ là chưa tune.
2. **Chạy script không phải bằng `python -m scripts.xxx`** mà chạy trực tiếp
   `python scripts/tune_on_train.py` — import `from core import ...` sẽ lỗi
   `ModuleNotFoundError` vì Python không thêm thư mục gốc project vào `sys.path` khi chạy file
   trực tiếp theo cách đó; luôn dùng `-m` từ thư mục gốc.
3. **Quên `matplotlib.use("Agg")` khi tự viết lại `reporting.py`** — chạy trên máy có màn hình
   (Windows/Mac local) vẫn có thể hoạt động (đôi khi tự chọn backend không-GUI mặc định), nhưng
   sẽ crash khi deploy lên Streamlit Cloud (Bài 08), nơi không có display — luôn set trước mọi
   `import matplotlib.pyplot`.
4. **Nhầm lẫn giữa `train_sub` (60 ảnh) và `train_ids` (700 ảnh) khi tự sửa lại grid-search** —
   nếu vô tình grid-search trên toàn bộ `train_ids`, thời gian chạy tăng hơn 10 lần mà không cải
   thiện đáng kể chất lượng chọn tham số ở lưới thô 3×3.

## Kết nối sang bài tiếp theo

`outputs/best_params.json` và `outputs/metrics.csv` được `frontend/app.py` (Bài 07) đọc trực tiếp
để hiển thị tổng hợp; hàm `load_config()` trong `run_batch.py` cũng được `export_report_images.py`
tái sử dụng để đảm bảo mọi nơi trong project dùng chung một bộ tham số đã tune.
