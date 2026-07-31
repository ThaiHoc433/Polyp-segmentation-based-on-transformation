# 07 — Tune tham số & Batch Evaluation

## Mục tiêu

Viết `core/reporting.py` (tiện ích lưu ảnh dùng chung) và 3 script: `scripts/tune_on_train.py` (đo
đặc tính dữ liệu + grid-search tham số), `scripts/run_batch.py` (đánh giá hàng loạt trên một
split, ghi `metrics.csv`/`report.md`), `scripts/export_report_images.py` (xuất ảnh từng bước cho 1
ảnh cụ thể, dùng cho báo cáo). Đây là chương đầu tiên dùng `data/splits.json` (chương 02) và toàn
bộ `run_pipeline` (chương 03–06) cùng lúc.

## Vấn đề cần giải quyết

`PipelineConfig` có các tham số không thể biết giá trị tốt trước khi thấy dữ liệu thật: polarity
Otsu (`otsu_invert`), `watershed_fg_ratio`, `slic_energy_weight`. Đoán bừa các giá trị này (hoặc
copy nguyên từ tài liệu viết cho dataset khác) có thể sai lệch hoàn toàn — nếu đoán sai polarity
Otsu, pipeline sẽ tách "nền" thay vì "polyp" một cách nhất quán trên toàn bộ ảnh, Dice gần như
bằng 0 ở mọi ảnh. Cần **đo thực nghiệm** trên chính dataset đang dùng, theo đúng kỷ luật
train/val/test (chương 02).

## Ý tưởng thuật toán

### 1. Đo polarity Otsu thực nghiệm (`detect_otsu_polarity`)

Câu hỏi: "polyp sáng hơn hay tối hơn nền, trung bình?" — lấy mẫu ngẫu nhiên 60 ảnh từ **train**
(không phải test), dùng chính ground-truth mask để tách pixel polyp/nền, so trung bình cường độ
xám giữa hai nhóm, **bỏ phiếu đa số** qua 60 ảnh:

```
với mỗi ảnh mẫu:
    nếu mean(gray[polyp]) > mean(gray[nền]): phiếu "sáng hơn"
otsu_invert = (tỉ lệ phiếu "sáng hơn" < 50%)
```

Kết quả đo thật: "Polyp sáng hơn nền ở 57/60 ảnh mẫu → dùng THRESH_BINARY (không invert)" — con số
57/60 là output thật của hàm này, không phải giả định. **Vì sao dùng vote đa số qua nhiều ảnh thay
vì quy tắc lý thuyết cố định:** đặc tính "polyp sáng hơn hay tối hơn nền" phụ thuộc thiết bị nội
soi, ánh sáng, loại polyp — không có câu trả lời đúng phổ quát.

### 2. Grid-search trên subsample train, chọn theo Dice val

```
otsu_invert = detect_otsu_polarity(train_ids)          # cố định trước, không nằm trong lưới
train_sub = sample 60 ảnh ngẫu nhiên từ train           # subsample để grid-search nhanh
với mỗi (fg_ratio, energy_weight) trong lưới {0.3,0.4,0.5} × {0.0,0.3,0.6}:
    chạy run_pipeline trên train_sub, tính Dice trung bình
chọn (fg_ratio, energy_weight) có Dice(train_sub) cao nhất
đo lại Dice trên TOÀN BỘ val (150 ảnh) với tham số đã chọn → val_dice để báo cáo
ghi ra outputs/best_params.json
```

**Vì sao grid-search trên *subsample* train (60 ảnh) chứ không phải toàn bộ 700 ảnh:**
`run_pipeline` không nhanh (nhiều bước OpenCV + SLIC + Watershed); 9 tổ hợp × 700 ảnh tốn thời
gian không cần thiết cho lưới chỉ 3×3 điểm. **Vì sao đo lại trên *toàn bộ* val sau khi chọn xong
tham số:** subsample 60 ảnh dùng để *chọn*, nhưng con số `val_dice` báo cáo phải đo trên tập đầy
đủ để đáng tin cậy hơn — vẫn không phải con số cuối cùng công bố (đó là việc của `run_batch.py`
trên test).

**Giới hạn cố hữu:** grid-search 3×3=9 tổ hợp là **rất thô** — không đảm bảo tối ưu toàn cục.
Không tune đồng thời tham số Phase A (`clahe_clip`, `specular_thresh`) — chỉ tune 2 tham số ảnh
hưởng trực tiếp nhất đến ranh giới foreground/background ở Phase B.

### 3. Batch evaluation trên test (`run_batch.py`)

CLI nhận 1 tham số dòng lệnh (`train`/`val`/`test`, mặc định `test`), tải `best_params.json` nếu
có (nếu chưa tune, dùng `PipelineConfig()` mặc định), chạy `run_pipeline` + `compute_metrics` +
`classify_failure` cho mỗi ảnh, ghi `outputs/metrics.csv` và `outputs/report.md`.

**Đây là bước duy nhất chạy trên `test` split** — con số trong `report.md` là con số công bố cuối
cùng (Dice 0.4003, IoU 0.2900, Precision 0.3840, Recall 0.6026 trên máy đã đo), vì `test` chưa
từng được nhìn thấy trong bước tune tham số ở trên.

### 4. Xuất ảnh báo cáo từng bước (`export_report_images.py` + `core/reporting.py`)

`core/reporting.py` cung cấp 2 hàm dùng chung cho cả script CLI **và** notebook nghiên cứu (tránh
viết trùng logic lưu ảnh ở 2 nơi):
- `save_step(img, path, title, cmap=None)` — lưu 1 ảnh kèm tiêu đề, tự BGR→RGB nếu ảnh màu.
- `make_montage(images_titles, path, cmaps=None)` — ghép nhiều ảnh thành 1 hàng ngang có tiêu đề
  riêng, dùng trực tiếp trong báo cáo/slide.

`export_report_images.py` chạy full pipeline cho **1 ảnh cụ thể**, gọi lại `load_config()` từ
`run_batch.py` (dùng `best_params.json` nếu đã tune) để nhất quán tham số với báo cáo tổng hợp, rồi
lưu ảnh từng bước của cả 4 phase cộng các ảnh montage tổng quan.

## Implementation — `core/reporting.py`

```python
# core/reporting.py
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
không cần màn hình vì script này sẽ chạy trên môi trường không có display (CI, Streamlit Cloud —
chương 09); để mặc định, matplotlib có thể chọn backend GUI và crash khi không tìm thấy display.

Test trước (`tests/test_reporting.py`):
```python
import numpy as np

from core.reporting import save_step, make_montage


def test_save_step_creates_file(tmp_path):
    img = np.zeros((50, 50, 3), dtype=np.uint8)
    out_path = tmp_path / "sub" / "step.png"
    save_step(img, out_path, "Test step")
    assert out_path.exists()


def test_save_step_handles_grayscale_cmap(tmp_path):
    img = np.random.randint(0, 255, (50, 50), dtype=np.uint8)
    out_path = tmp_path / "gray.png"
    save_step(img, out_path, "Gray", cmap="gray")
    assert out_path.exists()


def test_make_montage_creates_file(tmp_path):
    img1 = np.zeros((50, 50, 3), dtype=np.uint8)
    img2 = np.full((50, 50), 128, dtype=np.uint8)
    out_path = tmp_path / "montage.png"
    make_montage([(img1, "A"), (img2, "B")], out_path, cmaps=[None, "gray"])
    assert out_path.exists()
```

```powershell
python -m pytest tests/test_reporting.py -v
# 3 passed

git add core/reporting.py tests/test_reporting.py
git commit -m "feat: add shared report-image saving helpers"
```

## Implementation — `scripts/tune_on_train.py`

```python
# scripts/tune_on_train.py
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

Yêu cầu `raw/kvasir-seg/` đầy đủ (chương 00) và `data/splits.json` (chương 02) đã có:

```powershell
# mất vài phút — chạy pipeline ~9 × 60 ảnh + 150 ảnh val
python -m scripts.tune_on_train
```

Kỳ vọng kết thúc bằng dòng dạng:
```
Polyp sáng hơn nền ở 57/60 ảnh -> otsu_invert=False
...
Best: fg_ratio=0.3 energy_weight=0.6
Dice trên val (toàn bộ, 150 ảnh) = 0.4085
```

(Số liệu chính xác có thể lệch chút ít tuỳ thứ tự/phiên bản dataset tải về, nhưng xu hướng
`otsu_invert=False` và Dice quanh 0.40 phải nhất quán.)

Commit:
```powershell
git add scripts/tune_on_train.py
git commit -m "feat: add parameter tuning script (otsu polarity + grid-search)"
```

## Implementation — `scripts/run_batch.py`

```python
# scripts/run_batch.py
import json
import sys
from pathlib import Path

import cv2
import pandas as pd

from core import classify_failure, compute_metrics, prepare_gt, run_pipeline, summarize
from core.config import PipelineConfig
from core.phase_d import Metrics

IMAGES_DIR = Path("raw/kvasir-seg/images")
MASKS_DIR = Path("raw/kvasir-seg/masks")
SPLITS_PATH = Path("data/splits.json")
BEST_PARAMS_PATH = Path("outputs/best_params.json")
OUT_DIR = Path("outputs")


def load_config() -> PipelineConfig:
    if BEST_PARAMS_PATH.exists():
        params = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))
        return PipelineConfig(
            otsu_invert=params["otsu_invert"],
            watershed_fg_ratio=params["watershed_fg_ratio"],
            slic_energy_weight=params["slic_energy_weight"],
        )
    return PipelineConfig()


def main():
    split_name = sys.argv[1] if len(sys.argv) > 1 else "test"
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    ids = splits[split_name]
    cfg = load_config()

    rows = []
    for image_id in ids:
        img = cv2.imread(str(IMAGES_DIR / f"{image_id}.jpg"))
        gt_raw = cv2.imread(str(MASKS_DIR / f"{image_id}.jpg"), cv2.IMREAD_GRAYSCALE)
        if img is None or gt_raw is None:
            continue
        result = run_pipeline(img, cfg)
        gt = prepare_gt(gt_raw, cfg.resize_to)
        m = compute_metrics(result.final_mask, gt)
        rows.append({"id": image_id, **m.to_dict(), "failure_class": classify_failure(m)})

    df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "metrics.csv", index=False)

    metrics_list = [
        Metrics(row["dice"], row["iou"], row["precision"], row["recall"], row["specificity"])
        for row in rows
    ]
    stats = summarize(metrics_list)

    report_lines = [
        f"# Báo cáo đánh giá — split: {split_name}",
        "",
        f"Số ảnh: {stats.get('n', 0)}",
        "",
        "| Metric | Mean | Median | Std |",
        "|---|---|---|---|",
        f"| Dice | {stats.get('dice_mean', 0):.4f} | {stats.get('dice_median', 0):.4f} | {stats.get('dice_std', 0):.4f} |",
        f"| IoU | {stats.get('iou_mean', 0):.4f} | - | - |",
        f"| Precision | {stats.get('precision_mean', 0):.4f} | - | - |",
        f"| Recall | {stats.get('recall_mean', 0):.4f} | - | - |",
        "",
        f"% ảnh Dice >= 0.5: {stats.get('pct_dice_above_50', 0):.1f}%",
        f"% ảnh Dice < 0.10 (fail nặng): {stats.get('pct_fail_below_10', 0):.1f}%",
    ]
    (OUT_DIR / "report.md").write_text("\n".join(report_lines), encoding="utf-8")
    print("\n".join(report_lines))


if __name__ == "__main__":
    main()
```

```powershell
python -m scripts.run_batch test
```

Kỳ vọng tạo `outputs/metrics.csv` (150 dòng + header) và in `report.md` với Dice mean quanh 0.40,
`% ảnh Dice >= 0.5` quanh 39%.

Commit:
```powershell
git add scripts/run_batch.py
git commit -m "feat: add batch evaluation script producing metrics.csv and report.md"
```

## Implementation — `scripts/export_report_images.py`

```python
# scripts/export_report_images.py
import sys
from pathlib import Path

import cv2
import numpy as np

from core import classify_failure, compute_metrics, prepare_gt, run_pipeline
from core.reporting import make_montage, save_step
from scripts.run_batch import load_config

IMAGES_DIR = Path("raw/kvasir-seg/images")
MASKS_DIR = Path("raw/kvasir-seg/masks")
OUT_DIR = Path("outputs")


def _resolve_image_path(arg: str) -> Path:
    p = Path(arg)
    if p.exists():
        return p
    candidate = IMAGES_DIR / f"{arg}.jpg"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Không tìm thấy ảnh: {arg}")


def main():
    if len(sys.argv) < 2:
        print("Dùng: python -m scripts.export_report_images <image_id hoặc path> [--gt <path>]")
        sys.exit(1)

    image_arg = sys.argv[1]
    gt_arg = sys.argv[sys.argv.index("--gt") + 1] if "--gt" in sys.argv else None

    image_path = _resolve_image_path(image_arg)
    image_id = image_path.stem
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Không đọc được ảnh: {image_path}")

    gt_path = Path(gt_arg) if gt_arg else MASKS_DIR / f"{image_id}.jpg"
    gt_raw = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE) if gt_path.exists() else None

    cfg = load_config()
    result = run_pipeline(img, cfg)
    a, c, b = result.phase_a, result.phase_c, result.phase_b

    out_dir = OUT_DIR / image_id
    a_dir, c_dir, b_dir, d_dir = (out_dir / p for p in ("phase_a", "phase_c", "phase_b", "phase_d"))

    save_step(a.resized, a_dir / "01_resized.png", "1. Resized 256x256")
    save_step(a.specular_mask, a_dir / "02_specular_mask.png",
              f"2. Specular mask ({a.specular_ratio * 100:.1f}%)", cmap="gray")
    save_step(a.despeckled, a_dir / "03_despeckled.png", "3. Specular removed")
    save_step(a.denoised, a_dir / "04_bilateral.png", "4. Bilateral filter")
    save_step(a.color, a_dir / "05_clahe.png", "5. CLAHE (kênh L)")
    save_step(a.roi, a_dir / "06_roi.png", f"6. ROI mask ({a.roi_coverage * 100:.1f}%)", cmap="gray")

    save_step(c.fft_magnitude, c_dir / "01_fft_magnitude.png", "1. FFT magnitude (log)", cmap="viridis")
    save_step(c.denoised, c_dir / "02_wavelet_denoised.png", "2. Wavelet denoised", cmap="gray")
    save_step(c.energy_map, c_dir / "03_energy_map.png", "3. Energy map", cmap="hot")

    save_step(b.otsu_mask, b_dir / "01_otsu.png", f"1. Otsu (thr={b.otsu_threshold:.0f})", cmap="gray")
    save_step(b.morph_mask, b_dir / "02_morphology.png", "2. Morphology open+close", cmap="gray")
    save_step(b.largest_mask, b_dir / "03_largest_cc.png", "3. Largest component", cmap="gray")
    save_step(b.filled_mask, b_dir / "04_filled_holes.png", "4. Fill holes", cmap="gray")
    save_step(b.watershed_mask, b_dir / "05_watershed.png", "5. Watershed", cmap="gray")
    save_step(b.final_mask, b_dir / "06_final_slic.png", f"6. SLIC vote ({b.n_objects} vùng)", cmap="gray")

    overlay = a.color.copy()
    cv2.drawContours(overlay, b.contours, -1, (0, 255, 0), 2)
    save_step(overlay, b_dir / "07_contour_overlay.png", "7. Contour overlay")

    make_montage(
        [(a.resized, "Resized"), (a.despeckled, "Despeckled"), (a.denoised, "Bilateral"),
         (a.color, "CLAHE"), (a.roi, "ROI")],
        out_dir / "montage_phase_a.png", cmaps=[None, None, None, None, "gray"],
    )
    make_montage(
        [(c.fft_magnitude, "FFT"), (c.denoised, "Wavelet denoised"), (c.energy_map, "Energy map")],
        out_dir / "montage_phase_c.png", cmaps=["viridis", "gray", "hot"],
    )
    make_montage(
        [(b.otsu_mask, "Otsu"), (b.morph_mask, "Morphology"), (b.largest_mask, "Largest CC"),
         (b.filled_mask, "Fill holes"), (b.watershed_mask, "Watershed"), (b.final_mask, "SLIC final")],
        out_dir / "montage_phase_b.png", cmaps=["gray"] * 6,
    )

    if gt_raw is not None:
        gt = prepare_gt(gt_raw, cfg.resize_to)
        m = compute_metrics(b.final_mask, gt)
        label = classify_failure(m)

        diff = np.zeros((*b.final_mask.shape, 3), dtype=np.uint8)
        pred_bool, gt_bool = b.final_mask > 0, gt > 0
        diff[pred_bool & gt_bool] = (0, 255, 0)
        diff[pred_bool & ~gt_bool] = (0, 0, 255)
        diff[~pred_bool & gt_bool] = (255, 0, 0)
        save_step(diff, d_dir / "overlay_tp_fp_fn.png",
                  f"TP=xanh la FP=do FN=xanh duong | Dice={m.dice:.3f} ({label})")

        print(f"Dice={m.dice:.4f} IoU={m.iou:.4f} Precision={m.precision:.4f} Recall={m.recall:.4f}")
        print(f"Phân loại: {label}")

    make_montage(
        [(a.resized, "Input"), (a.color, "Phase A"), (c.energy_map, "Phase C energy"),
         (b.final_mask, "Phase B mask"), (overlay, "Contour")],
        out_dir / "montage_overview.png", cmaps=[None, None, "hot", "gray", None],
    )

    print(f"Đã lưu ảnh báo cáo vào {out_dir}")


if __name__ == "__main__":
    main()
```

```powershell
python -m scripts.export_report_images cju15ptjtppz40988odsm9azx
```

Kỳ vọng: thư mục `outputs/cju15ptjtppz40988odsm9azx/` xuất hiện với `phase_a/01_resized.png` ...
`montage_overview.png`. Mở `montage_overview.png` để xem nhanh cả pipeline trên 1 ảnh.

Commit:
```powershell
git add scripts/export_report_images.py
git commit -m "feat: add report-image export script for single-image walkthroughs"
```

## Lỗi thường gặp

1. **Chạy `run_batch.py test` trước khi tune** — vẫn chạy được (dùng `PipelineConfig()` mặc định)
   nhưng Dice thấp hơn kết quả đã tune — không phải bug, chỉ là chưa tune.
2. **Chạy script không bằng `python -m scripts.xxx`** mà chạy trực tiếp `python scripts/xxx.py` —
   `from core import ...` lỗi `ModuleNotFoundError` vì Python không thêm thư mục gốc project vào
   `sys.path` khi chạy file trực tiếp; luôn dùng `-m` từ thư mục gốc.
3. **Quên `matplotlib.use("Agg")` khi tự viết lại `reporting.py`** — chạy được trên máy có màn
   hình nhưng crash khi deploy lên Streamlit Cloud (chương 09).
4. **Nhầm lẫn `train_sub` (60 ảnh) và `train_ids` (700 ảnh)** khi tự sửa grid-search — grid-search
   trên toàn bộ `train_ids` tăng thời gian chạy hơn 10 lần mà không cải thiện đáng kể ở lưới thô
   3×3.

## Kết nối sang chương tiếp theo

`outputs/best_params.json` và `outputs/metrics.csv` được `frontend/app.py` (chương 08) đọc trực
tiếp để hiển thị tổng hợp; `load_config()` cũng được `export_report_images.py` tái sử dụng để đảm
bảo mọi nơi trong project dùng chung một bộ tham số đã tune.
