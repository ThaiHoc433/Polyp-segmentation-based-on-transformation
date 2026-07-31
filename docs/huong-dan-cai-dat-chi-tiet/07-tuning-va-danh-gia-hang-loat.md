# 07 — Tuning tham số & Đánh giá hàng loạt

Đây là hai script tạo ra **toàn bộ deliverable đánh giá thật trên dataset**: bộ tham số tốt nhất, và
các file `metrics.csv` / `report.md` / `predictions/` / `failure_cases/`.

## Phần 1 — `scripts/tune_on_train.py`: Hyperparameter Search

### Tại sao cần bước này

Xử lý ảnh cổ điển không có gradient descent, nhưng vẫn có các hằng số chọn tay (α, Otsu bias,
fg_ratio...). Grid-search các hằng số này trên `train` rồi kiểm chứng trên `val` chính là phiên bản
"chọn mô hình" (model selection) tương đương trong thế giới cổ điển.

### Test trước (TDD)

**Tại sao giả lập (`monkeypatch`) toàn bộ `pipeline.run_pipeline` thay vì chạy thật:** grid đầy đủ
(27 tổ hợp × 200 ảnh train, cộng thêm một lượt trên toàn bộ ~150 ảnh val) vốn dĩ được thiết kế để mất
vài phút khi chạy **thật** — không nên chạy full mỗi lần gọi `pytest`. Test này chỉ kiểm tra phần
"đấu nối": `mean_dice_for_params` có gọi đúng pipeline một lần cho mỗi id và tính trung bình đúng hay
không — đây là phần thật sự có thể có bug. Kết quả số liệu thật thì phải chạy script thật để xem, một
unit test không nên khẳng định trước con số đó.

Tạo file `tests/test_tune_on_train.py`:
```python
from scripts import tune_on_train


def test_sample_train_subset_deterministic():
    ids = [f"id_{i}" for i in range(500)]
    subset_a = tune_on_train.sample_train_subset(ids, n=50, seed=1)
    subset_b = tune_on_train.sample_train_subset(ids, n=50, seed=1)
    assert subset_a == subset_b
    assert len(subset_a) == 50
    assert len(set(subset_a)) == 50


def test_iter_param_combos_covers_full_grid():
    combos = list(tune_on_train.iter_param_combos())
    expected_count = 1
    for values in tune_on_train.PARAM_GRID.values():
        expected_count *= len(values)
    assert len(combos) == expected_count


def test_mean_dice_for_params_uses_pipeline(monkeypatch):
    calls = []

    def fake_run_pipeline(img, mask_gt=None, params=None):
        calls.append(params)
        return {"metrics": {"dice": 0.5}}

    monkeypatch.setattr(tune_on_train.pipeline, "run_pipeline", fake_run_pipeline)
    monkeypatch.setattr(tune_on_train.io_utils, "load_image", lambda image_id: "fake_img")
    monkeypatch.setattr(tune_on_train.io_utils, "load_mask", lambda image_id: "fake_mask")

    score = tune_on_train.mean_dice_for_params(["a", "b", "c"], {"alpha": 0.7})

    assert score == 0.5
    assert len(calls) == 3
```

### Implementation

Tạo file `scripts/tune_on_train.py`:
```python
import itertools
import json
import random

import numpy as np

from src import config, io_utils, pipeline

PARAM_GRID = {
    "alpha": [0.5, 0.7, 0.9],
    "otsu_bias": [-10, 0, 10],
    "fg_ratio": [0.3, 0.4, 0.5],
}

TOP_K_CANDIDATES = 5
TRAIN_SUBSAMPLE_SIZE = 200


def load_split():
    with open(config.SPLITS_PATH) as f:
        return json.load(f)


def sample_train_subset(train_ids, n=200, seed=42):
    ids = train_ids[:]
    random.Random(seed).shuffle(ids)
    return ids[:n]


def iter_param_combos():
    keys = list(PARAM_GRID.keys())
    for values in itertools.product(*(PARAM_GRID[k] for k in keys)):
        params = dict(config.DEFAULT_PARAMS)
        params.update(dict(zip(keys, values)))
        yield params


def mean_dice_for_params(ids, params):
    dices = []
    for image_id in ids:
        img = io_utils.load_image(image_id)
        mask = io_utils.load_mask(image_id)
        result = pipeline.run_pipeline(img, mask_gt=mask, params=params)
        dices.append(result["metrics"]["dice"])
    return float(np.mean(dices)) if dices else 0.0


def main():
    splits = load_split()
    tune_ids = sample_train_subset(splits["train"], n=TRAIN_SUBSAMPLE_SIZE)
    val_ids = splits["val"]

    # Coarse pass: rank every candidate cheaply on the train subsample.
    coarse_results = [(mean_dice_for_params(tune_ids, params), params) for params in iter_param_combos()]
    coarse_results.sort(key=lambda item: item[0], reverse=True)
    top_candidates = coarse_results[:TOP_K_CANDIDATES]

    # Fine pass: re-score only the top candidates on the FULL val split, pick the winner by that.
    best_params, best_val_score = None, -1.0
    for _, params in top_candidates:
        val_score = mean_dice_for_params(val_ids, params)
        if val_score > best_val_score:
            best_val_score, best_params = val_score, params

    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.BEST_PARAMS_PATH, "w") as f:
        json.dump(best_params, f, indent=2)

    print(f"best_params={best_params} val_dice={best_val_score:.4f}")


if __name__ == "__main__":
    main()
```

### Tại sao "thô rồi tinh" (coarse-to-fine) thay vì chấm điểm mọi ứng viên trực tiếp trên val

Grid có 27 tổ hợp. Chấm cả 27 trên toàn bộ ~150 ảnh val sẽ là 4.050 lượt chạy pipeline. Thay vào đó,
ta xếp hạng rẻ cả 27 trên một subsample 200 ảnh train trước, rồi chỉ chấm lại 5 ứng viên tốt nhất trên
val — tổng cộng 200×27 + 150×5 = 6.150 lượt chạy, nhưng quan trọng là phần **đắt đỏ** (chấm trên val
đầy đủ) chỉ chạy 5 lần thay vì 27 lần. Quyết định cuối cùng vẫn dựa trên val (không phải subsample
train) để tránh chọn phải một tổ hợp chỉ tốt vì hợp với 200 ảnh mẫu ngẫu nhiên đó.

### Chạy test rồi chạy thật

```powershell
python -m pytest tests/test_tune_on_train.py -v
# 3 passed

python -m scripts.tune_on_train
```

Lệnh chạy thật mất vài phút vì chạy pipeline cổ điển hàng nghìn lần trên toàn bộ dataset.

**Kết quả thực tế đo được trên dataset Kvasir-SEG (1000 ảnh, seed=42):**

```
best_params={'alpha': 0.7, 'otsu_bias': -10, 'morph_open_ksize': 2, 'morph_close_ksize': 3,
             'fg_ratio': 0.4, 'slic_n_segments': 150, 'slic_compactness': 10}
val_dice=0.4289
```

→ tham số thắng cuộc: `otsu_bias=-10` (hạ ngưỡng Otsu xuống một chút giúp bắt được nhiều polyp mờ
hơn), các tham số còn lại giữ nguyên mặc định. Mean Dice trên val ≈ 0.43 — mức hợp lý cho một pipeline
cổ điển (không deep learning) trên bài toán polyp segmentation vốn nổi tiếng khó vì biên polyp mờ và
không đồng nhất về màu/texture.

Commit:
```powershell
git add scripts/tune_on_train.py tests/test_tune_on_train.py
git commit -m "feat: add coarse-to-fine hyperparameter search on train/val"
```

## Phần 2 — `scripts/run_batch.py`: Đánh giá hàng loạt & Báo cáo

### Test trước (TDD)

Tạo file `tests/test_run_batch.py`:
```python
import json

import numpy as np

from scripts import run_batch


def test_build_overlay_colors():
    gt = np.zeros((4, 4), dtype=np.uint8)
    gt[0, 0] = 255  # will be TP
    gt[1, 1] = 255  # will be FN
    pred = np.zeros((4, 4), dtype=np.uint8)
    pred[0, 0] = 255  # TP
    pred[2, 2] = 255  # FP

    overlay = run_batch._build_overlay({"gt_mask": gt, "final_mask": pred})

    assert tuple(overlay[0, 0]) == (0, 255, 0)  # TP -> green
    assert tuple(overlay[2, 2]) == (0, 0, 255)  # FP -> red
    assert tuple(overlay[1, 1]) == (255, 0, 0)  # FN -> blue


def test_run_split_writes_outputs(tmp_path, monkeypatch):
    fake_splits = {"test": ["a", "b", "c"]}
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(json.dumps(fake_splits))
    monkeypatch.setattr(run_batch.config, "SPLITS_PATH", splits_path)
    monkeypatch.setattr(run_batch.config, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(run_batch.config, "load_params", lambda: {})

    fake_mask = np.zeros((256, 256), dtype=np.uint8)
    fake_mask[100:150, 100:150] = 255

    def fake_run_pipeline(img, mask_gt=None, params=None):
        pred_mask = np.zeros((256, 256), dtype=np.uint8)
        pred_mask[100:150, 100:150] = 255
        metrics = {"dice": 1.0, "iou": 1.0, "precision": 1.0, "recall": 1.0, "case": "good"}
        return {"final_mask": pred_mask, "gt_mask": mask_gt, "metrics": metrics}

    monkeypatch.setattr(run_batch.io_utils, "load_image", lambda image_id: np.zeros((256, 256, 3), np.uint8))
    monkeypatch.setattr(run_batch.io_utils, "load_mask", lambda image_id: fake_mask)
    monkeypatch.setattr(run_batch.pipeline, "run_pipeline", fake_run_pipeline)

    rows = run_batch.run_split("test")

    assert len(rows) == 3
    outputs_dir = tmp_path / "outputs"
    assert (outputs_dir / "metrics.csv").exists()
    assert (outputs_dir / "report.md").exists()
    assert (outputs_dir / "predictions" / "a.png").exists()
```

`tmp_path` chuyển hướng `config.OUTPUTS_DIR` để test không bao giờ đụng vào thư mục `outputs/` thật.

### Implementation

Tạo file `scripts/run_batch.py`:
```python
import csv
import json
import shutil
import sys

import cv2
import numpy as np

from src import config, io_utils, pipeline

FAILURE_CASES_PER_CATEGORY = 5


def _build_overlay(result):
    gt, pred = result["gt_mask"], result["final_mask"]
    overlay = np.zeros((*pred.shape, 3), dtype=np.uint8)
    overlay[(gt > 0) & (pred > 0)] = (0, 255, 0)   # TP: green
    overlay[(gt == 0) & (pred > 0)] = (0, 0, 255)  # FP: red
    overlay[(gt > 0) & (pred == 0)] = (255, 0, 0)  # FN: blue
    return overlay


def _write_report(rows, split_name, report_path):
    def stats(values):
        arr = np.array(values)
        return arr.mean(), np.median(arr), arr.std()

    lines = [f"# Báo cáo đánh giá — split: {split_name}", "", f"Số ảnh: {len(rows)}", "",
             "| Metric | Mean | Median | Std |", "|---|---|---|---|"]
    for label, key in (("Dice", "dice"), ("IoU", "iou"), ("Precision", "precision"), ("Recall", "recall")):
        mean, median, std = stats([r[key] for r in rows])
        lines.append(f"| {label} | {mean:.4f} | {median:.4f} | {std:.4f} |")
    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_split(split_name):
    with open(config.SPLITS_PATH) as f:
        splits = json.load(f)
    ids = splits[split_name]
    params = config.load_params()

    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    predictions_dir = config.OUTPUTS_DIR / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    failure_dir = config.OUTPUTS_DIR / "failure_cases"
    if failure_dir.exists():
        shutil.rmtree(failure_dir)
    failure_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    case_buckets = {}
    for image_id in ids:
        img = io_utils.load_image(image_id)
        mask_gt = io_utils.load_mask(image_id)
        result = pipeline.run_pipeline(img, mask_gt=mask_gt, params=params)
        metrics = result["metrics"]

        cv2.imwrite(str(predictions_dir / f"{image_id}.png"), result["final_mask"])
        rows.append({"image_id": image_id, **metrics})
        case_buckets.setdefault(metrics["case"], []).append((metrics["dice"], image_id, result))

    with open(config.OUTPUTS_DIR / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "dice", "iou", "precision", "recall", "case"])
        writer.writeheader()
        writer.writerows(rows)

    for case_name, entries in case_buckets.items():
        if case_name == "good":
            continue
        entries.sort(key=lambda item: item[0])
        for _, image_id, result in entries[:FAILURE_CASES_PER_CATEGORY]:
            cv2.imwrite(str(failure_dir / f"{case_name}_{image_id}.png"), _build_overlay(result))

    _write_report(rows, split_name, config.OUTPUTS_DIR / "report.md")
    return rows


if __name__ == "__main__":
    split_arg = sys.argv[1] if len(sys.argv) > 1 else "test"
    run_split(split_arg)
```

**Hai chi tiết đáng chú ý:**
- Mỗi nhóm lỗi được sắp xếp Dice **tăng dần** trước khi lấy 5 ảnh đầu — nghĩa là ta giữ lại các ca
  **tệ nhất** trong mỗi nhóm, vì đó là minh hoạ rõ ràng nhất cho từng loại lỗi khi viết báo cáo.
- `failure_cases/` bị xoá sạch (`shutil.rmtree`) trước mỗi lần chạy — chạy lại sau khi tune tham số
  mới sẽ không để lẫn overlay cũ (đã lỗi thời) với overlay mới.

### Chạy test rồi chạy thật trên test split

```powershell
python -m pytest tests/test_run_batch.py -v
# 2 passed

python -m scripts.run_batch test
```

**Kết quả thực tế trên 150 ảnh test split (dùng tham số đã tune ở Phần 1):**

`outputs/report.md`:
```
# Báo cáo đánh giá — split: test

Số ảnh: 150

| Metric | Mean | Median | Std |
|---|---|---|---|
| Dice | 0.4140 | 0.4040 | 0.2586 |
| IoU | 0.2963 | 0.2532 | 0.2190 |
| Precision | 0.3836 | 0.2848 | 0.3173 |
| Recall | 0.6504 | 0.7268 | 0.3035 |
```

Nhận xét: **Recall (0.65) cao hơn Precision (0.38) khá nhiều** — pipeline có xu hướng "bắt rộng"
(over-segment) hơn là bỏ sót, hợp lý với một pipeline dựa trên ngưỡng cường độ + texture (không có
ngữ nghĩa hình dạng polyp). `outputs/predictions/` chứa 150 mask dự đoán; `outputs/failure_cases/`
chứa đúng 20 ảnh (5 ảnh × 4 nhóm lỗi), không lẫn ảnh nào thuộc nhóm `good`.

Commit:
```powershell
git add scripts/run_batch.py tests/test_run_batch.py
git commit -m "feat: add batch evaluation script with failure-case export"
```

Tiếp theo: `08-app-streamlit.md`.
