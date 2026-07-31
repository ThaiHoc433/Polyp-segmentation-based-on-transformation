# 06 — Phase D: Đánh giá & phân loại lỗi (`core/phase_d.py`) + nối pipeline

## Mục tiêu

Viết `core/phase_d.py`: tính các chỉ số đánh giá segmentation chuẩn (Dice, IoU, Precision, Recall,
Specificity), xây cây quyết định tự động **phân loại kiểu lỗi** cho từng ảnh — biến một con số
Dice đơn lẻ thành một chẩn đoán có thể hành động được. Sau đó viết `core/__init__.py::run_pipeline`
để nối A → C → B thành một lệnh gọi duy nhất.

## Vấn đề cần giải quyết

Một con số Dice duy nhất không nói cho bạn biết **pipeline sai theo kiểu gì**: bỏ sót phần lớn
polyp (under-segmentation), lấy nhầm quá nhiều vùng không phải polyp (over-segmentation), hoàn
toàn không tìm thấy gì (miss), hay chỉ biên hơi lệch? Khi đánh giá hàng trăm ảnh (chương 07 chạy
150 ảnh test), cần **tự động phân loại lỗi theo nhóm** để biết nên cải thiện bước nào (Otsu?
Watershed? SLIC?) thay vì chỉ nhìn một con số trung bình.

## Ý tưởng thuật toán

### Công thức các chỉ số

```
TP = |pred ∩ gt|          FP = |pred ∩ ¬gt|
FN = |¬pred ∩ gt|         TN = |¬pred ∩ ¬gt|

Dice        = 2·TP / (2·TP + FP + FN)
IoU         = TP / (TP + FP + FN)
Precision   = TP / (TP + FP)
Recall      = TP / (TP + FN)
Specificity = TN / (TN + FP)
```

**Precision thấp hơn Recall** (đo được thật trên dataset: Precision=0.384, Recall=0.6026) nghĩa
là: pipeline tìm được phần lớn polyp thật (Recall khá) nhưng đồng thời gắn nhãn polyp cho khá
nhiều vùng không phải polyp (Precision thấp) → xu hướng **over-segment**, đúng giới hạn của Otsu
toàn cục đã nêu ở chương 05.

### Cây phân loại lỗi (`classify_failure`)

```
nếu Dice < 0.05                          → "Miss hoàn toàn"
nếu Recall < 0.5 và Precision >= 0.5     → "Under-segmentation"
nếu Precision < 0.5 và Recall >= 0.5     → "Over-segmentation"
nếu Dice < 0.5 (không rơi vào 3 nhánh trên) → "Biên mờ / contrast thấp"
ngược lại                                → "OK"
```

Thứ tự kiểm tra có chủ đích: "Miss hoàn toàn" trước (trường hợp cực đoan nhất) để không lọt xuống
nhánh dưới; hai nhánh Under/Over loại trừ lẫn nhau vì điều kiện đối xứng. Ảnh vừa có Precision vừa
Recall đều thấp (<0.5) được gán "Under-segmentation" do thứ tự if/elif — lựa chọn đơn giản hoá có
chủ đích.

**Giới hạn:** ngưỡng 0.05/0.5 là **cố định**, không tune theo dataset.

### Tổng hợp thống kê (`summarize`)

Mean/median/std cho từng chỉ số, cộng `pct_dice_above_50` và `pct_fail_below_10` — hai con số này
(39.3% và 20.7% trên tập test thật) mô tả hình dạng phân phối rõ hơn mean/median đơn thuần, vì
phân phối Dice của pipeline này không đối xứng (có cả nhóm ảnh dễ và nhóm polyp phẳng Dice gần 0).

## Test trước (TDD)

Tạo file `tests/test_phase_d.py`:
```python
import numpy as np

from core.phase_d import Metrics, compute_metrics, classify_failure, summarize


def test_compute_metrics_perfect_overlap():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:6, 2:6] = 255
    m = compute_metrics(mask, mask)
    assert m.dice == 1.0
    assert m.iou == 1.0
    assert m.precision == 1.0
    assert m.recall == 1.0


def test_compute_metrics_no_overlap():
    pred = np.zeros((10, 10), dtype=np.uint8)
    pred[0:3, 0:3] = 255
    gt = np.zeros((10, 10), dtype=np.uint8)
    gt[7:10, 7:10] = 255
    m = compute_metrics(pred, gt)
    assert m.dice == 0.0
    assert m.precision == 0.0
    assert m.recall == 0.0


def test_compute_metrics_known_values():
    pred = np.zeros((10, 10), dtype=np.uint8)
    pred[0:4, 0:4] = 255
    gt = np.zeros((10, 10), dtype=np.uint8)
    gt[0:2, 0:2] = 255
    m = compute_metrics(pred, gt)
    assert abs(m.recall - 1.0) < 1e-6
    assert abs(m.precision - 4 / 16) < 1e-6
    assert abs(m.dice - (2 * 4) / (16 + 4)) < 1e-6


def test_classify_failure_rules():
    assert classify_failure(Metrics(0.02, 0.01, 0.1, 0.1, 0.9)) == "Miss hoàn toàn"
    assert classify_failure(Metrics(0.4, 0.3, 0.8, 0.3, 0.9)) == "Under-segmentation"
    assert classify_failure(Metrics(0.4, 0.3, 0.3, 0.8, 0.9)) == "Over-segmentation"
    assert classify_failure(Metrics(0.3, 0.2, 0.55, 0.55, 0.9)) == "Biên mờ / contrast thấp"
    assert classify_failure(Metrics(0.9, 0.8, 0.9, 0.9, 0.99)) == "OK"


def test_summarize_stats():
    metrics_list = [
        Metrics(0.8, 0.6, 0.9, 0.8, 0.9),
        Metrics(0.4, 0.3, 0.4, 0.5, 0.8),
    ]
    stats = summarize(metrics_list)
    assert stats["n"] == 2
    assert abs(stats["dice_mean"] - 0.6) < 1e-6
    assert stats["pct_dice_above_50"] == 50.0
```

Test `test_compute_metrics_known_values` là ví dụ mẫu để tự kiểm chứng tay: `pred` là ô vuông 4×4
(16 pixel), `gt` là ô vuông 2×2 (4 pixel) nằm trọn trong `pred` → Recall = 1.0 (gt nằm hết trong
pred), Precision = 4/16 = 0.25, Dice = 2×4/(16+4) = 0.4.

## Implementation

Tạo file `core/phase_d.py`:
```python
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class Metrics:
    dice: float
    iou: float
    precision: float
    recall: float
    specificity: float

    def to_dict(self) -> dict:
        return asdict(self)


def compute_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> Metrics:
    pred = pred_mask > 0
    gt = gt_mask > 0

    tp = int(np.sum(pred & gt))
    fp = int(np.sum(pred & ~gt))
    fn = int(np.sum(~pred & gt))
    tn = int(np.sum(~pred & ~gt))

    dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    union = tp + fp + fn
    iou = tp / union if union > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return Metrics(dice=dice, iou=iou, precision=precision, recall=recall, specificity=specificity)


FAILURE_HINTS = {
    "OK": "Kết quả tốt, không có dấu hiệu lỗi rõ rệt.",
    "Over-segmentation": "Precision thấp — mask lẫn nhiều vùng không phải polyp (niêm mạc sáng, specular residue).",
    "Under-segmentation": "Recall thấp — pipeline bỏ sót phần lớn polyp thật, thường do độ tương phản polyp/nền thấp.",
    "Miss hoàn toàn": "Otsu không tách được polyp khỏi nền — thường do polyp phẳng, cùng tông màu niêm mạc. "
                      "Đây là giới hạn cố hữu của ngưỡng toàn cục.",
    "Biên mờ / contrast thấp": "Dice trung bình, Precision/Recall không quá thấp — biên polyp bị mờ khiến Otsu "
                               "phân mảnh trước khi lọc.",
}


def classify_failure(m: Metrics) -> str:
    if m.dice < 0.05:
        return "Miss hoàn toàn"
    if m.recall < 0.5 and m.precision >= 0.5:
        return "Under-segmentation"
    if m.precision < 0.5 and m.recall >= 0.5:
        return "Over-segmentation"
    if m.dice < 0.5:
        return "Biên mờ / contrast thấp"
    return "OK"


def summarize(metrics_list: list) -> dict:
    if not metrics_list:
        return {}
    dices = np.array([m.dice for m in metrics_list])
    ious = np.array([m.iou for m in metrics_list])
    precisions = np.array([m.precision for m in metrics_list])
    recalls = np.array([m.recall for m in metrics_list])
    return {
        "n": len(metrics_list),
        "dice_mean": float(dices.mean()),
        "dice_median": float(np.median(dices)),
        "dice_std": float(dices.std()),
        "iou_mean": float(ious.mean()),
        "precision_mean": float(precisions.mean()),
        "recall_mean": float(recalls.mean()),
        "pct_dice_above_50": float(np.mean(dices >= 0.5) * 100),
        "pct_fail_below_10": float(np.mean(dices < 0.10) * 100),
    }
```

## Chạy test rồi commit

```powershell
python -m pytest tests/test_phase_d.py -v
# 5 passed

git add core/phase_d.py tests/test_phase_d.py
git commit -m "feat: implement Phase D metrics and failure classification"
```

## Nối pipeline: `core/__init__.py`

Đây là 4 phase cuối cùng cần để có `run_pipeline()` hoàn chỉnh — nối A → C → B đúng thứ tự:

```python
# core/__init__.py
from dataclasses import dataclass

import cv2
import numpy as np

from core.config import PipelineConfig
from core.phase_a import PhaseAResult, run_phase_a
from core.phase_b import PhaseBResult, run_phase_b
from core.phase_c import PhaseCResult, run_phase_c
from core.phase_d import FAILURE_HINTS, Metrics, classify_failure, compute_metrics, summarize

__all__ = [
    "PipelineConfig", "PipelineResult", "run_pipeline", "prepare_gt",
    "PhaseAResult", "PhaseBResult", "PhaseCResult",
    "Metrics", "compute_metrics", "classify_failure", "summarize", "FAILURE_HINTS",
]


@dataclass
class PipelineResult:
    phase_a: PhaseAResult
    phase_c: PhaseCResult
    phase_b: PhaseBResult
    final_mask: np.ndarray


def run_pipeline(img_bgr: np.ndarray, cfg: PipelineConfig | None = None) -> PipelineResult:
    if cfg is None:
        cfg = PipelineConfig()
    phase_a = run_phase_a(img_bgr, cfg)
    phase_c = run_phase_c(phase_a.despeckled_gray_float, cfg)
    phase_b = run_phase_b(phase_a.color, phase_a.gray, phase_a.roi, phase_c.energy_map, cfg)
    return PipelineResult(phase_a=phase_a, phase_c=phase_c, phase_b=phase_b, final_mask=phase_b.final_mask)


def prepare_gt(gt_gray: np.ndarray, size: tuple[int, int] = (256, 256)) -> np.ndarray:
    resized = cv2.resize(gt_gray, size, interpolation=cv2.INTER_NEAREST)
    _, binary = cv2.threshold(resized, 127, 255, cv2.THRESH_BINARY)
    return binary
```

**Vì sao `prepare_gt` dùng `INTER_NEAREST`:** ground-truth là mask nhị phân {0,255}; nội suy song
tuyến (`INTER_LINEAR`, dùng cho ảnh màu) sẽ tạo ra giá trị trung gian ở biên (VD 127), phá vỡ tính
nhị phân — `INTER_NEAREST` giữ nguyên giá trị pixel gần nhất, không nội suy.

## Test smoke end-to-end

Tạo file `tests/test_pipeline_smoke.py`:
```python
from pathlib import Path

import cv2
import numpy as np
import pytest

from core import run_pipeline, prepare_gt
from core.config import PipelineConfig
from core.phase_d import compute_metrics

IMAGES_DIR = Path("raw/kvasir-seg/images")
MASKS_DIR = Path("raw/kvasir-seg/masks")


def _first_image_id():
    if not IMAGES_DIR.exists():
        return None
    ids = sorted(p.stem for p in IMAGES_DIR.glob("*.jpg"))
    return ids[0] if ids else None


_IMAGE_ID = _first_image_id()


@pytest.mark.skipif(_IMAGE_ID is None, reason="raw/kvasir-seg chưa có sẵn cục bộ")
def test_run_pipeline_smoke_on_real_image():
    img = cv2.imread(str(IMAGES_DIR / f"{_IMAGE_ID}.jpg"))
    gt_raw = cv2.imread(str(MASKS_DIR / f"{_IMAGE_ID}.jpg"), cv2.IMREAD_GRAYSCALE)
    assert img is not None and gt_raw is not None

    cfg = PipelineConfig()
    result = run_pipeline(img, cfg)
    assert result.final_mask.shape == (256, 256)
    assert set(np.unique(result.final_mask)).issubset({0, 255})

    gt = prepare_gt(gt_raw, cfg.resize_to)
    m = compute_metrics(result.final_mask, gt)
    assert 0.0 <= m.dice <= 1.0
```

`@pytest.mark.skipif` tự bỏ qua test này nếu `raw/kvasir-seg/` chưa có trên máy — cho phép chạy
`pytest` bình thường ngay cả trước khi tải dataset (chương 00), không cần dataset thật cho các
test đơn vị ở chương 03–06.

```powershell
python -m pytest tests/test_pipeline_smoke.py -v
# 1 passed (hoặc 1 skipped nếu chưa có raw/kvasir-seg)

git add core/__init__.py tests/test_pipeline_smoke.py
git commit -m "feat: wire run_pipeline orchestrator and prepare_gt helper"
```

## Lỗi thường gặp

1. **So sánh `pred_mask == gt_mask`** thay vì `> 0` — nếu một mask có nhiễu resize (giá trị
   1-254 do quên `INTER_NEAREST`), so sánh tuyệt đối cho kết quả sai toàn bộ.
2. **Chia cho 0 khi ảnh không có polyp và pipeline cũng không dự đoán gì** — công thức đã có guard
   `if ... > 0 else 0.0`; quên guard này khi tự viết lại sẽ crash `ZeroDivisionError`.
3. **Nhầm thứ tự tham số `compute_metrics(pred, gt)`** — Precision/Recall không đối xứng theo
   thứ tự pred/gt (Dice/IoU thì đối xứng, nên đảo ngược không lộ ra nếu chỉ test Dice).

## Kết nối sang chương tiếp theo

Chương 07 gọi lại `compute_metrics`, `classify_failure`, `summarize` hàng loạt trên train/val/test
để tune tham số và tạo báo cáo tổng hợp.
