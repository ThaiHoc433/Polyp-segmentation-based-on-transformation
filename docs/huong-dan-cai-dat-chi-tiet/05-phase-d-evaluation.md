# 05 — Phase D: Metrics & Failure Taxonomy (`src/evaluate.py`)

## Vị trí trong workflow

```
Phase B → Binary mask → [Phase D: Đánh giá] → Dice / IoU / Precision / Recall + nhãn lỗi
```

Con số Dice/IoU một mình không cho biết **tại sao** một ảnh bị segment sai. Bảng phân loại 4 nhóm lỗi
(failure taxonomy) biến một bảng số liệu thành một chẩn đoán có thể hành động được.

## Bốn công thức metric

Cho `pred` (mask dự đoán) và `gt` (ground-truth), cả hai nhị phân hoá về `{0,1}`:

- **Dice** = `2·TP / (2·TP + FP + FN)`
- **IoU** = `TP / (TP + FP + FN)`
- **Precision** = `TP / (TP + FP)` = tỉ lệ đúng trong số pixel đã dự đoán dương
- **Recall** = `TP / (TP + FN)` = tỉ lệ pixel dương thật sự được tìm thấy

**Tại sao báo cáo cả Dice lẫn IoU dù chúng "đo cùng một thứ":** chúng có tương quan nhưng không dư
thừa — Dice đếm phần giao hai lần (`2·TP`), nên khoan dung hơn với các mask nhỏ; IoU phạt nặng hơn
với sự bất đồng giữa pred và gt. Báo cáo cả hai giúp đối chiếu với các paper/tool khác dùng metric
khác nhau mà không phải tự suy ngược.

## Bốn nhóm nguyên nhân lỗi

| Nhóm | Điều kiện | Ý nghĩa lâm sàng/kỹ thuật |
|------|-----------|---------------------------|
| `good` | `dice ≥ 0.7` | Không tính là lỗi. |
| `severe_failure` | `dice < 0.2` | Thất bại nghiêm trọng — thường do rò rỉ ROI hoặc điều kiện ánh sáng bất thường. |
| `under_segmentation` | `recall < 0.5` và `precision ≥ 0.5` | Bỏ sót vùng polyp — thường do tương phản màu/texture với mô xung quanh quá thấp. |
| `over_segmentation` | `precision < 0.5` và `recall ≥ 0.5` | Lẫn nhầm vùng khác vào polyp — thường do vệt sáng còn sót, nếp gấp mô, hoặc tàn dư ScopeGuide. |
| `boundary_noise` | còn lại (cả hai ở mức trung bình, Dice 0.3–0.6) | Otsu toàn cục gặp khó với ánh sáng không đều, mask bị phân mảnh trước bước largest-CC. |

**Tại sao kiểm tra `dice < 0.2` (severe_failure) trước các nhánh precision/recall:** một thất bại
thảm hoạ (ví dụ mask rỗng hoàn toàn) có thể cho ra giá trị precision/recall suy biến (cả hai đều 0
hoặc đều 1 tuỳ định nghĩa) khiến nó bị xếp nhầm vào `boundary_noise`. Kiểm tra mức độ nghiêm trọng
trước đảm bảo các ca tệ nhất luôn rơi đúng vào `severe_failure`.

## Test trước (TDD)

Tạo file `tests/test_evaluate.py`:
```python
import numpy as np

from src import evaluate


def test_dice_iou_precision_recall_known_values():
    gt = np.array([[255, 255, 0, 0],
                   [255, 255, 0, 0],
                   [0, 0, 0, 0],
                   [0, 0, 0, 0]], dtype=np.uint8)
    pred = np.array([[255, 0, 0, 0],
                      [255, 255, 0, 0],
                      [0, 0, 0, 0],
                      [0, 0, 0, 0]], dtype=np.uint8)

    metrics = evaluate.compute_metrics(pred, gt)

    # TP=3 (matching 255s), FP=0, FN=1, gt_sum=4, pred_sum=3
    assert abs(metrics["precision"] - 1.0) < 1e-6
    assert abs(metrics["recall"] - 0.75) < 1e-6
    assert abs(metrics["dice"] - (2 * 3 / (4 + 3))) < 1e-6
    assert abs(metrics["iou"] - 0.75) < 1e-6


def test_perfect_match_scores_one():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:5, 2:5] = 255
    metrics = evaluate.compute_metrics(mask, mask)
    assert metrics == {"dice": 1.0, "iou": 1.0, "precision": 1.0, "recall": 1.0}


def test_classify_case_categories():
    assert evaluate.classify_case({"dice": 0.9, "precision": 0.9, "recall": 0.9}) == "good"
    assert evaluate.classify_case({"dice": 0.4, "precision": 0.8, "recall": 0.3}) == "under_segmentation"
    assert evaluate.classify_case({"dice": 0.4, "precision": 0.3, "recall": 0.8}) == "over_segmentation"
    assert evaluate.classify_case({"dice": 0.5, "precision": 0.55, "recall": 0.55}) == "boundary_noise"
    assert evaluate.classify_case({"dice": 0.1, "precision": 0.1, "recall": 0.1}) == "severe_failure"
```

## Implementation

Tạo file `src/evaluate.py`:
```python
import numpy as np


def _binarize(mask):
    return (mask > 0).astype(np.uint8)


def dice_score(pred_mask, gt_mask):
    pred, gt = _binarize(pred_mask), _binarize(gt_mask)
    intersection = np.logical_and(pred, gt).sum()
    total = pred.sum() + gt.sum()
    return 1.0 if total == 0 else float(2.0 * intersection / total)


def iou_score(pred_mask, gt_mask):
    pred, gt = _binarize(pred_mask), _binarize(gt_mask)
    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return 1.0 if union == 0 else float(intersection / union)


def precision_score(pred_mask, gt_mask):
    pred, gt = _binarize(pred_mask), _binarize(gt_mask)
    tp = np.logical_and(pred, gt).sum()
    predicted_positive = pred.sum()
    if predicted_positive == 0:
        return 1.0 if gt.sum() == 0 else 0.0
    return float(tp / predicted_positive)


def recall_score(pred_mask, gt_mask):
    pred, gt = _binarize(pred_mask), _binarize(gt_mask)
    tp = np.logical_and(pred, gt).sum()
    actual_positive = gt.sum()
    if actual_positive == 0:
        return 1.0 if pred.sum() == 0 else 0.0
    return float(tp / actual_positive)


def compute_metrics(pred_mask, gt_mask):
    return {
        "dice": dice_score(pred_mask, gt_mask),
        "iou": iou_score(pred_mask, gt_mask),
        "precision": precision_score(pred_mask, gt_mask),
        "recall": recall_score(pred_mask, gt_mask),
    }


def classify_case(metrics):
    """Assign one of 4 failure categories (or 'good') from Dice/Precision/Recall."""
    dice, precision, recall = metrics["dice"], metrics["precision"], metrics["recall"]

    if dice >= 0.7:
        return "good"
    if dice < 0.2:
        return "severe_failure"
    if recall < 0.5 and precision >= 0.5:
        return "under_segmentation"
    if precision < 0.5 and recall >= 0.5:
        return "over_segmentation"
    return "boundary_noise"
```

## Chạy test rồi commit

```powershell
python -m pytest tests/test_evaluate.py -v
# 3 passed

git add src/evaluate.py tests/test_evaluate.py
git commit -m "feat: implement Phase D metrics and failure taxonomy"
```

Tiếp theo: `06-pipeline-tong-hop.md` — nơi Phase A/C/B/D được ghép lại thành một luồng duy nhất.
