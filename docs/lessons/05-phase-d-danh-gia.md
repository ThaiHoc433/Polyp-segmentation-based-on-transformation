# Bài 05 — Phase D: Đánh giá & phân loại lỗi (`core/phase_d.py`)

## Mục tiêu bài học

Viết `core/phase_d.py`: tính các chỉ số đánh giá segmentation chuẩn (Dice, IoU, Precision,
Recall, Specificity), và xây cây quyết định tự động **phân loại kiểu lỗi** cho từng ảnh dựa trên
các chỉ số đó — biến một con số Dice đơn lẻ thành một chẩn đoán có thể hành động được.

## Vấn đề cần giải quyết

Một con số Dice duy nhất (VD: 0.40) không nói cho bạn biết **pipeline sai theo kiểu gì**: là bỏ
sót phần lớn polyp (under-segmentation), là lấy nhầm quá nhiều vùng không phải polyp
(over-segmentation), là hoàn toàn không tìm thấy gì (miss), hay chỉ là biên hơi lệch (Dice trung
bình khá nhưng không tệ)? Khi đánh giá hàng trăm ảnh (Bài 06 chạy trên 150 ảnh test), cần một
cách **tự động phân loại lỗi theo nhóm** để biết nên cải thiện bước nào của pipeline (Otsu?
Watershed? SLIC?) thay vì chỉ nhìn một con số trung bình.

## Ý tưởng thuật toán

### Công thức các chỉ số

Từ `pred_mask` (dự đoán) và `gt_mask` (ground truth), cả hai nhị phân, tính 4 giá trị nền tảng:

```
TP = |pred ∩ gt|          (dự đoán đúng là polyp)
FP = |pred ∩ ¬gt|         (dự đoán nhầm là polyp)
FN = |¬pred ∩ gt|         (bỏ sót polyp thật)
TN = |¬pred ∩ ¬gt|        (dự đoán đúng là không-polyp)
```

Từ đó:

```
Dice        = 2·TP / (2·TP + FP + FN)     # còn gọi F1-score, cân bằng Precision/Recall
IoU         = TP / (TP + FP + FN)          # Jaccard index, luôn ≤ Dice, phạt nặng hơn khi sai
Precision   = TP / (TP + FP)               # trong những gì dự đoán là polyp, bao nhiêu % đúng
Recall      = TP / (TP + FN)               # trong polyp thật, tìm được bao nhiêu %
Specificity = TN / (TN + FP)               # trong nền thật, giữ đúng bao nhiêu %
```

**Vì sao Dice và IoU luôn cho ra thứ tự xếp hạng giống nhau nhưng giá trị khác nhau**: cả hai đều
đo overlap, nhưng Dice đếm TP hai lần ở tử số (tương đương trung bình điều hoà của Precision và
Recall), còn IoU chỉ đếm một lần — với overlap thấp, chênh lệch giữa hai chỉ số càng rõ (Dice
luôn ≥ IoU với cùng TP/FP/FN). Dùng cả hai để báo cáo giúp người đọc không hiểu lầm mức độ overlap
thực tế nếu chỉ quen thang đo của một chỉ số.

**Precision thấp hơn Recall nghĩa là gì** (đúng tình huống đo được trên dataset thật:
Precision=0.384, Recall=0.6026): pipeline tìm được phần lớn polyp thật (Recall khá) nhưng đồng
thời gắn nhãn polyp cho khá nhiều vùng không phải polyp (Precision thấp) → **xu hướng
over-segment**, đúng như giới hạn của Otsu toàn cục đã nêu ở Bài 04.

### Cây phân loại lỗi (`classify_failure`)

```
nếu Dice < 0.05                          → "Miss hoàn toàn"
nếu Recall < 0.5 và Precision >= 0.5     → "Under-segmentation"
nếu Precision < 0.5 và Recall >= 0.5     → "Over-segmentation"
nếu Dice < 0.5 (nhưng không rơi vào 3 nhánh trên) → "Biên mờ / contrast thấp"
ngược lại                                → "OK"
```

Đây là một cây quyết định **dựa trên ngưỡng kinh nghiệm** (0.05, 0.5), không phải suy ra từ phân
phối thống kê của dữ liệu — đơn giản, dễ diễn giải, đủ dùng để phân nhóm lỗi cho báo cáo. Thứ tự
kiểm tra có chủ đích: kiểm tra "Miss hoàn toàn" trước (trường hợp cực đoan nhất, Dice gần 0) để nó
không lọt xuống các nhánh dưới; hai nhánh Under/Over-segmentation loại trừ lẫn nhau vì điều kiện
đối xứng (`recall<0.5 và precision>=0.5` ngược với `precision<0.5 và recall>=0.5`) — một ảnh không
thể rơi vào cả hai; ảnh vừa có Precision vừa Recall đều thấp (< 0.5) sẽ được nhánh Under xử lý
trước do thứ tự if/elif, tức được gán "Under-segmentation" dù về logic cũng có thể coi là
over-segment nhẹ — đây là lựa chọn đơn giản hoá có chủ đích, không phải một điểm mơ hồ ngẫu nhiên.

**Giới hạn:** các ngưỡng 0.05/0.5 là **cố định**, không tune theo dataset — với một bộ dữ liệu y
tế khác có phân phối Dice khác hẳn, các ngưỡng này có thể cần điều chỉnh lại để nhóm lỗi vẫn có ý
nghĩa thống kê (ví dụ nếu 90% ảnh có Dice < 0.5, nhãn "OK" gần như vô nghĩa).

### Tổng hợp thống kê (`summarize`)

Tính mean/median/std cho từng chỉ số qua một danh sách `Metrics`, cộng hai chỉ số tổng hợp đặc thù
cho bài toán này: `pct_dice_above_50` (% ảnh coi là "tạm chấp nhận được") và `pct_fail_below_10`
(% ảnh fail nặng, Dice < 0.10) — hai con số này (39.3% và 20.7% trên tập test thật) mô tả **hình
dạng phân phối** rõ hơn một mean/median đơn thuần, vì phân phối Dice của pipeline này không đối
xứng: có cả nhóm ảnh dễ (Dice cao) và nhóm ảnh polyp phẳng cùng tông màu niêm mạc (Dice gần 0),
mean/median một mình không lộ ra hai cực này.

## Các bước implement

```python
# core/phase_d.py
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

## Chạy thử & kiểm tra input/output

```bash
python -m pytest tests/test_phase_d.py -v
```

Kỳ vọng: **5 passed** — trong đó có một test tính tay chắc chắn (`test_compute_metrics_known_values`):
`pred` là ô vuông 4×4 (16 pixel), `gt` là ô vuông 2×2 (4 pixel) nằm trọn bên trong `pred` → Recall
phải đúng bằng 1.0 (gt nằm hết trong pred), Precision phải đúng bằng 4/16 = 0.25, Dice = 2×4/(16+4)
= 0.4 — nếu code sai công thức, test này báo lỗi ngay với số liệu cụ thể chứ không mơ hồ.

Tự kiểm tra với dữ liệu thật cuối pipeline (nối cả 4 phase):

```python
import cv2
from core import prepare_gt
from core.config import PipelineConfig
from core.phase_a import run_phase_a
from core.phase_c import run_phase_c
from core.phase_b import run_phase_b
from core.phase_d import compute_metrics, classify_failure, FAILURE_HINTS

img = cv2.imread("samples/images/cju2z6ez69g4u0801qwt088lw.jpg")
gt_raw = cv2.imread("samples/masks/cju2z6ez69g4u0801qwt088lw.jpg", cv2.IMREAD_GRAYSCALE)
cfg = PipelineConfig()
a = run_phase_a(img, cfg)
c = run_phase_c(a.despeckled_gray_float, cfg)
b = run_phase_b(a.color, a.gray, a.roi, c.energy_map, cfg)
gt = prepare_gt(gt_raw, cfg.resize_to)

m = compute_metrics(b.final_mask, gt)
label = classify_failure(m)
print(m, label, FAILURE_HINTS[label])
```

Ảnh mẫu `cju2z6ez69g4u0801qwt088lw` là ca "khó" (Dice ≈ 0.0 khi tune tham số mặc định) — quan sát
xem `classify_failure` có gán đúng nhãn "Miss hoàn toàn" hay "Under-segmentation" tương ứng.

## Lỗi thường gặp

1. **So sánh `pred_mask == gt_mask`** thay vì `pred_mask > 0` / `gt_mask > 0` — cả hai mask lưu
   dưới dạng `uint8` với giá trị {0, 255}, nhưng nếu một trong hai vô tình có nhiễu (giá trị 1-254
   do lỗi resize/interpolation không dùng `INTER_NEAREST`), so sánh bằng tuyệt đối cho kết quả sai
   toàn bộ — luôn dùng `> 0` để nhị phân hoá trước khi so sánh tập hợp.
2. **Chia cho 0 khi ảnh không có polyp và pipeline cũng không dự đoán gì** (TP=FP=FN=0) — công
   thức có guard `if ... > 0 else 0.0` cho từng chỉ số; quên guard này khi tự viết lại sẽ crash
   với `ZeroDivisionError` ngay tại ảnh test đầu tiên không có ground-truth polyp.
3. **Nhầm thứ tự tham số `compute_metrics(pred, gt)`** — Precision và Recall không đối xứng theo
   `pred`/`gt` (đảo ngược thứ tự tham số làm Precision và Recall hoán đổi cho nhau), trong khi Dice
   và IoU đối xứng nên đảo ngược không lộ ra bằng test đó — chỉ phát hiện được nếu có test riêng
   cho Precision/Recall như `test_compute_metrics_known_values`.

## Kết nối sang bài tiếp theo

Bài 06 gọi lại `compute_metrics`, `classify_failure`, `summarize` hàng loạt trên tập train/val/test
để tune tham số (`tune_on_train.py`) và tạo báo cáo tổng hợp (`run_batch.py`). Đây cũng là 4 phase
cuối cùng bạn cần để có `core/__init__.py::run_pipeline()` hoàn chỉnh — hãy đảm bảo viết
`run_pipeline(img_bgr, cfg=None)` nối A → C → B đúng thứ tự trước khi sang Bài 06:

```python
# core/__init__.py (rút gọn phần liên quan)
def run_pipeline(img_bgr, cfg=None):
    if cfg is None:
        cfg = PipelineConfig()
    phase_a = run_phase_a(img_bgr, cfg)
    phase_c = run_phase_c(phase_a.despeckled_gray_float, cfg)
    phase_b = run_phase_b(phase_a.color, phase_a.gray, phase_a.roi, phase_c.energy_map, cfg)
    return PipelineResult(phase_a=phase_a, phase_c=phase_c, phase_b=phase_b, final_mask=phase_b.final_mask)
```

Kiểm tra bằng `python -m pytest tests/test_pipeline_smoke.py -v` — kỳ vọng **1 passed** (chạy
full pipeline trên 1 ảnh thật trong `raw/kvasir-seg/`, không crash, `final_mask` đúng 256×256,
Dice tính được nằm trong [0, 1]).
