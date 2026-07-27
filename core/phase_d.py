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
