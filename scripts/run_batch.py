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
