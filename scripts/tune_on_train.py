import json
import random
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


def _load(image_id: str):
    img = cv2.imread(str(IMAGES_DIR / f"{image_id}.jpg"))
    gt_raw = cv2.imread(str(MASKS_DIR / f"{image_id}.jpg"), cv2.IMREAD_GRAYSCALE)
    return img, gt_raw


def detect_otsu_polarity(train_ids: list) -> bool:
    rng = random.Random(7)
    sample = rng.sample(train_ids, min(POLARITY_SAMPLE, len(train_ids)))
    brighter_votes, counted = 0, 0
    for image_id in sample:
        img, gt_raw = _load(image_id)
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
        img, gt_raw = _load(image_id)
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
    print(f"Đã ghi {OUT_PATH}")


if __name__ == "__main__":
    main()
