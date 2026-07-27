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
