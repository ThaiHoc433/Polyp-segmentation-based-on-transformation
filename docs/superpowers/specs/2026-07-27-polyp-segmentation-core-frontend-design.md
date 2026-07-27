# Thiết kế: Polyp Segmentation Pipeline (core/notebooks/frontend)

Ngày: 2026-07-27

## Bối cảnh

`D:\TGMT_final` là project mới, độc lập với `D:\TGMT` (project cũ, giữ nguyên không đụng vào).
Dataset Kvasir-SEG đã có sẵn tại `raw/kvasir-seg/{images,masks}/` (1000 ảnh + 1000 mask).

Có sẵn tài liệu lý thuyết `final.md` (Chrome_Download) mô tả chi tiết pipeline xử lý ảnh cổ điển
(không deep learning) theo 4 phase A/B/C/D, kèm luồng dữ liệu ASCII do người dùng cung cấp trực
tiếp (chính xác hơn phần code-demo trong final.md ở điểm nối giữa Phase A và Phase C — xem mục
"Data flow" bên dưới). Bản thiết kế này lấy ASCII diagram của người dùng làm nguồn chân lý cho
data flow, và final.md làm nguồn tham khảo cho chi tiết lý thuyết/API.

**Quyết định đã chốt với người dùng:**
- Viết lại toàn bộ thuật toán từ đầu (không copy code từ `D:\TGMT\src`), bám sát API/tên hàm
  trong final.md (`run_phase_a`, `PhaseAResult`, `run_phase_b`, `PhaseBResult`...).
- Tune tham số (Otsu BINARY/INV, `fg_ratio`...) bằng đo thực nghiệm trên dataset thật, không giả
  định — số liệu cuối cùng là số đo thật, có thể lệch so với final.md.
- Cấu trúc: `core/ notebooks/ frontend/` — **không có `backend/`**.
- Xuất ảnh báo cáo qua script CLI riêng, xuất cả ảnh lẻ có nhãn lẫn ảnh montage.
- Deploy Streamlit Community Cloud (theo Phase E của final.md).

## Cấu trúc thư mục

```
TGMT_final/
├── raw/kvasir-seg/{images,masks}/     # đã có sẵn — gitignore (dataset lớn)
├── samples/                            # 2-3 ảnh + mask copy từ raw, commit vào git để demo/notebook
├── data/splits.json                    # train/val/test 70/15/15, seed cố định — commit (nhỏ)
├── core/
│   ├── __init__.py        # run_pipeline(), prepare_gt(), compute_metrics, classify_failure, FAILURE_HINTS (re-export)
│   ├── config.py           # PipelineConfig (dataclass, mọi tham số tunable)
│   ├── phase_a.py           # PhaseAResult, run_phase_a
│   ├── phase_c.py            # PhaseCResult, run_phase_c
│   ├── phase_b.py             # PhaseBResult, run_phase_b
│   ├── phase_d.py              # Metrics, compute_metrics, classify_failure, summarize
│   └── reporting.py            # save_step(), make_montage() — dùng chung script export & notebook
├── scripts/
│   ├── split_dataset.py
│   ├── tune_on_train.py         # grid-search trên train, chọn theo Dice trên val
│   ├── run_batch.py              # đánh giá trên 1 split, ghi metrics.csv + report.md
│   └── export_report_images.py    # CLI: xuất ảnh từng bước + montage cho 1 ảnh
├── notebooks/
│   └── 01_pipeline_research.ipynb  # demo tương tác từng phase (giống final.md "Cách 1")
├── frontend/
│   └── app.py                       # Streamlit, 4 tab
├── streamlit_app.py                  # entrypoint gốc cho Streamlit Cloud (runpy → frontend/app.py)
├── requirements.txt                  # đủ để deploy: streamlit + core libs (opencv-python-headless...)
├── requirements-dev.txt              # + pytest, jupyter, ipykernel cho local
├── packages.txt                      # libgl1, libglib2.0-0
├── .streamlit/config.toml
├── tests/
│   ├── test_phase_a.py
│   ├── test_phase_c.py
│   ├── test_phase_b.py
│   ├── test_phase_d.py
│   └── test_pipeline_smoke.py
├── .gitignore
├── README.md
└── outputs/                           # sinh ra bởi scripts — gitignore, trừ khi cần demo commit thủ công
```

## Data flow tổng thể (nguồn chân lý — theo diagram người dùng cung cấp)

```
INPUT ảnh RGB gốc (bất kỳ kích thước)
   │
   ▼
Resize 256×256 → Specular Reflection Removal (mask vùng bão hòa sáng + inpaint)
   │  (điểm rẽ nhánh — cả 2 nhánh dưới đây nhận CÙNG ảnh despeckled)
   ├─────────────────────────────┬───────────────────────────────
   ▼                             ▼
Bilateral filter → CLAHE(L,LAB)   FFT (chẩn đoán) → DWT level-3 →
→ ROI mask                        VisuShrink denoise → Energy map
   │                             │
   │ color(LAB) uint8             │ denoised (nhánh thay thế,
   │ gray uint8 (Otsu/Watershed)  │   không dùng trong pipeline chính)
   │ roi mask                     │ energy_map [0,1] (feature phụ)
   └──────────────┬───────────────┘
                  ▼
   Otsu(gray, ROI) → Binary mask thô
                  ▼
   Morphology Open→Close → Keep-largest-CC → Fill holes   (cleanup, output ảnh riêng từng bước)
                  ▼
   Distance Transform + Marker Generation (sure-fg/sure-bg/unknown,
        trọng số marker giảm ở vùng energy cao)
                  ▼
   Watershed Transform (trên ảnh màu LAB + marker)
                  ▼
   SLIC Superpixel Majority Vote
        (chạy trên ảnh màu LAB + energy_map làm KÊNH THỨ 4, không chỉ 3 kênh màu)
                  ▼
   Contour Detection (trích xuất biên cuối — không refine mask)
                  ▼
   final_mask (256×256, nhị phân 0/255)
                  ▼
   PHASE D: Dice/IoU/Precision/Recall, failure classification, report, Streamlit
```

Điểm khác so với đoạn code-demo trong final.md: final.md cho `run_phase_c(a.gray_float)` dùng
`gray_float` là ảnh **đã CLAHE xong** (do đơn giản hoá lúc viết demo). Theo đúng ASCII flow của
người dùng (và đúng tinh thần "song song thật sự"), `run_phase_c` sẽ nhận `gray_float` là ảnh
**ngay sau specular removal**, trước Bilateral/CLAHE — để hai nhánh thực sự độc lập từ cùng một
điểm xuất phát. `PhaseAResult` sẽ expose rõ cả hai: `despeckled_gray_float` (input cho Phase C)
và `gray_float` (bản cuối, sau CLAHE+ROI, để tham khảo/hiển thị).

"Keep-largest-CC" và "Fill holes" không được vẽ thành ô riêng trong sơ đồ rút gọn của người dùng,
nhưng được gộp vào chú thích bước Morphology ("loại nhiễu nhỏ, lấp lỗ hổng"). Quyết định: giữ 2
bước này như hàm riêng trong `phase_b.py` (vẫn xuất ảnh nhãn riêng khi export báo cáo), vì cần
thiết để Distance Transform sinh marker đúng (loại bỏ mảnh rời rạc trước khi tính sure-foreground)
— đúng lý do đã giải thích trong final.md.

## Phase A — `core/phase_a.py`

```python
resize_image(img_bgr, size=(256,256)) -> resized
remove_specular(resized, thresh=240) -> despeckled, specular_mask
bilateral_denoise(despeckled) -> denoised
clahe_on_L(denoised, clip=2.0) -> color              # LAB, kênh L only
build_roi_mask(color, dark_thresh=25) -> roi

run_phase_a(img_bgr, cfg) -> PhaseAResult:
    resized, despeckled, denoised, specular_mask, specular_ratio
    color            # ảnh màu cuối (sau CLAHE), dùng cho SLIC + hiển thị
    gray             # uint8, cvtColor(color, BGR2GRAY) — dùng cho Otsu
    gray_float       # gray/255.0 — bản cuối, tham khảo
    despeckled_gray_float   # cvtColor(despeckled)/255.0 — INPUT THẬT SỰ CHO PHASE C
    roi, roi_coverage
```

## Phase C — `core/phase_c.py`

```python
fft_analysis(gray_float) -> fft_magnitude
wavelet_denoise(gray_float, wavelet="db4", level=3) -> denoised, total_energy, threshold, sigma
compute_energy_map(gray_float) -> energy_map   # [0,1], chuẩn hoá, cùng kích thước 256×256

run_phase_c(despeckled_gray_float, cfg) -> PhaseCResult:
    fft_magnitude, denoised, sigma, threshold, total_energy, energy_map
```

## Phase B — `core/phase_b.py`

```python
otsu_in_roi(gray_u8, roi) -> otsu_mask, otsu_threshold   # cờ BINARY/INV chọn theo đo thực nghiệm
clean_morphology(otsu_mask) -> morph_mask                 # Open(k=2) → Close(k=3)
keep_largest_component(morph_mask) -> largest_mask         # ưu tiên component gần tâm ảnh
fill_holes(largest_mask) -> filled_mask
generate_markers(filled_mask, energy_map, fg_ratio=0.4) -> sure_fg, sure_bg, unknown, markers
apply_watershed(color, filled_mask, markers) -> watershed_mask
slic_majority_vote(color, energy_map, watershed_mask, energy_weight=0.3) -> final_mask, slic_segments
    # ảnh feature cho SLIC = LAB (chuẩn hoá [0,1]) ghép thêm kênh energy_map * energy_weight
extract_contours(final_mask) -> contours

run_phase_b(color, gray, roi, energy_map, cfg) -> PhaseBResult:
    otsu_mask, otsu_threshold, morph_mask, largest_mask, filled_mask,
    watershed_mask, final_mask, slic_segments, n_objects, area_ratio, contours
```

## Phase D — `core/phase_d.py`

```python
compute_metrics(final_mask, gt_mask) -> Metrics(dice, iou, precision, recall, specificity)
classify_failure(metrics) -> "OK" | "Over-segmentation" | "Under-segmentation"
                            | "Miss hoàn toàn" | "Biên mờ / contrast thấp"
summarize(list[Metrics]) -> dict (mean/median/std mỗi metric, pct_dice_above_50, pct_fail_below_10)
FAILURE_HINTS: dict[str, str]   # gợi ý text cho mỗi nhãn lỗi
```

`core/__init__.py` expose `run_pipeline(img_bgr, cfg=None) -> PipelineResult` (orchestrate A→C→B),
`prepare_gt(gt_gray, size=(256,256)) -> gt_mask` (resize nearest-neighbor + nhị phân hoá).

## Tune tham số & đánh giá batch

- `split_dataset.py`: 70/15/15, seed cố định → `data/splits.json`.
- `tune_on_train.py`: bước đầu tiên **đo thực nghiệm** độ sáng polyp vs nền trên ground-truth
  của tập train (polyp sáng hơn hay tối hơn → chọn cờ Otsu `BINARY`/`BINARY_INV`), sau đó
  grid-search nhỏ trên `fg_ratio`, `energy_weight` (SLIC), ngưỡng ROI... trên subsample train,
  chọn bộ tham số tốt nhất theo Dice trung bình trên **toàn bộ val** → ghi `outputs/best_params.json`.
- `run_batch.py <split>`: chạy với best_params trên `test` (holdout khách quan) → `outputs/metrics.csv`
  (từng ảnh) + `outputs/report.md` (thống kê tổng hợp qua `summarize()`).

## Xuất ảnh báo cáo — `scripts/export_report_images.py`

```
python -m scripts.export_report_images <image_id hoặc path> [--gt <path>]
```

Chạy full pipeline cho 1 ảnh, dùng `core/reporting.py` để lưu:
- `outputs/<id>/phase_a/01_resized.png ... 0N_roi.png` — mỗi bước 1 PNG có tiêu đề chú thích.
- `outputs/<id>/phase_c/01_fft_magnitude.png, 02_denoised.png, 03_energy_map.png` (energy map vẽ dạng heatmap).
- `outputs/<id>/phase_b/01_otsu.png ... 0N_final_mask.png` + `contour_overlay.png` (đường viền vẽ lên ảnh gốc).
- `outputs/<id>/phase_d/metrics.png` (bảng số liệu) + `overlay_tp_fp_fn.png` nếu có `--gt`.
- `outputs/<id>/montage_phase_a.png`, `montage_phase_b.png`, `montage_phase_c.png`, `montage_overview.png`
  (lưới toàn bộ pipeline, 1 hàng/phase) — dùng trực tiếp trong báo cáo.

Notebook `01_pipeline_research.ipynb` gọi lại đúng các hàm trong `core/reporting.py` (không viết
trùng logic lưu ảnh).

## Frontend + Deploy

`frontend/app.py` — Streamlit, 4 tab: (1) Upload/chọn ảnh mẫu, (2) Phase A + C trực quan song song,
(3) Phase B trực quan từng bước + slider `fg_ratio`/`energy_weight`, (4) Phase D — metric + failure
label cho ảnh hiện tại, và view tổng hợp đọc `outputs/metrics.csv` nếu có.

`streamlit_app.py` ở gốc dùng `runpy.run_path` để nạp `frontend/app.py` (theo đúng pattern Phase E
của final.md, để Streamlit Cloud tìm thấy file gốc). `packages.txt` chứa `libgl1`, `libglib2.0-0`
(tránh lỗi `libGL.so.1`). Dùng `opencv-python-headless` trong `requirements.txt`. `.streamlit/config.toml`
đặt theme + giới hạn upload.

`requirements.txt` chỉ chứa đủ cho deploy (không có pytest/jupyter) — `requirements-dev.txt` thêm
cho local dev, tránh phải đổi tên file thủ công trước khi push như final.md gợi ý.

## Testing

- `test_phase_a.py`: shape/dtype đúng ở từng output; specular_ratio/roi_coverage nằm [0,1].
- `test_phase_c.py`: energy_map shape đúng, giá trị [0,1]; wavelet_denoise giảm năng lượng nhiễu
  trên input tổng hợp có nhiễu cao.
- `test_phase_b.py`: Otsu + morphology khôi phục đúng 1 blob tổng hợp đơn giản (hình tròn trên nền);
  keep_largest_component loại đúng blob nhỏ hơn; generate_markers cho sure_fg/sure_bg không giao nhau.
- `test_phase_d.py`: Dice/IoU/Precision/Recall khớp giá trị tính tay trên mask toy; classify_failure
  đúng theo từng rule (dùng Metrics giả lập).
- `test_pipeline_smoke.py`: `run_pipeline` chạy trên ảnh mẫu thật trong `samples/`, không crash,
  `final_mask` đúng shape 256×256, Dice tính được nằm trong [0,1].

## Sample images

Copy 2-3 ảnh + mask từ `raw/kvasir-seg/` vào `samples/` (chọn sau khi có kết quả `run_batch.py` —
1 ảnh Dice cao "easy", 1 ảnh Dice thấp "hard", đúng tinh thần phần "Chạy toàn bộ pipeline" của
final.md) để notebook/demo/test không phụ thuộc `raw/` đầy đủ (không commit vào git).

## Ghi chú số liệu

Vì viết lại từ đầu và tune trên máy hiện tại, Dice/Precision/Recall cuối cùng là **số đo thật**
của lần chạy này trên `test` split — không ép khớp con số 0.397/0.35/0.68 trong final.md. Kỳ vọng
cùng xu hướng định tính (over-segmentation do Otsu toàn cục), nhưng số tuyệt đối có thể khác.
