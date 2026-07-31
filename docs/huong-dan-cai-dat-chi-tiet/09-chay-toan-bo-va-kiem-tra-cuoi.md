# 09 — Chạy toàn bộ end-to-end & kiểm tra cuối

Đến đây toàn bộ mã nguồn đã được viết (chương 00–08). Chương này gom lại thành một quy trình chạy
một lượt từ đầu đến cuối trên một máy vừa cài xong, cộng với cách đọc kết quả.

## README.md ở gốc dự án

Tạo (hoặc xác nhận đã có) file `D:\TGMT\README.md`:

```markdown
# Classical Polyp Segmentation Pipeline (Kvasir-SEG)

Pipeline xử lý ảnh cổ điển (không deep learning) cho bài toán segmentation polyp,
theo 4 pha: Preprocessing (A) → FFT/Wavelet song song (C) → Segmentation (B) → Evaluation (D).

## Cài đặt

\`\`\`bash
pip install -r requirements.txt
\`\`\`

## Chạy end-to-end

\`\`\`bash
# 1. Tạo train/val/test split (70/15/15, seed cố định)
python -m scripts.split_dataset

# 2. Tìm tham số tốt nhất (grid-search trên train subsample, chọn theo Dice trên val)
#    Mất vài phút vì chạy pipeline cổ điển hàng nghìn lần.
python -m scripts.tune_on_train

# 3. Đánh giá cuối cùng trên test split (dùng tham số đã tune)
python -m scripts.run_batch test

# 4. Mở app demo tương tác
python -m streamlit run app/streamlit_app.py
\`\`\`

## Kết quả sinh ra ở `outputs/`

- `best_params.json` — tham số tốt nhất từ bước tune.
- `metrics.csv` — Dice/IoU/Precision/Recall + failure category cho từng ảnh.
- `predictions/<id>.png` — mask dự đoán.
- `failure_cases/<category>_<id>.png` — overlay TP/FP/FN cho 5 ảnh tệ nhất mỗi nhóm lỗi.
- `report.md` — thống kê tổng hợp (mean/median/std) trên split đã chạy.

## Chạy test

\`\`\`bash
python -m pytest -v
\`\`\`
```

## Chạy toàn bộ 4 bước, từ đầu, trên PowerShell

Đảm bảo virtual environment đang kích hoạt (`(.venv)` ở đầu dòng lệnh — nếu không, chạy lại
`.venv\Scripts\Activate.ps1` như ở chương 00), rồi từ `D:\TGMT`:

```powershell
# 1. Tạo train/val/test split (70/15/15, seed cố định)
python -m scripts.split_dataset

# 2. Tìm tham số tốt nhất (grid-search trên train subsample, chọn theo Dice trên val)
#    Mất vài phút vì chạy pipeline cổ điển hàng nghìn lần.
python -m scripts.tune_on_train

# 3. Đánh giá cuối cùng trên test split (dùng tham số đã tune)
python -m scripts.run_batch test

# 4. Mở app demo tương tác
python -m streamlit run app/streamlit_app.py
```

## Chạy toàn bộ test suite

```powershell
python -m pytest -v
```

Kết quả thật đã ghi nhận khi xây dựng project (30 test case, tất cả PASS):

```
tests/test_config.py::test_raw_dataset_paths_exist PASSED
tests/test_config.py::test_load_params_defaults_when_no_best_params PASSED
tests/test_config.py::test_load_params_merges_best_params PASSED
tests/test_evaluate.py::test_dice_iou_precision_recall_known_values PASSED
tests/test_evaluate.py::test_perfect_match_scores_one PASSED
tests/test_evaluate.py::test_classify_case_categories PASSED
tests/test_frequency.py::test_compute_fft_magnitude_shape_and_range PASSED
tests/test_frequency.py::test_hf_energy_ratio_higher_for_noisy_image PASSED
tests/test_frequency.py::test_wavelet_denoise_reduces_noise PASSED
tests/test_io_utils.py::test_list_dataset_ids_returns_nonempty_sorted_list PASSED
tests/test_io_utils.py::test_load_image_returns_bgr_uint8 PASSED
tests/test_io_utils.py::test_load_mask_returns_binary_uint8 PASSED
tests/test_io_utils.py::test_load_image_raises_for_missing_id PASSED
tests/test_pipeline.py::test_run_pipeline_on_real_sample PASSED
tests/test_pipeline.py::test_run_pipeline_without_ground_truth PASSED
tests/test_preprocessing.py::test_resize_image_and_mask PASSED
tests/test_preprocessing.py::test_remove_specular_inpaints_bright_spot PASSED
tests/test_preprocessing.py::test_compute_roi_mask_excludes_black_border PASSED
tests/test_preprocessing.py::test_preprocess_returns_expected_shapes PASSED
tests/test_run_batch.py::test_build_overlay_colors PASSED
tests/test_run_batch.py::test_run_split_writes_outputs PASSED
tests/test_segmentation.py::test_keep_largest_component_removes_small_noise PASSED
tests/test_segmentation.py::test_fill_holes_fills_interior_hole PASSED
tests/test_segmentation.py::test_otsu_threshold_restricted_to_roi PASSED
tests/test_segmentation.py::test_segment_recovers_synthetic_blob PASSED
tests/test_split_dataset.py::test_build_splits_disjoint_and_ratio PASSED
tests/test_split_dataset.py::test_build_splits_deterministic_with_seed PASSED
tests/test_tune_on_train.py::test_sample_train_subset_deterministic PASSED
tests/test_tune_on_train.py::test_iter_param_combos_covers_full_grid PASSED
tests/test_tune_on_train.py::test_mean_dice_for_params_uses_pipeline PASSED

30 passed in 1.31s
```

Nếu một test nào đó fail trên máy bạn, thứ tự chẩn đoán hợp lý là: (1) kiểm tra virtual environment
đã kích hoạt và `pip install -r requirements.txt` chạy thành công chưa, (2) kiểm tra dataset đã có
đúng vị trí `D:\TGMT\raw\kvasir-seg\images` và `masks` (mục Bước 6, chương 00) — hầu hết các test
liên quan `io_utils`/`pipeline` cần dataset thật tồn tại.

## Kết quả thật trên dataset Kvasir-SEG (1000 ảnh)

### Bước 1 — Split
```
train=700 val=150 test=150
```

### Bước 2 — Tuning (grid-search 27 tổ hợp, coarse-to-fine train→val)
```
best_params={'alpha': 0.7, 'otsu_bias': -10, 'morph_open_ksize': 2, 'morph_close_ksize': 3,
             'fg_ratio': 0.4, 'slic_n_segments': 150, 'slic_compactness': 10}
val_dice=0.4289
```

### Bước 3 — Đánh giá cuối cùng trên test split (150 ảnh, holdout thật sự)

`outputs/report.md`:

| Metric | Mean | Median | Std |
|---|---|---|---|
| Dice | 0.4140 | 0.4040 | 0.2586 |
| IoU | 0.2963 | 0.2532 | 0.2190 |
| Precision | 0.3836 | 0.2848 | 0.3173 |
| Recall | 0.6504 | 0.7268 | 0.3035 |

- `outputs/predictions/` — 150 file mask PNG.
- `outputs/failure_cases/` — 20 file overlay (5 ảnh × 4 nhóm lỗi: `under_segmentation`,
  `over_segmentation`, `boundary_noise`, `severe_failure`).

## Đọc kết quả thế nào

**Recall (0.65) cao hơn Precision (0.38) đáng kể.** Điều này có nghĩa: pipeline có xu hướng
**over-segment** (bắt rộng hơn polyp thật) nhiều hơn là bỏ sót. Điều này hợp lý về mặt kỹ thuật vì
Otsu + energy map chỉ dựa vào cường độ/texture, không có khái niệm "hình dạng polyp" — bất kỳ vùng
nào có cường độ/texture khác biệt với nền (nếp gấp mô, vùng viêm, vệt sáng còn sót) đều dễ bị gộp
nhầm vào polyp. Đây chính xác là điều bảng 4 nhóm lỗi ở chương 05 được thiết kế để phơi bày, và
`outputs/failure_cases/over_segmentation_*.png` cho bạn xem trực tiếp những ảnh minh hoạ cụ thể.

**So sánh với deep learning:** các baseline deep learning trên Kvasir-SEG (U-Net và các biến thể)
thường đạt Dice 0.80+ vì mạng học được đặc trưng hình dạng/ngữ cảnh polyp từ dữ liệu, còn pipeline cổ
điển ở đây chỉ dùng đặc trưng cường độ/texture cục bộ đã thiết kế tay — mức Dice ≈0.41 trên test là
một con số **hợp lý và có thể giải thích được** cho giới hạn của phương pháp cổ điển, không phải một
lỗi cài đặt.

## Danh sách toàn bộ file đã tạo, theo đúng thứ tự các chương

```
.gitignore, requirements.txt, pytest.ini, README.md
src/config.py, src/io_utils.py, src/preprocessing.py, src/frequency.py,
src/segmentation.py, src/evaluate.py, src/pipeline.py
scripts/split_dataset.py, scripts/tune_on_train.py, scripts/run_batch.py
app/streamlit_app.py
tests/test_*.py (10 file, 30 test case)
```

Mỗi file đều được tạo theo đúng chu trình TDD: viết test thất bại → xác nhận thất bại đúng lý do →
viết code tối thiểu → xác nhận test qua → commit. Toàn bộ pipeline chạy thật, không phải giả lập,
trên đúng dataset Kvasir-SEG 1000 ảnh.

## Sự cố thường gặp khi tự làm lại (troubleshooting)

| Triệu chứng | Nguyên nhân thường gặp | Cách sửa |
|---|---|---|
| `python : The term 'python' is not recognized...` | Python chưa được thêm vào PATH khi cài | Cài lại Python, tick "Add python.exe to PATH" (chương 00, Bước 1) |
| `.venv\Scripts\Activate.ps1 cannot be loaded because running scripts is disabled` | Execution Policy của PowerShell chặn script | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` rồi kích hoạt lại (chương 00, Bước 5) |
| `ModuleNotFoundError: No module named 'src'` khi chạy `pytest` | Thiếu `pytest.ini` hoặc chạy `pytest` từ sai thư mục | Xác nhận `pytest.ini` có dòng `pythonpath = .` (chương 01, Bước 4) và đang đứng ở `D:\TGMT` |
| `FileNotFoundError: Image not found` khi chạy test/script bất kỳ | Dataset chưa đặt đúng `D:\TGMT\raw\kvasir-seg\images` / `masks` | Xem lại chương 00, Bước 6 |
| `scripts.tune_on_train` chạy rất lâu | Đúng như thiết kế — grid-search hàng nghìn lượt pipeline cổ điển | Đợi vài phút; đây không phải lỗi (xem lý do coarse-to-fine ở chương 07) |
| Streamlit báo deprecation warning về `use_container_width` | Phiên bản Streamlit mới hơn bản đã dùng khi viết tài liệu | Đổi các lệnh gọi `.image(..., use_container_width=True)` thành `.image(..., width="stretch")` (đã áp dụng sẵn trong code ở chương 08) |

Đến đây bộ hướng dẫn cài đặt chi tiết đã hoàn tất — từ một máy Windows trống đến một pipeline
segmentation polyp cổ điển chạy đầy đủ, có test suite, có báo cáo kết quả, và có app demo tương tác.
