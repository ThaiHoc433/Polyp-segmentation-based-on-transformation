# Polyp Segmentation Pipeline (Kvasir-SEG) — xử lý ảnh cổ điển

Pipeline segmentation polyp bằng xử lý ảnh cổ điển (không deep learning), 4 phase:
Preprocessing (A) → FFT/Wavelet song song (C) → Segmentation (B) → Evaluation (D).
Cấu trúc `core/ notebooks/ frontend/` — xem `docs/superpowers/specs/` để biết thiết kế chi tiết.

## Cài đặt

```bash
pip install -r requirements-dev.txt
```

## Chạy end-to-end

```bash
# 1. Chia train/val/test (70/15/15, seed cố định)
python -m scripts.split_dataset

# 2. Tune tham số (đo polarity Otsu thực nghiệm + grid-search fg_ratio/energy_weight)
python -m scripts.tune_on_train

# 3. Đánh giá trên tập test (dùng tham số đã tune)
python -m scripts.run_batch test

# 4. Xuất ảnh từng bước cho báo cáo (ảnh lẻ có nhãn + montage)
python -m scripts.export_report_images <image_id>

# 5. Mở app demo tương tác
streamlit run frontend/app.py
```

## Kết quả đo được trên tập test (150 ảnh)

| Metric | Mean |
|---|---|
| Dice | 0.4003 |
| IoU | 0.2900 |
| Precision | 0.3840 |
| Recall | 0.6026 |

Precision thấp hơn Recall → pipeline có xu hướng **over-segment** (Otsu toàn cục không phân biệt
được niêm mạc sáng tự nhiên với polyp thật) — xem `docs/superpowers/specs/` mục "Ghi chú số liệu".
Đo thực nghiệm trên tập train xác nhận polyp sáng hơn nền ở 57/60 ảnh mẫu → dùng `THRESH_BINARY`
(không invert), tham số tốt nhất: `watershed_fg_ratio=0.3`, `slic_energy_weight=0.6`.

39.3% ảnh đạt Dice ≥ 0.5; 20.7% ảnh fail nặng (Dice < 0.10, thường do polyp phẳng cùng tông màu
niêm mạc — giới hạn cố hữu của ngưỡng Otsu toàn cục, không phải bug).

## Output sinh ra ở `outputs/`

- `best_params.json` — tham số tốt nhất từ `tune_on_train.py`.
- `metrics.csv` — Dice/IoU/Precision/Recall + nhãn lỗi cho từng ảnh test.
- `report.md` — thống kê tổng hợp.
- `<image_id>/phase_a/`, `phase_b/`, `phase_c/`, `phase_d/` — ảnh từng bước có nhãn (từ `export_report_images.py`).
- `<image_id>/montage_*.png` — ảnh ghép lưới tổng quan mỗi phase, dùng trực tiếp trong báo cáo.

## Deploy lên Streamlit Community Cloud

1. Push repo này lên GitHub (public, hoặc cấp quyền private cho Streamlit).
2. Vào https://share.streamlit.io → **New app** → chọn repo, branch `main`, main file path `streamlit_app.py`.
3. Streamlit Cloud cài `requirements.txt` (pip) + `packages.txt` (apt: `libgl1`, `libglib2.0-0`) tự động.
4. URL dạng `https://<tên-app>.streamlit.app`, tự rebuild mỗi lần `git push` lên `main`.

`raw/kvasir-seg/` (dataset đầy đủ) không được commit — `samples/` (2 ảnh mẫu: 1 ca dễ Dice 0.91,
1 ca khó Dice 0.0) đủ để app chạy demo trên Cloud mà không cần toàn bộ dataset.

## Chạy test

```bash
python -m pytest -v
```
