# Hướng dẫn cài đặt & dựng lại project từ đầu đến cuối

Bộ tài liệu này viết lại chi tiết hơn nội dung trong `docs/lessons/00`–`08`, dành cho người **bắt
đầu từ một máy tính trống** (chưa cài Python, chưa cài Git, chưa có project) và muốn tự tay dựng
lại toàn bộ pipeline segmentation polyp cổ điển (Kvasir-SEG) — `core/ + scripts/ + frontend/` —
từng bước một, đến khi deploy được lên Streamlit Community Cloud.

Khác biệt so với `docs/lessons/`:
- Thêm hẳn một chương (00) hướng dẫn cài Python 3.13+, Git, virtual environment, tải dataset —
  những thứ bản gốc giả định người đọc đã có sẵn.
- Mỗi lệnh shell được ghi cho **cả PowerShell lẫn Git Bash**.
- Gộp các bước tạo file + giải thích + chạy test + commit thành một quy trình liền mạch, đánh số
  theo đúng thứ tự gõ lệnh thực tế.
- Toàn bộ code trong tài liệu này **giống hệt** mã nguồn thật trong `core/`, `scripts/`,
  `frontend/` của project — có thể đối chiếu trực tiếp.

## Mục lục

| # | File | Nội dung |
|---|------|----------|
| 00 | [00-chuan-bi-moi-truong.md](00-chuan-bi-moi-truong.md) | Cài Python 3.13+, Git, tạo virtual environment, tải dataset Kvasir-SEG |
| 01 | [01-khoi-tao-cau-truc-du-an.md](01-khoi-tao-cau-truc-du-an.md) | `git init`, khung thư mục `core/scripts/frontend/tests`, `.gitignore`, `requirements.txt`/`requirements-dev.txt`, `packages.txt`, `pytest.ini`, `core/config.py` |
| 02 | [02-chia-du-lieu.md](02-chia-du-lieu.md) | `scripts/split_dataset.py` — train/val/test 70/15/15, tránh data leakage |
| 03 | [03-phase-a-tien-xu-ly.md](03-phase-a-tien-xu-ly.md) | `core/phase_a.py` — resize, specular removal, bilateral, CLAHE, ROI mask |
| 04 | [04-phase-c-fft-wavelet.md](04-phase-c-fft-wavelet.md) | `core/phase_c.py` — FFT chẩn đoán, DWT VisuShrink, energy map |
| 05 | [05-phase-b-phan-doan.md](05-phase-b-phan-doan.md) | `core/phase_b.py` — Otsu, morphology, marker+watershed, SLIC 4 kênh |
| 06 | [06-phase-d-danh-gia.md](06-phase-d-danh-gia.md) | `core/phase_d.py` — Dice/IoU/Precision/Recall/Specificity, phân loại lỗi, nối `core/__init__.py::run_pipeline` |
| 07 | [07-tune-va-batch-eval.md](07-tune-va-batch-eval.md) | `core/reporting.py`, `scripts/tune_on_train.py`, `scripts/run_batch.py`, `scripts/export_report_images.py` |
| 08 | [08-frontend-streamlit.md](08-frontend-streamlit.md) | `frontend/app.py` — app 4 tab tương tác |
| 09 | [09-deploy-streamlit-cloud.md](09-deploy-streamlit-cloud.md) | `streamlit_app.py`, `packages.txt`, `.streamlit/config.toml`, push & deploy |
| 10 | [10-chay-toan-bo-va-kiem-tra-cuoi.md](10-chay-toan-bo-va-kiem-tra-cuoi.md) | Chạy end-to-end, toàn bộ test suite, đọc kết quả, troubleshooting |

## Sơ đồ luồng dữ liệu (ghi nhớ trước khi bắt đầu)

```
INPUT ảnh RGB → Resize 256×256 → Specular Removal
        │  (điểm rẽ nhánh — CẢ HAI nhánh dưới đây nhận CÙNG ảnh vừa despeckled)
        ├──────────────┬──────────────────
        ▼              ▼
   Bilateral→CLAHE   FFT (chẩn đoán) → DWT level-3 →
   → ROI (Phase A)    VisuShrink → Energy map (Phase C)
        └──────┬───────┘
               ▼
   Otsu(ROI) → Morphology → Largest-CC (ưu tiên gần tâm) → Fill-holes
               ▼
   Marker (Distance Transform, trọng số energy) → Watershed
               ▼
   SLIC (LAB + energy 4 kênh) → Contour → final_mask   (Phase B)
               ▼
   Dice/IoU/Precision/Recall/Specificity, phân loại lỗi   (Phase D)
```

**Điểm quan trọng nhất, nhắc lại xuyên suốt các chương:** Phase A và Phase C chạy **song song
thật sự** — cả hai cùng nhận ảnh ngay-sau-specular-removal (`despeckled`), không phải A chạy xong
rồi C mới chạy trên kết quả CLAHE của A. Nhầm chỗ này là lỗi phổ biến nhất khi tự tái tạo pipeline.

## Quy ước dùng trong toàn bộ tài liệu

- **Thư mục gốc dự án**: `D:\TGMT_final` (PowerShell) tương đương `/d/TGMT_final` (Git Bash).
- Mỗi bước code đều theo chu trình **TDD**: viết test → chạy test, xác nhận **FAIL** đúng lý do →
  viết code tối thiểu để test **PASS** → commit.
- Khối lệnh có tiêu đề `PowerShell:` chạy trong PowerShell, khối `Git Bash:` chạy trong Git Bash —
  chỉ lệnh tạo thư mục/file khác cú pháp, lệnh `git`/`python`/`pip`/`pytest` giống hệt nhau.
- Nguyên tắc thiết kế xuyên suốt project: **mọi thuật toán chỉ được viết một lần trong `core/`**;
  `scripts/` và `frontend/app.py` chỉ gọi lại `core`, không viết logic xử lý ảnh riêng — đây là lý
  do project không có `backend/`.
