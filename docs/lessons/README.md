# Lộ trình học: Tái tạo Polyp Segmentation Pipeline từ đầu

Bộ bài học này hướng dẫn sinh viên tự cài đặt lại toàn bộ project (pipeline segmentation polyp
bằng xử lý ảnh cổ điển trên Kvasir-SEG) từ con số 0, theo đúng thứ tự luồng xử lý thật, đến khi
deploy thành công lên Streamlit Community Cloud.

## Cách dùng

- Học **đúng thứ tự 00 → 08** — mỗi bài build trực tiếp trên code đã viết ở bài trước, không thể
  nhảy cóc.
- Mỗi bài đều có: mục tiêu, vấn đề cần giải quyết, ý tưởng thuật toán (kèm giới hạn cố hữu), code
  mẫu đầy đủ theo từng hàm, lệnh chạy thử + kết quả mong đợi, lỗi thường gặp, và bài tiếp theo.
- Gõ lại code mẫu thay vì copy-paste thẳng — mục tiêu là hiểu, không chỉ chạy được.
- Sau mỗi bài có phần **Chạy thử & kiểm tra input/output** — luôn chạy `pytest` tương ứng và xác
  nhận đúng số lượng test PASS trước khi sang bài kế tiếp.

## Mục lục

| Bài | Nội dung | Kết quả đạt được |
|---|---|---|
| [00 — Setup & tổng quan](00-setup-tong-quan.md) | Cài môi trường, tải dataset, kiến trúc + data flow tổng | Môi trường sẵn sàng, hiểu bản đồ toàn bộ pipeline |
| [01 — Chia dữ liệu](01-chia-du-lieu.md) | `split_dataset.py`, tránh data leakage | `data/splits.json` (train 700 / val 150 / test 150) |
| [02 — Phase A: Tiền xử lý](02-phase-a-tien-xu-ly.md) | Specular removal, Bilateral, CLAHE, ROI | `core/phase_a.py` — 5 test pass |
| [03 — Phase C: FFT/Wavelet](03-phase-c-fft-wavelet.md) | FFT chẩn đoán, DWT VisuShrink, energy map | `core/phase_c.py` — 4 test pass |
| [04 — Phase B: Phân đoạn](04-phase-b-phan-doan.md) | Otsu, morphology, marker+watershed, SLIC 4-kênh | `core/phase_b.py` — 10 test pass |
| [05 — Phase D: Đánh giá](05-phase-d-danh-gia.md) | Dice/IoU/Precision/Recall, phân loại lỗi | `core/phase_d.py` — 5 test pass; `run_pipeline` hoàn chỉnh |
| [06 — Tune & Batch Eval](06-tune-va-batch-eval.md) | Đo polarity thực nghiệm, grid-search, đánh giá test | `outputs/best_params.json`, `metrics.csv`, `report.md` |
| [07 — Frontend Streamlit](07-frontend-streamlit.md) | App 4 tab tương tác | `streamlit run frontend/app.py` chạy local |
| [08 — Deploy Streamlit Cloud](08-deploy-streamlit-cloud.md) | Entrypoint, requirements/packages, push & deploy | URL public `https://<ten-app>.streamlit.app` |

## Sơ đồ luồng dữ liệu (ghi nhớ trước khi bắt đầu Bài 02)

```
INPUT ảnh RGB → Resize 256×256 → Specular Removal
        │  (rẽ nhánh — cả 2 nhánh nhận CÙNG ảnh despeckled)
        ├──────────────┬──────────────────
        ▼              ▼
   Bilateral→CLAHE   FFT → DWT level-3 →
   → ROI (Phase A)    VisuShrink → Energy map (Phase C)
        └──────┬───────┘
               ▼
   Otsu(ROI) → Morphology → Largest-CC → Fill-holes
               ▼
   Marker (Distance Transform, trọng số energy) → Watershed
               ▼
   SLIC (LAB + energy 4 kênh) → Contour → final_mask   (Phase B)
               ▼
   Dice/IoU/Precision/Recall, phân loại lỗi             (Phase D)
```

Chi tiết đầy đủ (giải thích từng mũi tên) ở [Bài 00](00-setup-tong-quan.md).

## Tài liệu tham khảo thêm

- `README.md` (gốc project) — kết quả đo thực tế trên tập test 150 ảnh.
- `docs/superpowers/specs/2026-07-27-polyp-segmentation-core-frontend-design.md` — spec thiết kế
  gốc, nguồn chân lý cho data flow.
- `docs/superpowers/plans/2026-07-27-polyp-segmentation-pipeline.md` — implementation plan chi
  tiết từng task (TDD, code đầy đủ) mà bộ bài học này dựa theo.
