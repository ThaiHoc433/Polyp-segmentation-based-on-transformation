# Thiết kế: Bộ bài học hướng dẫn tái tạo lại project (docs/lessons/)

Ngày: 2026-07-28

## Bối cảnh

Project `polyp-segmentation-pipeline` đã chạy thành công end-to-end (4 phase A/B/C/D, tune,
batch eval, frontend Streamlit, sẵn sàng deploy Cloud — xem `docs/superpowers/specs/2026-07-27-polyp-segmentation-core-frontend-design.md`
và `README.md`). Người dùng muốn có một bộ bài học dạng Markdown để **sinh viên tự cài đặt lại
toàn bộ project từ đầu**, theo đúng thứ tự luồng xử lý, hiểu được vấn đề + thuật toán + giới hạn
của thuật toán ở mỗi bước, tự chạy kiểm tra input/output, và kết thúc bằng việc deploy thành công
lên Streamlit Community Cloud.

Đây là tài liệu học tập, không phải thay đổi code. Không đụng vào `core/`, `scripts/`,
`frontend/` — chỉ đọc để trích xuất nội dung giảng dạy chính xác.

## Đối tượng & giả định

- Sinh viên đã học xử lý ảnh cơ bản (ảnh số, kênh màu, ngưỡng nhị phân, khái niệm Fourier ở mức
  nhập môn) — không cần giảng lại kiến thức nền, nhưng thuật toán cụ thể (Otsu, Watershed, SLIC,
  DWT VisuShrink, CLAHE) phải giải thích từ đầu.
- Sinh viên có Python cơ bản, biết dùng `pip`, `pytest`, dòng lệnh.
- Mỗi bài cho **code mẫu đầy đủ** (giống hệt code thật trong `core/`) kèm giải thích — không phải
  bài tập điền khuyết. Mục tiêu là hiểu + tái tạo đúng, không phải tự nghĩ ra thuật toán.

## Cấu trúc thư mục output

```
docs/lessons/
├── README.md                       # mục lục lộ trình, cách dùng bộ bài học
├── 00-setup-tong-quan.md
├── 01-chia-du-lieu.md
├── 02-phase-a-tien-xu-ly.md
├── 03-phase-c-fft-wavelet.md
├── 04-phase-b-phan-doan.md
├── 05-phase-d-danh-gia.md
├── 06-tune-va-batch-eval.md
├── 07-frontend-streamlit.md
└── 08-deploy-streamlit-cloud.md
```

Thứ tự file = thứ tự sinh viên thực hiện = đúng thứ tự cần thiết để build lại project (setup →
data → 3 phase lõi theo đúng data flow A→C song song →B → D đánh giá → tune/batch → frontend →
deploy).

## Khung chuẩn mỗi bài (áp dụng cho 02–08; 00/01/06 lược bớt mục không áp dụng)

1. **Mục tiêu bài học** — 2-4 câu: làm được gì, output này dùng ở đâu trong pipeline tổng.
2. **Vấn đề cần giải quyết** — mô tả cụ thể vấn đề ảnh y tế đặt ra (VD: đốm sáng specular do đèn
   nội soi phản chiếu dịch nhầy làm hỏng Otsu bước sau).
3. **Ý tưởng thuật toán** — giải thích thuật toán bằng lời + công thức toán tối thiểu cần thiết,
   lý do chọn thuật toán này, và **giới hạn/nhược điểm cố hữu** (không phải bug, là giới hạn lý
   thuyết — VD Otsu toàn cục không phân biệt được niêm mạc sáng tự nhiên với polyp thật).
4. **Các bước implement** — chia theo từng hàm nhỏ (đúng thứ tự gọi trong `run_phase_x`), mỗi
   hàm: code đầy đủ (copy chính xác từ `core/`) + giải thích dòng/tham số không hiển nhiên.
5. **Chạy thử & kiểm tra input/output** — lệnh `pytest tests/test_phase_x.py -v` kèm output số
   test PASS mong đợi (khớp implementation plan), cộng ít nhất 1 đoạn Python/REPL nhỏ để sinh
   viên tự in shape/giá trị/ảnh trung gian, không chỉ tin vào test xanh.
6. **Lỗi thường gặp** — 2-3 lỗi thực tế khi tự gõ lại (nhầm trục ROI, quên ép kiểu float32, áp
   dụng bilateral trên ảnh grayscale thay vì màu, quên `channel_axis` cho SLIC...).
7. **Kết nối sang bài tiếp theo** — output bài này là input bài nào, để sinh viên thấy mạch nối.

Nội dung thuật toán/số liệu phải khớp với những gì đã đo thực nghiệm trong README/spec gốc
(Dice 0.4003, over-segmentation do Otsu toàn cục, `watershed_fg_ratio=0.3`, `slic_energy_weight=0.6`
là *kết quả tune* — các file lesson dùng default `PipelineConfig` trong code mẫu, không hardcode
số đã tune, vì `tune_on_train.py` mới là nơi sinh ra số đó ở Bài 06).

## Nội dung từng bài (tóm tắt, nguồn trích)

| # | File | Nội dung chính | Nguồn |
|---|---|---|---|
| 00 | `00-setup-tong-quan.md` | Cài Python 3.13 + `requirements-dev.txt`, tải Kvasir-SEG vào `raw/kvasir-seg/`, giải thích cấu trúc `core/scripts/frontend/tests`, sơ đồ ASCII data flow tổng (A → C song song → B → D) | README.md, spec 2026-07-27 |
| 01 | `01-chia-du-lieu.md` | Vấn đề rò rỉ dữ liệu khi tune tham số trên tập test; giải pháp split 70/15/15 seed cố định; code `split_dataset.py` | `scripts/split_dataset.py` |
| 02 | `02-phase-a-tien-xu-ly.md` | Specular removal (threshold + inpaint TELEA), Bilateral filter, CLAHE trên kênh L (LAB), ROI mask (connected component lớn nhất + erode) | `core/phase_a.py`, `tests/test_phase_a.py` |
| 03 | `03-phase-c-fft-wavelet.md` | FFT 2D chẩn đoán nhiễu, DWT `db4` level-3, ước lượng sigma bằng MAD trên detail coeffs, ngưỡng VisuShrink, soft-threshold, energy map chuẩn hoá [0,1] | `core/phase_c.py`, `tests/test_phase_c.py` |
| 04 | `04-phase-b-phan-doan.md` | Otsu trong ROI (chọn polarity BINARY/INV), morphology open→close, keep-largest-CC ưu tiên gần tâm, fill holes, Distance Transform + energy-weighted marker, Watershed, SLIC 4-kênh (LAB norm + energy*weight), majority vote, contour | `core/phase_b.py`, `tests/test_phase_b.py` |
| 05 | `05-phase-d-danh-gia.md` | Công thức Dice/IoU/Precision/Recall/Specificity từ TP/FP/FN/TN, cây quyết định `classify_failure`, giải thích vì sao Precision thấp hơn Recall trong project thật (over-segmentation) | `core/phase_d.py`, `tests/test_phase_d.py`, README |
| 06 | `06-tune-va-batch-eval.md` | Đo polarity Otsu thực nghiệm trên train (so trung bình pixel polyp vs nền), grid-search `fg_ratio`×`energy_weight` trên subsample train chọn theo Dice val, batch eval trên test → `metrics.csv`/`report.md`, xuất ảnh từng bước + montage cho báo cáo | `scripts/tune_on_train.py`, `run_batch.py`, `export_report_images.py`, `core/reporting.py` |
| 07 | `07-frontend-streamlit.md` | Kiến trúc 4-tab Streamlit, slider tham số Phase B live, hiển thị overlay TP/FP/FN, đọc `outputs/metrics.csv` tổng hợp | `frontend/app.py` |
| 08 | `08-deploy-streamlit-cloud.md` | `streamlit_app.py` (runpy entrypoint), tách `requirements.txt`/`requirements-dev.txt`, `packages.txt` (libgl1/libglib2.0-0), `.streamlit/config.toml`, quy trình push GitHub + New app trên share.streamlit.io, lỗi `libGL.so.1` thường gặp và cách sửa | `streamlit_app.py`, `packages.txt`, README |

`docs/lessons/README.md` là mục lục: bảng 9 bài + 1 dòng mô tả + link, cộng lưu ý "học theo đúng
thứ tự, mỗi bài build trên code đã có ở bài trước".

## Testing / xác nhận nội dung

Không có test tự động cho tài liệu — xác nhận bằng cách đối chiếu từng lệnh `pytest`/CLI nêu
trong lesson với lệnh thật đã chạy trong implementation plan (`docs/superpowers/plans/2026-07-27-polyp-segmentation-pipeline.md`)
và README, đảm bảo số lượng test PASS và tên hàm khớp chính xác với code hiện có trong `core/`.

## Ngoài phạm vi

- Không sửa code trong `core/scripts/frontend/tests`.
- Không tự động push/deploy — Bài 08 dừng ở "sẵn sàng deploy", việc bấm nút trên share.streamlit.io
  là hành động của sinh viên.
- Không viết bài tập trắc nghiệm/quiz — chỉ hướng dẫn cài đặt + chạy + hiểu.
