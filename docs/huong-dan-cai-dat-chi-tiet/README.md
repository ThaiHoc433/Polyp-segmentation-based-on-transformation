# Hướng dẫn cài đặt & dựng lại project từ đầu đến cuối

Bộ tài liệu này viết lại chi tiết hơn nội dung trong `docs/tutorial/00`–`08`, dành cho người
**bắt đầu từ một máy tính trống** (chưa cài Python, chưa cài Git, chưa có project) và muốn tự tay
dựng lại toàn bộ pipeline segmentation polyp cổ điển (Kvasir-SEG) từng bước một, hiểu rõ **vì sao**
mỗi bước tồn tại chứ không chỉ copy-paste lệnh.

Khác biệt so với `docs/tutorial/`:
- Thêm hẳn một chương (00) hướng dẫn cài Python, Git, virtual environment, tải dataset — những thứ
  bản gốc giả định người đọc đã có sẵn.
- Mỗi lệnh shell được ghi cho **cả PowerShell lẫn Git Bash** (môi trường làm việc trên Windows
  thường dùng một trong hai, cú pháp tạo thư mục/file khác nhau).
- Gộp các bước tạo file + giải thích + chạy test + commit thành một quy trình liền mạch, đánh số
  theo đúng thứ tự gõ lệnh thực tế, để có thể làm theo từ trên xuống dưới mà không phải nhảy qua lại.

## Mục lục

| # | File | Nội dung |
|---|------|----------|
| 00 | [00-chuan-bi-moi-truong.md](00-chuan-bi-moi-truong.md) | Cài Python, Git, tạo virtual environment, tải dataset Kvasir-SEG |
| 01 | [01-khoi-tao-cau-truc-du-an.md](01-khoi-tao-cau-truc-du-an.md) | `git init`, khung thư mục, `.gitignore`, `requirements.txt`, `pytest.ini`, `src/config.py`, `src/io_utils.py`, `scripts/split_dataset.py` |
| 02 | [02-phase-a-preprocessing.md](02-phase-a-preprocessing.md) | `src/preprocessing.py` — resize, khử vệt sáng, bilateral filter, CLAHE, ROI mask |
| 03 | [03-phase-c-fft-wavelet.md](03-phase-c-fft-wavelet.md) | `src/frequency.py` — FFT spectrum, tỉ lệ năng lượng tần số cao, khử nhiễu wavelet |
| 04 | [04-phase-b-segmentation.md](04-phase-b-segmentation.md) | `src/segmentation.py` — Otsu, morphology, watershed, SLIC |
| 05 | [05-phase-d-evaluation.md](05-phase-d-evaluation.md) | `src/evaluate.py` — Dice/IoU/Precision/Recall + phân loại 4 nhóm lỗi |
| 06 | [06-pipeline-tong-hop.md](06-pipeline-tong-hop.md) | `src/pipeline.py` — ghép A → C → B → D thành một luồng duy nhất |
| 07 | [07-tuning-va-danh-gia-hang-loat.md](07-tuning-va-danh-gia-hang-loat.md) | `scripts/tune_on_train.py`, `scripts/run_batch.py` |
| 08 | [08-app-streamlit.md](08-app-streamlit.md) | `app/streamlit_app.py` — demo 4 tab |
| 09 | [09-chay-toan-bo-va-kiem-tra-cuoi.md](09-chay-toan-bo-va-kiem-tra-cuoi.md) | Chạy end-to-end, chạy toàn bộ test suite, đọc kết quả |

## Quy ước dùng trong toàn bộ tài liệu

- **Thư mục gốc dự án**: `D:\TGMT` (PowerShell) tương đương `/d/TGMT` (Git Bash).
- Mỗi bước code đều theo chu trình **TDD**: viết test → chạy test, xác nhận **FAIL** đúng lý do →
  viết code tối thiểu để test **PASS** → commit. Đây không phải thủ tục hình thức — thấy test fail
  đúng lý do trước khi viết code là cách duy nhất để biết chắc test đó thật sự kiểm tra được thứ bạn
  nghĩ nó kiểm tra.
- Khối lệnh có tiêu đề `PowerShell:` chạy trong PowerShell (shell mặc định trên Windows), khối có
  tiêu đề `Git Bash:` chạy trong Git Bash (cài kèm Git for Windows). Lệnh `git`, `python`, `pip`,
  `pytest` giống hệt nhau ở cả hai — chỉ lệnh tạo thư mục/file (`mkdir`, `touch`) khác cú pháp.
- Toàn bộ mã nguồn Python trong tài liệu này **giống hệt** mã nguồn thật đang có trong `src/`,
  `scripts/`, `app/`, `tests/` của project — có thể đối chiếu trực tiếp.
