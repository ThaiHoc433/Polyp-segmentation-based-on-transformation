# 10 — Chạy toàn bộ end-to-end & kiểm tra cuối

Đến đây toàn bộ mã nguồn đã được viết (chương 00–09). Chương này gom lại quy trình chạy một lượt
từ đầu đến cuối trên một máy vừa cài xong, cộng cách đọc kết quả và bảng troubleshooting.

## README.md ở gốc dự án

Xác nhận (hoặc tạo) `D:\TGMT_final\README.md`:

```markdown
# Polyp Segmentation Pipeline (Kvasir-SEG) — xử lý ảnh cổ điển

Pipeline segmentation polyp bằng xử lý ảnh cổ điển (không deep learning), 4 phase:
Preprocessing (A) → FFT/Wavelet song song (C) → Segmentation (B) → Evaluation (D).
Cấu trúc `core/ notebooks/ frontend/`.

## Cài đặt

\`\`\`bash
pip install -r requirements-dev.txt
\`\`\`

## Chạy end-to-end

\`\`\`bash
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
\`\`\`

## Chạy test

\`\`\`bash
python -m pytest -v
\`\`\`
```

## Chạy toàn bộ 5 bước, từ đầu, trên PowerShell

Đảm bảo virtual environment đang kích hoạt (`(.venv)` ở đầu dòng lệnh), rồi từ `D:\TGMT_final`:

```powershell
# 1. Chia train/val/test
python -m scripts.split_dataset

# 2. Tune tham số (mất vài phút)
python -m scripts.tune_on_train

# 3. Đánh giá trên tập test
python -m scripts.run_batch test

# 4. Xuất ảnh từng bước cho 1 ảnh cụ thể
python -m scripts.export_report_images cju15ptjtppz40988odsm9azx

# 5. Mở app demo tương tác
streamlit run frontend/app.py
```

## Chạy toàn bộ test suite

```powershell
python -m pytest -v
```

Kỳ vọng theo từng module (30 test case nếu tính cả `test_pipeline_smoke.py`, hoặc 29 passed + 1
skipped nếu chưa có `raw/kvasir-seg/` trên máy):

| File test | Số lượng | Ghi chú |
|---|---|---|
| `tests/test_phase_a.py` | 5 passed | dùng ảnh tổng hợp, không cần dataset thật |
| `tests/test_phase_c.py` | 4 passed | dùng ảnh tổng hợp |
| `tests/test_phase_b.py` | 10 passed | dùng ảnh tổng hợp |
| `tests/test_phase_d.py` | 5 passed | tính tay được, không phụ thuộc ảnh |
| `tests/test_reporting.py` | 3 passed | dùng `tmp_path`, không đụng `outputs/` thật |
| `tests/test_pipeline_smoke.py` | 1 passed / 1 skipped | cần `raw/kvasir-seg/` mới chạy thật |

Nếu một test fail trên máy bạn, thứ tự chẩn đoán hợp lý: (1) virtual environment đã kích hoạt và
`pip install -r requirements-dev.txt` chạy thành công chưa, (2) dataset đã đúng vị trí
`raw/kvasir-seg/images` và `masks` (chương 00) — cần cho `test_pipeline_smoke.py` và mọi script.

## Kết quả thật trên dataset Kvasir-SEG (1000 ảnh, đo trên máy phát triển project)

### Bước 1 — Split
```
train=700 val=150 test=150
```

### Bước 2 — Tune

```
Polyp sáng hơn nền ở 57/60 ảnh -> otsu_invert=False
...
Best: fg_ratio=0.3 energy_weight=0.6
Dice trên val (toàn bộ, 150 ảnh) = 0.4085
```

### Bước 3 — Đánh giá cuối cùng trên 150 ảnh test (holdout thật sự)

| Metric | Mean |
|---|---|
| Dice | 0.4003 |
| IoU | 0.2900 |
| Precision | 0.3840 |
| Recall | 0.6026 |

39.3% ảnh đạt Dice ≥ 0.5; 20.7% ảnh fail nặng (Dice < 0.10, thường do polyp phẳng cùng tông màu
niêm mạc — giới hạn cố hữu của ngưỡng Otsu toàn cục, không phải bug).

## Đọc kết quả thế nào

**Precision (0.384) thấp hơn Recall (0.6026) đáng kể** — pipeline có xu hướng **over-segment**:
tìm được phần lớn polyp thật nhưng cũng gắn nhãn polyp cho khá nhiều vùng không phải polyp (niêm
mạc sáng tự nhiên, tàn dư specular). Đây là hệ quả trực tiếp của giới hạn lý thuyết đã nêu ở
chương 05: Otsu là ngưỡng cường độ toàn cục hai lớp, không có khái niệm "hình dạng polyp" hay ngữ
cảnh mô học — bất kỳ vùng nào đủ sáng theo đúng polarity đã đo đều có nguy cơ bị gộp nhầm.

**39.3%/20.7%** (ảnh đạt Dice≥0.5 / ảnh fail nặng Dice<0.10) mô tả rõ hơn mean/median: phân phối
Dice của pipeline này **không đối xứng** — một nhóm ảnh dễ (biên polyp rõ, tương phản tốt) đạt Dice
khá cao, trong khi nhóm polyp phẳng cùng tông màu niêm mạc gần như luôn fail nặng vì vi phạm giả
định hai lớp tách biệt của Otsu.

**So sánh với deep learning:** các baseline U-Net và biến thể trên Kvasir-SEG thường đạt Dice
0.80+ vì mạng học được đặc trưng hình dạng/ngữ cảnh polyp từ dữ liệu, còn pipeline cổ điển ở đây
chỉ dùng đặc trưng cường độ/texture cục bộ thiết kế tay — Dice ≈0.40 là con số hợp lý, giải thích
được cho giới hạn của phương pháp cổ điển, không phải lỗi cài đặt.

## Danh sách toàn bộ file đã tạo, theo đúng thứ tự các chương

```
.gitignore, requirements.txt, requirements-dev.txt, packages.txt, pytest.ini, README.md
core/config.py, core/phase_a.py, core/phase_c.py, core/phase_b.py, core/phase_d.py,
core/reporting.py, core/__init__.py
scripts/split_dataset.py, scripts/tune_on_train.py, scripts/run_batch.py,
scripts/export_report_images.py
frontend/app.py
streamlit_app.py, .streamlit/config.toml
tests/test_*.py (6 file)
samples/images/, samples/masks/ (2 cặp ảnh mẫu)
```

Mỗi file `core/` đều được tạo theo đúng chu trình TDD: viết test thất bại → xác nhận thất bại đúng
lý do → viết code tối thiểu → xác nhận test qua → commit. Toàn bộ pipeline chạy thật, không giả
lập, trên đúng dataset Kvasir-SEG 1000 ảnh.

## Sự cố thường gặp khi tự làm lại (troubleshooting tổng hợp)

| Triệu chứng | Nguyên nhân thường gặp | Cách sửa |
|---|---|---|
| `python : The term 'python' is not recognized...` | Python chưa thêm vào PATH khi cài | Cài lại, tick "Add python.exe to PATH" (chương 00) |
| `.venv\Scripts\Activate.ps1 cannot be loaded because running scripts is disabled` | Execution Policy PowerShell chặn script | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` (chương 00) |
| `ModuleNotFoundError: No module named 'core'` khi chạy `pytest` hoặc `scripts.xxx` | Thiếu `pytest.ini`, hoặc chạy script không dùng `-m`, hoặc sai thư mục | Xác nhận `pytest.ini` có `pythonpath = .` (chương 01); luôn chạy `python -m scripts.xxx` từ `D:\TGMT_final` |
| `split_dataset.py` in ra `train=0 val=0 test=0` | Sai tên thư mục dataset (viết hoa, hoặc `bkai-igh...`) | Kiểm tra đúng `raw/kvasir-seg/images` và `raw/kvasir-seg/masks` (chữ thường, chương 00) |
| Energy map "lật trục" hoặc lệch bất thường | `cv2.resize(band_energy, (w, h))` bị nhầm `(h, w)` | OpenCV nhận `(width, height)`, ngược NumPy shape — xem chương 04 |
| Otsu cho mask gần như toàn ảnh hoặc gần như rỗng ở mọi ảnh | `otsu_invert` sai polarity | Chạy lại `scripts.tune_on_train` để đo lại thực nghiệm (chương 07), đừng đoán bằng mắt |
| `scripts.tune_on_train` chạy rất lâu | Đúng thiết kế — grid-search 9 tổ hợp trên nhiều ảnh | Đợi vài phút; nếu quá lâu, kiểm tra có nhầm `train_ids` (700 ảnh) thay vì `train_sub` (60 ảnh) không |
| `libGL.so.1: cannot open shared object file` (Linux/Cloud) | Dùng `opencv-python` thay vì `opencv-python-headless`, hoặc thiếu `packages.txt` | Chỉ giữ `opencv-python-headless` trong `requirements.txt`; xác nhận `packages.txt` ở gốc repo (chương 09) |
| App Streamlit Cloud deploy xong nhưng sidebar trống | Quên commit `samples/`, hoặc `.gitignore` chặn nhầm | `git add samples/`; kiểm tra `.gitignore` chỉ chặn `raw/` (chương 09) |
| Streamlit báo deprecation warning `use_container_width` | Phiên bản Streamlit mới hơn | Đổi thành `width="stretch"` (đã áp dụng sẵn trong code chương 08) |

Đến đây bộ hướng dẫn cài đặt chi tiết đã hoàn tất — từ một máy Windows trống đến một pipeline
segmentation polyp cổ điển chạy đầy đủ 4 phase, có test suite, có báo cáo kết quả, có app demo
tương tác, và deploy được công khai trên Streamlit Community Cloud.
