# 01 — Khởi tạo cấu trúc dự án & module nền tảng

## Kiến trúc tổng thể

```
TGMT_final/
├── raw/kvasir-seg/{images,masks}/   # dataset gốc (1000 ảnh + 1000 mask), KHÔNG commit git
├── samples/{images,masks}/          # 2 ảnh mẫu (1 dễ, 1 khó) — dùng cho demo/notebook/test
├── data/splits.json                 # train/val/test cố định (chương 02)
├── core/                            # THUẬT TOÁN THUẦN — không phụ thuộc UI, không phụ thuộc script
│   ├── config.py                    # PipelineConfig: mọi tham số tunable ở MỘT chỗ
│   ├── phase_a.py                   # Tiền xử lý
│   ├── phase_c.py                   # FFT / Wavelet (nhánh song song với B)
│   ├── phase_b.py                   # Otsu → Watershed → SLIC (phân đoạn)
│   ├── phase_d.py                   # Metric + phân loại lỗi
│   ├── reporting.py                 # Lưu ảnh từng bước / ảnh montage (dùng chung script + notebook)
│   └── __init__.py                  # run_pipeline() nối A → C → B, prepare_gt()
├── scripts/                         # CLI mỏng, chỉ orchestrate — gọi lại core, không viết logic mới
│   ├── split_dataset.py
│   ├── tune_on_train.py
│   ├── run_batch.py
│   └── export_report_images.py
├── notebooks/01_pipeline_research.ipynb
├── frontend/app.py                  # Streamlit — import core trực tiếp
├── streamlit_app.py                 # entrypoint cho Streamlit Cloud
└── tests/                           # 1 file test / 1 module core
```

**Vì sao không có `backend/`?** `core/` đã là tập hàm thuần (nhận mảng NumPy, trả mảng NumPy +
dataclass kết quả), không giữ state, không cần server. `scripts/` và `frontend/app.py` đều import
thẳng `core` trong cùng tiến trình Python — không cần lớp API trung gian.

## Bước 1 — Khởi tạo git & khung thư mục

PowerShell:
```powershell
Set-Location D:\TGMT_final
git init
New-Item -ItemType Directory -Force -Path core, scripts, frontend, tests, data, outputs, notebooks, samples\images, samples\masks
```

Git Bash:
```bash
cd /d/TGMT_final
git init
mkdir -p core scripts frontend tests data outputs notebooks samples/images samples/masks
```

## Bước 2 — `.gitignore`

```
__pycache__/
*.pyc
.pytest_cache/
.venv/
raw/
outputs/
data/splits.json
```

*Tại sao `raw/` bị bỏ qua:* dataset gốc (1000+ ảnh, dung lượng lớn) không nên commit vào git.
*Tại sao `samples/` KHÔNG nằm trong danh sách trên:* 2 ảnh mẫu trong `samples/` phải được commit —
đây là dữ liệu duy nhất app có trên Streamlit Cloud (không có `raw/` ở đó). Một lỗi thường gặp khi
tự viết `.gitignore` là dùng pattern quá rộng (`*.jpg`) vô tình chặn luôn `samples/` — luôn kiểm tra
`.gitignore` chỉ chặn `raw/`, không chặn `samples/`.

## Bước 3 — `requirements.txt` và `requirements-dev.txt`

`requirements.txt` (đủ để **chạy** ứng dụng — Cloud sẽ cài đúng file này):
```
opencv-python-headless
numpy
scipy
scikit-image
PyWavelets
streamlit
pandas
matplotlib
```

*Tại sao `opencv-python-headless` chứ không phải `opencv-python`:* cả hai cung cấp cùng API
`cv2.*`, khác biệt duy nhất là bản headless không kèm thành phần GUI (`cv2.imshow`...) mà project
này chưa từng dùng — mọi hiển thị đều qua Streamlit hoặc `matplotlib` lưu file. Bản đầy đủ phụ
thuộc thư viện đồ hoạ hệ thống (`libGL.so.1`) chỉ có sẵn trên máy có màn hình, gây lỗi ngay khi
`import cv2` trên môi trường Cloud không có display (chi tiết ở chương 09).

`requirements-dev.txt` (dùng khi phát triển local — thêm test/notebook):
```
-r requirements.txt
pytest
jupyter
ipykernel
```

Cài đặt (dùng bản dev khi code local):
```powershell
pip install -r requirements-dev.txt
```

Kiểm tra:
```powershell
python -c "import cv2, numpy, scipy, skimage, pywt, streamlit, pandas, matplotlib, pytest; print('OK')"
```

## Bước 4 — `packages.txt` (chuẩn bị sẵn từ đầu cho bước deploy ở chương 09)

```
libgl1
libglib2.0-0
```

Tạo sẵn file này ngay từ bây giờ dù chưa cần trên máy Windows local — Streamlit Cloud đọc file này
để `apt-get install` các thư viện hệ thống mà `scikit-image`/`matplotlib` cần gián tiếp, ngay cả
khi đã dùng bản `opencv-python-headless`.

## Bước 5 — `pytest.ini`

```ini
[pytest]
pythonpath = .
```

*Tại sao cần dòng này:* các file test dùng `from core import ...`. Không có `pythonpath = .`,
pytest không tự thêm thư mục gốc project vào `sys.path`.

## Bước 6 — Package markers

PowerShell:
```powershell
New-Item -ItemType File -Path core\__init__.py, scripts\__init__.py
```

Git Bash:
```bash
touch core/__init__.py scripts/__init__.py
```

`core/__init__.py` sẽ được viết đầy đủ ở chương 06 (chứa `run_pipeline`) — để trống ở bước này.

## Bước 7 — `core/config.py` (module nền tảng — mọi tham số tunable ở MỘT chỗ)

Không cần test riêng cho file này (chỉ là một `dataclass` khai báo giá trị mặc định, không có
logic để kiểm tra) — nhưng đây là module **mọi phase khác đều import**, nên viết trước tiên.

```python
# core/config.py
from dataclasses import dataclass


@dataclass
class PipelineConfig:
    resize_to: tuple[int, int] = (256, 256)
    specular_thresh: int = 240
    clahe_clip: float = 2.0
    roi_dark_thresh: int = 25
    wavelet_name: str = "db4"
    wavelet_level: int = 3
    otsu_invert: bool = False
    morph_open_kernel: int = 2
    morph_close_kernel: int = 3
    watershed_fg_ratio: float = 0.4
    slic_n_segments: int = 100
    slic_compactness: float = 10.0
    slic_energy_weight: float = 0.3
    slic_vote_threshold: float = 0.5
```

**Giải thích:** mỗi tham số có một giá trị mặc định hợp lý ngay từ đầu (không phải giá trị "để
trống rồi tune sau") — `otsu_invert`, `watershed_fg_ratio`, `slic_energy_weight` là 3 tham số sẽ
được đo/tune bằng dữ liệu thật ở chương 07 (`tune_on_train.py`); các tham số còn lại
(`specular_thresh`, `clahe_clip`, `roi_dark_thresh`, `wavelet_name`, `wavelet_level`,
`morph_open_kernel`, `morph_close_kernel`) là hằng số cố định dựa trên đặc tính vật lý của ảnh nội
soi và không nằm trong lưới grid-search (giữ không gian tìm kiếm nhỏ).

Commit:
```powershell
git add .gitignore requirements.txt requirements-dev.txt packages.txt pytest.ini core/__init__.py core/config.py scripts/__init__.py
git commit -m "chore: scaffold project structure and config"
```

Tiếp theo: `02-chia-du-lieu.md`.
