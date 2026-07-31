# 00 — Chuẩn bị môi trường (từ một máy Windows trống)

Chương này dành cho trường hợp máy **chưa có gì cả**. Nếu máy bạn đã có sẵn Python 3.13+ và Git,
lướt nhanh xuống mục "Bước 5 — Tạo virtual environment".

## Bước 1 — Cài Python 3.13+

Project yêu cầu Python 3.13 trở lên (cú pháp type hint kiểu `tuple[int, int]` và `str | None` dùng
trong `core/` chỉ hoạt động từ Python 3.10+, và project được phát triển/test trên 3.13).

PowerShell:
```powershell
winget install --id Python.Python.3.13 --source winget
```

Hoặc tải thủ công tại https://www.python.org/downloads/ — **nhớ tick "Add python.exe to PATH"**
ở màn hình cài đặt đầu tiên.

Đóng và mở lại terminal, kiểm tra:
```powershell
python --version
python -m pip --version
```

## Bước 2 — Cài Git

```powershell
winget install --id Git.Git --source winget
```

Kiểm tra (mở terminal mới trước):
```powershell
git --version
```

Cấu hình danh tính commit lần đầu (một lần cho cả máy):
```powershell
git config --global user.name "Tên của bạn"
git config --global user.email "email@cua-ban.com"
```

## Bước 3 — (Tuỳ chọn) VS Code + Jupyter

Tải tại https://code.visualstudio.com/, cài thêm extension **Python** và **Jupyter** (project có
`notebooks/01_pipeline_research.ipynb` — cần extension Jupyter nếu muốn mở trực tiếp trong VS Code).

## Bước 4 — Tạo thư mục dự án

PowerShell:
```powershell
New-Item -ItemType Directory -Force -Path D:\TGMT_final
Set-Location D:\TGMT_final
```

Git Bash:
```bash
mkdir -p /d/TGMT_final
cd /d/TGMT_final
```

Từ đây trở đi, mọi lệnh trong toàn bộ tài liệu chạy từ bên trong `D:\TGMT_final`.

## Bước 5 — Tạo virtual environment

PowerShell:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Nếu PowerShell báo lỗi Execution Policy:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Git Bash:
```bash
python -m venv .venv
source .venv/Scripts/activate
```

Kiểm tra đang dùng đúng Python trong venv:
```powershell
python -c "import sys; print(sys.executable)"
```

Nâng cấp pip:
```powershell
python -m pip install --upgrade pip
```

**Lưu ý:** mọi lệnh `python`/`pip`/`pytest`/`streamlit` ở các chương sau đều giả định virtual
environment này đang được kích hoạt (tiền tố `(.venv)` ở đầu dòng lệnh).

## Bước 6 — Tải dataset Kvasir-SEG

Tải tại https://datasets.simula.no/kvasir-seg/, giải nén sao cho đúng cấu trúc (chữ thường bắt
buộc — mọi script trong `scripts/` hard-code đường dẫn `raw/kvasir-seg/images` và
`raw/kvasir-seg/masks`, viết hoa hoặc sai tên sẽ khiến `split_dataset.py` tìm thấy 0 ảnh mà không
báo lỗi rõ ràng):

```
D:\TGMT_final\raw\kvasir-seg\
  images\             1000 file .jpg
  masks\              1000 file .jpg
  kavsir_bboxes.json  (đi kèm dataset gốc, không dùng trong pipeline này)
```

PowerShell:
```powershell
New-Item -ItemType Directory -Force -Path D:\TGMT_final\raw\kvasir-seg
# copy thủ công images/ và masks/ đã giải nén vào D:\TGMT_final\raw\kvasir-seg\
(Get-ChildItem D:\TGMT_final\raw\kvasir-seg\images -Filter *.jpg).Count   # phải ra 1000
(Get-ChildItem D:\TGMT_final\raw\kvasir-seg\masks -Filter *.jpg).Count    # phải ra 1000
```

`raw/` sẽ nằm trong `.gitignore` (chương 01) — không commit dataset đầy đủ lên git. Về sau (chương
07) project tự chọn ra 2 ảnh mẫu (1 ca dễ, 1 ca khó) lưu vào `samples/` — **đó** là thư mục được
commit, dùng để demo/deploy mà không cần `raw/` đầy đủ trên máy khác.

## Kiểm tra cài đặt trước khi sang chương 01

```powershell
python -c "import cv2, numpy, scipy, skimage, pywt, streamlit; print('OK')"
```

Nếu chưa cài các thư viện này thì lệnh trên sẽ báo lỗi — bình thường ở bước này vì `requirements.txt`
chưa được tạo; chương 01 sẽ tạo file đó và cài đặt. Lỗi cần lưu ý riêng: nếu sau này gặp
`libGL.so.1: cannot open shared object file` (thường trên Linux/Cloud, không phải Windows local) —
đó là lý do project dùng `opencv-python-headless` thay vì `opencv-python` (xem chương 09).

Tiếp theo: `01-khoi-tao-cau-truc-du-an.md`.
