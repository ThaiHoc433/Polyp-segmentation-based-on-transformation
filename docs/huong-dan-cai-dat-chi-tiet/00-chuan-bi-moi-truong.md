# 00 — Chuẩn bị môi trường (từ một máy Windows trống)

Chương này dành cho trường hợp máy **chưa có gì cả** — chưa có Python, chưa có Git, chưa có project.
Nếu máy bạn đã có sẵn Python 3.11+ và Git, có thể lướt nhanh xuống mục "Bước 5 — Tạo virtual
environment".

## Bước 1 — Cài Python

### Kiểm tra đã có Python chưa

PowerShell:
```powershell
python --version
```

Nếu lệnh báo `python: command not found` hoặc mở ra Microsoft Store, nghĩa là chưa cài Python thật.

### Cài Python bằng winget (khuyến nghị — nhanh nhất trên Windows 11)

PowerShell (mở với quyền người dùng bình thường là đủ):
```powershell
winget install --id Python.Python.3.12 --source winget
```

### Hoặc cài thủ công

1. Vào https://www.python.org/downloads/, tải bản Python 3.11 trở lên (project được viết và test
   với các thư viện đòi hỏi Python khá mới — 3.11+ là an toàn).
2. Chạy file cài đặt, **nhớ tick vào ô "Add python.exe to PATH"** ở màn hình đầu tiên — đây là lỗi
   phổ biến nhất khiến sau này gõ `python` không nhận lệnh.
3. Chọn "Install Now".

### Kiểm tra lại sau khi cài

Đóng và mở lại cửa sổ PowerShell (PATH chỉ được nạp lại khi mở terminal mới), rồi:
```powershell
python --version
python -m pip --version
```
Cả hai lệnh phải in ra số phiên bản, không báo lỗi.

## Bước 2 — Cài Git

PowerShell:
```powershell
winget install --id Git.Git --source winget
```

Hoặc tải thủ công tại https://git-scm.com/download/win rồi cài với tuỳ chọn mặc định.

Kiểm tra (mở lại terminal mới trước):
```powershell
git --version
```

Nếu đây là máy mới, cấu hình danh tính commit lần đầu (chỉ cần làm một lần cho cả máy):
```powershell
git config --global user.name "Tên của bạn"
git config --global user.email "email@cua-ban.com"
```

## Bước 3 — (Tuỳ chọn nhưng nên có) VS Code

Tải tại https://code.visualstudio.com/, cài đặt, sau đó vào tab Extensions và cài thêm:
- **Python** (của Microsoft) — cho phép chạy/debug file `.py`, nhận diện virtual environment.
- **Pylance** — thường được cài kèm tự động cùng extension Python.

Không bắt buộc phải dùng VS Code — mọi bước trong bộ tài liệu này chỉ cần một terminal và một trình
soạn thảo text bất kỳ.

## Bước 4 — Tạo thư mục dự án

PowerShell:
```powershell
New-Item -ItemType Directory -Force -Path D:\TGMT
Set-Location D:\TGMT
```

Git Bash:
```bash
mkdir -p /d/TGMT
cd /d/TGMT
```

Từ đây trở đi, **mọi lệnh trong toàn bộ tài liệu đều chạy từ bên trong `D:\TGMT`**, trừ khi ghi chú
khác.

## Bước 5 — Tạo virtual environment

Tại sao cần: virtual environment cô lập các thư viện Python của riêng project này (OpenCV, SciPy,
scikit-image, PyWavelets, Streamlit...) khỏi Python cài trên toàn hệ thống — tránh xung đột phiên
bản với các project Python khác trên cùng máy.

PowerShell:
```powershell
python -m venv .venv
```

Kích hoạt:
```powershell
.venv\Scripts\Activate.ps1
```

Nếu PowerShell báo lỗi kiểu *"cannot be loaded because running scripts is disabled on this
system"* (do Execution Policy mặc định chặn script `.ps1`), chạy lệnh sau **một lần** rồi thử kích
hoạt lại (chỉ nới lỏng cho phiên PowerShell hiện tại, không đổi cấu hình toàn hệ thống):
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Git Bash:
```bash
python -m venv .venv
source .venv/Scripts/activate
```

Sau khi kích hoạt thành công, đầu dòng lệnh sẽ hiện tiền tố `(.venv)`. Kiểm tra lại đang dùng đúng
Python bên trong venv (không phải Python hệ thống):
```powershell
python -c "import sys; print(sys.executable)"
# phải in ra đường dẫn nằm trong D:\TGMT\.venv\...
```

**Lưu ý:** mọi lệnh `python`, `pip`, `pytest`, `streamlit` ở các chương sau đều giả định bạn đang ở
trong virtual environment đã kích hoạt này. Nếu mở terminal mới, phải kích hoạt lại bằng đúng lệnh ở
trên trước khi chạy bất cứ gì.

Nâng cấp `pip` lên bản mới nhất (tránh lỗi cài đặt vặt do pip cũ):
```powershell
python -m pip install --upgrade pip
```

## Bước 6 — Tải dataset Kvasir-SEG

Dataset gồm 1000 ảnh nội soi RGB và 1000 mask nhị phân ground-truth tương ứng, tải tại trang chính
thức của Simula Research Laboratory: https://datasets.simula.no/kvasir-seg/

Sau khi tải và giải nén, sắp xếp lại sao cho đúng cấu trúc sau (đây là cấu trúc mà toàn bộ code
trong `src/config.py` giả định sẵn — xem chương 01):

```
D:\TGMT\raw\kvasir-seg\
  images\             1000 file .jpg — ảnh nội soi gốc
  masks\              1000 file .jpg — mask nhị phân (trắng = polyp, đen = nền)
  kavsir_bboxes.json  (đi kèm dataset gốc; không dùng trong pipeline này)
```

PowerShell — tạo thư mục đích nếu chưa có, rồi copy nội dung đã giải nén vào đúng chỗ:
```powershell
New-Item -ItemType Directory -Force -Path D:\TGMT\raw\kvasir-seg
# copy thủ công thư mục images/ và masks/ đã giải nén vào D:\TGMT\raw\kvasir-seg\
```

Kiểm tra đã đặt đúng chỗ chưa:
```powershell
(Get-ChildItem D:\TGMT\raw\kvasir-seg\images -Filter *.jpg).Count   # phải ra 1000
(Get-ChildItem D:\TGMT\raw\kvasir-seg\masks -Filter *.jpg).Count    # phải ra 1000
```

Git Bash tương đương:
```bash
ls raw/kvasir-seg/images/*.jpg | wc -l   # 1000
ls raw/kvasir-seg/masks/*.jpg | wc -l    # 1000
```

**Dataset này không bao giờ được commit vào git** (1000+ ảnh, dung lượng lớn, và là dữ liệu gốc
không nên chỉnh sửa) — lý do cụ thể và cách khai báo trong `.gitignore` sẽ ở chương 01, Bước 2.

## Đã sẵn sàng

Đến đây máy đã có: Python 3.11+, Git, virtual environment `.venv` đã kích hoạt và có `pip` mới nhất,
dataset Kvasir-SEG đúng chỗ tại `D:\TGMT\raw\kvasir-seg`. Tiếp theo: `01-khoi-tao-cau-truc-du-an.md`
— tạo khung project, cài các thư viện qua `requirements.txt`, và viết module nền tảng đầu tiên.
