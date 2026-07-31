# 09 — Deploy lên Streamlit Community Cloud

## Mục tiêu

Đưa `frontend/app.py` (chương 08) lên internet dưới dạng URL công khai
(`https://<tên-app>.streamlit.app`), tự động rebuild mỗi khi push code mới lên GitHub.

## Vấn đề cần giải quyết

App chạy tốt ở local nhưng môi trường Cloud khác local ở 3 điểm, mỗi điểm nếu bỏ qua sẽ gây lỗi dù
local hoàn toàn ổn:

1. **Cloud không có màn hình (headless)** — `opencv-python` (bản đầy đủ) phụ thuộc thư viện đồ
   hoạ hệ thống (`libGL.so.1`...) chỉ có sẵn khi có môi trường desktop; server Cloud không có, gây
   `ImportError: libGL.so.1: cannot open shared object file` ngay khi `import cv2`.
2. **Cloud cần biết chính xác file nào là entrypoint** — cần 1 file gốc chuẩn ở thư mục gốc repo
   để công cụ deploy dò tìm.
3. **Cloud tự cài dependency từ file chuẩn** — `requirements.txt` (pip) và `packages.txt` (gói hệ
   điều hành, cài bằng `apt`) được đọc tự động; thiếu 2 file này, Cloud không biết cài gì.

## Ý tưởng giải pháp

### 1. `opencv-python-headless` thay vì `opencv-python`

Đã dùng đúng từ chương 01 (`requirements.txt`) — cùng API `cv2.*`, chỉ khác không kèm GUI
(`cv2.imshow`) mà project chưa từng dùng (mọi hiển thị qua Streamlit hoặc `matplotlib` lưu file).

### 2. `packages.txt` — cài gói hệ điều hành

Đã tạo ở chương 01:
```
libgl1
libglib2.0-0
```

Ngay cả với bản headless, phụ thuộc gián tiếp qua `scikit-image`/`matplotlib` vẫn cần các thư viện
chia sẻ hệ điều hành này. Streamlit Cloud chạy `apt-get install` từ file này trước khi cài Python
packages.

### 3. `streamlit_app.py` — entrypoint gốc dùng `runpy`

Tạo file `streamlit_app.py` ở **thư mục gốc** project:
```python
import os
import runpy

runpy.run_path(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend", "app.py"),
    run_name="__main__",
)
```

`runpy.run_path` thực thi `frontend/app.py` **như thể được chạy trực tiếp**
(`run_name="__main__"` đảm bảo khối `if __name__ == "__main__":` chạy đúng như mong đợi), không
cần biến `frontend/` thành package phải import theo cú pháp module. Vì sao không dùng
`exec(open(...).read())` đơn giản hơn: `runpy.run_path` xử lý đúng cả import tương đối, đường dẫn
`__file__`, và stack trace lỗi chỉ thẳng vào đúng dòng trong `frontend/app.py` thay vì vào một
chuỗi `exec` vô danh — dễ debug hơn nhiều khi Cloud báo lỗi.

### 4. `.streamlit/config.toml`

PowerShell:
```powershell
New-Item -ItemType Directory -Force -Path .streamlit
```

Tạo file `.streamlit/config.toml`:
```toml
[theme]
primaryColor = "#1a7f5a"
backgroundColor = "#ffffff"
secondaryBackgroundColor = "#f0f2f6"
textColor = "#262730"

[server]
maxUploadSize = 20
```

`maxUploadSize = 20` (MB) giới hạn kích thước file upload ở Tab 1 (chương 08) — quan trọng trên
Cloud vì gói miễn phí có giới hạn tài nguyên.

## Các bước thực hiện

### Bước 1 — Xác nhận checklist file cấu hình đã đủ

```
requirements.txt         # từ chương 01, chỉ core libs
packages.txt              # libgl1, libglib2.0-0 (chương 01)
.streamlit/config.toml
streamlit_app.py          # entrypoint runpy ở thư mục gốc
```

### Bước 2 — Chọn và commit `samples/`

Chọn 2 ảnh đại diện từ `raw/kvasir-seg/` (1 ca dễ, 1 ca khó — VD dùng kết quả `metrics.csv` từ
chương 07, sắp theo Dice, lấy 1 ảnh Dice cao nhất và 1 ảnh Dice thấp nhất) và copy vào
`samples/images/` + `samples/masks/`. Đây là dữ liệu **duy nhất** app có trên Cloud — nếu
`samples/` trống, sidebar app trên Cloud sẽ trống, không ai demo được vì `raw/kvasir-seg/` không
tồn tại trên Cloud.

```powershell
git status samples/
```

Nếu chưa track:
```powershell
git add samples/
git commit -m "chore: add curated sample images for Cloud demo"
```

### Bước 3 — Push code lên GitHub

```powershell
git remote add origin <URL-repo-github-cua-ban>   # nếu chưa có remote
git push -u origin main
```

Repo cần public, hoặc nếu private thì cấp quyền truy cập cho Streamlit Cloud khi được hỏi.

### Bước 4 — Tạo app trên Streamlit Community Cloud

1. Vào `https://share.streamlit.io`, đăng nhập bằng GitHub.
2. Bấm **New app**.
3. Chọn repo vừa push, chọn branch `main`.
4. **Main file path**: nhập `streamlit_app.py` (không phải `frontend/app.py`).
5. Bấm **Deploy**.

### Bước 5 — Theo dõi log build

Streamlit Cloud hiển thị log cài đặt trực tiếp — theo dõi để phát hiện lỗi thiếu package hoặc lỗi
runtime ngay khi build xong.

## Chạy thử & kiểm tra

Sau khi deploy xong (thường 2-5 phút), URL dạng `https://<tên-app>.streamlit.app` hoạt động. Kiểm
tra checklist giống chương 08 nhưng trên URL thật:

1. Trang mở được, sidebar liệt kê đúng số ảnh mẫu trong `samples/images/`.
2. Chọn 1 ảnh mẫu → 4 tab render đầy đủ, không lỗi 500 hay màn hình trắng.
3. Kéo slider tham số → cập nhật kết quả (xác nhận `core/` chạy đúng trên Cloud, không chỉ local).
4. Sửa 1 dòng bất kỳ trong `frontend/app.py`, commit, push lên `main` → quay lại URL, F5 sau khi
   build lại xong → xác nhận thay đổi xuất hiện (Cloud tự rebuild mỗi lần push).

## Lỗi thường gặp

1. **`ModuleNotFoundError: No module named 'cv2'` dù `requirements.txt` đã có
   `opencv-python-headless`** — thường do gõ sai chính tả, hoặc có **cả hai**
   `opencv-python`/`opencv-python-headless` cùng lúc (copy-paste chồng chéo) — hai bản đóng gói
   cùng module `cv2` xung đột, chỉ giữ một bản (`headless`).
2. **`libGL.so.1: cannot open shared object file`** dù đã dùng bản headless — kiểm tra
   `packages.txt` nằm đúng **thư mục gốc repo**, tên file chính xác `packages.txt` (Streamlit
   Cloud chỉ tự đọc đúng tên này ở gốc repo).
3. **Main file path trỏ nhầm vào `frontend/app.py` trực tiếp** — vẫn có thể chạy được nhờ
   `ROOT = Path(__file__).resolve().parent.parent`, nhưng để nhất quán với entrypoint đã thiết kế,
   luôn trỏ vào `streamlit_app.py` ở gốc.
4. **App deploy xong nhưng sidebar trống, không có ảnh mẫu** — quên bước 2 (commit `samples/`)
   hoặc `.gitignore` có pattern quá rộng (VD `*.jpg` thay vì chỉ `raw/`) vô tình loại luôn ảnh
   mẫu — kiểm tra `.gitignore` chỉ chặn `raw/`, không chặn `samples/`.
5. **Ứng dụng chạy chậm/treo trên gói Cloud miễn phí** khi nhiều người dùng cùng lúc upload ảnh
   lớn — giới hạn tài nguyên instance miễn phí, không phải lỗi code; `maxUploadSize=20` giảm thiểu
   nhưng không loại bỏ hoàn toàn rủi ro.

## Hoàn thành lộ trình

Nếu bước "Chạy thử" đều qua (URL public hoạt động, tương tác được, tự rebuild khi push), bạn đã
tái tạo thành công toàn bộ pipeline: từ tiền xử lý ảnh y tế bằng xử lý ảnh cổ điển, qua tune tham
số bằng đo thực nghiệm, đến một ứng dụng web triển khai thật.

Tiếp theo: `10-chay-toan-bo-va-kiem-tra-cuoi.md` — chạy lại toàn bộ end-to-end từ đầu để xác nhận,
cộng bảng troubleshooting tổng hợp.
