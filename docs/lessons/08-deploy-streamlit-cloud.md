# Bài 08 — Deploy lên Streamlit Community Cloud

## Mục tiêu bài học

Đưa `frontend/app.py` (Bài 07) lên internet dưới dạng một URL công khai
(`https://<tên-app>.streamlit.app`), tự động rebuild mỗi khi push code mới lên GitHub. Đây là bài
**cuối cùng** của lộ trình — hoàn thành bài này nghĩa là bạn đã tái tạo toàn bộ project từ đầu.

## Vấn đề cần giải quyết

Ứng dụng chạy tốt ở local (`streamlit run frontend/app.py`) nhưng môi trường Cloud khác local ở
3 điểm quan trọng, mỗi điểm nếu bỏ qua sẽ gây lỗi khi deploy dù local hoàn toàn ổn:

1. **Cloud không có màn hình (headless)** — thư viện OpenCV bản đầy đủ (`opencv-python`) phụ
   thuộc các thư viện đồ hoạ hệ thống (`libGL.so.1` và tương tự) chỉ có sẵn khi có môi trường
   desktop; máy chủ Cloud không có, gây lỗi `ImportError: libGL.so.1: cannot open shared object
   file` ngay khi `import cv2`.
2. **Cloud cần biết chính xác file nào là entrypoint** — Streamlit Cloud yêu cầu chỉ định "main
   file path" khi tạo app; nếu trỏ thẳng vào `frontend/app.py`, các import tương đối trong
   `frontend/app.py` (dùng `Path(__file__).resolve().parent.parent` để tìm `samples/`) vẫn hoạt
   động vì đường dẫn tự tính từ vị trí file, nhưng convention của nhiều template Streamlit Cloud
   (và của `final.md` — tài liệu lý thuyết gốc dự án dựa theo) là có 1 file gốc tên chuẩn ở
   thư mục gốc repo để công cụ dò tìm dễ dàng, nhất quán giữa các project.
3. **Cloud tự cài dependency từ file chuẩn** — `requirements.txt` (pip) và `packages.txt` (gói hệ
   điều hành, cài bằng `apt`) được Streamlit Cloud đọc tự động; không có 2 file này, Cloud không
   biết cài gì.

## Ý tưởng giải pháp

### 1. `opencv-python-headless` thay vì `opencv-python`

Cả hai cung cấp cùng API `cv2.*` — khác biệt duy nhất là bản headless không kèm các thành phần
GUI (`cv2.imshow`, các cửa sổ hiển thị) mà project này chưa từng dùng (mọi hiển thị đều qua
Streamlit hoặc `matplotlib` lưu file). Vì không dùng `cv2.imshow` ở đâu trong `core/scripts/frontend`,
đổi sang bản headless không mất tính năng gì, chỉ loại bỏ phụ thuộc hệ thống gây lỗi trên Cloud.

### 2. `packages.txt` — cài gói hệ điều hành

```
libgl1
libglib2.0-0
```

Ngay cả với `opencv-python-headless`, một số phần phụ thuộc gián tiếp (qua `scikit-image`,
`matplotlib`) vẫn cần các thư viện chia sẻ cấp hệ điều hành này. Streamlit Cloud đọc file này và
chạy `apt-get install` tương ứng trước khi cài Python packages — đây là lý do project không thể
chỉ dựa vào `requirements.txt`.

### 3. `streamlit_app.py` — entrypoint gốc dùng `runpy`

```python
import os
import runpy

runpy.run_path(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend", "app.py"),
    run_name="__main__",
)
```

`runpy.run_path` thực thi `frontend/app.py` **như thể nó được chạy trực tiếp** (`run_name="__main__"`
đảm bảo khối `if __name__ == "__main__":` — nếu `app.py` có — chạy đúng như mong đợi), mà không
cần biến `frontend/` thành một package phải import theo cú pháp module. Vì sao không dùng cách đơn
giản hơn là `exec(open(...).read())`: `runpy.run_path` xử lý đúng cả trường hợp file có
import tương đối, đường dẫn `__file__`, và stack trace lỗi chỉ thẳng vào đúng dòng trong
`frontend/app.py` thay vì vào một chuỗi `exec` vô danh — dễ debug hơn nhiều khi Cloud báo lỗi.

### 4. Tách `requirements.txt` / `requirements-dev.txt`

`requirements.txt` chỉ chứa đúng những gì cần để **chạy** ứng dụng (không có `pytest`, `jupyter`)
— Cloud cài càng ít gói, build càng nhanh và càng ít khả năng xung đột version. Việc tách file này
ngay từ Bài 00 (không phải sửa lại ở bước deploy) tránh phải đổi tên file thủ công trước mỗi lần
push, một bước dễ quên nếu để đến phút chót.

### 5. `.streamlit/config.toml`

```toml
[theme]
primaryColor = "#1a7f5a"
backgroundColor = "#ffffff"
secondaryBackgroundColor = "#f0f2f6"
textColor = "#262730"

[server]
maxUploadSize = 20
```

`maxUploadSize = 20` (MB) giới hạn kích thước file upload ở Tab 1 (Bài 07) — quan trọng trên Cloud
vì gói miễn phí có giới hạn tài nguyên; giới hạn upload tránh người dùng vô tình tải ảnh quá lớn
làm treo hoặc tốn hết bộ nhớ instance miễn phí.

## Các bước thực hiện

### Bước 1 — Xác nhận checklist file cấu hình đã đủ

```
requirements.txt         # đã có từ Bài 00, chỉ core libs
packages.txt              # libgl1, libglib2.0-0
.streamlit/config.toml
streamlit_app.py          # entrypoint runpy ở thư mục gốc
```

### Bước 2 — Chuẩn bị `samples/` để demo không cần `raw/`

Xác nhận `samples/images/` và `samples/masks/` có ít nhất 1-2 ảnh (đã chọn ở Bài 00/06 — 1 ảnh dễ
Dice cao, 1 ảnh khó Dice thấp) và **đã được commit vào git** (khác `raw/` bị gitignore) — nếu
không, app trên Cloud sẽ có sidebar trống, không ai demo được vì `raw/kvasir-seg/` không tồn tại
trên Cloud.

```bash
git status samples/
```

Nếu `samples/` chưa được track, thêm và commit:

```bash
git add samples/
git commit -m "chore: add curated sample images for Cloud demo"
```

### Bước 3 — Push code lên GitHub

```bash
git remote add origin <URL-repo-github-cua-ban>   # nếu chưa có remote
git push -u origin main
```

Repo cần ở chế độ public, hoặc nếu private thì cấp quyền truy cập cho Streamlit Cloud khi được
hỏi ở bước tiếp theo.

### Bước 4 — Tạo app trên Streamlit Community Cloud

1. Vào `https://share.streamlit.io`, đăng nhập bằng tài khoản GitHub.
2. Bấm **New app**.
3. Chọn repo vừa push, chọn branch `main`.
4. **Main file path**: nhập `streamlit_app.py` (không phải `frontend/app.py`).
5. Bấm **Deploy**.

### Bước 5 — Theo dõi log build

Streamlit Cloud hiển thị log cài đặt trực tiếp — theo dõi để phát hiện lỗi thiếu package hoặc
lỗi runtime ngay khi build xong.

## Chạy thử & kiểm tra input/output

Sau khi deploy xong (thường 2-5 phút), URL dạng `https://<tên-app>.streamlit.app` hoạt động. Kiểm
tra checklist giống Bài 07 nhưng trên URL thật:

1. Trang mở được, sidebar liệt kê đúng số ảnh mẫu trong `samples/images/`.
2. Chọn 1 ảnh mẫu → 4 tab render đầy đủ, không có lỗi 500 hay màn hình trắng.
3. Kéo slider tham số → cập nhật kết quả (xác nhận `core/` chạy đúng trên môi trường Cloud, không
   chỉ trên máy local).
4. Sửa 1 dòng bất kỳ trong `frontend/app.py` (VD đổi `st.title`), commit, push lên `main` → quay
   lại URL, F5 sau khi build lại xong → xác nhận thay đổi xuất hiện (Cloud tự rebuild mỗi lần
   push, không cần thao tác thủ công thêm).

## Lỗi thường gặp

1. **`ModuleNotFoundError: No module named 'cv2'` dù `requirements.txt` đã có `opencv-python-headless`**
   — thường do gõ nhầm tên package (`opencv-python-headless` viết liền sai chính tả) hoặc do có
   **cả hai** `opencv-python` và `opencv-python-headless` cùng lúc trong `requirements.txt` (từ
   copy-paste chồng chéo) — hai bản đóng gói cùng module `cv2` xung đột khi cài chung, chỉ giữ một
   bản duy nhất (`headless`).
2. **`libGL.so.1: cannot open shared object file`** dù đã dùng bản headless — kiểm tra lại
   `packages.txt` có đúng nằm ở **thư mục gốc repo** (không phải trong `frontend/` hay bất kỳ thư
   mục con nào) và tên file chính xác `packages.txt` (không phải `apt-packages.txt` hay biến thể
   khác) — Streamlit Cloud chỉ tự động đọc đúng tên file này ở gốc repo.
3. **Main file path trỏ nhầm vào `frontend/app.py` trực tiếp** — vẫn có thể chạy được nếu đường
   dẫn tương đối trong code đủ mạnh (`ROOT = Path(__file__).resolve().parent.parent` như đã viết
   ở Bài 07), nhưng để nhất quán với entrypoint đã thiết kế và dễ bảo trì, luôn trỏ vào
   `streamlit_app.py` ở gốc.
4. **App "Deploy" xong nhưng sidebar trống, không có ảnh mẫu** — do quên bước 2 (commit
   `samples/`) hoặc do `.gitignore` có pattern quá rộng (VD `*.jpg` thay vì chỉ `raw/`) vô tình
   loại luôn ảnh mẫu cần thiết — kiểm tra `.gitignore` chỉ chặn `raw/`, không chặn `samples/`.
5. **Ứng dụng chạy chậm/treo trên gói Cloud miễn phí** khi nhiều người dùng cùng lúc upload ảnh
   lớn — đây là giới hạn tài nguyên instance miễn phí, không phải lỗi code; `maxUploadSize=20`
   trong `config.toml` giảm thiểu nhưng không loại bỏ hoàn toàn rủi ro này.

## Hoàn thành lộ trình

Nếu Bước "Chạy thử" ở trên đều qua (URL public hoạt động, tương tác được, tự rebuild khi push),
bạn đã tái tạo thành công toàn bộ pipeline: từ tiền xử lý ảnh y tế bằng các thuật toán xử lý ảnh
cổ điển, qua tune tham số bằng đo thực nghiệm, đến một ứng dụng web triển khai thật — đúng lộ
trình `00 → 08` đã đi qua. Bước tiếp theo tuỳ bạn: thử các bộ tham số khác trong `PipelineConfig`,
thử thêm ảnh mẫu, hoặc đọc lại mục "Giới hạn cố hữu" ở Bài 04/05 để nghĩ hướng cải tiến pipeline
(ví dụ: ngưỡng thích nghi cục bộ thay vì Otsu toàn cục).
