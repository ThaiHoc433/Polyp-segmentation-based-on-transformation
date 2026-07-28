# Bài 00 — Setup môi trường & tổng quan kiến trúc

## Mục tiêu bài học

Sau bài này bạn sẽ:

- Cài được môi trường Python để chạy toàn bộ project.
- Có dataset Kvasir-SEG sẵn sàng trên máy.
- Hiểu **tại sao** project được tổ chức thành `core/ scripts/ frontend/` và không có `backend/`.
- Nắm được sơ đồ luồng dữ liệu tổng thể — bản đồ để không bị lạc khi cài từng phase ở các bài sau.

## Vấn đề cần giải quyết

Đây là bài toán **segmentation ảnh y tế bằng xử lý ảnh cổ điển (không deep learning)**: cho một
ảnh nội soi đại tràng (Kvasir-SEG), tự động khoanh vùng polyp (u tuyến) trong ảnh, không dùng
mạng nơ-ron, chỉ dùng các phép biến đổi ảnh kinh điển (ngưỡng, hình thái học, watershed,
superpixel...). Thách thức chính không nằm ở việc cài đặt từng hàm OpenCV — mà ở việc **ghép
đúng thứ tự và đúng dữ liệu đi qua từng bước**, vì một sai lệch nhỏ ở đầu pipeline (ví dụ đưa
nhầm ảnh đã CLAHE vào nhánh lẽ ra phải nhận ảnh gốc) sẽ làm sai kết quả ở rất xa phía sau mà khó
truy ngược.

## Kiến trúc tổng thể

```
TGMT_final/
├── raw/kvasir-seg/{images,masks}/   # dataset gốc (1000 ảnh + 1000 mask), KHÔNG commit git
├── samples/{images,masks}/          # 2 ảnh mẫu (1 dễ, 1 khó) — dùng cho demo/notebook/test
├── data/splits.json                 # train/val/test cố định (Bài 01)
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
thẳng `core` trong cùng tiến trình Python — không cần lớp API trung gian. Nguyên tắc xuyên suốt
project: **mọi thuật toán chỉ được viết một lần trong `core/`**; script và UI chỉ gọi lại.

## Sơ đồ luồng dữ liệu tổng thể (thuộc lòng trước khi code)

```
INPUT ảnh RGB gốc (kích thước bất kỳ)
   │
   ▼
Resize 256×256 → Specular Reflection Removal (mask vùng bão hòa sáng + inpaint)
   │   (điểm rẽ nhánh — CẢ HAI nhánh dưới đây nhận CÙNG một ảnh vừa despeckled)
   ├─────────────────────────────┬───────────────────────────────
   ▼                             ▼
Bilateral filter → CLAHE(L,LAB)   FFT (chẩn đoán) → DWT level-3 →
→ ROI mask                        VisuShrink denoise → Energy map
   │  color(LAB) uint8            │  energy_map [0,1] (feature phụ)
   │  gray uint8 (dùng cho Otsu)  │
   │  roi mask                    │
   └──────────────┬───────────────┘
                  ▼
   Otsu(gray, ROI) → Binary mask thô
                  ▼
   Morphology Open→Close → Keep-largest-CC → Fill holes
                  ▼
   Distance Transform + Marker Generation (sure-fg/sure-bg/unknown,
        trọng số marker giảm ở vùng energy cao)
                  ▼
   Watershed Transform (ảnh màu LAB + marker)
                  ▼
   SLIC Superpixel Majority Vote
        (ảnh màu LAB + energy_map làm KÊNH THỨ 4 — không chỉ 3 kênh màu)
                  ▼
   Contour Detection → final_mask (256×256, nhị phân 0/255)
                  ▼
   PHASE D: Dice/IoU/Precision/Recall, phân loại lỗi, báo cáo, Streamlit
```

Đây gọi là 4 "Phase": **A** (tiền xử lý) và **C** (FFT/Wavelet) chạy **song song thật sự** — cả
hai cùng nhận đầu vào là ảnh ngay-sau-specular-removal, không phải A chạy xong rồi C mới chạy trên
kết quả của A. **B** (phân đoạn) là nơi hai nhánh gặp lại nhau: nó cần `color`/`gray`/`roi` từ A
và `energy_map` từ C cùng lúc. **D** chỉ chạy sau khi có `final_mask` từ B.

Bạn sẽ cài đặt theo đúng thứ tự này ở các bài 02→05, nên hãy nhớ: **Phase C không nhận ảnh đã
CLAHE của Phase A** — đây là điểm sinh viên hay code sai nhất khi tự tái tạo pipeline (xem chi
tiết ở Bài 03).

## Các bước thực hiện

### Bước 1 — Cài Python và thư viện

Yêu cầu Python 3.13+. Tạo virtual environment rồi cài:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |    Linux/Mac: source .venv/bin/activate
pip install -r requirements-dev.txt
```

`requirements-dev.txt` = `requirements.txt` (đủ để deploy) + `pytest`, `jupyter`, `ipykernel` cho
việc phát triển local. Thư viện lõi: `opencv-python-headless` (xử lý ảnh), `numpy`, `scipy`
(distance transform, fill holes), `scikit-image` (SLIC), `PyWavelets` (DWT), `streamlit`,
`pandas`, `matplotlib`.

### Bước 2 — Tải dataset Kvasir-SEG

Tải bộ dữ liệu Kvasir-SEG (1000 ảnh nội soi + 1000 mask nhị phân tương ứng) và giải nén sao cho
có đúng cấu trúc:

```
raw/kvasir-seg/images/<id>.jpg
raw/kvasir-seg/masks/<id>.jpg
```

Thư mục `raw/` nằm trong `.gitignore` — không commit dataset đầy đủ lên git (quá lớn). Project đã
kèm sẵn 2 ảnh mẫu trong `samples/` (1 ảnh dễ, 1 ảnh khó) để bạn chạy demo/test mà **không cần**
tải toàn bộ `raw/` ngay — nhưng để tune và đánh giá đầy đủ ở Bài 06 thì bắt buộc phải có `raw/`.

### Bước 3 — Kiểm tra cài đặt

```bash
python -c "import cv2, numpy, scipy, skimage, pywt, streamlit; print('OK')"
```

Nếu lỗi `libGL.so.1` (thường gặp trên Linux/Cloud, không phải Windows) — đó là lý do project dùng
`opencv-python-headless` thay vì `opencv-python`, và có `packages.txt` cài `libgl1 libglib2.0-0`
(xem Bài 08).

## Chạy thử & kiểm tra input/output

Chưa có code `core/` nào ở bài này, nên "kiểm tra" ở đây là xác nhận môi trường:

```bash
python -m pytest --collect-only
```

Kỳ vọng: lệnh chạy được, hiện danh sách rỗng hoặc báo "no tests ran" nếu bạn bắt đầu từ project
trống — không có traceback lỗi import. Nếu bạn đang dùng repo đã có sẵn code mẫu để đối chiếu,
lệnh `python -m pytest -v` phải cho **30 passed**.

## Lỗi thường gặp

1. **Quên tạo virtualenv** → cài thư viện vào Python hệ thống, dễ xung đột version với project
   khác trên máy.
2. **Dùng `opencv-python` thay vì `opencv-python-headless`** khi định deploy Cloud sau này — cả
   hai đều chạy được ở local nhưng `opencv-python` kéo theo GUI dependencies gây lỗi trên server
   không có màn hình (xem Bài 08).
3. **Tải dataset nhưng đặt sai tên thư mục** (`Kvasir-SEG/images` viết hoa, hoặc `bkai-igh...`) —
   mọi script trong `scripts/` hard-code đường dẫn `raw/kvasir-seg/images` và
   `raw/kvasir-seg/masks` (chữ thường), sai tên sẽ khiến `split_dataset.py` ở Bài 01 tìm thấy 0
   ảnh mà không báo lỗi rõ ràng.

## Kết nối sang bài tiếp theo

Bài 01 dùng `raw/kvasir-seg/images/` bạn vừa tải để tạo `data/splits.json` — nền tảng để mọi
script tune/eval sau này không bị rò rỉ dữ liệu giữa tập huấn luyện và tập kiểm thử.
