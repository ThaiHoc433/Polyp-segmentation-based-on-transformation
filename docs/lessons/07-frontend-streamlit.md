# Bài 07 — Frontend Streamlit (`frontend/app.py`)

## Mục tiêu bài học

Xây dựng `frontend/app.py`: một ứng dụng Streamlit cho phép chọn/upload ảnh, xem trực quan từng
bước của cả 4 phase, chỉnh tham số Phase B bằng slider và thấy kết quả cập nhật ngay, xem chỉ số
đánh giá nếu có ground-truth, và xem tổng hợp `outputs/metrics.csv` nếu đã chạy Bài 06.

## Vấn đề cần giải quyết

Đến bài này, pipeline đã hoàn chỉnh và có thể chạy qua dòng lệnh (`scripts/`), nhưng dòng lệnh
không phù hợp để **giảng dạy/trình diễn**: người xem không thấy được ảnh trung gian, không thể
thử nhanh các giá trị tham số khác nhau để cảm nhận ảnh hưởng của `fg_ratio`/`energy_weight` mà
không sửa code và chạy lại script. Cần một giao diện tương tác, chạy trực tiếp trên cùng
`core.run_pipeline` (không viết lại logic xử lý ảnh ở tầng UI — nguyên tắc "mọi thuật toán chỉ
viết một lần trong `core/`" đã nêu ở Bài 00).

## Ý tưởng thiết kế

Ứng dụng chia làm 2 phần: **sidebar** (input + tham số) và **4 tab nội dung** (theo đúng 4 phase).
Điểm quan trọng về kiến trúc: **mọi tính toán chạy lại từ đầu mỗi khi người dùng đổi tham số**
(Streamlit chạy lại toàn bộ script từ trên xuống mỗi lần có tương tác — mô hình lập trình khác
hẳn framework UI có state giữ nguyên như React). Vì `run_pipeline` không quá chậm cho 1 ảnh đơn lẻ
(khác với chạy hàng loạt ở Bài 06), việc chạy lại toàn bộ mỗi lần kéo slider vẫn đủ mượt để demo.

- **Sidebar**: chọn ảnh mẫu có sẵn trong `samples/` HOẶC upload ảnh riêng; 2 slider
  (`watershed_fg_ratio`, `slic_energy_weight`) + checkbox `otsu_invert` để chỉnh trực tiếp
  `PipelineConfig` — không hard-code tham số đã tune, để sinh viên tự thấy ảnh hưởng khi kéo
  slider ra khỏi giá trị tối ưu.
- **Tab 1 — Ảnh gốc**: so sánh ảnh input gốc (kích thước bất kỳ) với ảnh sau resize 256×256.
- **Tab 2 — Phase A + C**: hiển thị song song đúng tinh thần "hai nhánh cùng xuất phát từ một
  điểm" (Bài 00/03) — cả 2 nhánh trong cùng 1 tab, không tách riêng, để người xem thấy trực quan
  tính song song thay vì tưởng nhầm A chạy trước rồi mới đến C.
- **Tab 3 — Phase B**: 6 bước biến đổi mask (Otsu → Morphology → Largest CC → Fill holes →
  Watershed → SLIC final) cộng ảnh overlay contour lên ảnh gốc.
- **Tab 4 — Phase D**: 4 chỉ số dạng `st.metric` (Dice/IoU/Precision/Recall) + nhãn phân loại lỗi
  kèm gợi ý (`FAILURE_HINTS`) nếu ảnh có ground-truth; ảnh overlay TP(xanh lá)/FP(đỏ)/FN(xanh
  dương) để nhìn trực quan pipeline sai lệch ở đâu; và bảng tổng hợp đọc từ `outputs/metrics.csv`
  nếu Bài 06 đã chạy — cho phép so sánh 1 ảnh cụ thể với thống kê toàn tập test.

**Xử lý kiểu dữ liệu ảnh cho Streamlit** (`_to_rgb`, `_normalize_float`): `st.image` hiển thị đúng
với mảng `uint8` [0,255] hoặc `float` [0,1] có cùng shape ảnh chuẩn RGB — nhưng `core/` trả về
nhiều kiểu khác nhau tuỳ hàm (BGR uint8 cho ảnh màu, float32 [0,1] cho `gray_float`/`energy_map`,
float32 không giới hạn thang cho `fft_magnitude` ở đơn vị dB). Hai hàm tiện ích chuẩn hoá:

- `_to_rgb`: nếu ảnh không phải `uint8`, giả định là float [0,1] (nhân 255, clip, ép kiểu); sau
  đó nếu là ảnh màu, đổi BGR (quy ước OpenCV) sang RGB (quy ước Streamlit/matplotlib/web) —
  **quên bước đổi kênh này là lỗi phổ biến nhất khi lần đầu tích hợp OpenCV với bất kỳ thư viện
  hiển thị web nào**, ảnh vẫn hiển thị được nhưng màu bị đảo (da người ngả xanh, máu ngả xanh
  dương).
- `_normalize_float`: dùng riêng cho `fft_magnitude` (thang giá trị dB không cố định [0,1]) — co
  giãn min-max về [0,1] trước khi hiển thị, tránh ảnh toàn đen hoặc toàn trắng do thang giá trị
  gốc quá rộng.

## Các bước implement

```python
# frontend/app.py
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from core import classify_failure, compute_metrics, prepare_gt, run_pipeline, FAILURE_HINTS
from core.config import PipelineConfig

ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "samples"
OUTPUTS_DIR = ROOT / "outputs"

st.set_page_config(page_title="Polyp Segmentation Pipeline", layout="wide")
st.title("Polyp Segmentation Pipeline (xử lý ảnh cổ điển)")


def _to_rgb(img: np.ndarray) -> np.ndarray:
    if img.dtype != np.uint8:
        arr = img.astype(np.float32)
        arr = arr * 255.0 if arr.max() <= 1.0 + 1e-6 else arr
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    else:
        arr = img
    if arr.ndim == 2:
        return arr
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def _normalize_float(img: np.ndarray) -> np.ndarray:
    arr = img.astype(np.float32)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-8:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def _list_samples() -> list:
    images_dir = SAMPLES_DIR / "images"
    if not images_dir.exists():
        return []
    return sorted(p.stem for p in images_dir.glob("*.jpg"))


def _load_from_sample(sample_id: str):
    img = cv2.imread(str(SAMPLES_DIR / "images" / f"{sample_id}.jpg"))
    gt_path = SAMPLES_DIR / "masks" / f"{sample_id}.jpg"
    gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE) if gt_path.exists() else None
    return img, gt


def _load_from_upload(data: bytes):
    arr = np.frombuffer(data, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR), None


with st.sidebar:
    st.header("Đầu vào")
    samples = _list_samples()
    choice = st.selectbox("Ảnh mẫu", ["(upload ảnh riêng)"] + samples)
    uploaded = st.file_uploader("Hoặc upload ảnh", type=["jpg", "jpeg", "png"])

    st.header("Tham số Phase B")
    fg_ratio = st.slider("watershed_fg_ratio", 0.1, 0.7, 0.4, 0.05)
    energy_weight = st.slider("slic_energy_weight", 0.0, 1.0, 0.3, 0.1)
    otsu_invert = st.checkbox("Otsu invert (polyp tối hơn nền)", value=False)

if uploaded is not None:
    img, gt_raw = _load_from_upload(uploaded.read())
elif choice != "(upload ảnh riêng)":
    img, gt_raw = _load_from_sample(choice)
else:
    img, gt_raw = None, None

if img is None:
    st.info("Chọn ảnh mẫu ở thanh bên hoặc upload ảnh để bắt đầu.")
    st.stop()

cfg = PipelineConfig(watershed_fg_ratio=fg_ratio, slic_energy_weight=energy_weight, otsu_invert=otsu_invert)
result = run_pipeline(img, cfg)
a, c, b = result.phase_a, result.phase_c, result.phase_b

tab1, tab2, tab3, tab4 = st.tabs(["Ảnh gốc", "Phase A + C", "Phase B", "Phase D — Đánh giá"])

with tab1:
    col1, col2 = st.columns(2)
    col1.image(_to_rgb(img), caption=f"Input gốc {img.shape}", width="stretch")
    col2.image(_to_rgb(a.resized), caption="Resized 256x256", width="stretch")

with tab2:
    st.subheader("Phase A — Preprocessing")
    cols = st.columns(4)
    cols[0].image(a.specular_mask, caption=f"Specular mask ({a.specular_ratio * 100:.1f}%)", width="stretch")
    cols[1].image(_to_rgb(a.despeckled), caption="Specular removed", width="stretch")
    cols[2].image(_to_rgb(a.denoised), caption="Bilateral filter", width="stretch")
    cols[3].image(_to_rgb(a.color), caption="CLAHE (kênh L)", width="stretch")
    st.image(a.roi, caption=f"ROI mask ({a.roi_coverage * 100:.1f}%)", width="stretch")

    st.subheader("Phase C — FFT / Wavelet (song song, input sau specular removal)")
    cols2 = st.columns(3)
    cols2[0].image(_normalize_float(c.fft_magnitude), caption="FFT magnitude (log, chuẩn hoá)", width="stretch")
    cols2[1].image(c.denoised, caption="Wavelet denoised", width="stretch", clamp=True)
    cols2[2].image(c.energy_map, caption="Energy map", width="stretch", clamp=True)
    st.caption(f"sigma={c.sigma:.5f}  threshold={c.threshold:.5f}  total_energy={c.total_energy:.1f}")

with tab3:
    st.subheader("Phase B — Segmentation")
    cols = st.columns(3)
    cols[0].image(b.otsu_mask, caption=f"Otsu (thr={b.otsu_threshold:.0f})", width="stretch")
    cols[1].image(b.morph_mask, caption="Morphology open+close", width="stretch")
    cols[2].image(b.largest_mask, caption="Largest component", width="stretch")
    cols3 = st.columns(3)
    cols3[0].image(b.filled_mask, caption="Fill holes", width="stretch")
    cols3[1].image(b.watershed_mask, caption="Watershed", width="stretch")
    cols3[2].image(b.final_mask, caption=f"SLIC vote ({b.n_objects} vùng, {b.area_ratio * 100:.1f}%)", width="stretch")

    overlay = a.color.copy()
    cv2.drawContours(overlay, b.contours, -1, (0, 255, 0), 2)
    st.image(_to_rgb(overlay), caption="Contour overlay lên ảnh gốc", width="stretch")

with tab4:
    st.subheader("Phase D — Đánh giá ảnh hiện tại")
    if gt_raw is not None:
        gt = prepare_gt(gt_raw, cfg.resize_to)
        m = compute_metrics(b.final_mask, gt)
        label = classify_failure(m)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Dice", f"{m.dice:.4f}")
        c2.metric("IoU", f"{m.iou:.4f}")
        c3.metric("Precision", f"{m.precision:.4f}")
        c4.metric("Recall", f"{m.recall:.4f}")
        st.write(f"**Phân loại:** {label} — {FAILURE_HINTS[label]}")

        diff = np.zeros((*b.final_mask.shape, 3), dtype=np.uint8)
        pred_bool, gt_bool = b.final_mask > 0, gt > 0
        diff[pred_bool & gt_bool] = (0, 255, 0)
        diff[pred_bool & ~gt_bool] = (0, 0, 255)
        diff[~pred_bool & gt_bool] = (255, 0, 0)
        st.image(diff, caption="TP=xanh lá  FP=đỏ  FN=xanh dương", width="stretch")
    else:
        st.info("Ảnh này không có ground-truth mask (upload tự do) — không tính được metric.")

    st.subheader("Tổng hợp trên tập test (nếu đã chạy scripts/run_batch.py)")
    metrics_csv = OUTPUTS_DIR / "metrics.csv"
    if metrics_csv.exists():
        df = pd.read_csv(metrics_csv)
        st.dataframe(df.describe())
        st.bar_chart(df.set_index("id")["dice"])
    else:
        st.caption("Chưa có outputs/metrics.csv — chạy `python -m scripts.run_batch test` trước.")
```

## Chạy thử & kiểm tra input/output

```bash
streamlit run frontend/app.py
```

Trình duyệt tự mở `http://localhost:8501`. Kiểm tra theo checklist:

1. Chọn 1 ảnh mẫu trong sidebar → 4 tab đều có ảnh hiển thị, không có traceback đỏ.
2. Kéo slider `watershed_fg_ratio` từ 0.1 lên 0.7 → quan sát Tab 3, `SLIC vote (N vùng, X%)` thay
   đổi theo thời gian thực — xác nhận UI thực sự nối tới `core.run_pipeline`, không hiển thị ảnh
   tĩnh.
3. Tab 4 với ảnh mẫu có ground-truth → 4 số liệu (Dice/IoU/Precision/Recall) hiển thị, nhãn phân
   loại lỗi đúng định dạng (VD "Under-segmentation — Recall thấp...").
4. Upload 1 ảnh bất kỳ không có mask → Tab 4 hiển thị đúng thông báo "không tính được metric",
   không crash.
5. Nếu đã chạy `scripts/run_batch.py test` (Bài 06), phần dưới Tab 4 hiển thị bảng `describe()` +
   biểu đồ cột Dice theo từng ảnh.

## Lỗi thường gặp

1. **Dùng `use_container_width=True`** (tham số cũ của Streamlit) thay vì `width="stretch"` — các
   phiên bản Streamlit gần đây (≥1.5x) đã deprecate tham số cũ; dùng nhầm vẫn chạy được (có
   warning) trên bản cũ nhưng lỗi trên bản mới đã bỏ hẳn tham số đó.
2. **Không gọi `st.stop()` khi chưa có ảnh** — nếu bỏ qua bước này và để code chạy tiếp xuống
   `run_pipeline(None, cfg)`, toàn bộ ứng dụng crash với traceback khó hiểu ngay khi mới mở trang
   (trước khi người dùng kịp chọn ảnh).
3. **Quên đổi BGR→RGB (`_to_rgb`)** trước khi gọi `st.image` cho ảnh màu đọc bằng `cv2.imread` —
   ảnh vẫn hiển thị, không báo lỗi, nhưng màu sắc bị đảo kênh đỏ/xanh dương, rất dễ bỏ sót khi tự
   kiểm tra qua loa (ảnh polyp đỏ nhìn giống polyp xanh dương lúc đầu vẫn "trông hợp lý").
4. **Đặt `st.set_page_config` không phải lệnh Streamlit đầu tiên trong script** — Streamlit yêu
   cầu `set_page_config` phải chạy trước bất kỳ lệnh `st.*` nào khác; đặt sau `st.title` hoặc bất
   kỳ output nào sẽ báo lỗi rõ ràng ngay khi chạy.

## Kết nối sang bài tiếp theo

`frontend/app.py` chạy tốt ở local là điều kiện cần trước khi deploy — Bài 08 chỉ thêm một lớp
entrypoint mỏng (`streamlit_app.py`) và cấu hình môi trường Cloud xung quanh đúng file này, không
sửa logic UI.
