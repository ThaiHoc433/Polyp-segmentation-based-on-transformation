# 08 — App Streamlit 4 tab (`app/streamlit_app.py`)

## Vai trò

Đây là deliverable mà một người không lập trình có thể bấm thử trực tiếp — gọi **đúng cùng một** hàm
`pipeline.run_pipeline()` như script batch (chương 07), chỉ khác là trực quan hoá theo từng tab thay
vì đổ ra CSV.

**Tại sao không viết automated pytest cho file này:** ứng dụng Streamlit chạy trong một runtime thực
thi script (`ScriptRunContext`) mà `pytest`/`import` thông thường không cung cấp — import trực tiếp
module có thể không làm gì hoặc phát sinh cảnh báo runtime không liên quan đến bug thật. Mọi hàm mà
file này gọi (`pipeline.run_pipeline` và toàn bộ bên dưới nó) đã có test thật ở các chương 02–06;
đúng đắn riêng của file này được xác minh bằng `AppTest` (headless) và checklist thủ công bên dưới.

## Bốn tab và nội dung

| Tab | Nội dung |
|-----|----------|
| 1. Upload | Chọn ảnh mẫu từ dataset hoặc upload ảnh mới; hiển thị ảnh gốc + metadata (kích thước). |
| 2. Preprocessing | 4 ảnh Phase A (specular removed, bilateral, CLAHE, ROI mask) + 3 ảnh Phase C (FFT spectrum, wavelet denoised, energy map) + chỉ số HF energy ratio. |
| 3. Segmentation | 6 giai đoạn của Phase B (fused → Otsu → morphology → largest-CC+fill-holes → watershed → SLIC) + overlay biên contour lên ảnh gốc. |
| 4. Evaluation | Nếu ảnh có ground-truth: Dice/IoU/Precision/Recall + nhãn nhóm lỗi + tam liên GT/prediction/diff (TP/FP/FN). Bên dưới: biểu đồ Dice tổng hợp + bảng 10 ảnh tệ nhất đọc từ `outputs/metrics.csv`. |

Sidebar có 3 slider (`alpha`, `fg_ratio`, `slic_n_segments`) để chỉnh tham số trực tiếp và xem kết
quả thay đổi ngay ở tab 3/4 — mặc định đọc từ `outputs/best_params.json` nếu file này tồn tại (tức là
tham số đã tune ở chương 07), nếu không thì dùng `config.DEFAULT_PARAMS`.

## Implementation

Tạo file `app/streamlit_app.py`:
```python
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src import config, io_utils, pipeline

st.set_page_config(page_title="Polyp Segmentation (Classical CV)", layout="wide")


def to_rgb(img_bgr):
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def to_display(float_or_gray):
    arr = float_or_gray
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    return arr


@st.cache_data
def get_sample_ids():
    return io_utils.list_dataset_ids()


def sidebar_params():
    defaults = config.load_params()
    st.sidebar.header("Tham số Segmentation")
    params = dict(defaults)
    params["alpha"] = st.sidebar.slider("alpha (fusion weight)", 0.0, 1.0, float(defaults["alpha"]), 0.05)
    params["fg_ratio"] = st.sidebar.slider("fg_ratio (watershed)", 0.1, 0.9, float(defaults["fg_ratio"]), 0.05)
    params["slic_n_segments"] = st.sidebar.slider("SLIC n_segments", 50, 400, int(defaults["slic_n_segments"]), 10)
    return params


def main():
    st.title("Classical Polyp Segmentation Pipeline — Kvasir-SEG")

    st.sidebar.header("Nguồn ảnh")
    mode = st.sidebar.radio("Chọn nguồn", ["Ảnh mẫu trong dataset", "Upload ảnh mới"])

    img_bgr, mask_gt, image_label = None, None, ""
    if mode == "Ảnh mẫu trong dataset":
        image_id = st.sidebar.selectbox("Chọn ảnh", get_sample_ids())
        img_bgr = io_utils.load_image(image_id)
        mask_gt = io_utils.load_mask(image_id)
        image_label = image_id
    else:
        uploaded = st.sidebar.file_uploader("Upload ảnh (jpg/png)", type=["jpg", "jpeg", "png"])
        if uploaded is not None:
            file_bytes = np.frombuffer(uploaded.read(), np.uint8)
            img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            image_label = uploaded.name

    params = sidebar_params()

    if img_bgr is None:
        st.info("Hãy chọn một ảnh mẫu hoặc upload ảnh để bắt đầu.")
        return

    result = pipeline.run_pipeline(img_bgr, mask_gt=mask_gt, params=params)
    tab1, tab2, tab3, tab4 = st.tabs(["1. Upload", "2. Preprocessing", "3. Segmentation", "4. Evaluation"])

    with tab1:
        st.subheader(f"Ảnh gốc: {image_label}")
        col1, col2 = st.columns(2)
        col1.image(to_rgb(img_bgr), caption="Ảnh gốc", width="stretch")
        col2.write({"height": img_bgr.shape[0], "width": img_bgr.shape[1], "channels": img_bgr.shape[2]})

    with tab2:
        st.subheader("Phase A — Preprocessing")
        pre = result["preprocessing"]
        cols = st.columns(4)
        cols[0].image(to_rgb(pre["specular_removed"]), caption="Specular removed", width="stretch")
        cols[1].image(to_rgb(pre["bilateral"]), caption="Bilateral filter", width="stretch")
        cols[2].image(to_rgb(pre["clahe"]), caption="CLAHE (LAB)", width="stretch")
        cols[3].image(pre["roi_mask"], caption="ROI mask", width="stretch")

        st.subheader("Phase C — FFT / Wavelet (song song)")
        cols2 = st.columns(3)
        cols2[0].image(to_display(result["fft_magnitude"]), caption="FFT log-magnitude", width="stretch")
        cols2[1].image(to_display(result["wavelet_denoised"]), caption="Wavelet denoised", width="stretch")
        cols2[2].image(to_display(result["energy_map"]), caption="Energy map", width="stretch")
        st.metric("High-frequency energy ratio", f"{result['hf_energy_ratio']:.4f}")

    with tab3:
        st.subheader("Phase B — Segmentation")
        seg = result["segmentation"]
        cols = st.columns(3)
        cols[0].image(seg["fused"], caption="Fused (gray + energy)", width="stretch")
        cols[1].image(seg["otsu_mask"], caption="Otsu", width="stretch")
        cols[2].image(seg["morph_mask"], caption="Morphology open+close", width="stretch")
        cols = st.columns(3)
        cols[0].image(seg["filled_mask"], caption="Largest CC + fill holes", width="stretch")
        cols[1].image(seg["watershed_mask"], caption="Watershed", width="stretch")
        cols[2].image(seg["final_mask"], caption="SLIC majority vote (final)", width="stretch")

        overlay = cv2.resize(img_bgr, (config.IMG_SIZE, config.IMG_SIZE)).copy()
        cv2.drawContours(overlay, seg["contours"], -1, (0, 255, 0), 2)
        st.image(to_rgb(overlay), caption="Contour overlay", width="stretch")

    with tab4:
        st.subheader("Phase D — Evaluation")
        if "metrics" in result:
            metrics = result["metrics"]
            cols = st.columns(4)
            cols[0].metric("Dice", f"{metrics['dice']:.4f}")
            cols[1].metric("IoU", f"{metrics['iou']:.4f}")
            cols[2].metric("Precision", f"{metrics['precision']:.4f}")
            cols[3].metric("Recall", f"{metrics['recall']:.4f}")
            st.write(f"Failure category: **{metrics['case']}**")

            gt, pred = result["gt_mask"], result["final_mask"]
            diff = np.zeros((*pred.shape, 3), dtype=np.uint8)
            diff[(gt > 0) & (pred > 0)] = (0, 255, 0)
            diff[(gt == 0) & (pred > 0)] = (0, 0, 255)
            diff[(gt > 0) & (pred == 0)] = (255, 0, 0)
            cols = st.columns(3)
            cols[0].image(gt, caption="Ground truth", width="stretch")
            cols[1].image(pred, caption="Prediction", width="stretch")
            cols[2].image(diff, caption="Diff (green=TP, đỏ=FP, xanh dương=FN)", width="stretch")
        else:
            st.info("Ảnh upload không có ground-truth để so sánh.")

        st.subheader("Thống kê tổng hợp (outputs/metrics.csv)")
        metrics_csv = config.OUTPUTS_DIR / "metrics.csv"
        if metrics_csv.exists():
            df = pd.read_csv(metrics_csv)
            st.bar_chart(df["dice"])
            st.dataframe(df.sort_values("dice").head(10))
        else:
            st.info("Chưa có outputs/metrics.csv — hãy chạy scripts/run_batch.py trước.")


if __name__ == "__main__":
    main()
```

**Tại sao app gọi `pipeline.run_pipeline` với đúng cấu trúc `params` như script batch:** nếu app tự
tính segmentation theo cách khác (ví dụ bỏ qua SLIC cho nhanh), một sinh viên có thể thấy Dice trên
app không khớp với `outputs/metrics.csv` cho cùng một ảnh — đây chính xác là sự không nhất quán mà
thiết kế "một orchestrator duy nhất" (chương 06) tồn tại để ngăn chặn.

## Cài thêm gì trước khi chạy app

App dùng đúng các thư viện đã có trong `requirements.txt` (`streamlit`, `pandas`) — nếu đã làm đúng
chương 01, không cần cài thêm gì.

## Chạy thử app

```powershell
python -m streamlit run app/streamlit_app.py
```

Streamlit sẽ tự mở trình duyệt tại `http://localhost:8501`. Nếu cổng 8501 bận, Streamlit tự chuyển
sang cổng kế tiếp và in ra địa chỉ trong terminal.

## Xác minh không cần trình duyệt (headless)

Kiểm tra cú pháp và khởi động headless:
```powershell
python -m py_compile app/streamlit_app.py
python -m streamlit run app/streamlit_app.py --server.headless true --server.port 8502
```
Mở một terminal khác, gọi thử:
```powershell
Invoke-WebRequest -Uri http://localhost:8502 -UseBasicParsing | Select-Object -ExpandProperty StatusCode
# → 200, log ở terminal chạy streamlit không có exception
```

Kiểm tra sâu hơn bằng `streamlit.testing.v1.AppTest` (chạy thật logic của app — gọi
`pipeline.run_pipeline`, dựng cả 4 tab — mà không cần trình duyệt), lưu vào một file script tạm rồi
chạy bằng `python`:
```python
from streamlit.testing.v1 import AppTest

at = AppTest.from_file("app/streamlit_app.py", default_timeout=60)
at.run()

print("exceptions:", at.exception)        # ElementList() — rỗng, không lỗi
print("tabs:", len(at.tabs))               # 4
print("sidebar sliders:", len(at.sidebar.slider))  # 3
print("tab4 metric widgets:", len(at.tabs[3].metric))  # 4 (Dice/IoU/Precision/Recall)
```

Kết quả thật (đã xác minh trong quá trình xây dựng project): không có exception, đủ 4 tab, đủ 3
slider, tab 4 hiện đủ 4 metric.

**Lỗi thật đã từng gặp ở bước kiểm thử này:** phiên bản Streamlit cũ dùng `use_container_width=True`
cho `.image(...)`, nhưng tham số này đã bị đánh dấu loại bỏ và cần thay bằng `width="stretch"` (đã áp
dụng sẵn trong code ở trên) — nếu bạn thấy cảnh báo deprecation tương tự với bản Streamlit bạn đang
cài, đây là chỗ cần sửa.

**Kiểm tra slider thực sự phản ứng** (xác nhận "kéo slider làm thay đổi kết quả" thay vì chỉ hiển thị
tĩnh):
```python
alpha_slider = at.sidebar.slider[0]
dice_before = at.tabs[3].metric[0].value          # ví dụ 0.7266 (alpha mặc định 0.7)
alpha_slider.set_value(0.1).run()
dice_after = at.tabs[3].metric[0].value            # ví dụ 0.0468 (alpha đổi còn 0.1)
```
Dice phải thay đổi rõ rệt khi kéo slider — xác nhận app thực sự gọi lại pipeline với tham số mới.

## Checklist thủ công (phần cần mắt người xem hình ảnh)

Chạy `python -m streamlit run app/streamlit_app.py` rồi tự kiểm tra:
- [ ] Tab 1 hiện ảnh mẫu đã chọn và kích thước của nó.
- [ ] Tab 2 hiện 4 ảnh Phase A + 3 ảnh Phase C + chỉ số HF energy ratio, không lỗi.
- [ ] Tab 3 hiện đủ 6 giai đoạn segmentation + overlay contour.
- [ ] Tab 4 hiện Dice/IoU/Precision/Recall, nhãn nhóm lỗi, và tam liên GT/prediction/diff.
- [ ] Kéo các slider `alpha` / `fg_ratio` / `slic_n_segments` làm thay đổi kết quả ở tab 3 và tab 4.
- [ ] Chuyển sang "Upload ảnh mới" và tải một jpg bất kỳ: tab 1–3 hoạt động, tab 4 hiện thông báo
      "không có ground-truth" thay vì crash.

## Commit

```powershell
git add app/streamlit_app.py
git commit -m "feat: add Streamlit 4-tab interactive demo"
```

Tiếp theo: `09-chay-toan-bo-va-kiem-tra-cuoi.md`.
