# 06 — Pipeline tổng hợp (`src/pipeline.py`)

## Vai trò

Đây là module **mã hoá chính xác sơ đồ workflow** của toàn bộ project: gọi Phase A, rồi Phase C
(dùng output của A), rồi Phase B (hoà trộn A + C), rồi tuỳ chọn Phase D. Đây là điểm gọi **duy nhất**
mà cả script đánh giá hàng loạt (`scripts/run_batch.py`) lẫn app Streamlit
(`app/streamlit_app.py`) đều dùng — đảm bảo kết quả không bao giờ lệch nhau giữa "báo cáo" và "demo".

## Test trước (TDD)

**Tại sao test trên ảnh thật từ dataset ở đây, khác với các chương trước:** nhiệm vụ của module này
là **đấu nối (wiring)**, không phải tính đúng thuật toán — từng mảnh đã có test riêng ở các chương
02–05. Điều đáng kiểm tra ở đây là "lệnh gọi đầu-cuối thật có chạy được trên ảnh thật không, không
crash, số liệu trong khoảng hợp lệ" — một ảnh tổng hợp sẽ không phơi bày các vấn đề bàn giao
shape/dtype thật giữa các pha như một file JPEG thật.

Tạo file `tests/test_pipeline.py`:
```python
from src import io_utils, pipeline


def test_run_pipeline_on_real_sample():
    sample_id = io_utils.list_dataset_ids()[0]
    img = io_utils.load_image(sample_id)
    mask = io_utils.load_mask(sample_id)

    result = pipeline.run_pipeline(img, mask_gt=mask)

    assert result["final_mask"].shape == (256, 256)
    assert "metrics" in result
    metrics = result["metrics"]
    for key in ("dice", "iou", "precision", "recall"):
        assert 0.0 <= metrics[key] <= 1.0
    assert metrics["case"] in {
        "good", "under_segmentation", "over_segmentation", "boundary_noise", "severe_failure",
    }


def test_run_pipeline_without_ground_truth():
    sample_id = io_utils.list_dataset_ids()[0]
    img = io_utils.load_image(sample_id)

    result = pipeline.run_pipeline(img)

    assert "metrics" not in result
    assert result["final_mask"].shape == (256, 256)
```

## Implementation

Tạo file `src/pipeline.py`:
```python
from src import config, evaluate, frequency, preprocessing, segmentation


def run_pipeline(img_bgr, mask_gt=None, params=None):
    if params is None:
        params = config.load_params()

    # Phase A
    pre = preprocessing.preprocess(img_bgr, size=config.IMG_SIZE)

    # Phase C (parallel branch, consumes Phase A's float grayscale)
    denoised_gray, energy_map = frequency.wavelet_denoise(pre["float"])
    fft_magnitude = frequency.compute_fft_magnitude(pre["float"])
    hf_energy_ratio = frequency.compute_hf_energy_ratio(pre["float"])

    # Phase B (fuses Phase C's energy map with Phase A's denoised grayscale)
    seg = segmentation.segment(
        gray_float=denoised_gray,
        energy_map=energy_map,
        roi_mask=pre["roi_mask"],
        img_bgr_color=pre["clahe"],
        params=params,
    )

    result = {
        "preprocessing": pre,
        "fft_magnitude": fft_magnitude,
        "hf_energy_ratio": hf_energy_ratio,
        "wavelet_denoised": denoised_gray,
        "energy_map": energy_map,
        "segmentation": seg,
        "final_mask": seg["final_mask"],
        "params": params,
    }

    # Phase D (only if ground truth is available)
    if mask_gt is not None:
        gt_resized = preprocessing.resize_mask(mask_gt, size=config.IMG_SIZE)
        metrics = evaluate.compute_metrics(seg["final_mask"], gt_resized)
        metrics["case"] = evaluate.classify_case(metrics)
        result["gt_mask"] = gt_resized
        result["metrics"] = metrics

    return result
```

## Quyết định thiết kế quan trọng nhất trong file này

`params=None` mặc định gọi `config.load_params()`, **không** gọi thẳng `config.DEFAULT_PARAMS`. Đây
là nơi duy nhất quyết định "tham số nào thực sự được dùng". Một khi script tune (chương 07) ghi ra
`outputs/best_params.json`, **mọi** nơi gọi hàm này — script batch lẫn app Streamlit — tự động dùng
tham số đã tune mà không cần sửa code ở đâu khác, vì tất cả đều đi qua đúng một hàm này.

## Chạy test rồi commit

```powershell
python -m pytest tests/test_pipeline.py -v
# 2 passed — cả hai đều chạy thật trên một ảnh Kvasir-SEG thật

git add src/pipeline.py tests/test_pipeline.py
git commit -m "feat: add pipeline orchestrator wiring Phase A/C/B/D"
```

Tiếp theo: `07-tuning-va-danh-gia-hang-loat.md` — nơi ta thực sự chạy pipeline trên toàn bộ dataset.
