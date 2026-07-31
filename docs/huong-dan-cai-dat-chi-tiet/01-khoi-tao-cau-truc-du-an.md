# 01 — Khởi tạo cấu trúc dự án & module nền tảng

## Bài toán đang giải

Dataset: **Kvasir-SEG** tại `D:\TGMT\raw\kvasir-seg\` — 1000 ảnh nội soi RGB (`images/`), 1000 mask
nhị phân ground-truth tương ứng (`masks/`). Ảnh có kích thước thay đổi (vd. 622×529, 1348×1070...)
và có viền đen của khung nội soi.

Mục tiêu: xây dựng pipeline **segmentation polyp hoàn toàn bằng xử lý ảnh cổ điển** (không deep
learning), theo đúng 4 pha:

```
Ảnh RGB → Phase A (Preprocessing) → Phase C (FFT/Wavelet, song song) → Phase B (Segmentation) → Phase D (Evaluation)
```

và một app Streamlit để demo trực quan.

## Vì sao cấu trúc thư mục như thế này

```
D:\TGMT\
  raw\kvasir-seg\        (dataset gốc — không sửa)
  data\splits.json        (train/val/test, sinh tự động)
  src\
    config.py              # đường dẫn + tham số mặc định
    io_utils.py              # đọc ảnh/mask
    preprocessing.py          # Phase A
    frequency.py               # Phase C
    segmentation.py             # Phase B
    evaluate.py                  # Phase D (metrics + failure taxonomy)
    pipeline.py                   # orchestrator: gọi A → C → B → D theo đúng thứ tự
  scripts\
    split_dataset.py               # tạo train/val/test split
    tune_on_train.py                 # grid-search tham số
    run_batch.py                      # đánh giá hàng loạt, xuất outputs/
  app\
    streamlit_app.py                   # UI 4 tab
  outputs\                              # sinh ra: metrics.csv, report.md, predictions/, failure_cases/
  tests\                                 # 1 file test cho mỗi module trên
```

**Nguyên tắc quan trọng nhất của toàn bộ project:** `src/pipeline.py` là **nơi duy nhất** gọi cả 4
pha theo đúng thứ tự. Cả `scripts/run_batch.py` (đánh giá hàng loạt) lẫn `app/streamlit_app.py`
(demo tương tác) đều gọi cùng một hàm `pipeline.run_pipeline()` — không module nào được phép tự cài
lại logic segmentation. Lý do: nếu app và batch script tính toán khác nhau dù chỉ một chút, con số
Dice hiển thị trên app sẽ không khớp với `outputs/metrics.csv`, gây nhầm lẫn khi báo cáo.

## Bước 1 — Khởi tạo git & khung thư mục

PowerShell:
```powershell
Set-Location D:\TGMT
git init
New-Item -ItemType Directory -Force -Path src, scripts, app, tests, data, outputs
```

Git Bash:
```bash
cd /d/TGMT
git init
mkdir -p src scripts app tests data outputs
```

## Bước 2 — Tạo file `.gitignore`

Tạo file `D:\TGMT\.gitignore` với nội dung:

```
__pycache__/
*.pyc
.pytest_cache/
outputs/
data/splits.json
.venv/
raw/
```

*Tại sao bỏ qua `outputs/` và `data/splits.json`:* đây là artifact được sinh ra bởi script, chạy lại
là có ngay, không cần lưu trong git (tránh git diff nhiễu). *Tại sao bỏ qua `raw/`:* đây là dataset
gốc (1000+ ảnh, dung lượng lớn) — không bao giờ nên commit dataset vào git. *Tại sao bỏ qua
`.venv/`:* virtual environment là môi trường cục bộ của từng máy, tái tạo lại bằng
`requirements.txt` chứ không commit thẳng.

## Bước 3 — Tạo `requirements.txt`

```
opencv-python>=5.0
numpy>=2.2
scipy>=1.16
scikit-image>=0.26
PyWavelets>=1.8
streamlit>=1.56
pandas>=2.2
matplotlib>=3.10
pytest>=9.1
```

Cài đặt toàn bộ thư viện (đảm bảo virtual environment ở chương 00 đang được kích hoạt — thấy tiền tố
`(.venv)` ở đầu dòng lệnh):
```powershell
pip install -r requirements.txt
```

Lệnh này sẽ mất vài phút vì OpenCV, SciPy, scikit-image là các gói khá nặng. Kiểm tra cài thành công:
```powershell
python -c "import cv2, numpy, scipy, skimage, pywt, streamlit, pandas, matplotlib, pytest; print('OK')"
```
Phải in ra `OK` không có traceback.

## Bước 4 — Tạo `pytest.ini`

```ini
[pytest]
pythonpath = .
```

*Tại sao cần dòng này:* các file test dùng `from src import config`. Không có dòng
`pythonpath = .`, pytest sẽ không tự thêm thư mục gốc dự án vào `sys.path`, và import sẽ lỗi bất kể
bạn chạy `pytest` từ thư mục nào.

## Bước 5 — Package markers

PowerShell:
```powershell
New-Item -ItemType File -Path src\__init__.py, scripts\__init__.py
```

Git Bash:
```bash
touch src/__init__.py scripts/__init__.py
```

File này để trống — sự tồn tại của nó là thứ báo cho Python biết `src/` và `scripts/` là package
(cho phép cú pháp `from src import config`).

## Bước 6 — `src/config.py` (module nền tảng — mọi thứ khác đều phụ thuộc vào đây)

### Test trước (TDD — viết test fail trước khi viết code)

Tạo file `tests/test_config.py`:
```python
import json

from src import config


def test_raw_dataset_paths_exist():
    assert config.IMAGES_DIR.exists()
    assert config.MASKS_DIR.exists()


def test_load_params_defaults_when_no_best_params(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "BEST_PARAMS_PATH", tmp_path / "best_params.json")
    params = config.load_params()
    assert params == config.DEFAULT_PARAMS


def test_load_params_merges_best_params(tmp_path, monkeypatch):
    best_path = tmp_path / "best_params.json"
    best_path.write_text(json.dumps({"alpha": 0.55}))
    monkeypatch.setattr(config, "BEST_PARAMS_PATH", best_path)
    params = config.load_params()
    assert params["alpha"] == 0.55
    assert params["fg_ratio"] == config.DEFAULT_PARAMS["fg_ratio"]
```

Chạy để xác nhận **FAIL** đúng lý do (module `src.config` chưa tồn tại — đây là bước "red" bắt buộc
trong TDD: phải thấy test thất bại vì lý do đúng trước khi viết code):
```powershell
python -m pytest tests/test_config.py -v
```

### Implementation

Tạo file `src/config.py`:
```python
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "raw" / "kvasir-seg"
IMAGES_DIR = RAW_DIR / "images"
MASKS_DIR = RAW_DIR / "masks"
DATA_DIR = PROJECT_ROOT / "data"
SPLITS_PATH = DATA_DIR / "splits.json"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
BEST_PARAMS_PATH = OUTPUTS_DIR / "best_params.json"

IMG_SIZE = 256

DEFAULT_PARAMS = {
    "alpha": 0.7,               # fusion weight: gray vs energy map before Otsu
    "otsu_bias": 0,             # additive bias applied to the Otsu threshold
    "morph_open_ksize": 2,
    "morph_close_ksize": 3,
    "fg_ratio": 0.4,            # watershed sure-foreground ratio
    "slic_n_segments": 150,
    "slic_compactness": 10,
}


def load_params():
    """DEFAULT_PARAMS merged with outputs/best_params.json, if it exists."""
    params = dict(DEFAULT_PARAMS)
    if BEST_PARAMS_PATH.exists():
        with open(BEST_PARAMS_PATH) as f:
            params.update(json.load(f))
    return params
```

**Giải thích:**
- `PROJECT_ROOT` tính từ `__file__`, không hardcode — code chạy đúng bất kể bạn `cd` vào đâu.
- `load_params()` luôn bắt đầu từ `DEFAULT_PARAMS` rồi hoà trộn `outputs/best_params.json` nếu có.
  Đây chính là cơ chế để script tune tham số (xem chương 07) tự động "nâng cấp" tham số cho mọi nơi
  gọi `load_params()`, không cần sửa code ở đâu khác.
- `alpha=0.7` mặc định thiên về cường độ gray đã khử nhiễu (70%) hơn energy map từ wavelet (30%) —
  vì energy map chỉ là gợi ý về texture, không nên lấn át thông tin cường độ gốc.

Chạy lại test → phải **PASS** (3 passed):
```powershell
python -m pytest tests/test_config.py -v
```

Commit:
```powershell
git add .gitignore requirements.txt pytest.ini src/__init__.py src/config.py scripts/__init__.py tests/test_config.py
git commit -m "chore: scaffold project structure and config"
```

## Bước 7 — `src/io_utils.py` (đọc dataset)

### Test trước

Tạo file `tests/test_io_utils.py`:
```python
import numpy as np
import pytest

from src import io_utils


def test_list_dataset_ids_returns_nonempty_sorted_list():
    ids = io_utils.list_dataset_ids()
    assert len(ids) > 0
    assert ids == sorted(ids)


def test_load_image_returns_bgr_uint8():
    sample_id = io_utils.list_dataset_ids()[0]
    img = io_utils.load_image(sample_id)
    assert img.dtype == np.uint8
    assert img.ndim == 3
    assert img.shape[2] == 3


def test_load_mask_returns_binary_uint8():
    sample_id = io_utils.list_dataset_ids()[0]
    mask = io_utils.load_mask(sample_id)
    assert mask.dtype == np.uint8
    unique_values = set(np.unique(mask).tolist())
    assert unique_values <= {0, 255}


def test_load_image_raises_for_missing_id():
    with pytest.raises(FileNotFoundError):
        io_utils.load_image("this_id_does_not_exist")
```

### Implementation

Tạo file `src/io_utils.py`:
```python
import cv2

from src import config


def list_dataset_ids():
    """Sorted list of ids present in both images/ and masks/."""
    image_ids = {p.stem for p in config.IMAGES_DIR.glob("*.jpg")}
    mask_ids = {p.stem for p in config.MASKS_DIR.glob("*.jpg")}
    return sorted(image_ids & mask_ids)


def load_image(image_id):
    """Load a BGR image (uint8, HxWx3) by id."""
    path = config.IMAGES_DIR / f"{image_id}.jpg"
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")
    return img


def load_mask(image_id):
    """Load a strictly-binary mask (uint8, HxW, {0,255}) by id."""
    path = config.MASKS_DIR / f"{image_id}.jpg"
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Mask not found: {path}")
    _, mask_bin = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    return mask_bin
```

**Giải thích:** `load_mask` re-threshold ảnh mask ở ngưỡng 127 vì mask trong Kvasir-SEG được lưu ở
định dạng JPEG — một định dạng **lossy** (mất dữ liệu). Sau khi giải nén, một số pixel có thể lệch
khỏi 0/255 sạch (vd. 253, 2) do nén ảnh. Mọi metric ở Phase D đều giả định ground-truth nhị phân
tuyệt đối, nên ta làm sạch một lần ở đây thay vì phải xử lý ở từng hàm metric.

Chạy test, xác nhận PASS, rồi commit:
```powershell
python -m pytest tests/test_io_utils.py -v
git add src/io_utils.py tests/test_io_utils.py
git commit -m "feat: add dataset I/O helpers"
```

## Bước 8 — `scripts/split_dataset.py` (train/val/test)

**Tại sao cần bước này trước khi đụng vào thuật toán:** pipeline không có tham số học được, nhưng
vẫn có các hằng số chọn tay (α, Otsu bias, fg_ratio...). Ta cần một phân chia dữ liệu cố định, tái
lập được: `train` (lấy mẫu con) để grid-search tham số, `val` để chọn bộ tham số thắng cuộc, `test`
giữ lại hoàn toàn để báo cáo kết quả cuối cùng một cách khách quan.

### Test trước

Dùng `monkeypatch` để giả lập danh sách id, không phụ thuộc số lượng ảnh thật hiện tại — nếu không,
test sẽ vỡ ngay khi ai đó thêm/bớt ảnh trong dataset.

Tạo file `tests/test_split_dataset.py`:
```python
from scripts import split_dataset


def test_build_splits_disjoint_and_ratio(monkeypatch):
    fake_ids = [f"id_{i:03d}" for i in range(100)]
    monkeypatch.setattr(split_dataset.io_utils, "list_dataset_ids", lambda: fake_ids)

    splits = split_dataset.build_splits(train_ratio=0.7, val_ratio=0.15, seed=42)

    all_ids = splits["train"] + splits["val"] + splits["test"]
    assert sorted(all_ids) == sorted(fake_ids)
    assert len(splits["train"]) == 70
    assert len(splits["val"]) == 15
    assert len(splits["test"]) == 15


def test_build_splits_deterministic_with_seed(monkeypatch):
    fake_ids = [f"id_{i:03d}" for i in range(50)]
    monkeypatch.setattr(split_dataset.io_utils, "list_dataset_ids", lambda: fake_ids)

    splits_a = split_dataset.build_splits(seed=7)
    splits_b = split_dataset.build_splits(seed=7)

    assert splits_a == splits_b
```

### Implementation

Tạo file `scripts/split_dataset.py`:
```python
import json
import random

from src import config, io_utils


def build_splits(train_ratio=0.7, val_ratio=0.15, seed=42):
    ids = io_utils.list_dataset_ids()
    shuffled = ids[:]
    random.Random(seed).shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train:n_train + n_val],
        "test": shuffled[n_train + n_val:],
    }


def main():
    splits = build_splits()
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.SPLITS_PATH, "w") as f:
        json.dump(splits, f, indent=2)
    print(f"train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}")


if __name__ == "__main__":
    main()
```

**Giải thích:** dùng `random.Random(seed)` (một instance riêng) thay vì module `random` toàn cục —
gọi `build_splits()` nhiều lần trong cùng tiến trình sẽ luôn cho cùng kết quả với cùng seed, không bị
ảnh hưởng bởi trạng thái RNG toàn cục còn sót lại từ chỗ khác.

Chạy test, rồi chạy thật để sinh split trên dataset thật:
```powershell
python -m pytest tests/test_split_dataset.py -v

python -m scripts.split_dataset
# → train=700 val=150 test=150
```

Commit (lưu ý `data/splits.json` bị `.gitignore` — là artifact sinh ra, tạo lại bất cứ lúc nào bằng
lệnh trên, không commit):
```powershell
git add scripts/split_dataset.py tests/test_split_dataset.py
git commit -m "feat: add train/val/test split generator"
```

## Kết quả kiểm chứng thực tế

Chạy trên dataset thật (1000 ảnh): `train=700 val=150 test=150` — khớp đúng tỉ lệ 70/15/15.

Tiếp theo: `02-phase-a-preprocessing.md`.
