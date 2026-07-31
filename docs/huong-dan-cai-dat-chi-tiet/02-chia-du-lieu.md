# 02 — Chia tập train / val / test (`scripts/split_dataset.py`)

## Mục tiêu

Tạo `data/splits.json` chia 1000 ảnh Kvasir-SEG thành train (70%) / val (15%) / test (15%) với
seed cố định, dùng xuyên suốt mọi bước tune tham số và đánh giá ở các chương sau.

## Vấn đề cần giải quyết

Pipeline này không "học" trọng số như deep learning, nhưng vẫn có **tham số cần tune bằng dữ liệu
thật**: cờ Otsu `BINARY`/`BINARY_INV` (`otsu_invert`), `watershed_fg_ratio`, `slic_energy_weight`
(xem chương 07). Nếu tune các tham số này bằng cách thử trực tiếp trên toàn bộ 1000 ảnh rồi cũng
dùng chính 1000 ảnh đó để báo cáo Dice/IoU cuối cùng, con số đo được sẽ **lạc quan giả tạo** — vì
tham số đã được chọn để "ăn khớp" với chính tập dữ liệu dùng để đánh giá nó. Đây là **data
leakage**, lỗi phương pháp luận phổ biến nhất khi báo cáo kết quả một pipeline.

Giải pháp chuẩn — 3 tập tách biệt, không giao nhau:
- **train**: đo đặc tính thống nghiệm của dữ liệu (polyp sáng hơn hay tối hơn nền?) và grid-search
  thô tham số.
- **val**: *chọn* bộ tham số tốt nhất trong số các ứng viên đã thử trên train.
- **test**: không đụng đến cho tới bước đánh giá cuối cùng — con số công bố trong báo cáo phải đo
  trên tập này.

## Ý tưởng thuật toán

Chỉ là **shuffle có seed cố định rồi cắt theo tỉ lệ**. Ba điểm mấu chốt:

1. **Seed cố định** (`random.Random(42)`) — mọi lần chạy lại cho ra đúng cùng cách chia.
2. **Sort danh sách ID trước khi shuffle** — `Path.glob()` trả về thứ tự phụ thuộc hệ điều hành,
   không `sorted()` trước thì cùng seed trên hai máy khác nhau có thể ra hai cách chia khác nhau.
3. **Cắt theo tỉ lệ trên danh sách đã shuffle**, không random riêng lẻ từng tập — tránh trùng lặp
   ảnh giữa các tập.

**Giới hạn cố hữu:** với 1000 ảnh, val/test 150 ảnh mỗi tập đủ để ước lượng Dice trung bình ổn
định, nhưng không đủ lớn để phát hiện chênh lệch nhỏ (<1-2%) giữa hai bộ tham số gần nhau —
grid-search ở chương 07 vì vậy chỉ thử một lưới tham số **thô** (3×3 tổ hợp).

## Implementation

```python
# scripts/split_dataset.py
import json
import random
from pathlib import Path

RAW_IMAGES = Path("raw/kvasir-seg/images")
OUT_PATH = Path("data/splits.json")
SEED = 42
TRAIN_RATIO, VAL_RATIO = 0.70, 0.15


def main():
    ids = sorted(p.stem for p in RAW_IMAGES.glob("*.jpg"))
    rng = random.Random(SEED)
    rng.shuffle(ids)

    n = len(ids)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    splits = {
        "train": sorted(ids[:n_train]),
        "val": sorted(ids[n_train:n_train + n_val]),
        "test": sorted(ids[n_train + n_val:]),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    print(f"train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}")


if __name__ == "__main__":
    main()
```

**Giải thích các điểm không hiển nhiên:**
- `p.stem` lấy tên file không kèm đuôi — `images/` và `masks/` dùng chung ID, chỉ cần lưu ID.
- `ids[n_train + n_val:]` tự động là test — không tính `n_test` riêng, tránh lỗi làm tròn.
- `sorted()` áp cho từng tập con sau khi cắt chỉ để `splits.json` dễ đọc bằng mắt, không ảnh hưởng
  tới việc train/val/test đã được chốt bởi bước shuffle.

## Chạy thử & kiểm tra

```powershell
python -m scripts.split_dataset
```

Kỳ vọng in ra đúng:
```
train=700 val=150 test=150
```

Kiểm tra thêm 3 tập không giao nhau và tổng đúng 1000:
```python
import json
splits = json.load(open("data/splits.json", encoding="utf-8"))
all_ids = splits["train"] + splits["val"] + splits["test"]
print(len(all_ids), len(set(all_ids)))             # phải bằng nhau và bằng 1000
print(set(splits["train"]) & set(splits["test"]))  # phải là set() rỗng
```

## Lỗi thường gặp

1. **Dùng `random.shuffle()` (module-level) thay vì `random.Random(SEED).shuffle()`** — module
   `random` toàn cục có thể bị ảnh hưởng bởi code khác gọi `random` trước đó, khiến kết quả không
   tái lập được.
2. **Chạy lại script sau khi đã tune xong** — nếu dataset thay đổi (thêm/bớt ảnh) sau khi
   `outputs/best_params.json` đã tune trên cách chia cũ, tham số không còn khớp với val/test mới.
3. **Chạy script từ sai thư mục** — `RAW_IMAGES = Path("raw/kvasir-seg/images")` là đường dẫn
   tương đối; phải chạy `python -m scripts.split_dataset` từ `D:\TGMT_final`, không phải từ trong
   `scripts/`.

## Kết nối sang chương tiếp theo

`data/splits.json` chưa dùng ngay ở chương 03–06 (các chương đó code từng hàm `core/` độc lập,
kiểm tra bằng ảnh tổng hợp qua `pytest`, không cần dataset thật). Nó được dùng lại từ chương 07
(`tune_on_train.py`, `run_batch.py`).

Tiếp theo: `03-phase-a-tien-xu-ly.md`.
