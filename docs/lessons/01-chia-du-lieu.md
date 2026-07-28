# Bài 01 — Chia tập train / val / test

## Mục tiêu bài học

Tạo `data/splits.json` chia 1000 ảnh Kvasir-SEG thành train (70%) / val (15%) / test (15%) với
seed cố định, dùng xuyên suốt mọi bước tune tham số và đánh giá ở các bài sau.

## Vấn đề cần giải quyết

Pipeline này không "học" trọng số như deep learning, nhưng vẫn có **tham số cần tune bằng dữ liệu
thật**: cờ Otsu `BINARY`/`BINARY_INV`, `watershed_fg_ratio`, `slic_energy_weight`... (xem Bài 06).
Nếu tune các tham số này bằng cách thử trực tiếp trên toàn bộ 1000 ảnh rồi cũng dùng chính 1000
ảnh đó để báo cáo Dice/IoU cuối cùng, con số đo được sẽ **lạc quan giả tạo** — vì tham số đã được
chọn để "ăn khớp" với chính tập dữ liệu dùng để đánh giá nó. Đây là **data leakage**, lỗi phương
pháp luận phổ biến nhất khi báo cáo kết quả một pipeline (dù có deep learning hay không).

Giải pháp chuẩn: chia dữ liệu thành 3 tập tách biệt, không giao nhau:

- **train**: dùng để đo các đặc tính thống nghiệm của dữ liệu (ví dụ: polyp sáng hơn hay tối hơn
  nền?) và grid-search thô tham số.
- **val**: dùng để *chọn* bộ tham số tốt nhất trong số các ứng viên đã thử trên train.
- **test**: **không đụng đến cho tới bước đánh giá cuối cùng** — con số Dice/IoU/Precision/Recall
  công bố trong báo cáo phải đo trên tập này.

## Ý tưởng thuật toán

Không có thuật toán học máy nào ở đây — chỉ là **shuffle có seed cố định rồi cắt theo tỉ lệ**.
Điểm mấu chốt cần làm đúng:

1. **Seed cố định** (`random.Random(42)`) — để mọi lần chạy lại `split_dataset.py` cho ra đúng
   cùng một cách chia, đảm bảo tái lập được kết quả.
2. **Sort danh sách ID trước khi shuffle** — `Path.glob()` trả về thứ tự phụ thuộc hệ điều hành
   (không đảm bảo), nếu không `sorted()` trước, cùng một seed trên hai máy khác nhau có thể ra
   hai cách chia khác nhau.
3. **Cắt theo tỉ lệ trên danh sách đã shuffle, không random riêng lẻ từng tập** — tránh trùng lặp
   ảnh giữa các tập (một ảnh chỉ có thể rơi vào đúng 1 trong 3 tập).

**Giới hạn cố hữu:** với 1000 ảnh, tách 15% cho val (150 ảnh) và 15% cho test (150 ảnh) là đủ để
ước lượng Dice trung bình ổn định, nhưng không đủ lớn để phát hiện chênh lệch nhỏ (< 1-2%) giữa
hai bộ tham số gần nhau — grid-search ở Bài 06 vì vậy chỉ thử một lưới tham số **thô** (3×3 tổ
hợp), không cố tinh chỉnh đến độ chính xác 2 chữ số thập phân.

## Các bước implement

`scripts/split_dataset.py`:

```python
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

Giải thích các điểm không hiển nhiên:

- `p.stem` lấy tên file không kèm đuôi (`cju15pt....jpg` → `cju15pt...`) — vì `images/` và
  `masks/` dùng chung ID, chỉ khác thư mục, nên chỉ cần lưu ID, không lưu đường dẫn đầy đủ.
  `splits.json` gọn và không phụ thuộc vị trí tuyệt đối của `raw/` trên máy bạn.
- Phần còn lại (`ids[n_train + n_val:]`) tự động là test — không cần tính `n_test` riêng, tránh
  lỗi làm tròn khiến tổng 3 tập lệch với `n`.
- `sorted()` áp cho cả từng tập con sau khi cắt — chỉ để `splits.json` dễ đọc bằng mắt (diff gọn
  khi mở lại file), không ảnh hưởng tới việc train/val/test đã được chốt bởi bước shuffle.

## Chạy thử & kiểm tra input/output

```bash
python -m scripts.split_dataset
```

Kỳ vọng in ra đúng:

```
train=700 val=150 test=150
```

Kiểm tra thêm bằng Python để chắc chắn 3 tập không giao nhau và tổng đúng 1000:

```python
import json
splits = json.load(open("data/splits.json", encoding="utf-8"))
all_ids = splits["train"] + splits["val"] + splits["test"]
print(len(all_ids), len(set(all_ids)))          # phải bằng nhau và bằng 1000
print(set(splits["train"]) & set(splits["test"]))  # phải là set() rỗng
```

## Lỗi thường gặp

1. **Dùng `random.shuffle()` (module-level) thay vì `random.Random(SEED).shuffle()`** — module
   `random` toàn cục có thể bị ảnh hưởng bởi các đoạn code khác gọi `random` trước đó trong cùng
   tiến trình, khiến kết quả không tái lập được giữa các lần chạy.
2. **Chạy script nhiều lần và ghi đè `splits.json` sau khi đã tune xong** — nếu vô tình chạy lại
   `split_dataset.py` với dataset đã thay đổi (thêm/bớt ảnh) sau khi `outputs/best_params.json` đã
   được tune trên cách chia cũ, tham số tune không còn khớp với tập val/test mới. Chỉ chạy lại
   nếu chủ động muốn chia lại từ đầu.
3. **Chạy script từ sai thư mục** — `RAW_IMAGES = Path("raw/kvasir-seg/images")` là đường dẫn
   tương đối; phải chạy `python -m scripts.split_dataset` từ thư mục gốc project (`TGMT_final/`),
   không phải từ trong `scripts/`.

## Kết nối sang bài tiếp theo

`data/splits.json` chưa được dùng ngay ở Bài 02–05 (các bài đó code từng hàm `core/` độc lập,
kiểm tra bằng ảnh tổng hợp qua `pytest`, không cần dataset thật). Nó sẽ được dùng lại từ Bài 06
(`tune_on_train.py`, `run_batch.py`) — nơi ba tập train/val/test lần lượt đóng vai trò "đo đặc
tính dữ liệu", "chọn tham số", "báo cáo kết quả cuối".
