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
