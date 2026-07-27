from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _to_bgr_uint8(img: np.ndarray) -> np.ndarray:
    if img.dtype != np.uint8:
        arr = img.astype(np.float32)
        if arr.max() <= 1.0 + 1e-6:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    else:
        arr = img
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    return arr


def save_step(img: np.ndarray, path, title: str, cmap: str | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4, 4))
    if cmap is not None:
        ax.imshow(img, cmap=cmap)
    else:
        ax.imshow(cv2.cvtColor(_to_bgr_uint8(img), cv2.COLOR_BGR2RGB))
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def make_montage(images_titles: list, path, cmaps: list | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(images_titles)
    if cmaps is None:
        cmaps = [None] * n
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, (img, title), cmap in zip(axes, images_titles, cmaps):
        if cmap is not None:
            ax.imshow(img, cmap=cmap)
        else:
            ax.imshow(cv2.cvtColor(_to_bgr_uint8(img), cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
