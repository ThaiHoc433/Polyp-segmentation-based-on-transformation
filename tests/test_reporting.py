import numpy as np

from core.reporting import save_step, make_montage


def test_save_step_creates_file(tmp_path):
    img = np.zeros((50, 50, 3), dtype=np.uint8)
    out_path = tmp_path / "sub" / "step.png"
    save_step(img, out_path, "Test step")
    assert out_path.exists()


def test_save_step_handles_grayscale_cmap(tmp_path):
    img = np.random.randint(0, 255, (50, 50), dtype=np.uint8)
    out_path = tmp_path / "gray.png"
    save_step(img, out_path, "Gray", cmap="gray")
    assert out_path.exists()


def test_make_montage_creates_file(tmp_path):
    img1 = np.zeros((50, 50, 3), dtype=np.uint8)
    img2 = np.full((50, 50), 128, dtype=np.uint8)
    out_path = tmp_path / "montage.png"
    make_montage([(img1, "A"), (img2, "B")], out_path, cmaps=[None, "gray"])
    assert out_path.exists()
