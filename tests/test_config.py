from core.config import PipelineConfig


def test_default_values():
    cfg = PipelineConfig()
    assert cfg.resize_to == (256, 256)
    assert cfg.wavelet_level == 3
    assert 0.0 < cfg.watershed_fg_ratio < 1.0
    assert cfg.otsu_invert is False


def test_override():
    cfg = PipelineConfig(watershed_fg_ratio=0.5, otsu_invert=True)
    assert cfg.watershed_fg_ratio == 0.5
    assert cfg.otsu_invert is True
