from dataclasses import dataclass


@dataclass
class PipelineConfig:
    resize_to: tuple[int, int] = (256, 256)
    specular_thresh: int = 240
    clahe_clip: float = 2.0
    roi_dark_thresh: int = 25
    wavelet_name: str = "db4"
    wavelet_level: int = 3
    otsu_invert: bool = False
    morph_open_kernel: int = 2
    morph_close_kernel: int = 3
    watershed_fg_ratio: float = 0.4
    slic_n_segments: int = 100
    slic_compactness: float = 10.0
    slic_energy_weight: float = 0.3
    slic_vote_threshold: float = 0.5
