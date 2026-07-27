from dataclasses import dataclass

import cv2
import numpy as np

from core.config import PipelineConfig
from core.phase_a import PhaseAResult, run_phase_a
from core.phase_b import PhaseBResult, run_phase_b
from core.phase_c import PhaseCResult, run_phase_c
from core.phase_d import FAILURE_HINTS, Metrics, classify_failure, compute_metrics, summarize

__all__ = [
    "PipelineConfig", "PipelineResult", "run_pipeline", "prepare_gt",
    "PhaseAResult", "PhaseBResult", "PhaseCResult",
    "Metrics", "compute_metrics", "classify_failure", "summarize", "FAILURE_HINTS",
]


@dataclass
class PipelineResult:
    phase_a: PhaseAResult
    phase_c: PhaseCResult
    phase_b: PhaseBResult
    final_mask: np.ndarray


def run_pipeline(img_bgr: np.ndarray, cfg: PipelineConfig | None = None) -> PipelineResult:
    if cfg is None:
        cfg = PipelineConfig()
    phase_a = run_phase_a(img_bgr, cfg)
    phase_c = run_phase_c(phase_a.despeckled_gray_float, cfg)
    phase_b = run_phase_b(phase_a.color, phase_a.gray, phase_a.roi, phase_c.energy_map, cfg)
    return PipelineResult(phase_a=phase_a, phase_c=phase_c, phase_b=phase_b, final_mask=phase_b.final_mask)


def prepare_gt(gt_gray: np.ndarray, size: tuple[int, int] = (256, 256)) -> np.ndarray:
    resized = cv2.resize(gt_gray, size, interpolation=cv2.INTER_NEAREST)
    _, binary = cv2.threshold(resized, 127, 255, cv2.THRESH_BINARY)
    return binary
