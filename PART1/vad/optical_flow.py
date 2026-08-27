"""Dense optical flow motion analysis (Farneback), per the proposal's Section 3.1
"Motion Analysis (Optical Flow)" and Eq. (1).

The proposal's architecture (Fig. 1) feeds this as a third parallel perception module,
alongside YOLO11 object detection and the LLaVA-Next caption, into the LLaMA reasoning
engine's prompt (a "Motion status" field) -- it is NOT one of the four terms in the
composite anomaly score (Eq. 17 only sums semantic/visual/object/temporal). This module
restores that missing piece of the architecture.

As an extension beyond the proposal (which only uses motion as a text flag for the LLM),
`motion_anomaly_score` also exposes it as a normalized [0,1] signal so it can optionally
be added as a fifth fusion modality for ablation (see `vad/evaluate.py`), using the same
rolling-history z-score pattern as the other three "fast" signals.
"""

from __future__ import annotations

import cv2
import numpy as np


def compute_flow_magnitude(prev_gray: np.ndarray, curr_gray: np.ndarray) -> float:
    """Farneback dense optical flow between two consecutive grayscale frames; returns
    the mean flow-vector magnitude M-bar over the whole frame, per Eq. (1):
    M-bar = (1 / (W*H)) * sum_{x,y} sqrt(u(x,y)^2 + v(x,y)^2)."""
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, curr_gray, None,
        pyr_scale=0.5, levels=3, winsize=15, iterations=3,
        poly_n=5, poly_sigma=1.2, flags=0,
    )
    magnitude = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    return float(magnitude.mean())


class MotionAnalyzer:
    """Tracks frame-to-frame motion magnitude and flags "significant motion" for the
    LLM prompt, the same role optical flow plays in the proposal's architecture (Fig. 1,
    Section 3.1): a coarse motion-status signal alongside YOLO objects and the VLM caption.

    The proposal specifies only "a predefined threshold" without giving its value; here
    the threshold adapts to the clip's own recent motion (mean + `n_std` standard
    deviations of recent magnitudes), consistent with how every other signal in this
    pipeline defines "anomalous" relative to rolling history rather than a fixed global
    constant.
    """

    def __init__(self, window_size: int = 30, n_std: float = 2.0, min_history: int = 5):
        self.window_size = window_size
        self.n_std = n_std
        self.min_history = min_history
        self.prev_gray: np.ndarray | None = None
        self.magnitude_history: list[float] = []

    @staticmethod
    def to_gray(frame_bgr: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    def step(self, frame_bgr: np.ndarray) -> tuple[float, bool]:
        """Call once per analyzed frame. Returns (magnitude, is_significant_motion)."""
        gray = self.to_gray(frame_bgr)

        if self.prev_gray is None:
            self.prev_gray = gray
            return 0.0, False

        magnitude = compute_flow_magnitude(self.prev_gray, gray)
        self.prev_gray = gray

        is_significant = False
        if len(self.magnitude_history) >= self.min_history:
            recent = np.array(self.magnitude_history[-self.window_size:])
            threshold = recent.mean() + self.n_std * recent.std()
            is_significant = magnitude > threshold

        self.magnitude_history.append(magnitude)
        if len(self.magnitude_history) > self.window_size:
            self.magnitude_history.pop(0)

        return magnitude, is_significant

    def status_text(self, magnitude: float, is_significant: bool) -> str:
        flag = "significant motion detected" if is_significant else "normal motion levels"
        return f"{flag} (mean flow magnitude={magnitude:.3f})"


def motion_anomaly_score(magnitude: float, magnitude_history: list[float], window_size: int = 30, min_history: int = 5) -> float:
    """Normalizes flow magnitude into a [0,1] anomaly score via the same rolling
    z-score + sigmoid pattern used by `compute_visual_anomaly_score`, so motion can
    optionally be added as a fifth fusion modality (extension beyond the proposal's
    LLM-prompt-only use of optical flow)."""
    if len(magnitude_history) < min_history:
        return 0.0
    recent = np.array(magnitude_history[-window_size:])
    std = recent.std() + 1e-6
    z = (magnitude - recent.mean()) / std
    return float(np.clip(1 / (1 + np.exp(-0.8 * (z - 1.5))), 0.0, 1.0))
