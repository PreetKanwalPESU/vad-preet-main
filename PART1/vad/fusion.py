"""Fusion strategies for combining the four per-frame anomaly signals
(semantic, visual, object, temporal) into one composite anomaly score.

Two strategies are provided so they can be A/B compared in the benchmark:

  - `static_fusion`: the original fixed-weight linear combination
    (kept byte-for-byte equivalent to the notebook's original formula, as the baseline).
  - `adaptive_attention_fusion`: the novel contribution. Instead of hand-picked fixed
    weights, each modality's current value is converted to a z-score against its OWN
    recent rolling history, and a softmax over the four z-scores produces per-frame
    dynamic weights. The modality that is currently most "surprising" relative to its
    own baseline noise dominates that frame's decision, instead of every modality always
    contributing the same fixed proportion regardless of how informative it currently is.
"""

from __future__ import annotations

import numpy as np

MODALITIES = ("semantic", "visual", "object", "temporal")

DEFAULT_STATIC_WEIGHTS = {"semantic": 0.30, "visual": 0.35, "object": 0.25, "temporal": 0.10}


def static_fusion(scores: dict[str, float], weights: dict[str, float] = None) -> float:
    """Baseline: fixed-weight linear combination (the notebook's original formula).

    Operates on whatever modality keys are present in `scores` (renormalizing their
    weights to sum to 1), so it also works for the benchmark's "fast" mode which
    only computes a subset of the four modalities (skipping the LLaVA-caption-derived
    semantic signal)."""
    weights = weights or DEFAULT_STATIC_WEIGHTS
    active = {m: weights[m] for m in scores if m in weights}
    total = sum(active.values()) or 1.0
    composite = sum((w / total) * scores[m] for m, w in active.items())
    return float(np.clip(composite, 0.0, 1.0))


def _zscore(value: float, history: list[float], min_history: int = 5) -> float:
    """How many standard deviations `value` is from the recent mean of `history`.
    Returns 0.0 until there's enough history to make the statistic meaningful."""
    if len(history) < min_history:
        return 0.0
    hist = np.asarray(history[-30:])
    std = hist.std() + 1e-6
    return float((value - hist.mean()) / std)


def adaptive_attention_fusion(
    scores: dict[str, float],
    modality_histories: dict[str, list[float]],
    temperature: float = 1.0,
) -> tuple[float, dict[str, float]]:
    """Adaptive fusion (novel contribution): softmax-over-per-modality-z-scores dynamic weighting.

    Args:
        scores: current frame's {semantic, visual, object, temporal} raw scores in [0, 1].
        modality_histories: rolling per-modality score history used to compute each modality's
            own baseline mean/std (e.g. `{"semantic": [...], "visual": [...], ...}`).
        temperature: softmax temperature; lower values make weighting more winner-take-all.

    Returns:
        (composite_score, dynamic_weights_used) — the weights are returned for logging/explainability.

    Operates on whatever modality keys are present in `scores`, so the same function
    serves both the full pipeline (4 modalities) and the benchmark's "fast" mode
    (visual/object/temporal only, skipping the LLaVA-caption-derived semantic signal).
    """
    modalities = list(scores.keys())
    z_scores = np.array([
        _zscore(scores[m], modality_histories.get(m, [])) for m in modalities
    ])

    # Only the *magnitude* of surprise matters (a modality can be surprising by being
    # unusually low or unusually high), softmax needs non-negative, comparable inputs.
    surprise = np.abs(z_scores) / max(temperature, 1e-6)
    surprise -= surprise.max()  # numerical stability
    exp_surprise = np.exp(surprise)
    dynamic_weights = exp_surprise / exp_surprise.sum()

    weights_dict = dict(zip(modalities, dynamic_weights.tolist()))
    composite = sum(weights_dict[m] * scores[m] for m in modalities)
    return float(np.clip(composite, 0.0, 1.0)), weights_dict


def fuse(
    scores: dict[str, float],
    mode: str,
    modality_histories: dict[str, list[float]] | None = None,
    weights: dict[str, float] | None = None,
    temperature: float = 1.0,
) -> tuple[float, dict[str, float]]:
    """Dispatch helper so callers can switch fusion strategy via a single `mode` string.
    `temperature` is only used by "adaptive" mode (see `adaptive_attention_fusion`)."""
    if mode == "static":
        w = weights or DEFAULT_STATIC_WEIGHTS
        active = {m: w[m] for m in scores if m in w}
        total = sum(active.values()) or 1.0
        weights_used = {m: v / total for m, v in active.items()}
        return static_fusion(scores, w), weights_used
    if mode == "adaptive":
        return adaptive_attention_fusion(scores, modality_histories or {}, temperature=temperature)
    raise ValueError(f"Unknown fusion mode: {mode!r} (expected 'static' or 'adaptive')")
