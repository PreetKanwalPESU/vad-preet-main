"""Named hardware/model-size + tuned-hyperparameter profiles, loaded from
`configs/profiles.yaml`. Lets you pick "local 12GB card" vs "Colab A100" vs "low
resource" explicitly, rather than only relying on `vad/hardware.py`'s automatic
free-VRAM detection -- useful when you want to force a smaller/larger model than
auto-detection would pick (e.g. to compare quality/speed, or because Colab's assigned
GPU varies run to run and free-tier T4 vs Pro+ A100 warrant different defaults).

Select a profile via the `VAD_PROFILE` env var (`.env`, or a Colab secret) or the
`profile` argument accepted by `GeneralSceneAnalyzer`/`select_llava_kwargs`/
`select_yolo_weights`. Unset/"auto" defers entirely to `vad/hardware.py`'s detection.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_PROFILES_PATH = Path(__file__).resolve().parent.parent / "configs" / "profiles.yaml"
DEFAULT_PROFILE_NAME = "local_12gb"


@dataclass
class Profile:
    name: str
    description: str
    llava_quantization: str  # "auto" | "4bit" | "8bit" | "fp16" | "cpu"
    yolo_checkpoint: str  # "auto" | "<file>.pt"
    reasoning_model: str
    window_size: int
    temporal_window: int
    temperature: float
    fusion_mode: str


def load_profiles(path: str | Path = DEFAULT_PROFILES_PATH) -> dict[str, Profile]:
    with open(path) as f:
        raw = yaml.safe_load(f)
    return {
        name: Profile(
            name=name,
            description=" ".join(fields.get("description", "").split()),
            llava_quantization=fields["llava_quantization"],
            yolo_checkpoint=fields["yolo_checkpoint"],
            reasoning_model=fields["reasoning_model"],
            window_size=fields["window_size"],
            temporal_window=fields["temporal_window"],
            temperature=fields["temperature"],
            fusion_mode=fields["fusion_mode"],
        )
        for name, fields in raw.items()
    }


def get_profile(name: str | None = None, path: str | Path = DEFAULT_PROFILES_PATH) -> Profile:
    """`name` defaults to the VAD_PROFILE env var, then DEFAULT_PROFILE_NAME."""
    name = name or os.environ.get("VAD_PROFILE") or DEFAULT_PROFILE_NAME
    profiles = load_profiles(path)
    if name not in profiles:
        available = ", ".join(sorted(profiles))
        raise ValueError(f"Unknown profile {name!r}. Available profiles: {available}")
    return profiles[name]
