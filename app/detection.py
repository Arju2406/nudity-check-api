"""Nudity detector wrapper.

NudeNet's 320n ONNX model is bundled with the ``nudenet`` package (MIT
license), so the service does not download anything at runtime.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from nudenet import NudeDetector

MODEL_NAME = "nudenet-320n"

# NudeNet classes that represent explicit nudity, mapped to the human-readable
# reason returned by the API. Raw class names stay internal. Everything else
# NudeNet can emit (covered body parts, faces, male chest, belly, feet, armpits)
# is ignored.
EXPLICIT_LABEL_DESCRIPTIONS: dict[str, str] = {
    "FEMALE_BREAST_EXPOSED": "Exposed female breast",
    "FEMALE_GENITALIA_EXPOSED": "Exposed female genitalia",
    "MALE_GENITALIA_EXPOSED": "Exposed male genitalia",
    "BUTTOCKS_EXPOSED": "Exposed buttocks",
    "ANUS_EXPOSED": "Exposed anus",
}

EXPLICIT_LABELS: frozenset[str] = frozenset(EXPLICIT_LABEL_DESCRIPTIONS)


@dataclass(frozen=True, slots=True)
class Box:
    """Bounding box normalized to the analyzed image (0..1)."""

    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True, slots=True)
class Detection:
    label: str
    score: float
    box: Box


class Detector(Protocol):
    def detect(self, image_bytes: bytes, width: int, height: int) -> list[Detection]:
        """Return all raw detections for PNG- or JPEG-encoded image bytes."""
        ...


class NudenetDetector:
    """Thread-safe wrapper around NudeNet's ONNX session."""

    def __init__(self, model_path: str | None = None) -> None:
        self._model = NudeDetector(model_path=model_path, inference_resolution=320)

    def detect(self, image_bytes: bytes, width: int, height: int) -> list[Detection]:
        if width <= 0 or height <= 0:
            return []

        raw_detections = self._model.detect(image_bytes)
        results: list[Detection] = []

        for raw in raw_detections:
            try:
                label = str(raw["class"])
                score = float(raw["score"])
                x, y, box_width, box_height = (float(value) for value in raw["box"])
            except (KeyError, TypeError, ValueError):
                continue

            if not math.isfinite(score):
                continue
            score = min(max(score, 0.0), 1.0)

            # Clip in pixel space, then normalize against the analyzed image.
            x0 = min(max(x / width, 0.0), 1.0)
            y0 = min(max(y / height, 0.0), 1.0)
            x1 = min(max((x + box_width) / width, 0.0), 1.0)
            y1 = min(max((y + box_height) / height, 0.0), 1.0)

            results.append(
                Detection(
                    label=label,
                    score=score,
                    box=Box(
                        x=round(x0, 4),
                        y=round(y0, 4),
                        width=round(max(x1 - x0, 0.0), 4),
                        height=round(max(y1 - y0, 0.0), 4),
                    ),
                )
            )

        return results
