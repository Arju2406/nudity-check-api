from __future__ import annotations

import pytest

from app.detection import Box, NudenetDetector


class StubModel:
    def __init__(self, raw: list[dict]) -> None:
        self.raw = raw
        self.received: list[bytes] = []

    def detect(self, image: bytes) -> list[dict]:
        self.received.append(image)
        return self.raw


def make_detector(raw: list[dict]) -> tuple[NudenetDetector, StubModel]:
    stub = StubModel(raw)
    detector = object.__new__(NudenetDetector)
    detector._model = stub
    return detector, stub


def test_box_is_normalized_against_image_dimensions() -> None:
    detector, stub = make_detector(
        [{"class": "FEMALE_BREAST_EXPOSED", "score": 0.9, "box": [100, 50, 100, 50]}]
    )

    result = detector.detect(b"png", 200, 100)

    assert stub.received == [b"png"]
    assert len(result) == 1
    assert result[0].label == "FEMALE_BREAST_EXPOSED"
    assert result[0].score == pytest.approx(0.9)
    assert result[0].box == Box(x=0.5, y=0.5, width=0.5, height=0.5)


def test_boxes_are_clipped_and_scores_clamped() -> None:
    detector, _ = make_detector(
        [
            {"class": "A", "score": 1.5, "box": [-50, -25, 100, 50]},
            {"class": "B", "score": -0.2, "box": [150, 50, 100, 100]},
        ]
    )

    first, second = detector.detect(b"png", 200, 100)

    assert first.score == 1.0
    assert first.box == Box(x=0.0, y=0.0, width=0.25, height=0.25)
    assert second.score == 0.0
    assert second.box == Box(x=0.75, y=0.5, width=0.25, height=0.5)


def test_malformed_and_non_finite_detections_are_skipped() -> None:
    detector, _ = make_detector(
        [
            {"class": "GOOD", "score": 0.5, "box": [0, 0, 20, 20]},
            {"class": "NAN", "score": float("nan"), "box": [0, 0, 20, 20]},
            {"class": "INF", "score": float("inf"), "box": [0, 0, 20, 20]},
            {"class": "MISSING_BOX", "score": 0.9},
            {"score": 0.9, "box": [0, 0, 20, 20]},
            {"class": "BAD_BOX", "score": 0.9, "box": ["a", 0, 20, 20]},
        ]
    )

    result = detector.detect(b"png", 100, 100)

    assert [item.label for item in result] == ["GOOD"]
    assert result[0].box == Box(x=0.0, y=0.0, width=0.2, height=0.2)


@pytest.mark.parametrize(("width", "height"), [(0, 100), (100, 0), (-1, 100)])
def test_invalid_dimensions_skip_inference(width: int, height: int) -> None:
    detector, stub = make_detector([])

    assert detector.detect(b"png", width, height) == []
    assert stub.received == []
