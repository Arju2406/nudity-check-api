from __future__ import annotations

import pytest

from tests.helpers import FakeDetector, detection, make_image

PNG = make_image("PNG")

EXPLICIT_REASONS = [
    ("FEMALE_BREAST_EXPOSED", "Exposed female breast"),
    ("FEMALE_GENITALIA_EXPOSED", "Exposed female genitalia"),
    ("MALE_GENITALIA_EXPOSED", "Exposed male genitalia"),
    ("BUTTOCKS_EXPOSED", "Exposed buttocks"),
    ("ANUS_EXPOSED", "Exposed anus"),
]


def _post(client, auth_headers, payload: bytes = PNG):
    return client.post(
        "/v1/check",
        headers=auth_headers,
        files={"file": ("photo.png", payload, "image/png")},
    )


def test_high_confidence_explicit_detection_blocks(make_client, auth_headers) -> None:
    detector = FakeDetector([detection("FEMALE_BREAST_EXPOSED", 0.93, (0.1, 0.2, 0.3, 0.4))])

    with make_client(detector=detector) as client:
        response = _post(client, auth_headers)

    assert response.status_code == 200
    body = response.json()
    assert body["data"]["decision"] == "block"
    assert body["status"] == 0
    assert body["message"] == "the file is rejected"
    assert set(body) == {"status", "message", "data"}
    assert "request_id" not in body
    assert "decision" not in body
    data = body["data"]
    assert data["reason"] == "Exposed female breast"
    assert "labels" not in body
    assert data["score"] == 0.93
    assert data["model"] == "nudenet-320n"
    assert data["kind"] == "image"
    assert data["format"] == "png"
    assert data["bytes"] == len(PNG)
    assert data["pages_checked"] == 1
    assert data["frames_checked"] == 1
    assert data["duration_seconds"] == 0.0
    assert data["sampling_interval_seconds"] == 0.0
    assert "findings" not in data
    assert data["thresholds"] == {"review": 0.45, "block": 0.75}
    assert isinstance(data["processing_ms"], int)
    assert data["processing_ms"] >= 0
    assert "X-Request-ID" in response.headers
    assert "FEMALE_BREAST_EXPOSED" not in response.text
    assert "box" not in data


@pytest.mark.parametrize(("label", "reason"), EXPLICIT_REASONS)
def test_each_explicit_class_maps_to_human_reason(
    make_client, auth_headers, label: str, reason: str
) -> None:
    with make_client(detector=FakeDetector([detection(label, 0.9)])) as client:
        response = _post(client, auth_headers)

    body = response.json()
    assert body["data"]["decision"] == "block"
    assert body["status"] == 0
    assert body["message"] == "the file is rejected"
    assert body["data"]["reason"] == reason
    assert body["data"]["score"] == 0.9
    assert "findings" not in body["data"]
    assert label not in response.text
    assert "labels" not in body


def test_review_band_flags_for_human_review(make_client, auth_headers) -> None:
    detector = FakeDetector([detection("BUTTOCKS_EXPOSED", 0.6)])

    with make_client(detector=detector) as client:
        body = _post(client, auth_headers).json()

    assert body["data"]["decision"] == "review"
    assert body["status"] == 0
    assert body["message"] == "the file is under review"
    assert body["data"]["reason"] == "Exposed buttocks"
    assert body["data"]["score"] == 0.6
    assert "findings" not in body["data"]


def test_below_review_threshold_allows_but_reports_score(make_client, auth_headers) -> None:
    detector = FakeDetector([detection("FEMALE_BREAST_EXPOSED", 0.3)])

    with make_client(detector=detector) as client:
        body = _post(client, auth_headers).json()

    assert body["data"]["decision"] == "allow"
    assert body["status"] == 1
    assert body["message"] == "the file is approved"
    assert body["data"]["reason"] == "No explicit nudity detected"
    assert body["data"]["score"] == 0.3
    assert "findings" not in body["data"]
    assert "labels" not in body


@pytest.mark.parametrize(
    "label",
    [
        "FEMALE_GENITALIA_COVERED",
        "FEMALE_BREAST_COVERED",
        "MALE_BREAST_EXPOSED",
        "BUTTOCKS_COVERED",
        "ANUS_COVERED",
        "BELLY_EXPOSED",
        "BELLY_COVERED",
        "FEET_EXPOSED",
        "FEET_COVERED",
        "ARMPITS_EXPOSED",
        "ARMPITS_COVERED",
        "FACE_FEMALE",
        "FACE_MALE",
    ],
)
def test_non_explicit_labels_are_ignored(make_client, auth_headers, label: str) -> None:
    detector = FakeDetector([detection(label, 0.99)])

    with make_client(detector=detector) as client:
        body = _post(client, auth_headers).json()

    assert body["data"]["decision"] == "allow"
    assert body["status"] == 1
    assert body["message"] == "the file is approved"
    assert body["data"]["reason"] == "No explicit nudity detected"
    assert body["data"]["score"] == 0.0
    assert "findings" not in body["data"]
    assert "labels" not in body


def test_ignored_labels_do_not_inflate_max_score(make_client, auth_headers) -> None:
    detector = FakeDetector(
        [
            detection("MALE_BREAST_EXPOSED", 0.99),
            detection("FEMALE_BREAST_EXPOSED", 0.3),
        ]
    )

    with make_client(detector=detector) as client:
        body = _post(client, auth_headers).json()

    assert body["data"]["decision"] == "allow"
    assert body["data"]["reason"] == "No explicit nudity detected"
    assert body["data"]["score"] == 0.3


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.4499, "allow"),
        (0.45, "review"),
        (0.7499, "review"),
        (0.75, "block"),
        (1.0, "block"),
    ],
)
def test_threshold_boundaries(make_client, auth_headers, score: float, expected: str) -> None:
    with make_client(detector=FakeDetector([detection(score=score)])) as client:
        body = _post(client, auth_headers).json()

    assert body["data"]["decision"] == expected
    assert body["status"] == (1 if expected == "allow" else 0)
    expected_message = {
        "allow": "the file is approved",
        "review": "the file is under review",
        "block": "the file is rejected",
    }[expected]
    assert body["message"] == expected_message
    assert body["data"]["score"] == pytest.approx(score)


def test_scores_are_rounded_before_comparison(make_client, auth_headers) -> None:
    with make_client(detector=FakeDetector([detection(score=0.44996)])) as client:
        body = _post(client, auth_headers).json()

    assert body["data"]["score"] == 0.45
    assert body["data"]["decision"] == "review"
    assert body["data"]["reason"] == "Exposed female breast"


def test_custom_thresholds_are_applied_and_reported(make_client, auth_headers) -> None:
    detector = FakeDetector([detection(score=0.55)])

    with make_client(detector=detector, review_threshold=0.3, block_threshold=0.6) as client:
        body = _post(client, auth_headers).json()

    assert body["data"]["decision"] == "review"
    assert body["status"] == 0
    assert body["message"] == "the file is under review"
    assert body["data"]["model"] == "nudenet-320n"
    assert body["data"]["thresholds"] == {"review": 0.3, "block": 0.6}


def test_many_detections_collapse_to_single_highest_result(make_client, auth_headers) -> None:
    detections = [
        detection(
            label="FEMALE_BREAST_EXPOSED" if index % 2 == 0 else "BUTTOCKS_EXPOSED",
            score=0.99 - index * 0.005,
            box=(index * 0.01, 0.0, 0.05, 0.05),
        )
        for index in range(60)
    ]

    with make_client(detector=FakeDetector(detections)) as client:
        response = _post(client, auth_headers)

    body = response.json()
    data = body["data"]
    assert data["decision"] == "block"
    assert body["status"] == 0
    assert body["message"] == "the file is rejected"
    assert data["reason"] == "Exposed female breast"
    assert data["score"] == 0.99
    assert "findings" not in data
    assert "findings" not in body
    assert set(data) == {
        "decision",
        "reason",
        "score",
        "model",
        "kind",
        "format",
        "bytes",
        "pages_checked",
        "frames_checked",
        "duration_seconds",
        "sampling_interval_seconds",
        "thresholds",
        "processing_ms",
    }
    assert "labels" not in body
    assert "FEMALE_BREAST_EXPOSED" not in response.text
    assert "BUTTOCKS_EXPOSED" not in response.text


def test_highest_scoring_detection_sets_single_reason(make_client, auth_headers) -> None:
    detector = FakeDetector(
        [
            detection("FEMALE_BREAST_EXPOSED", 0.8),
            detection("BUTTOCKS_EXPOSED", 0.91),
        ]
    )

    with make_client(detector=detector) as client:
        body = _post(client, auth_headers).json()

    data = body["data"]
    assert data["decision"] == "block"
    assert body["status"] == 0
    assert body["message"] == "the file is rejected"
    assert data["reason"] == "Exposed buttocks"
    assert data["score"] == 0.91
    assert "findings" not in data


def test_multiple_same_reason_detections_return_one_result(make_client, auth_headers) -> None:
    detector = FakeDetector(
        [
            detection("FEMALE_BREAST_EXPOSED", 0.822),
            detection("FEMALE_BREAST_EXPOSED", 0.684),
            detection("ANUS_EXPOSED", 0.5),
        ]
    )

    with make_client(detector=detector) as client:
        body = _post(client, auth_headers).json()

    data = body["data"]
    assert data["decision"] == "block"
    assert body["status"] == 0
    assert body["message"] == "the file is rejected"
    assert data["reason"] == "Exposed female breast"
    assert data["score"] == 0.822
    assert "findings" not in data
    assert "page" not in data
    assert "box" not in data
    assert "timestamp_seconds" not in data
