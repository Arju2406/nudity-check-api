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
    assert data["findings"] == [
        {
            "page": 1,
            "reason": "Exposed female breast",
            "score": 0.93,
            "box": {"x": 0.1, "y": 0.2, "width": 0.3, "height": 0.4},
            "timestamp_seconds": 0.0,
        }
    ]
    assert data["thresholds"] == {"review": 0.45, "block": 0.75}
    assert isinstance(data["processing_ms"], int)
    assert data["processing_ms"] >= 0
    assert "X-Request-ID" in response.headers
    assert "FEMALE_BREAST_EXPOSED" not in response.text
    assert "label" not in data["findings"][0]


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
    assert body["data"]["findings"][0]["reason"] == reason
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
    assert [finding["reason"] for finding in body["data"]["findings"]] == ["Exposed buttocks"]


def test_below_review_threshold_allows_but_reports_score(make_client, auth_headers) -> None:
    detector = FakeDetector([detection("FEMALE_BREAST_EXPOSED", 0.3)])

    with make_client(detector=detector) as client:
        body = _post(client, auth_headers).json()

    assert body["data"]["decision"] == "allow"
    assert body["status"] == 1
    assert body["message"] == "the file is approved"
    assert body["data"]["reason"] == "No explicit nudity detected"
    assert body["data"]["score"] == 0.3
    assert body["data"]["findings"] == []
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
    assert body["data"]["findings"] == []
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


def test_findings_are_sorted_capped_and_reason_uses_highest_score(
    make_client, auth_headers
) -> None:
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
    assert body["data"]["decision"] == "block"
    assert body["status"] == 0
    assert body["message"] == "the file is rejected"
    assert body["data"]["reason"] == "Exposed female breast"
    assert "labels" not in body
    assert len(body["data"]["findings"]) == 50
    scores = [finding["score"] for finding in body["data"]["findings"]]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] == 0.99
    assert scores[-1] == 0.745
    assert body["data"]["findings"][0]["reason"] == "Exposed female breast"
    assert body["data"]["findings"][1]["reason"] == "Exposed buttocks"
    assert {finding["reason"] for finding in body["data"]["findings"]} == {
        "Exposed female breast",
        "Exposed buttocks",
    }
    assert body["data"]["score"] == 0.99
    assert "FEMALE_BREAST_EXPOSED" not in response.text
    assert "BUTTOCKS_EXPOSED" not in response.text


def test_top_level_reason_comes_from_highest_scoring_finding(make_client, auth_headers) -> None:
    detector = FakeDetector(
        [
            detection("FEMALE_BREAST_EXPOSED", 0.8),
            detection("BUTTOCKS_EXPOSED", 0.91),
        ]
    )

    with make_client(detector=detector) as client:
        body = _post(client, auth_headers).json()

    assert body["data"]["decision"] == "block"
    assert body["status"] == 0
    assert body["message"] == "the file is rejected"
    assert body["data"]["reason"] == "Exposed buttocks"
    assert [finding["reason"] for finding in body["data"]["findings"]] == [
        "Exposed buttocks",
        "Exposed female breast",
    ]


def test_repeated_reasons_are_reported_per_finding(make_client, auth_headers) -> None:
    detector = FakeDetector(
        [
            detection("FEMALE_BREAST_EXPOSED", 0.9),
            detection("FEMALE_BREAST_EXPOSED", 0.8),
            detection("ANUS_EXPOSED", 0.5),
        ]
    )

    with make_client(detector=detector) as client:
        body = _post(client, auth_headers).json()

    assert body["data"]["decision"] == "block"
    assert body["status"] == 0
    assert body["message"] == "the file is rejected"
    assert body["data"]["reason"] == "Exposed female breast"
    assert [finding["reason"] for finding in body["data"]["findings"]] == [
        "Exposed female breast",
        "Exposed female breast",
        "Exposed anus",
    ]
    assert [finding["score"] for finding in body["data"]["findings"]] == [0.9, 0.8, 0.5]
