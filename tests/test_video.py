from __future__ import annotations

import pytest

from tests.helpers import (
    FakeDetector,
    SequenceDetector,
    detection,
    make_audio_only_mp4,
    make_video,
)


def _post(
    client,
    auth_headers,
    payload: bytes,
    filename: str = "clip.mp4",
    content_type: str = "video/mp4",
):
    return client.post(
        "/v1/check",
        headers=auth_headers,
        files={"file": (filename, payload, content_type)},
    )


def _six_frame_detections(finding_index: int, detections: list) -> SequenceDetector:
    per_call: list[list] = [[] for _ in range(6)]
    per_call[finding_index] = detections
    return SequenceDetector(per_call)


def test_mp4_video_is_sampled_and_analyzed(client, auth_headers, fake_detector) -> None:
    payload = make_video("mp4", duration=6.0)

    response = _post(client, auth_headers, payload)

    assert response.status_code == 200
    body = response.json()
    assert body["data"]["decision"] == "allow"
    assert body["status"] == 1
    assert body["message"] == "the file is approved"
    assert "labels" not in body
    data = body["data"]
    assert data["reason"] == "No explicit nudity detected"
    assert data["score"] == 0.0
    assert data["model"] == "nudenet-320n"
    assert data["findings"] == []
    assert data["kind"] == "video"
    assert data["format"] == "mp4"
    assert data["bytes"] == len(payload)
    assert data["pages_checked"] == 0
    assert data["frames_checked"] == 6
    assert data["duration_seconds"] == 6.0
    assert data["sampling_interval_seconds"] == 1.0
    assert data["thresholds"] == {"review": 0.45, "block": 0.75}
    assert len(fake_detector.calls) == 6
    assert fake_detector.calls[0][0:2] == (320, 180)


@pytest.mark.parametrize(
    ("container", "expected_format"),
    [("mp4", "mp4"), ("mov", "mov"), ("webm", "webm"), ("mkv", "mkv")],
)
def test_video_formats_are_detected_from_content(
    client, auth_headers, fake_detector, container: str, expected_format: str
) -> None:
    payload = make_video(container, duration=3.0, rate=5)

    response = _post(
        client,
        auth_headers,
        payload,
        filename=f"clip.{container}",
        content_type="application/octet-stream",
    )

    assert response.status_code == 200
    body = response.json()
    assert body["data"]["decision"] == "allow"
    assert body["status"] == 1
    assert body["data"]["kind"] == "video"
    assert body["data"]["format"] == expected_format
    assert body["data"]["frames_checked"] == 3
    assert body["data"]["duration_seconds"] == 3.0
    assert len(fake_detector.calls) == 3


def test_video_content_sniffing_ignores_filename(client, auth_headers) -> None:
    payload = make_video("mp4", duration=2.0, rate=5)

    response = _post(
        client,
        auth_headers,
        payload,
        filename="photo.jpg",
        content_type="image/jpeg",
    )

    assert response.status_code == 200
    body = response.json()
    assert body["data"]["kind"] == "video"
    assert body["data"]["format"] == "mp4"
    assert body["data"]["frames_checked"] == 2


def test_video_finding_includes_frame_number_and_timestamp(make_client, auth_headers) -> None:
    detector = _six_frame_detections(
        2, [detection("FEMALE_BREAST_EXPOSED", 0.91, (0.2, 0.3, 0.1, 0.2))]
    )

    with make_client(detector=detector) as client:
        body = _post(client, auth_headers, make_video("mp4", duration=6.0)).json()

    assert body["data"]["decision"] == "block"
    assert body["status"] == 0
    assert body["message"] == "the file is rejected"
    assert body["data"]["reason"] == "Exposed female breast"
    assert body["data"]["findings"] == [
        {
            "page": 3,
            "reason": "Exposed female breast",
            "score": 0.91,
            "box": {"x": 0.2, "y": 0.3, "width": 0.1, "height": 0.2},
            "timestamp_seconds": 2.0,
        }
    ]
    assert "labels" not in body
    assert "FEMALE_BREAST_EXPOSED" not in str(body)


def test_video_review_band_is_flagged(make_client, auth_headers) -> None:
    detector = _six_frame_detections(1, [detection("BUTTOCKS_EXPOSED", 0.6)])

    with make_client(detector=detector) as client:
        body = _post(client, auth_headers, make_video("mp4", duration=6.0)).json()

    assert body["data"]["decision"] == "review"
    assert body["status"] == 0
    assert body["message"] == "the file is under review"
    assert body["data"]["reason"] == "Exposed buttocks"
    assert body["data"]["score"] == 0.6
    finding = body["data"]["findings"][0]
    assert finding["page"] == 2
    assert finding["reason"] == "Exposed buttocks"
    assert finding["timestamp_seconds"] == 1.0
    assert "labels" not in body


def test_longer_video_spreads_samples_to_cover_full_duration(make_client, auth_headers) -> None:
    detector = FakeDetector()

    with make_client(detector=detector, max_video_frames=4) as client:
        response = _post(
            client,
            auth_headers,
            make_video("mp4", duration=10.0, rate=5),
        )

    assert response.status_code == 200
    body = response.json()
    assert body["data"]["frames_checked"] == 4
    assert body["data"]["duration_seconds"] == 10.0
    assert body["data"]["sampling_interval_seconds"] == 2.5
    assert len(detector.calls) == 4


def test_video_sample_fps_is_used_for_short_videos(make_client, auth_headers) -> None:
    detector = FakeDetector()

    with make_client(detector=detector, max_video_frames=12, video_sample_fps=2.0) as client:
        response = _post(
            client,
            auth_headers,
            make_video("mp4", duration=5.0, rate=10),
        )

    assert response.status_code == 200
    body = response.json()
    assert body["data"]["frames_checked"] == 10
    assert body["data"]["sampling_interval_seconds"] == 0.5
    assert len(detector.calls) == 10


def test_video_frames_are_scaled_behind_cap(make_client, auth_headers) -> None:
    detector = FakeDetector()

    with make_client(detector=detector, video_frame_max_dimension=640) as client:
        response = _post(
            client,
            auth_headers,
            make_video("mp4", duration=2.0, width=800, height=450, rate=5),
        )

    assert response.status_code == 200
    assert len(detector.calls) == 2
    assert detector.calls[0][0:2] == (640, 360)


def test_video_longer_than_limit_is_rejected_without_detection(make_client, auth_headers) -> None:
    detector = FakeDetector()

    with make_client(detector=detector, max_video_duration_seconds=3) as client:
        response = _post(
            client,
            auth_headers,
            make_video("mp4", duration=4.0, rate=5),
        )

    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "video_too_long"
    assert "4.0" in body["error"]["message"]
    assert "3" in body["error"]["message"]
    assert detector.calls == []


def test_corrupt_video_returns_invalid_video(client, auth_headers, fake_detector) -> None:
    corrupt = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64

    response = _post(client, auth_headers, corrupt)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_video"
    assert fake_detector.calls == []


def test_audio_only_mp4_is_rejected_as_unsupported(client, auth_headers, fake_detector) -> None:
    response = _post(client, auth_headers, make_audio_only_mp4())

    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_media_type"
    assert "video stream" in response.json()["error"]["message"]
    assert fake_detector.calls == []
