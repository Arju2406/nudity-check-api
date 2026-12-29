from __future__ import annotations

import pytest

from tests.helpers import FakeDetector, make_animated_png, make_animated_webp, make_image


@pytest.mark.parametrize(
    ("image_format", "expected_format"),
    [("PNG", "png"), ("JPEG", "jpeg"), ("WEBP", "webp")],
)
def test_supported_image_formats_are_allowed(
    client,
    auth_headers,
    fake_detector,
    image_format: str,
    expected_format: str,
) -> None:
    payload = make_image(image_format, size=(80, 60))

    response = client.post(
        "/v1/check",
        headers=auth_headers,
        files={"file": (f"photo.{expected_format}", payload, f"image/{expected_format}")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["data"]["decision"] == "allow"
    assert body["status"] == 1
    assert body["message"] == "the file is approved"
    assert "labels" not in body
    assert "reason" not in body
    assert "findings" not in body
    data = body["data"]
    assert data["reason"] == "No explicit nudity detected"
    assert data["score"] == 0.0
    assert data["model"] == "nudenet-320n"
    assert data["kind"] == "image"
    assert data["format"] == expected_format
    assert data["bytes"] == len(payload)
    assert data["pages_checked"] == 1
    assert data["frames_checked"] == 1
    assert data["duration_seconds"] == 0.0
    assert data["sampling_interval_seconds"] == 0.0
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
        "findings",
        "thresholds",
        "processing_ms",
    }
    assert data["findings"] == []
    assert data["thresholds"] == {"review": 0.45, "block": 0.75}
    assert isinstance(data["processing_ms"], int)
    assert data["processing_ms"] >= 0
    assert len(fake_detector.calls) == 1
    assert fake_detector.calls[0][0:2] == (80, 60)


def test_rgba_png_with_transparency_is_supported(client, auth_headers) -> None:
    payload = make_image("PNG", size=(48, 48), mode="RGBA", color=(20, 200, 40, 0))

    response = client.post(
        "/v1/check",
        headers=auth_headers,
        files={"file": ("transparent.png", payload, "image/png")},
    )

    assert response.status_code == 200
    assert response.json()["data"]["format"] == "png"


def test_exif_orientation_is_applied_before_detection(client, auth_headers, fake_detector) -> None:
    # Orientation 6 means "rotate 90 degrees clockwise for display", so a
    # stored 120x80 image is presented as 80x120.
    payload = make_image("JPEG", size=(120, 80), exif_orientation=6)

    response = client.post(
        "/v1/check",
        headers=auth_headers,
        files={"file": ("rotated.jpg", payload, "image/jpeg")},
    )

    assert response.status_code == 200
    assert len(fake_detector.calls) == 1
    assert fake_detector.calls[0][0:2] == (80, 120)


def test_content_sniffing_ignores_filename_and_declared_type(client, auth_headers) -> None:
    payload = make_image("JPEG", size=(40, 40))

    response = client.post(
        "/v1/check",
        headers=auth_headers,
        files={"file": ("not-really.txt", payload, "text/plain")},
    )

    assert response.status_code == 200
    assert response.json()["data"]["format"] == "jpeg"
    assert response.json()["data"]["kind"] == "image"


def test_animated_webp_is_rejected(client, auth_headers, fake_detector) -> None:
    payload = make_animated_webp()

    response = client.post(
        "/v1/check",
        headers=auth_headers,
        files={"file": ("animated.webp", payload, "image/webp")},
    )

    assert response.status_code == 415
    assert response.json()["error"]["code"] == "animated_image_not_supported"
    assert fake_detector.calls == []


def test_apng_is_rejected(client, auth_headers, fake_detector) -> None:
    payload = make_animated_png()

    response = client.post(
        "/v1/check",
        headers=auth_headers,
        files={"file": ("animated.png", payload, "image/png")},
    )

    assert response.status_code == 415
    assert response.json()["error"]["code"] == "animated_image_not_supported"
    assert fake_detector.calls == []


def test_pixel_limit_is_enforced_exactly(make_client, auth_headers) -> None:
    detector = FakeDetector()
    with make_client(detector=detector, max_image_pixels=10_000) as client:
        at_limit = client.post(
            "/v1/check",
            headers=auth_headers,
            files={"file": ("ok.png", make_image("PNG", size=(100, 100)), "image/png")},
        )
        over_limit = client.post(
            "/v1/check",
            headers=auth_headers,
            files={"file": ("big.png", make_image("PNG", size=(101, 100)), "image/png")},
        )

    assert at_limit.status_code == 200
    assert over_limit.status_code == 422
    assert over_limit.json()["error"]["code"] == "image_too_large"
    assert len(detector.calls) == 1


def test_dimension_limit_is_enforced(make_client, auth_headers) -> None:
    detector = FakeDetector()
    with make_client(detector=detector, max_image_dimension=128) as client:
        at_limit = client.post(
            "/v1/check",
            headers=auth_headers,
            files={"file": ("ok.png", make_image("PNG", size=(128, 10)), "image/png")},
        )
        over_limit = client.post(
            "/v1/check",
            headers=auth_headers,
            files={"file": ("wide.png", make_image("PNG", size=(129, 10)), "image/png")},
        )

    assert at_limit.status_code == 200
    assert over_limit.status_code == 422
    assert over_limit.json()["error"]["code"] == "image_too_large"
    assert len(detector.calls) == 1


def test_tiny_image_is_still_analyzed(client, auth_headers, fake_detector) -> None:
    response = client.post(
        "/v1/check",
        headers=auth_headers,
        files={"file": ("pixel.png", make_image("PNG", size=(1, 1)), "image/png")},
    )

    assert response.status_code == 200
    assert fake_detector.calls[0][0:2] == (1, 1)
