from __future__ import annotations

from tests.helpers import (
    FakeDetector,
    SequenceDetector,
    detection,
    make_image,
    make_pdf,
    read_fixture,
)


def _post(
    client,
    auth_headers,
    payload: bytes,
    filename: str = "document.pdf",
    content_type: str = "application/pdf",
):
    return client.post(
        "/v1/check",
        headers=auth_headers,
        files={"file": (filename, payload, content_type)},
    )


def test_multi_page_pdf_is_scanned_page_by_page(client, auth_headers, fake_detector) -> None:
    payload = make_pdf(pages=2, width=300, height=400)

    response = _post(client, auth_headers, payload)

    assert response.status_code == 200
    body = response.json()
    assert body["data"]["decision"] == "allow"
    assert body["status"] == 1
    assert body["message"] == "the file is approved"
    data = body["data"]
    assert data["kind"] == "pdf"
    assert data["format"] == "pdf"
    assert data["bytes"] == len(payload)
    assert data["pages_checked"] == 2
    assert data["frames_checked"] == 2
    assert data["duration_seconds"] == 0.0
    assert data["sampling_interval_seconds"] == 0.0
    assert data["reason"] == "No explicit nudity detected"
    assert len(fake_detector.calls) == 2
    assert fake_detector.calls[0][0:2] == (600, 800)
    assert fake_detector.calls[1][0:2] == (600, 800)


def test_finding_on_later_pdf_page_blocks(make_client, auth_headers) -> None:
    detector = SequenceDetector(
        [[], [detection("FEMALE_BREAST_EXPOSED", 0.91, (0.2, 0.3, 0.1, 0.2))]]
    )
    payload = make_pdf(pages=2)

    with make_client(detector=detector) as client:
        response = _post(client, auth_headers, payload)

    assert response.status_code == 200
    body = response.json()
    assert body["data"]["decision"] == "block"
    assert body["status"] == 0
    assert body["message"] == "the file is rejected"
    data = body["data"]
    assert data["pages_checked"] == 2
    assert data["reason"] == "Exposed female breast"
    assert data["score"] == 0.91
    assert data["findings"] == [
        {
            "page": 2,
            "reason": "Exposed female breast",
            "score": 0.91,
            "box": {"x": 0.2, "y": 0.3, "width": 0.1, "height": 0.2},
            "timestamp_seconds": 0.0,
        }
    ]


def test_pdf_content_is_detected_even_when_named_as_image(client, auth_headers) -> None:
    payload = make_pdf(pages=1)

    response = _post(
        client,
        auth_headers,
        payload,
        filename="photo.jpg",
        content_type="image/jpeg",
    )

    assert response.status_code == 200
    assert response.json()["data"]["kind"] == "pdf"
    assert response.json()["data"]["format"] == "pdf"


def test_too_many_pdf_pages_is_rejected_without_inference(make_client, auth_headers) -> None:
    detector = FakeDetector()

    with make_client(detector=detector, max_pdf_pages=2) as client:
        response = _post(client, auth_headers, make_pdf(pages=3))

    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "pdf_too_many_pages"
    assert "3" in body["error"]["message"]
    assert "2" in body["error"]["message"]
    assert detector.calls == []


def test_encrypted_pdf_is_rejected(client, auth_headers, fake_detector) -> None:
    payload = read_fixture("encrypted.pdf")

    response = _post(client, auth_headers, payload)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "pdf_encrypted"
    assert fake_detector.calls == []


def test_corrupt_pdf_is_rejected(client, auth_headers, fake_detector) -> None:
    response = _post(client, auth_headers, b"%PDF-1.7\nthis is not a real pdf")

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_pdf"
    assert fake_detector.calls == []


def test_pdf_render_is_capped_to_max_page_dimension(make_client, auth_headers) -> None:
    detector = FakeDetector()
    payload = make_pdf(pages=1, width=2000, height=1000)

    with make_client(detector=detector, max_page_dimension=512) as client:
        response = _post(client, auth_headers, payload)

    assert response.status_code == 200
    width, height, _ = detector.calls[0]
    assert width == 512
    assert height == 256


def test_pdf_rendering_uses_configured_dpi(make_client, auth_headers) -> None:
    detector = FakeDetector()
    payload = make_pdf(pages=1, width=300, height=400)

    with make_client(detector=detector, pdf_render_dpi=72) as client:
        response = _post(client, auth_headers, payload)

    assert response.status_code == 200
    assert detector.calls[0][0:2] == (300, 400)


def test_image_inside_pdf_still_works(client, auth_headers) -> None:
    # A PDF starting with a JPEG-looking name is routed by content; a JPEG
    # itself must not be mistaken for a PDF.
    response = _post(
        client,
        auth_headers,
        make_image("JPEG"),
        filename="photo.pdf",
        content_type="application/pdf",
    )

    assert response.status_code == 200
    assert response.json()["data"]["kind"] == "image"
    assert response.json()["data"]["format"] == "jpeg"
