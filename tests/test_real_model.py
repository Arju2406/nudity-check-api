"""End-to-end smoke tests using the real bundled NudeNet model.

These tests do not assert that any particular real-world photo is safe; they
verify that the model loads at startup and that benign synthetic inputs pass
through the full decoding, inference, and response pipeline.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.api import create_app
from app.config import Settings
from tests.conftest import TEST_TOKEN
from tests.helpers import make_image, make_pdf, make_video


def test_real_model_handles_benign_image_and_pdf() -> None:
    app = create_app(settings=Settings(api_token=TEST_TOKEN))
    headers = {"Authorization": f"Bearer {TEST_TOKEN}"}

    with TestClient(app) as client:
        image_response = client.post(
            "/v1/check",
            headers=headers,
            files={
                "file": (
                    "gradient.jpg",
                    make_image("JPEG", size=(256, 256), color=(40, 90, 150)),
                    "image/jpeg",
                )
            },
        )
        pdf_response = client.post(
            "/v1/check",
            headers=headers,
            files={"file": ("blank.pdf", make_pdf(pages=1), "application/pdf")},
        )
        video_response = client.post(
            "/v1/check",
            headers=headers,
            files={
                "file": (
                    "test-pattern.mp4",
                    make_video("mp4", duration=2.0, rate=5),
                    "video/mp4",
                )
            },
        )

    assert image_response.status_code == 200
    image_body = image_response.json()
    assert image_body["data"]["decision"] == "allow"
    assert image_body["status"] == 1
    assert image_body["message"] == "the file is approved"
    image_data = image_body["data"]
    assert image_data["score"] == 0.0
    assert image_data["reason"] == "No explicit nudity detected"
    assert image_data["model"] == "nudenet-320n"
    assert image_data["kind"] == "image"
    assert image_data["format"] == "jpeg"
    assert image_data["thresholds"] == {"review": 0.45, "block": 0.75}
    assert image_data["processing_ms"] >= 0

    assert pdf_response.status_code == 200
    pdf_body = pdf_response.json()
    assert pdf_body["data"]["decision"] == "allow"
    assert pdf_body["status"] == 1
    assert pdf_body["data"]["kind"] == "pdf"
    assert "pages_checked" not in pdf_body["data"]

    assert video_response.status_code == 200
    video_body = video_response.json()
    assert video_body["data"]["decision"] == "allow"
    assert video_body["status"] == 1
    assert video_body["data"]["kind"] == "video"
    assert "frames_checked" not in video_body["data"]
