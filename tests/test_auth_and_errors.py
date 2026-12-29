from __future__ import annotations

import logging
import re

import pytest

from tests.conftest import TEST_TOKEN, WRONG_TOKEN
from tests.helpers import FailingDetector, FakeDetector, make_image, make_noisy_png

PNG = make_image()


def test_healthz_is_public(client, auth_headers) -> None:
    response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers["X-Request-ID"]
    assert response.headers["X-Content-Type-Options"] == "nosniff"


def test_openapi_and_docs_are_available(client) -> None:
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json")
    assert schema.status_code == 200
    assert "/v1/check" in schema.json()["paths"]


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong-token"},
        {"Authorization": f"Basic {TEST_TOKEN}"},
        {"Authorization": "Bearer "},
        {"X-API-Key": WRONG_TOKEN},
    ],
)
def test_missing_or_wrong_token_is_rejected(client, fake_detector, headers) -> None:
    response = client.post(
        "/v1/check",
        headers=headers,
        files={"file": ("photo.png", PNG, "image/png")},
    )

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"].startswith("Bearer")
    assert response.headers["Cache-Control"] == "no-store"
    body = response.json()
    assert body["error"] == {
        "code": "unauthorized",
        "message": "Missing or invalid API token.",
    }
    assert "request_id" not in body
    assert response.headers["X-Request-ID"]
    assert fake_detector.calls == []


def test_token_in_query_string_is_not_accepted(client, fake_detector) -> None:
    response = client.post(
        f"/v1/check?api_token={TEST_TOKEN}",
        files={"file": ("photo.png", PNG, "image/png")},
    )

    assert response.status_code == 401
    assert fake_detector.calls == []


@pytest.mark.parametrize(
    "headers",
    [
        {"Authorization": f"Bearer {TEST_TOKEN}"},
        {"Authorization": f"bearer {TEST_TOKEN}"},
        {"X-API-Key": TEST_TOKEN},
    ],
)
def test_valid_static_token_is_accepted(client, fake_detector, headers) -> None:
    response = client.post(
        "/v1/check",
        headers=headers,
        files={"file": ("photo.png", PNG, "image/png")},
    )

    assert response.status_code == 200
    assert response.json()["data"]["decision"] == "allow"
    assert len(fake_detector.calls) == 1


def test_request_id_is_echoed_when_valid(client) -> None:
    response = client.get("/healthz", headers={"X-Request-ID": "req-123_ABC.def"})

    assert response.headers["X-Request-ID"] == "req-123_ABC.def"


@pytest.mark.parametrize("supplied", ["bad id!", "x" * 65, "abc\nxyz", ""])
def test_invalid_request_id_is_replaced(client, supplied) -> None:
    response = client.get("/healthz", headers={"X-Request-ID": supplied})

    generated = response.headers["X-Request-ID"]
    assert generated != supplied
    assert re.fullmatch(r"[A-Za-z0-9._-]{1,64}", generated)


def test_request_id_header_is_echoed_but_absent_from_body(client, auth_headers) -> None:
    response = client.post(
        "/v1/check",
        headers={**auth_headers, "X-Request-ID": "trace-42"},
        files={"file": ("photo.png", PNG, "image/png")},
    )

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "trace-42"
    assert "request_id" not in response.json()
    assert response.headers["Cache-Control"] == "no-store"


def test_missing_file_returns_structured_validation_error(client, auth_headers) -> None:
    response = client.post("/v1/check", headers=auth_headers, data={"other": "value"})

    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "invalid_request"
    assert body["details"][0]["field"] == "file"
    assert "request_id" not in body
    assert response.headers["X-Request-ID"]


def test_empty_file_is_rejected(client, auth_headers, fake_detector) -> None:
    response = client.post(
        "/v1/check",
        headers=auth_headers,
        files={"file": ("empty.png", b"", "image/png")},
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "empty_file"
    assert fake_detector.calls == []


def test_upload_limit_is_enforced(make_client, auth_headers) -> None:
    detector = FakeDetector()
    with make_client(detector=detector, max_upload_bytes=1024) as client:
        response = client.post(
            "/v1/check",
            headers=auth_headers,
            files={"file": ("big.png", make_noisy_png(), "image/png")},
        )

    assert response.status_code == 413
    body = response.json()
    assert body["error"]["code"] == "file_too_large"
    assert "1024" in body["error"]["message"]
    assert detector.calls == []


def test_upload_at_exact_limit_is_accepted(make_client, auth_headers) -> None:
    detector = FakeDetector()
    png = make_image()
    exactly_1024 = png + b"\x00" * (1024 - len(png))
    too_big = exactly_1024 + b"\x00"

    with make_client(detector=detector, max_upload_bytes=1024) as client:
        accepted = client.post(
            "/v1/check",
            headers=auth_headers,
            files={"file": ("exact.png", exactly_1024, "image/png")},
        )
        rejected = client.post(
            "/v1/check",
            headers=auth_headers,
            files={"file": ("over.png", too_big, "image/png")},
        )

    assert accepted.status_code == 200
    assert accepted.json()["data"]["bytes"] == 1024
    assert rejected.status_code == 413
    assert rejected.json()["error"]["code"] == "file_too_large"


@pytest.mark.parametrize(
    ("payload", "declared_type"),
    [
        (b"hello, this is plain text", "text/plain"),
        (make_image("GIF"), "image/gif"),
        (make_image("BMP"), "image/bmp"),
    ],
)
def test_unsupported_content_is_rejected(
    client, auth_headers, fake_detector, payload: bytes, declared_type: str
) -> None:
    response = client.post(
        "/v1/check",
        headers=auth_headers,
        files={"file": ("upload.bin", payload, declared_type)},
    )

    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_media_type"
    assert fake_detector.calls == []


def test_corrupt_png_returns_invalid_file(client, auth_headers, fake_detector) -> None:
    corrupt = b"\x89PNG\r\n\x1a\n" + b"garbage" * 20

    response = client.post(
        "/v1/check",
        headers=auth_headers,
        files={"file": ("broken.png", corrupt, "image/png")},
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_file"
    assert fake_detector.calls == []


def test_unknown_route_returns_structured_404(client) -> None:
    response = client.get("/v1/does-not-exist")

    assert response.status_code == 404
    body = response.json()
    assert body["error"]["code"] == "not_found"
    assert "request_id" not in body
    assert response.headers["X-Request-ID"]


def test_unexpected_error_returns_safe_json_500(make_client, auth_headers, caplog) -> None:
    caplog.set_level(logging.ERROR)
    with make_client(detector=FailingDetector(), raise_server_exceptions=False) as client:
        response = client.post(
            "/v1/check",
            headers=auth_headers,
            files={"file": ("photo.png", PNG, "image/png")},
        )

    assert response.status_code == 500
    body = response.json()
    assert body["error"] == {
        "code": "internal_error",
        "message": "An unexpected internal error occurred.",
    }
    assert "request_id" not in body
    assert response.headers["X-Request-ID"]
    assert "simulated detector failure" not in response.text
    assert "unhandled_error" in caplog.text
