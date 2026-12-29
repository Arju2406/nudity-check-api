from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.config import Settings
from tests.helpers import FailingDetector, FakeDetector, SequenceDetector

TEST_TOKEN = "unit-test-token-0123456789-abcdefghijklmnopqrstuvwxyz"
WRONG_TOKEN = "wrong-token-0123456789-abcdefghijklmnopqrstuvwxyz"
_UNSET = object()


@pytest.fixture
def fake_detector() -> FakeDetector:
    return FakeDetector()


@pytest.fixture
def settings() -> Settings:
    return Settings(api_token=TEST_TOKEN)


@pytest.fixture
def auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {TEST_TOKEN}"}


@pytest.fixture
def make_client():
    """Build a TestClient around the app with optional settings overrides.

    By default a FakeDetector is injected. Pass ``detector=None`` explicitly to
    exercise the real NudeNet model, or pass a SequenceDetector/FailingDetector.
    """

    @contextmanager
    def _make(
        *,
        detector=_UNSET,
        raise_server_exceptions: bool = True,
        **overrides,
    ) -> Iterator[TestClient]:
        chosen = FakeDetector() if detector is _UNSET else detector
        app_settings = Settings(api_token=TEST_TOKEN, **overrides)
        app = create_app(settings=app_settings, detector=chosen)
        with TestClient(app, raise_server_exceptions=raise_server_exceptions) as client:
            yield client

    return _make


@pytest.fixture
def client(make_client, fake_detector) -> Iterator[TestClient]:
    with make_client(detector=fake_detector) as test_client:
        yield test_client


@pytest.fixture
def sequence_detector_cls():
    return SequenceDetector


@pytest.fixture
def failing_detector_cls():
    return FailingDetector
