from __future__ import annotations

import pytest

from app.config import ConfigError, Settings

TOKEN = "x" * 40


def test_defaults_from_minimal_env() -> None:
    settings = Settings.from_env({"API_TOKEN": TOKEN})

    assert settings.api_token == TOKEN
    assert settings.max_upload_bytes == 15 * 1024 * 1024
    assert settings.max_image_pixels == 40_000_000
    assert settings.max_image_dimension == 10_000
    assert settings.max_pdf_pages == 20
    assert settings.pdf_render_dpi == 144
    assert settings.max_page_dimension == 2048
    assert settings.max_video_duration_seconds == 60
    assert settings.video_sample_fps == 1.0
    assert settings.max_video_frames == 16
    assert settings.video_frame_max_dimension == 1280
    assert settings.video_ffmpeg_timeout_seconds == 90
    assert settings.review_threshold == 0.45
    assert settings.block_threshold == 0.75
    assert settings.max_concurrent_inferences == 2
    assert settings.docs_enabled is True
    assert settings.log_level == "INFO"


def test_env_overrides_are_parsed() -> None:
    settings = Settings.from_env(
        {
            "API_TOKEN": f"  {TOKEN}  ",
            "MAX_UPLOAD_BYTES": "2048",
            "MAX_IMAGE_PIXELS": "10000",
            "MAX_IMAGE_DIMENSION": "512",
            "MAX_PDF_PAGES": "3",
            "PDF_RENDER_DPI": "96",
            "MAX_PAGE_DIMENSION": "1024",
            "MAX_VIDEO_DURATION_SECONDS": "30",
            "VIDEO_SAMPLE_FPS": "2.0",
            "MAX_VIDEO_FRAMES": "12",
            "VIDEO_FRAME_MAX_DIMENSION": "640",
            "VIDEO_FFMPEG_TIMEOUT_SECONDS": "120",
            "REVIEW_THRESHOLD": "0.3",
            "BLOCK_THRESHOLD": "0.8",
            "MAX_CONCURRENT_INFERENCES": "4",
            "DOCS_ENABLED": "off",
            "LOG_LEVEL": "debug",
        }
    )

    assert settings.api_token == TOKEN
    assert settings.max_upload_bytes == 2048
    assert settings.max_image_pixels == 10_000
    assert settings.max_image_dimension == 512
    assert settings.max_pdf_pages == 3
    assert settings.pdf_render_dpi == 96
    assert settings.max_page_dimension == 1024
    assert settings.max_video_duration_seconds == 30
    assert settings.video_sample_fps == 2.0
    assert settings.max_video_frames == 12
    assert settings.video_frame_max_dimension == 640
    assert settings.video_ffmpeg_timeout_seconds == 120
    assert settings.review_threshold == 0.3
    assert settings.block_threshold == 0.8
    assert settings.max_concurrent_inferences == 4
    assert settings.docs_enabled is False
    assert settings.log_level == "DEBUG"


def test_repr_does_not_expose_token() -> None:
    assert TOKEN not in repr(Settings(api_token=TOKEN))


@pytest.mark.parametrize("env", [{}, {"API_TOKEN": ""}, {"API_TOKEN": "   "}])
def test_missing_token_is_rejected(env: dict[str, str]) -> None:
    with pytest.raises(ConfigError, match="API_TOKEN is required"):
        Settings.from_env(env)


@pytest.mark.parametrize("token", ["too-short", "x" * 31])
def test_short_token_is_rejected(token: str) -> None:
    with pytest.raises(ConfigError, match="at least 32 characters"):
        Settings(api_token=token)


def test_token_with_whitespace_is_rejected() -> None:
    with pytest.raises(ConfigError, match="must not contain whitespace"):
        Settings(api_token="x" * 20 + " " + "y" * 20)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"review_threshold": 0.0}, "0 < REVIEW_THRESHOLD"),
        ({"review_threshold": 0.8, "block_threshold": 0.8}, "0 < REVIEW_THRESHOLD"),
        ({"review_threshold": 0.9, "block_threshold": 0.8}, "0 < REVIEW_THRESHOLD"),
        ({"block_threshold": 1.01}, "0 < REVIEW_THRESHOLD"),
        ({"review_threshold": float("nan")}, "must be finite"),
        ({"block_threshold": float("inf")}, "must be finite"),
        ({"max_upload_bytes": 100}, "MAX_UPLOAD_BYTES"),
        ({"max_image_pixels": 100}, "MAX_IMAGE_PIXELS"),
        ({"max_image_dimension": 10}, "MAX_IMAGE_DIMENSION"),
        ({"max_pdf_pages": 0}, "MAX_PDF_PAGES"),
        ({"pdf_render_dpi": 400}, "PDF_RENDER_DPI"),
        ({"max_page_dimension": 100}, "MAX_PAGE_DIMENSION"),
        ({"max_video_duration_seconds": 0}, "MAX_VIDEO_DURATION_SECONDS"),
        ({"max_video_duration_seconds": 601}, "MAX_VIDEO_DURATION_SECONDS"),
        ({"video_sample_fps": 0.0}, "VIDEO_SAMPLE_FPS"),
        ({"video_sample_fps": 20.0}, "VIDEO_SAMPLE_FPS"),
        ({"video_sample_fps": float("inf")}, "VIDEO_SAMPLE_FPS"),
        ({"max_video_frames": 0}, "MAX_VIDEO_FRAMES"),
        ({"max_video_frames": 101}, "MAX_VIDEO_FRAMES"),
        ({"video_frame_max_dimension": 100}, "VIDEO_FRAME_MAX_DIMENSION"),
        ({"video_ffmpeg_timeout_seconds": 2}, "VIDEO_FFMPEG_TIMEOUT_SECONDS"),
        ({"max_concurrent_inferences": 0}, "MAX_CONCURRENT_INFERENCES"),
        ({"log_level": "LOUD"}, "LOG_LEVEL"),
    ],
)
def test_out_of_range_settings_are_rejected(overrides: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        Settings(api_token=TOKEN, **overrides)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("MAX_UPLOAD_BYTES", "lots", "must be an integer"),
        ("REVIEW_THRESHOLD", "high", "must be a number"),
        ("REVIEW_THRESHOLD", "nan", "must be a finite number"),
        ("DOCS_ENABLED", "maybe", "must be true or false"),
    ],
)
def test_malformed_env_values_are_rejected(key: str, value: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        Settings.from_env({"API_TOKEN": TOKEN, key: value})
