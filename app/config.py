"""Environment-based configuration for the service."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field


class ConfigError(ValueError):
    """Raised when the service is misconfigured."""


_TOKEN_MIN_LENGTH = 32
_TOKEN_HELP = 'Generate one with: python -c "import secrets; print(secrets.token_urlsafe(32))"'


def _env_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer.") from exc


def _env_float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number.") from exc
    if not math.isfinite(value):
        raise ConfigError(f"{name} must be a finite number.")
    return value


def _env_bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ConfigError(f"{name} must be true or false.")


@dataclass(frozen=True, slots=True)
class Settings:
    """Validated runtime settings.

    The API token is excluded from ``repr`` so it cannot leak into logs that
    accidentally format the settings object.
    """

    api_token: str = field(repr=False)

    max_upload_bytes: int = 15 * 1024 * 1024
    max_image_pixels: int = 40_000_000
    max_image_dimension: int = 10_000

    max_pdf_pages: int = 20
    pdf_render_dpi: int = 144
    max_page_dimension: int = 2048

    max_video_duration_seconds: int = 60
    video_sample_fps: float = 1.0
    max_video_frames: int = 16
    video_frame_max_dimension: int = 1280
    video_ffmpeg_timeout_seconds: int = 90

    review_threshold: float = 0.45
    block_threshold: float = 0.75
    max_concurrent_inferences: int = 2

    docs_enabled: bool = True
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        if not isinstance(self.api_token, str) or len(self.api_token) < _TOKEN_MIN_LENGTH:
            raise ConfigError(
                f"API_TOKEN must be at least {_TOKEN_MIN_LENGTH} characters long. {_TOKEN_HELP}"
            )
        if any(char.isspace() for char in self.api_token):
            raise ConfigError("API_TOKEN must not contain whitespace.")

        if not 1_024 <= self.max_upload_bytes <= 100 * 1024 * 1024:
            raise ConfigError("MAX_UPLOAD_BYTES must be between 1024 and 104857600.")
        if not 10_000 <= self.max_image_pixels <= 200_000_000:
            raise ConfigError("MAX_IMAGE_PIXELS must be between 10000 and 200000000.")
        if not 128 <= self.max_image_dimension <= 65_535:
            raise ConfigError("MAX_IMAGE_DIMENSION must be between 128 and 65535.")
        if not 1 <= self.max_pdf_pages <= 100:
            raise ConfigError("MAX_PDF_PAGES must be between 1 and 100.")
        if not 72 <= self.pdf_render_dpi <= 300:
            raise ConfigError("PDF_RENDER_DPI must be between 72 and 300.")
        if not 256 <= self.max_page_dimension <= 4096:
            raise ConfigError("MAX_PAGE_DIMENSION must be between 256 and 4096.")

        if not 1 <= self.max_video_duration_seconds <= 600:
            raise ConfigError("MAX_VIDEO_DURATION_SECONDS must be between 1 and 600.")
        if not math.isfinite(self.video_sample_fps) or not 0.1 <= self.video_sample_fps <= 10.0:
            raise ConfigError("VIDEO_SAMPLE_FPS must be a finite number between 0.1 and 10.")
        if not 1 <= self.max_video_frames <= 100:
            raise ConfigError("MAX_VIDEO_FRAMES must be between 1 and 100.")
        if not 256 <= self.video_frame_max_dimension <= 4096:
            raise ConfigError("VIDEO_FRAME_MAX_DIMENSION must be between 256 and 4096.")
        if not 5 <= self.video_ffmpeg_timeout_seconds <= 300:
            raise ConfigError("VIDEO_FFMPEG_TIMEOUT_SECONDS must be between 5 and 300.")

        if not 1 <= self.max_concurrent_inferences <= 16:
            raise ConfigError("MAX_CONCURRENT_INFERENCES must be between 1 and 16.")

        if not (math.isfinite(self.review_threshold) and math.isfinite(self.block_threshold)):
            raise ConfigError("REVIEW_THRESHOLD and BLOCK_THRESHOLD must be finite numbers.")
        if not 0.0 < self.review_threshold < self.block_threshold <= 1.0:
            raise ConfigError(
                "Thresholds must satisfy 0 < REVIEW_THRESHOLD < BLOCK_THRESHOLD <= 1."
            )

        if self.log_level not in {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"}:
            raise ConfigError("LOG_LEVEL must be one of CRITICAL, ERROR, WARNING, INFO, DEBUG.")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        values = os.environ if env is None else env

        token = (values.get("API_TOKEN") or "").strip()
        if not token:
            raise ConfigError(f"API_TOKEN is required. {_TOKEN_HELP}")

        log_level = (values.get("LOG_LEVEL") or "INFO").strip().upper()

        return cls(
            api_token=token,
            max_upload_bytes=_env_int(values, "MAX_UPLOAD_BYTES", 15 * 1024 * 1024),
            max_image_pixels=_env_int(values, "MAX_IMAGE_PIXELS", 40_000_000),
            max_image_dimension=_env_int(values, "MAX_IMAGE_DIMENSION", 10_000),
            max_pdf_pages=_env_int(values, "MAX_PDF_PAGES", 20),
            pdf_render_dpi=_env_int(values, "PDF_RENDER_DPI", 144),
            max_page_dimension=_env_int(values, "MAX_PAGE_DIMENSION", 2048),
            max_video_duration_seconds=_env_int(values, "MAX_VIDEO_DURATION_SECONDS", 60),
            video_sample_fps=_env_float(values, "VIDEO_SAMPLE_FPS", 1.0),
            max_video_frames=_env_int(values, "MAX_VIDEO_FRAMES", 16),
            video_frame_max_dimension=_env_int(values, "VIDEO_FRAME_MAX_DIMENSION", 1280),
            video_ffmpeg_timeout_seconds=_env_int(values, "VIDEO_FFMPEG_TIMEOUT_SECONDS", 90),
            review_threshold=_env_float(values, "REVIEW_THRESHOLD", 0.45),
            block_threshold=_env_float(values, "BLOCK_THRESHOLD", 0.75),
            max_concurrent_inferences=_env_int(values, "MAX_CONCURRENT_INFERENCES", 2),
            docs_enabled=_env_bool(values, "DOCS_ENABLED", True),
            log_level=log_level,
        )
