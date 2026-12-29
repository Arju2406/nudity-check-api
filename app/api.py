"""FastAPI application factory and HTTP endpoints."""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, File, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from . import __version__
from .auth import require_api_token
from .config import Settings
from .detection import MODEL_NAME, Detector, NudenetDetector
from .errors import ApiError, register_exception_handlers
from .moderation import moderate_bytes
from .schemas import (
    BoundingBox,
    ErrorResponse,
    Finding,
    ModerationData,
    ModerationResponse,
    Thresholds,
)

logger = logging.getLogger(__name__)

_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_READ_CHUNK_BYTES = 1024 * 1024


def _status_and_message(decision: str) -> tuple[int, str]:
    """Map a moderation decision to the app-level status and message."""

    if decision == "allow":
        return 1, "the file is approved"
    if decision == "block":
        return 0, "the file is rejected"
    return 0, "the file is under review"


async def _read_upload(file: UploadFile, max_bytes: int) -> bytes:
    """Read an upload with a hard byte cap, then close the spooled file."""

    chunks: list[bytes] = []
    total = 0
    read_limit = max_bytes + 1

    try:
        while total < read_limit:
            chunk = await file.read(min(_READ_CHUNK_BYTES, read_limit - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
    finally:
        await file.close()

    data = b"".join(chunks)
    if not data:
        raise ApiError(422, "empty_file", "The uploaded file is empty.")
    if len(data) > max_bytes:
        raise ApiError(
            413,
            "file_too_large",
            f"The uploaded file exceeds the {max_bytes}-byte limit.",
        )
    return data


def create_app(
    settings: Settings | None = None,
    detector: Detector | None = None,
) -> FastAPI:
    """Build the ASGI app.

    ``detector`` is injectable so tests can run deterministically without the
    real model. In normal operation it is created during application startup.
    """

    settings = settings or Settings.from_env()
    logging.getLogger("app").setLevel(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if app.state.detector is None:
            app.state.detector = await run_in_threadpool(NudenetDetector)
        app.state.inference_limiter = asyncio.Semaphore(settings.max_concurrent_inferences)
        logger.info(
            "model_ready model=%s review_threshold=%s block_threshold=%s",
            MODEL_NAME,
            settings.review_threshold,
            settings.block_threshold,
        )
        yield

    docs_url = "/docs" if settings.docs_enabled else None
    openapi_url = "/openapi.json" if settings.docs_enabled else None

    app = FastAPI(
        title="Nudity Check API",
        version=__version__,
        description=(
            "Checks JPG, PNG, WebP, PDF, MP4, MOV, WebM, and MKV uploads for explicit "
            "nudity using a local NudeNet model. PDFs are checked page by page and "
            "videos by sampled frames. Authenticate with the static token in "
            "`Authorization: Bearer <token>` or `X-API-Key: <token>`. "
            "Only `decision=allow` should pass automatically; `review` needs a human "
            "and `block` should be rejected."
        ),
        docs_url=docs_url,
        redoc_url=None,
        openapi_url=openapi_url,
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.detector = detector
    app.state.inference_limiter = None

    register_exception_handlers(app)

    @app.middleware("http")
    async def request_context(request: Request, call_next: Callable) -> JSONResponse:
        supplied = request.headers.get("x-request-id")
        if supplied and _REQUEST_ID_PATTERN.fullmatch(supplied):
            request_id = supplied
        else:
            request_id = uuid.uuid4().hex
        request.state.request_id = request_id

        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        if request.url.path.startswith("/v1/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    @app.get("/healthz", tags=["operations"], summary="Liveness probe")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post(
        "/v1/check",
        response_model=ModerationResponse,
        tags=["moderation"],
        summary="Check an image, PDF, or video for explicit nudity",
        description=(
            "Accepts one multipart file field named `file` containing a JPG, PNG, WebP, "
            "PDF, MP4, MOV, WebM, or MKV. The file type is detected from its content. "
            "Animated images and password-protected PDFs are rejected. PDFs are checked "
            "page by page; videos are sampled into frames and checked with timestamps. "
            "Uploads are processed transiently and are never stored by this service."
        ),
        responses={
            401: {"model": ErrorResponse, "description": "Missing or invalid API token."},
            413: {"model": ErrorResponse, "description": "Upload is larger than allowed."},
            415: {
                "model": ErrorResponse,
                "description": (
                    "Unsupported media, animated image, or video with no video stream."
                ),
            },
            422: {
                "model": ErrorResponse,
                "description": "Invalid, oversized, or too-long media.",
            },
            500: {"model": ErrorResponse, "description": "Unexpected server error."},
        },
    )
    async def check_media(
        request: Request,
        file: Annotated[
            UploadFile,
            File(
                description=(
                    "JPG, PNG, WebP, PDF, MP4, MOV, WebM, or MKV file. Filename and "
                    "declared Content-Type are not trusted; the bytes are inspected."
                )
            ),
        ],
        _auth: Annotated[None, Depends(require_api_token)],
    ) -> ModerationResponse:
        started = time.perf_counter()

        data = await _read_upload(file, settings.max_upload_bytes)

        limiter: asyncio.Semaphore = request.app.state.inference_limiter
        detector_instance: Detector = request.app.state.detector

        async with limiter:
            result = await run_in_threadpool(moderate_bytes, data, settings, detector_instance)

        processing_ms = round((time.perf_counter() - started) * 1000)
        request_id = request.state.request_id

        logger.info(
            "moderation_complete request_id=%s decision=%s kind=%s format=%s "
            "pages=%d frames=%s duration_s=%s bytes=%d findings=%d duration_ms=%d",
            request_id,
            result.decision,
            result.input.kind,
            result.input.format,
            result.input.pages_checked,
            result.input.frames_checked,
            result.input.duration_seconds,
            result.input.bytes,
            len(result.findings),
            processing_ms,
        )

        status, message = _status_and_message(result.decision)

        return ModerationResponse(
            status=status,
            message=message,
            data=ModerationData(
                decision=result.decision,
                reason=result.reason,
                score=result.max_explicit_score,
                model=MODEL_NAME,
                kind=result.input.kind,
                format=result.input.format,
                bytes=result.input.bytes,
                pages_checked=result.input.pages_checked,
                frames_checked=result.input.frames_checked,
                duration_seconds=result.input.duration_seconds,
                sampling_interval_seconds=result.input.sampling_interval_seconds,
                findings=[
                    Finding(
                        page=finding.page,
                        reason=finding.reason,
                        score=finding.score,
                        box=BoundingBox(
                            x=finding.box.x,
                            y=finding.box.y,
                            width=finding.box.width,
                            height=finding.box.height,
                        ),
                        timestamp_seconds=(
                            finding.timestamp_seconds
                            if finding.timestamp_seconds is not None
                            else 0.0
                        ),
                    )
                    for finding in result.findings
                ],
                thresholds=Thresholds(
                    review=settings.review_threshold,
                    block=settings.block_threshold,
                ),
                processing_ms=processing_ms,
            ),
        )

    return app
