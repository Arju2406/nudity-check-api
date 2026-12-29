"""Pydantic models used for request validation and API documentation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

FileKind = Literal["image", "pdf", "video"]
FileFormat = Literal["jpeg", "png", "webp", "pdf", "mp4", "mov", "webm", "mkv"]


class BoundingBox(BaseModel):
    """Normalized box relative to the analyzed image, PDF page, or video frame."""

    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    width: float = Field(ge=0, le=1)
    height: float = Field(ge=0, le=1)


class Finding(BaseModel):
    page: int = Field(
        ge=1,
        description="1 for images; PDF page number; sampled-frame number for videos.",
    )
    reason: str = Field(description="Human-readable reason, for example 'Exposed female breast'.")
    score: float = Field(ge=0, le=1)
    box: BoundingBox
    timestamp_seconds: float | None = Field(
        default=None,
        ge=0,
        description="Videos only: approximate timestamp of the sampled frame.",
    )


class Thresholds(BaseModel):
    review: float = Field(ge=0, le=1)
    block: float = Field(ge=0, le=1)


class ModerationData(BaseModel):
    decision: Literal["allow", "review", "block"] = Field(
        description=(
            "allow: no explicit label reached the review threshold (status 1). "
            "review: explicit content reached the review threshold but not the block threshold "
            "(status 0). block: explicit content reached the block threshold (status 0). "
            "For PDFs the riskiest page wins; for videos the riskiest sampled frame wins."
        )
    )
    reason: str = Field(
        description=(
            "Overall human-readable reason: the highest-scoring finding's description, "
            "or 'No explicit nudity detected' when the decision is allow."
        )
    )
    score: float = Field(
        ge=0,
        le=1,
        description="Highest explicit score across the image, PDF pages, or sampled video frames.",
    )
    model: str = Field(description="Detection model name.")
    kind: FileKind = Field(description="Detected media kind, based on file bytes.")
    format: FileFormat = Field(description="Detected media format, based on file bytes.")
    bytes: int = Field(ge=1, description="Size of the uploaded file in bytes.")
    pages_checked: int = Field(ge=0, description="1 for images, PDF page count, or 0 for videos.")
    frames_checked: int | None = Field(
        default=None, ge=1, description="Videos only: number of sampled frames analyzed."
    )
    duration_seconds: float | None = Field(
        default=None, ge=0, description="Videos only: source duration in seconds."
    )
    sampling_interval_seconds: float | None = Field(
        default=None,
        gt=0,
        description="Videos only: spacing between sampled frames in seconds.",
    )
    findings: list[Finding] = Field(
        description="Up to 50 highest-scoring findings at or above the review threshold."
    )
    thresholds: Thresholds
    processing_ms: int = Field(ge=0)


class ModerationResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "request_id": "4f04c4e0c0de4e3f9a3f5e4a2b1c9d8e",
                    "status": 0,
                    "message": "the file is rejected",
                    "data": {
                        "decision": "block",
                        "reason": "Exposed female breast",
                        "score": 0.9312,
                        "model": "nudenet-320n",
                        "kind": "image",
                        "format": "jpeg",
                        "bytes": 26324,
                        "pages_checked": 1,
                        "findings": [
                            {
                                "page": 1,
                                "reason": "Exposed female breast",
                                "score": 0.9312,
                                "box": {
                                    "x": 0.4125,
                                    "y": 0.218,
                                    "width": 0.201,
                                    "height": 0.256,
                                },
                            }
                        ],
                        "thresholds": {"review": 0.45, "block": 0.75},
                        "processing_ms": 184,
                    },
                }
            ]
        }
    )

    request_id: str
    status: int = Field(
        ge=0,
        le=1,
        description=(
            "Application-level approval status: 1 only when data.decision is allow; "
            "0 for review and block. The HTTP status is still 200 for processed files."
        ),
    )
    message: str = Field(
        description=(
            "'the file is approved' for allow, 'the file is under review' for review, "
            "or 'the file is rejected' for block."
        )
    )
    data: ModerationData


class ErrorDetail(BaseModel):
    code: str
    message: str


class ValidationIssue(BaseModel):
    field: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail
    request_id: str
    details: list[ValidationIssue] | None = None
