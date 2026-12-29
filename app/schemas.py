"""Pydantic models used for request validation and API documentation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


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


class InputSummary(BaseModel):
    kind: Literal["image", "pdf", "video"]
    format: Literal["jpeg", "png", "webp", "pdf", "mp4", "mov", "webm", "mkv"]
    bytes: int = Field(ge=1)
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


class ModelSummary(BaseModel):
    name: str
    review_threshold: float = Field(ge=0, le=1)
    block_threshold: float = Field(ge=0, le=1)


class ModerationResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "request_id": "4f04c4e0c0de4e3f9a3f5e4a2b1c9d8e",
                    "decision": "block",
                    "reason": "Exposed female breast",
                    "max_explicit_score": 0.9312,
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
                    "input": {
                        "kind": "image",
                        "format": "jpeg",
                        "bytes": 184320,
                        "pages_checked": 1,
                    },
                    "model": {
                        "name": "nudenet-320n",
                        "review_threshold": 0.45,
                        "block_threshold": 0.75,
                    },
                    "processing_ms": 184,
                }
            ]
        }
    )

    request_id: str
    decision: Literal["allow", "review", "block"] = Field(
        description=(
            "allow: no explicit label reached the review threshold. "
            "review: explicit label reached the review threshold but not the block threshold. "
            "block: explicit label reached the block threshold. "
            "For PDFs the riskiest page wins; for videos the riskiest sampled frame wins. "
            "Only allow should pass automatically."
        )
    )
    reason: str = Field(
        description=(
            "Overall human-readable reason: the highest-scoring finding's description, "
            "or 'No explicit nudity detected' when the decision is allow."
        )
    )
    max_explicit_score: float = Field(ge=0, le=1)
    findings: list[Finding] = Field(
        description="Up to 50 highest-scoring findings at or above the review threshold."
    )
    input: InputSummary
    model: ModelSummary
    processing_ms: int = Field(ge=0)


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
