"""Decision policy on top of raw detector output."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from .config import Settings
from .detection import EXPLICIT_LABEL_DESCRIPTIONS, EXPLICIT_LABELS, Box, Detector
from .media import open_media

Decision = Literal["allow", "review", "block"]

MAX_FINDINGS_IN_RESPONSE = 50
NO_EXPLICIT_NUDITY_REASON = "No explicit nudity detected"


@dataclass(frozen=True, slots=True)
class Finding:
    page: int
    reason: str
    score: float
    box: Box
    timestamp_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class InputSummary:
    kind: str
    format: str
    bytes: int
    pages_checked: int
    frames_checked: int | None = None
    duration_seconds: float | None = None
    sampling_interval_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class ModerationResult:
    decision: Decision
    reason: str
    max_explicit_score: float
    findings: list[Finding]
    input: InputSummary


def moderate_bytes(data: bytes, settings: Settings, detector: Detector) -> ModerationResult:
    """Analyze every frame/page and return a moderation decision.

    ``allow``  - no explicit label reached the review threshold.
    ``review`` - at least one explicit label reached the review threshold but
                 none reached the block threshold; route to human moderation.
    ``block``  - at least one explicit label reached the block threshold.
    """

    explicit_findings: list[Finding] = []

    with open_media(data, settings) as (media_info, frames):
        for frame in frames:
            raw_detections = detector.detect(frame.image_bytes, frame.width, frame.height)
            for detection in raw_detections:
                if detection.label not in EXPLICIT_LABELS:
                    continue

                raw_score = float(detection.score)
                if not math.isfinite(raw_score):
                    continue
                score = round(min(max(raw_score, 0.0), 1.0), 4)

                explicit_findings.append(
                    Finding(
                        page=frame.page,
                        reason=EXPLICIT_LABEL_DESCRIPTIONS[detection.label],
                        score=score,
                        box=detection.box,
                        timestamp_seconds=frame.timestamp_seconds,
                    )
                )

    max_score = max((finding.score for finding in explicit_findings), default=0.0)

    if max_score >= settings.block_threshold:
        decision: Decision = "block"
    elif max_score >= settings.review_threshold:
        decision = "review"
    else:
        decision = "allow"

    flagged = [
        finding for finding in explicit_findings if finding.score >= settings.review_threshold
    ]
    flagged.sort(key=lambda finding: (-finding.score, finding.page, finding.reason))
    returned = flagged[:MAX_FINDINGS_IN_RESPONSE]
    top_reason = flagged[0].reason if flagged else NO_EXPLICIT_NUDITY_REASON

    return ModerationResult(
        decision=decision,
        reason=top_reason,
        max_explicit_score=max_score,
        findings=returned,
        input=InputSummary(
            kind=media_info.kind,
            format=media_info.format,
            bytes=media_info.bytes,
            pages_checked=media_info.pages_checked,
            frames_checked=media_info.frames_checked,
            duration_seconds=media_info.duration_seconds,
            sampling_interval_seconds=media_info.sampling_interval_seconds,
        ),
    )
