"""Safe decoding of uploaded images and PDFs into frames for detection."""

from __future__ import annotations

import logging
import math
import re
import subprocess
import tempfile
import threading
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import imageio_ffmpeg
import pypdfium2 as pdfium
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import Settings
from .errors import ApiError

logger = logging.getLogger(__name__)

# PDFium is not designed for unsynchronized concurrent use. Keeping every
# PDFium call behind one lock is cheap compared with model inference and makes
# the service safe with multiple worker threads.
_PDFIUM_LOCK = threading.Lock()

_ALLOWED_IMAGE_FORMATS = {"JPEG": "jpeg", "PNG": "png", "WEBP": "webp"}
_UNSUPPORTED_MESSAGE = (
    "Unsupported file type. Upload a JPG, PNG, WebP, PDF, MP4, MOV, WebM, or MKV."
)

# ftyp brands that belong to still-image formats (for example HEIC/AVIF), not video.
_IMAGE_FTYP_BRANDS = frozenset(
    {b"heic", b"heix", b"hevc", b"hevx", b"heif", b"mif1", b"msf1", b"avif", b"avis"}
)
_VIDEO_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_VIDEO_PROBE_TIMEOUT_SECONDS = 15


def _safe_close(resource: object, name: str) -> None:
    """Close a native/Pillow resource without hiding an earlier error."""

    close = getattr(resource, "close", None)
    if close is None:
        return
    try:
        close()
    except Exception:
        logger.debug("resource_close_failed resource=%s", name, exc_info=True)


@dataclass(frozen=True, slots=True)
class Frame:
    page: int  # 1 for images, page number for PDFs, sampled-frame number for videos
    image_bytes: bytes
    width: int
    height: int
    timestamp_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class MediaInfo:
    kind: str  # "image" | "pdf" | "video"
    format: str  # "jpeg" | "png" | "webp" | "pdf" | "mp4" | "mov" | "webm" | "mkv"
    bytes: int
    pages_checked: int
    frames_checked: int = 0
    duration_seconds: float = 0.0
    sampling_interval_seconds: float = 0.0


def _looks_like_pdf(data: bytes) -> bool:
    # The PDF header must appear near the start of the file.
    return data[:1024].lstrip().startswith(b"%PDF-")


def _video_format(data: bytes) -> str | None:
    """Return the video container format when the bytes look like video."""

    if len(data) >= 12 and data[4:8] == b"ftyp":
        brand = data[8:12]
        if brand in _IMAGE_FTYP_BRANDS:
            return None
        return "mov" if brand == b"qt  " else "mp4"

    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return "mkv" if b"matroska" in data[:128] else "webm"

    return None


@lru_cache(maxsize=1)
def _ffmpeg_executable() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def _has_supported_image_signature(data: bytes) -> bool:
    """True when the bytes start like JPG, PNG, or WebP even if truncated.

    This lets the API distinguish "recognized but corrupt" (422 invalid_file)
    from "not a supported format at all" (415 unsupported_media_type).
    """

    return data.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")) or (
        len(data) >= 12 and data.startswith(b"RIFF") and data[8:12] == b"WEBP"
    )


def _flatten_to_rgb(image: Image.Image) -> Image.Image:
    """Flatten transparency onto white, matching how clients display images."""

    has_alpha = "A" in image.getbands() or "transparency" in image.info
    if has_alpha:
        rgba = image.convert("RGBA")
        try:
            background = Image.new("RGB", rgba.size, (255, 255, 255))
            mask = rgba.getchannel("A")
            try:
                background.paste(rgba, mask=mask)
            finally:
                mask.close()
            return background
        finally:
            rgba.close()

    return image.convert("RGB")


def _decode_image(data: bytes, settings: Settings) -> tuple[str, Frame]:
    try:
        with warnings.catch_warnings():
            # The service enforces its own pixel/dimension limits below, before
            # decoding pixel data. Pillow's warning would only add log noise.
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            image = Image.open(BytesIO(data))
    except Image.DecompressionBombError as exc:
        raise ApiError(
            422,
            "image_too_large",
            "The image exceeds the allowed pixel or dimension limit.",
        ) from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        if _has_supported_image_signature(data):
            raise ApiError(422, "invalid_file", "The image could not be read.") from exc
        raise ApiError(415, "unsupported_media_type", _UNSUPPORTED_MESSAGE) from exc

    try:
        image_format = (image.format or "").upper()
        if image_format not in _ALLOWED_IMAGE_FORMATS:
            raise ApiError(415, "unsupported_media_type", _UNSUPPORTED_MESSAGE)

        try:
            frame_count = getattr(image, "n_frames", 1)
            animated = bool(getattr(image, "is_animated", False)) or frame_count > 1
        except Exception as exc:
            raise ApiError(422, "invalid_file", "The image could not be read.") from exc

        if animated:
            raise ApiError(
                415,
                "animated_image_not_supported",
                "Animated images are not supported. Upload a single-frame JPG, PNG, or WebP.",
            )

        width, height = image.size
        if width <= 0 or height <= 0:
            raise ApiError(422, "invalid_file", "The image has invalid dimensions.")
        if (
            width * height > settings.max_image_pixels
            or max(width, height) > settings.max_image_dimension
        ):
            raise ApiError(
                422,
                "image_too_large",
                "The image exceeds the allowed pixel or dimension limit.",
            )

        try:
            image.load()
        except Image.DecompressionBombError as exc:
            raise ApiError(
                422,
                "image_too_large",
                "The image exceeds the allowed pixel or dimension limit.",
            ) from exc
        except (OSError, SyntaxError, ValueError, EOFError) as exc:
            raise ApiError(422, "invalid_file", "The image could not be read.") from exc

        try:
            oriented = ImageOps.exif_transpose(image)
        except Exception as exc:
            raise ApiError(422, "invalid_file", "The image could not be read.") from exc

        try:
            try:
                rgb = _flatten_to_rgb(oriented)
            except Exception as exc:
                raise ApiError(422, "invalid_file", "The image could not be read.") from exc

            try:
                rgb_width, rgb_height = rgb.size
                if (
                    rgb_width * rgb_height > settings.max_image_pixels
                    or max(rgb_width, rgb_height) > settings.max_image_dimension
                ):
                    raise ApiError(
                        422,
                        "image_too_large",
                        "The image exceeds the allowed pixel or dimension limit.",
                    )

                buffer = BytesIO()
                rgb.save(buffer, format="PNG")
                png_bytes = buffer.getvalue()
            finally:
                rgb.close()
        finally:
            oriented.close()

        frame = Frame(
            page=1,
            image_bytes=png_bytes,
            width=rgb_width,
            height=rgb_height,
        )
        return _ALLOWED_IMAGE_FORMATS[image_format], frame
    finally:
        image.close()


def _pdf_frames(doc: pdfium.PdfDocument, page_count: int, settings: Settings) -> Iterator[Frame]:
    for index in range(page_count):
        with _PDFIUM_LOCK:
            page: pdfium.PdfPage | None = None
            bitmap: pdfium.PdfBitmap | None = None
            pil_image: Image.Image | None = None
            try:
                page = doc[index]
                width_pt, height_pt = page.get_size()
                if (
                    not math.isfinite(width_pt)
                    or not math.isfinite(height_pt)
                    or width_pt <= 0
                    or height_pt <= 0
                ):
                    raise ApiError(
                        422, "pdf_render_failed", f"PDF page {index + 1} has invalid dimensions."
                    )

                scale = min(
                    settings.pdf_render_dpi / 72.0,
                    settings.max_page_dimension / max(width_pt, height_pt),
                )
                bitmap = page.render(scale=scale, may_draw_forms=True)
                pil_image = bitmap.to_pil()
                width, height = pil_image.size

                buffer = BytesIO()
                pil_image.save(buffer, format="PNG")
                png_bytes = buffer.getvalue()
            except ApiError:
                raise
            except Exception as exc:
                raise ApiError(
                    422,
                    "pdf_render_failed",
                    f"PDF page {index + 1} could not be rendered.",
                ) from exc
            finally:
                if pil_image is not None:
                    _safe_close(pil_image, "pdf_pil_image")
                if bitmap is not None:
                    _safe_close(bitmap, "pdf_bitmap")
                if page is not None:
                    _safe_close(page, "pdf_page")

        yield Frame(page=index + 1, image_bytes=png_bytes, width=width, height=height)


@contextmanager
def _open_pdf(data: bytes, settings: Settings) -> Iterator[tuple[MediaInfo, Iterator[Frame]]]:
    with _PDFIUM_LOCK:
        try:
            doc = pdfium.PdfDocument(data)
        except pdfium.PdfiumError as exc:
            if exc.err_code == pdfium.raw.FPDF_ERR_PASSWORD:
                raise ApiError(
                    422,
                    "pdf_encrypted",
                    "Encrypted PDFs are not supported. Upload a PDF that opens "
                    "without a user password.",
                ) from exc
            raise ApiError(422, "invalid_pdf", "The PDF could not be opened.") from exc
        except Exception as exc:
            raise ApiError(422, "invalid_pdf", "The PDF could not be opened.") from exc

        try:
            page_count = len(doc)
            if page_count < 1:
                raise ApiError(422, "invalid_pdf", "The PDF contains no pages.")
            if page_count > settings.max_pdf_pages:
                raise ApiError(
                    422,
                    "pdf_too_many_pages",
                    f"PDF has {page_count} pages; the maximum is {settings.max_pdf_pages}.",
                )
        except BaseException:
            _safe_close(doc, "pdf_document")
            raise

    media_info = MediaInfo(
        kind="pdf",
        format="pdf",
        bytes=len(data),
        pages_checked=page_count,
        frames_checked=page_count,
    )
    try:
        yield media_info, _pdf_frames(doc, page_count, settings)
    finally:
        with _PDFIUM_LOCK:
            _safe_close(doc, "pdf_document")


def _probe_video_duration(path: Path) -> float:
    """Read video metadata without decoding the whole file."""

    command = [
        _ffmpeg_executable(),
        "-hide_banner",
        "-nostdin",
        "-i",
        str(path),
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_VIDEO_PROBE_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ApiError(422, "video_processing_failed", "Video inspection timed out.") from exc

    info = completed.stderr or ""
    duration_match = _VIDEO_DURATION_RE.search(info)

    if "Video:" not in info:
        if duration_match is None:
            raise ApiError(422, "invalid_video", "The video could not be read.")
        raise ApiError(
            415,
            "unsupported_media_type",
            "The file has no supported video stream.",
        )

    if duration_match is None:
        raise ApiError(422, "invalid_video", "The video duration could not be determined.")

    hours, minutes, seconds = duration_match.groups()
    duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    if not math.isfinite(duration) or duration <= 0:
        raise ApiError(422, "invalid_video", "The video has an invalid duration.")
    return duration


def _video_sampling_interval(duration_seconds: float, settings: Settings) -> float:
    """Choose one interval that covers the full video within the frame cap.

    Short videos are sampled at up to VIDEO_SAMPLE_FPS; longer videos are spread
    evenly so the last sample is never left many seconds before the end.
    """

    return max(
        1.0 / settings.video_sample_fps,
        duration_seconds / settings.max_video_frames,
    )


def _extract_video_frames(
    video_path: Path, frames_dir: Path, interval_seconds: float, settings: Settings
) -> list[Frame]:
    fps = 1.0 / interval_seconds
    max_dimension = settings.video_frame_max_dimension
    filter_graph = (
        f"fps={fps:.6f},"
        f"scale=w='min({max_dimension},iw)':h='min({max_dimension},ih)':"
        "force_original_aspect_ratio=decrease:force_divisible_by=2"
    )
    output_pattern = frames_dir / "frame_%04d.jpg"
    command = [
        _ffmpeg_executable(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-threads",
        "1",
        "-i",
        str(video_path),
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        filter_graph,
        "-frames:v",
        str(settings.max_video_frames),
        "-q:v",
        "3",
        "-threads",
        "1",
        str(output_pattern),
    ]

    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            timeout=settings.video_ffmpeg_timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ApiError(422, "video_processing_failed", "Video frame extraction timed out.") from exc

    if completed.returncode != 0:
        logger.debug(
            "ffmpeg_extract_failed returncode=%s stderr=%s",
            completed.returncode,
            (completed.stderr or b"")[:500].decode("utf-8", errors="replace"),
        )
        raise ApiError(422, "invalid_video", "The video could not be decoded.")

    frame_files = sorted(frames_dir.glob("frame_*.jpg"))[: settings.max_video_frames]
    if not frame_files:
        raise ApiError(422, "invalid_video", "No frames could be decoded from the video.")

    frames: list[Frame] = []
    for index, frame_path in enumerate(frame_files):
        try:
            jpeg_bytes = frame_path.read_bytes()
            with Image.open(BytesIO(jpeg_bytes)) as frame_image:
                width, height = frame_image.size
        except Exception as exc:
            raise ApiError(
                422, "invalid_video", "A decoded video frame could not be read."
            ) from exc

        if width <= 0 or height <= 0:
            raise ApiError(422, "invalid_video", "A decoded video frame has invalid dimensions.")

        frames.append(
            Frame(
                page=index + 1,
                image_bytes=jpeg_bytes,
                width=width,
                height=height,
                timestamp_seconds=round(index * interval_seconds, 3),
            )
        )

    return frames


def _prepare_video(
    data: bytes, settings: Settings, video_format: str
) -> tuple[MediaInfo, list[Frame]]:
    with tempfile.TemporaryDirectory(prefix="nudity-video-") as temp_dir:
        temp_path = Path(temp_dir)
        video_path = temp_path / "input.video"
        video_path.write_bytes(data)

        duration = _probe_video_duration(video_path)
        if duration > settings.max_video_duration_seconds:
            raise ApiError(
                422,
                "video_too_long",
                f"Video duration is {duration:.1f} seconds; the maximum is "
                f"{settings.max_video_duration_seconds} seconds.",
            )

        interval = _video_sampling_interval(duration, settings)
        frames_dir = temp_path / "frames"
        frames_dir.mkdir()
        frames = _extract_video_frames(video_path, frames_dir, interval, settings)

    media_info = MediaInfo(
        kind="video",
        format=video_format,
        bytes=len(data),
        pages_checked=0,
        frames_checked=len(frames),
        duration_seconds=round(duration, 3),
        sampling_interval_seconds=round(interval, 3),
    )
    return media_info, frames


@contextmanager
def open_media(data: bytes, settings: Settings) -> Iterator[tuple[MediaInfo, Iterator[Frame]]]:
    """Yield metadata plus a lazy stream of frames to analyze.

    The media type is determined from the file content, not its filename or
    the multipart Content-Type supplied by the client.
    """

    if _looks_like_pdf(data):
        with _open_pdf(data, settings) as opened:
            yield opened
        return

    video_format = _video_format(data)
    if video_format is not None:
        media_info, frames = _prepare_video(data, settings, video_format)
        yield media_info, iter(frames)
        return

    image_format, frame = _decode_image(data, settings)
    media_info = MediaInfo(
        kind="image",
        format=image_format,
        bytes=len(data),
        pages_checked=1,
        frames_checked=1,
    )
    yield media_info, iter((frame,))
