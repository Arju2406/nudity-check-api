"""Safe decoding of uploaded images and PDFs into frames for detection."""

from __future__ import annotations

import logging
import math
import threading
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO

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
_UNSUPPORTED_MESSAGE = "Unsupported file type. Upload a JPG, PNG, WebP image, or a PDF."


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
    page: int
    image_png: bytes
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class MediaInfo:
    kind: str  # "image" | "pdf"
    format: str  # "jpeg" | "png" | "webp" | "pdf"
    bytes: int
    pages_checked: int


def _looks_like_pdf(data: bytes) -> bool:
    # The PDF header must appear near the start of the file.
    return data[:1024].lstrip().startswith(b"%PDF-")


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
            image_png=png_bytes,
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

        yield Frame(page=index + 1, image_png=png_bytes, width=width, height=height)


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

    media_info = MediaInfo(kind="pdf", format="pdf", bytes=len(data), pages_checked=page_count)
    try:
        yield media_info, _pdf_frames(doc, page_count, settings)
    finally:
        with _PDFIUM_LOCK:
            _safe_close(doc, "pdf_document")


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

    image_format, frame = _decode_image(data, settings)
    media_info = MediaInfo(kind="image", format=image_format, bytes=len(data), pages_checked=1)
    yield media_info, iter((frame,))
