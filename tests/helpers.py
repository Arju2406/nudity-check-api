"""Test data builders shared by the test modules."""

from __future__ import annotations

import random
import subprocess
import tempfile
from functools import cache
from io import BytesIO
from pathlib import Path

import imageio_ffmpeg
import pypdfium2 as pdfium
from PIL import Image

from app.detection import Box, Detection


class FakeDetector:
    """Detector stub returning the same detections for every frame."""

    def __init__(self, detections: list[Detection] | None = None) -> None:
        self.detections = list(detections or [])
        self.calls: list[tuple[int, int, int]] = []

    def detect(self, image_bytes: bytes, width: int, height: int) -> list[Detection]:
        self.calls.append((width, height, len(image_bytes)))
        return list(self.detections)


class SequenceDetector:
    """Detector stub returning a different result list per invocation."""

    def __init__(self, per_call: list[list[Detection]]) -> None:
        self.per_call = per_call
        self.calls: list[tuple[int, int, int]] = []

    def detect(self, image_bytes: bytes, width: int, height: int) -> list[Detection]:
        index = len(self.calls)
        self.calls.append((width, height, len(image_bytes)))
        if not self.per_call:
            return []
        return list(self.per_call[min(index, len(self.per_call) - 1)])


class FailingDetector:
    def detect(self, image_bytes: bytes, width: int, height: int) -> list[Detection]:
        raise RuntimeError("simulated detector failure with sensitive detail")


def detection(
    label: str = "FEMALE_BREAST_EXPOSED",
    score: float = 0.9,
    box: tuple[float, float, float, float] = (0.1, 0.2, 0.3, 0.4),
) -> Detection:
    x, y, width, height = box
    return Detection(label=label, score=score, box=Box(x=x, y=y, width=width, height=height))


def make_image(
    fmt: str = "PNG",
    size: tuple[int, int] = (64, 64),
    mode: str = "RGB",
    color: tuple[int, ...] | None = None,
    exif_orientation: int | None = None,
    **save_kwargs,
) -> bytes:
    if color is None:
        color = (180, 120, 90, 128) if mode == "RGBA" else (180, 120, 90)
    image = Image.new(mode, size, color)
    options = dict(save_kwargs)
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = exif_orientation
        options["exif"] = exif
    buffer = BytesIO()
    try:
        image.save(buffer, format=fmt, **options)
    finally:
        image.close()
    return buffer.getvalue()


def make_noisy_png(size: tuple[int, int] = (128, 128)) -> bytes:
    rng = random.Random(1234)
    raw = rng.randbytes(size[0] * size[1] * 3)
    image = Image.frombytes("RGB", size, raw)
    try:
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()
    finally:
        image.close()


def make_animated_webp() -> bytes:
    first = Image.new("RGB", (32, 32), (200, 40, 40))
    second = Image.new("RGB", (32, 32), (40, 40, 200))
    try:
        buffer = BytesIO()
        first.save(
            buffer,
            format="WEBP",
            save_all=True,
            append_images=[second],
            duration=100,
            loop=0,
        )
        return buffer.getvalue()
    finally:
        first.close()
        second.close()


def make_animated_png() -> bytes:
    first = Image.new("RGB", (32, 32), (200, 40, 40))
    second = Image.new("RGB", (32, 32), (40, 40, 200))
    try:
        buffer = BytesIO()
        first.save(
            buffer,
            format="PNG",
            save_all=True,
            append_images=[second],
            duration=100,
            loop=0,
        )
        return buffer.getvalue()
    finally:
        first.close()
        second.close()


def make_pdf(pages: int = 1, width: int = 300, height: int = 400) -> bytes:
    doc = pdfium.PdfDocument.new()
    try:
        for _ in range(pages):
            page = doc.new_page(width, height)
            page.close()
        buffer = BytesIO()
        doc.save(buffer)
        return buffer.getvalue()
    finally:
        doc.close()


def read_fixture(name: str) -> bytes:
    return (Path(__file__).parent / "fixtures" / name).read_bytes()


@cache
def make_video(
    container: str = "mp4",
    duration: float = 6.0,
    width: int = 320,
    height: int = 180,
    rate: int = 10,
) -> bytes:
    """Generate a small synthetic test-pattern video with the bundled FFmpeg."""

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    source = f"testsrc2=size={width}x{height}:rate={rate}:duration={duration}"
    with tempfile.TemporaryDirectory(prefix="nudity-test-video-") as temp_dir:
        output = Path(temp_dir) / f"sample.{container}"
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            source,
        ]
        if container in {"mp4", "mov", "mkv"}:
            command += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast"]
            if container == "mp4":
                command += ["-movflags", "+faststart"]
        elif container == "webm":
            command += ["-c:v", "libvpx", "-b:v", "200k", "-pix_fmt", "yuv420p"]
        else:
            raise ValueError(f"Unsupported test video container: {container}")
        command.append(str(output))
        subprocess.run(command, capture_output=True, check=True, timeout=60)
        return output.read_bytes()


@cache
def make_audio_only_mp4() -> bytes:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory(prefix="nudity-test-audio-") as temp_dir:
        output = Path(temp_dir) / "audio.mp4"
        subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=1",
                "-c:a",
                "aac",
                "-b:a",
                "64k",
                str(output),
            ],
            capture_output=True,
            check=True,
            timeout=60,
        )
        return output.read_bytes()
