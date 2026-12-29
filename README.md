# Nudity Check API

A small, self-hosted FastAPI service for a dating app to screen profile uploads for explicit nudity. It accepts **JPG, PNG, WebP, PDF, MP4, MOV, WebM, and MKV**, protects every check with a **static API token**, and runs the open-source **NudeNet 320n** ONNX model locally. No image, video, PDF, or result is sent to a third party, and uploads are not stored by the service.

- Endpoint: `POST /v1/check` (multipart field `file`)
- Auth: `Authorization: Bearer <API_TOKEN>` or `X-API-Key: <API_TOKEN>`
- Output: app-level `status` (`1` = approved, `0` = not approved), `message`, and `data` containing `decision`, the human-readable `reason`, score, file info, findings, boxes, and page/timestamp locations
- Runtime: Python 3.12, deployed as a native Render web service — no Docker required

## How it works (short)

- **Auth:** every `/v1/check` request must carry the static token in `Authorization: Bearer <token>` or `X-API-Key: <token>`.
- **Decode:** uploaded bytes are sniffed as JPG/PNG/WebP, PDF, MP4/MOV, or WebM/MKV. Images are validated with Pillow, EXIF-rotated, flattened to RGB, and checked against pixel/dimension limits.
- **PDF pages:** PDFs are opened with pypdfium2 (PDFium); each page is rendered to an image (up to `MAX_PDF_PAGES`), then checked like a normal image. Encrypted, corrupt, or oversized PDFs are rejected.
- **Video frames:** FFmpeg (bundled through `imageio-ffmpeg`) samples frames across the full video, up to `MAX_VIDEO_FRAMES`; frames are scaled within `VIDEO_FRAME_MAX_DIMENSION` and checked like images. Audio is not analyzed. Videos longer than `MAX_VIDEO_DURATION_SECONDS` are rejected.
- **Detect:** NudeNet 320n (MIT, bundled in the `nudenet` wheel) runs locally through ONNX Runtime. Only exposed female breast, female genitalia, male genitalia, buttocks, and anus count as explicit; the API returns those as human-readable reasons, not raw model class names.
- **Decide:** highest explicit score `< 0.45` → `allow` / `status: 1` / `"the file is approved"`; `0.45–0.75` → `review` / `status: 0` / `"the file is under review"`; `>= 0.75` → `block` / `status: 0` / `"the file is rejected"`. For PDFs, the riskiest page decides; for videos, the riskiest sampled frame decides.
- **Store:** nothing. No external AI call, no database, no uploaded file retained.

One-page PDF summary: [`docs/nudenet-detector-how-it-works.pdf`](docs/nudenet-detector-how-it-works.pdf).

## Quick start

### Local (Windows PowerShell)

```powershell
cd C:\Users\sanka\nudity-check-api
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

$token = python -c "import secrets; print(secrets.token_urlsafe(32))"
$env:API_TOKEN = $token
Write-Output "Token: $token"

python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Keep that token somewhere safe; clients must send the same value. The server refuses to start if `API_TOKEN` is missing or shorter than 32 characters.

### Local (Linux/macOS)

```bash
cd nudity-check-api
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

export API_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Render (native Python, no Docker)

The repository includes `render.yaml` and `.python-version` (Python 3.12.8). To create the service from the Render Dashboard:

| Setting | Value |
| --- | --- |
| Type | Web Service |
| Runtime / Language | Python |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `python -m uvicorn app.main:app --host 0.0.0.0 --port $PORT` |
| Health Check Path | `/healthz` |
| Region | Singapore (or nearest) |
| Instance Type | Free for testing, or paid for production |

Add `API_TOKEN` (generate with `python -c "import secrets; print(secrets.token_urlsafe(32))"`) and `PYTHON_VERSION=3.12.8` as environment variables. The service is then available at `https://<service-name>.onrender.com`, with the endpoint `POST https://<service-name>.onrender.com/v1/check`.

Render-tuned limits for a Free instance (0.1 CPU / 512 MB) are in `render.yaml`:

```text
MAX_UPLOAD_BYTES=20971520      MAX_IMAGE_PIXELS=8000000
MAX_IMAGE_DIMENSION=5000       MAX_CONCURRENT_INFERENCES=1
MAX_PDF_PAGES=10               PDF_RENDER_DPI=120
MAX_PAGE_DIMENSION=1400        REVIEW_THRESHOLD=0.45 / BLOCK_THRESHOLD=0.75
MAX_VIDEO_DURATION_SECONDS=30  VIDEO_SAMPLE_FPS=2.0
MAX_VIDEO_FRAMES=12            VIDEO_FRAME_MAX_DIMENSION=1280
VIDEO_FFMPEG_TIMEOUT_SECONDS=90
```

A 20 MiB upload is the Render Free setting for short profile videos. Raise `MAX_VIDEO_FRAMES`/`VIDEO_SAMPLE_FPS` on a paid instance for denser sampling.

Free Render web services **spin down after 15 minutes without traffic** and take roughly a minute to wake on the next request. Use a paid instance for production so the API stays warm and gets more CPU/RAM. No Dockerfile or container registry is involved.

## API reference

Interactive docs are available at `http://localhost:8000/docs` (disable with `DOCS_ENABLED=false`). The OpenAPI schema is at `/openapi.json`.

### Authentication

Every `/v1/*` request needs the static token in one of these headers:

```http
Authorization: Bearer <API_TOKEN>
```

```http
X-API-Key: <API_TOKEN>
```

Tokens in query strings are not accepted. Missing or wrong credentials return `401`:

```json
{
  "error": { "code": "unauthorized", "message": "Missing or invalid API token." },
}
```

`GET /healthz` is unauthenticated and returns `{"status":"ok"}`. It is intended for load balancers and Render health checks, not for checking whether a specific worker has capacity.

### Check an image, PDF, or video

```bash
curl -s http://localhost:8000/v1/check \
  -H "Authorization: Bearer $API_TOKEN" \
  -H "X-Request-ID: profile-photo-123" \
  -F "file=@photo.jpg"
```

```bash
curl -s http://localhost:8000/v1/check \
  -H "X-API-Key: $API_TOKEN" \
  -F "file=@document.pdf"
```

```bash
curl -s http://localhost:8000/v1/check \
  -H "Authorization: Bearer $API_TOKEN" \
  -F "file=@profile-video.mp4"
```

On Windows, use `curl.exe` in PowerShell. Python client example:

```python
import os
import httpx

with open("photo.jpg", "rb") as handle:
    response = httpx.post(
        "http://localhost:8000/v1/check",
        headers={"Authorization": f"Bearer {os.environ['API_TOKEN']}"},
        files={"file": ("photo.jpg", handle, "image/jpeg")},
        timeout=60,
    )
response.raise_for_status()
result = response.json()
if result["status"] != 1:
    ...  # result["data"]["decision"], result["message"], result["data"]["reason"]
```

#### Successful response

```json
{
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
    "frames_checked": 1,
    "duration_seconds": 0.0,
    "sampling_interval_seconds": 0.0,
    "findings": [
      {
        "page": 1,
        "reason": "Exposed female breast",
        "score": 0.9312,
        "box": { "x": 0.4125, "y": 0.218, "width": 0.201, "height": 0.256 }
      }
    ],
    "thresholds": { "review": 0.45, "block": 0.75 },
    "processing_ms": 184
  }
}
```

Processed files return HTTP **200** for all three decisions; use the JSON `status` field (`1` or `0`) for approval. HTTP 4xx/5xx responses are errors. Every successful response uses the **same keys** for images, PDFs, and videos; video-only fields are `0`/`0.0` for images and PDFs, and `findings[].timestamp_seconds` is `0.0` for images and PDFs. There is no `request_id` in the body; use the `X-Request-ID` response header for tracing.

| Field | Meaning |
| --- | --- |
| `status` | App-level approval: `1` only for `allow`; `0` for `review` and `block`. |
| `message` | `the file is approved` for `allow`, `the file is under review` for `review`, `the file is rejected` for `block`. |
| `data.decision` | `allow`, `review`, or `block` — see [decisions](#how-decisions-work). |
| `data.reason` | Overall human-readable reason: the highest-scoring finding's description, or `No explicit nudity detected` when `data.decision` is `allow`. |
| `data.score` | Highest explicit score across the image, PDF pages, or sampled video frames, rounded to 4 decimals (`0.0` if none). |
| `data.model` | Detection model name: `nudenet-320n`. |
| `data.kind` | `image`, `pdf`, or `video`, based on actual bytes — not filename or multipart `Content-Type`. |
| `data.format` | `jpeg`, `png`, `webp`, `pdf`, `mp4`, `mov`, `webm`, or `mkv`. |
| `data.bytes` | Uploaded file size in bytes. |
| `data.pages_checked` | `1` for an image; number of rendered PDF pages; `0` for a video. |
| `data.frames_checked` | Frames analyzed by the model: `1` for an image, PDF page count, or sampled frames for a video. |
| `data.duration_seconds` | Video duration in seconds; `0.0` for images and PDFs. |
| `data.sampling_interval_seconds` | Video frame-sampling interval in seconds; `0.0` for images and PDFs. |
| `data.findings` | Up to 50 highest-scoring findings at or above the review threshold. Empty for `allow`. |
| `data.findings[].page` | `1` for an image; 1-based PDF page number for a PDF; sampled-frame number for a video. |
| `data.findings[].reason` | Human-readable description for that finding, for example `Exposed female breast`. |
| `data.findings[].score` | Finding confidence score (0–1). |
| `data.findings[].box` | Normalized `x/y/width/height` (0–1) relative to the analyzed image, rendered PDF page, or sampled video frame. |
| `data.findings[].timestamp_seconds` | Videos: approximate time of the sampled frame in seconds; `0.0` for images and PDFs. |
| `data.thresholds` | Active thresholds: `review` and `block`. |
| `data.processing_ms` | Server-side time including waiting for an inference slot. |

For PDFs, keep the aspect ratio of each rendered page when mapping a `box`; rendering is capped at `MAX_PAGE_DIMENSION` on the longest side. For videos, `timestamp_seconds` is approximate; multiply the normalized box by the displayed video frame size at that time.

Example video finding (an item inside `data.findings`):

```json
{
  "page": 3,
  "reason": "Exposed female breast",
  "score": 0.91,
  "box": { "x": 0.2, "y": 0.3, "width": 0.1, "height": 0.2 },
  "timestamp_seconds": 2.0
}
```

#### Error response

All errors use the same JSON shape:

```json
{
  "error": { "code": "invalid_pdf", "message": "The PDF could not be opened." },
  "details": [{ "field": "file", "message": "Field required" }]
}
```

`details` is only present for request-validation errors and never includes submitted file contents. Error bodies do not include `request_id`; the `X-Request-ID` response header is always present for tracing.

| HTTP | `error.code` | When |
| --- | --- | --- |
| 401 | `unauthorized` | Missing or invalid static token. |
| 404 | `not_found` | Unknown route. |
| 405 | `method_not_allowed` | Wrong HTTP method. |
| 413 | `file_too_large` | Upload exceeds `MAX_UPLOAD_BYTES`. |
| 415 | `unsupported_media_type` | Not JPG, PNG, WebP, PDF, MP4, MOV, WebM, or MKV, or a video has no video stream (for example audio-only MP4). |
| 415 | `animated_image_not_supported` | Animated WebP/APNG (or any multi-frame image). |
| 422 | `invalid_request` | Multipart field `file` is missing or malformed. |
| 422 | `empty_file` | Zero-byte upload. |
| 422 | `invalid_file` | Image looks like a supported format but cannot be decoded. |
| 422 | `image_too_large` | Exceeds `MAX_IMAGE_PIXELS` or `MAX_IMAGE_DIMENSION`. |
| 422 | `invalid_pdf` | Corrupt/empty PDF. |
| 422 | `pdf_encrypted` | PDF requires a user password. |
| 422 | `pdf_too_many_pages` | More than `MAX_PDF_PAGES`. |
| 422 | `pdf_render_failed` | A PDF page could not be rendered. |
| 422 | `invalid_video` | Corrupt/unreadable video, missing duration, or no frames could be decoded. |
| 422 | `video_too_long` | Longer than `MAX_VIDEO_DURATION_SECONDS`. |
| 422 | `video_processing_failed` | FFmpeg inspection or frame extraction timed out. |
| 500 | `internal_error` | Unexpected server error; details are logged server-side, not returned. |

### How decisions work

NudeNet emits internal classes such as `FEMALE_BREAST_EXPOSED`, but the API does **not** return raw class names. Only these five reasons count as **explicit nudity**:

| API `reason` | Internal NudeNet class (not returned) |
| --- | --- |
| `Exposed female breast` | `FEMALE_BREAST_EXPOSED` |
| `Exposed female genitalia` | `FEMALE_GENITALIA_EXPOSED` |
| `Exposed male genitalia` | `MALE_GENITALIA_EXPOSED` |
| `Exposed buttocks` | `BUTTOCKS_EXPOSED` |
| `Exposed anus` | `ANUS_EXPOSED` |

Everything else is ignored for the decision, including covered body parts, male chest, belly, feet, armpits, and faces. This avoids blocking ordinary dating photos such as shirtless beach or gym pictures. If your policy is stricter or you want different wording, edit `EXPLICIT_LABEL_DESCRIPTIONS` in `app/detection.py` and re-run the tests. When `allow` is returned, `data.reason` is `No explicit nudity detected`; when `review` or `block` is returned, `data.reason` is the highest-scoring finding's description and each item in `data.findings` has its own `reason`.

Scores are rounded to 4 decimals, then compared with the thresholds:

| Highest explicit score | `data.decision` | `status` | `message` | Recommended action |
| --- | --- | --- | --- | --- |
| `< 0.45` (`REVIEW_THRESHOLD`) | `allow` | `1` | `the file is approved` | Safe to publish automatically. |
| `0.45` to `< 0.75` (`BLOCK_THRESHOLD`) | `review` | `0` | `the file is under review` | Do not publish yet; send to human moderation. |
| `>= 0.75` | `block` | `0` | `the file is rejected` | Reject the upload. |

For a PDF, every page is evaluated and the **highest-risk page wins**. For a video, every sampled frame is evaluated and the **riskiest sampled frame wins**; `page` is the sampled-frame number and `timestamp_seconds` tells the moderator where to look. `data.findings` for a `review`/`block` result includes the location.

Only `status == 1` (`data.decision == "allow"`) should pass automatically. Treat `review` as pending, `block` as rejected, and any HTTP error as **not approved** (fail closed) in your upload workflow.

## Configuration

All settings are environment variables. `.env.example` lists every option. Invalid values stop the service at startup with a clear error.

| Variable | Default | Description |
| --- | --- | --- |
| `API_TOKEN` | required | Static token, at least 32 characters, no whitespace. |
| `MAX_UPLOAD_BYTES` | `15728640` (15 MiB) | Maximum upload size; allowed range 1 KiB–100 MiB. |
| `MAX_IMAGE_PIXELS` | `40000000` | Maximum decoded image pixels (40 MP); range 10,000–200,000,000. |
| `MAX_IMAGE_DIMENSION` | `10000` | Maximum image width or height in pixels; range 128–65,535. |
| `MAX_PDF_PAGES` | `20` | Maximum PDF pages to render and analyze; range 1–100. |
| `PDF_RENDER_DPI` | `144` | PDF rasterization resolution before the page-dimension cap; range 72–300. |
| `MAX_PAGE_DIMENSION` | `2048` | Longest side of a rendered PDF page in pixels; range 256–4096. |
| `MAX_VIDEO_DURATION_SECONDS` | `60` | Maximum video duration; longer videos are rejected; range 1–600. |
| `VIDEO_SAMPLE_FPS` | `1.0` | Target frames per second for short videos; range 0.1–10. |
| `MAX_VIDEO_FRAMES` | `16` | Hard cap on sampled frames per video; range 1–100. Longer videos are sampled evenly across their duration. |
| `VIDEO_FRAME_MAX_DIMENSION` | `1280` | Longest side of extracted video frames in pixels; range 256–4096. |
| `VIDEO_FFMPEG_TIMEOUT_SECONDS` | `90` | Timeout for video frame extraction; range 5–300. |
| `REVIEW_THRESHOLD` | `0.45` | Explicit score at or above which a review is required. |
| `BLOCK_THRESHOLD` | `0.75` | Explicit score at or above which content is blocked. Must be greater than the review threshold and at most 1. |
| `MAX_CONCURRENT_INFERENCES` | `2` | Per-worker cap on concurrent decodes/inferences/PDF renders; range 1–16. Extra requests wait. |
| `DOCS_ENABLED` | `true` | Set to `false` to disable `/docs` and `/openapi.json`. |
| `LOG_LEVEL` | `INFO` | `CRITICAL`, `ERROR`, `WARNING`, `INFO`, or `DEBUG`. |

## Supported inputs and limits

- **Images:** single-frame JPEG, PNG, or WebP. File type is identified from the file signature/content. EXIF orientation is applied before detection, and transparency is flattened onto white so boxes match what users see.
- **PDFs:** every page is rendered and checked. Password-protected PDFs are rejected because their content cannot be inspected. Encrypted-with-owner-password-only PDFs that open without a password are supported.
- **Videos:** MP4, MOV, WebM, and MKV containers with a video stream. FFmpeg extracts up to `MAX_VIDEO_FRAMES` frames across the full duration, scales them within `VIDEO_FRAME_MAX_DIMENSION`, and NudeNet checks each frame. Audio is ignored. Corrupt, over-duration, or audio-only MP4s are rejected. Video input goes to a temporary directory and is deleted after the request.
- **Animated images** are rejected (`415`) instead of checking only the first frame, because later frames could otherwise hide content. Convert them to video and upload the video instead.
- **No storage:** uploads remain in memory, the multipart spool, or a temporary directory cleaned up after the request. Application logs contain request ID, decision, kind/format, page/frame count, duration, byte count, finding count, and timing — not filenames, file bytes, or tokens.

## Testing

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

The suite covers auth, error handling, upload limits, all three image formats, EXIF orientation, transparency, content sniffing, animated-image rejection, PDF limits/encryption/rendering, video formats, sampling/duration limits, frame scaling, timestamps, threshold boundaries, score rounding, sorting/capping, and a real-model smoke test on benign synthetic images, PDF, and video.

## Production notes and limitations

- **This is a screening aid, not a guarantee.** NudeNet is a 320×320 detector. Very small, occluded, dark, heavily compressed, illustrated, or unusual explicit content can be missed; false positives can happen with swimwear, skin-toned regions, statues, or illustrations. Calibrate both thresholds on a labeled sample of your own uploads before rollout.
- **Keep humans in the loop.** Use `review` for human moderation and keep an appeal/report path for `allow` results.
- **PDF pages are analyzed as a whole.** A very small explicit image on an otherwise dense page may be missed after page rasterization. Raise `PDF_RENDER_DPI`/`MAX_PAGE_DIMENSION` within memory limits if PDFs are important in your flows.
- **Video checks are sampled frames, not every frame.** Brief nudity between sampled frames can be missed, and audio is not checked. The Render Free setting samples 12 frames across up to 30 seconds; raise `MAX_VIDEO_FRAMES`/`VIDEO_SAMPLE_FPS` or use scene-change sampling on a larger paid instance for stronger coverage. FFmpeg runs as a subprocess and is bundled by `imageio-ffmpeg`.
- **Protect the token and transport.** Terminate TLS at a reverse proxy or load balancer, keep `.env` out of version control, and rotate the token by redeploying. This service has no per-client identities, rate limiting, or quotas; add those at the API gateway, along with a request-body limit slightly above `MAX_UPLOAD_BYTES` (for example `client_max_body_size 24m` in nginx). The app-level size limit is enforced after multipart parsing.
- **Capacity planning.** Run one Uvicorn worker per Render instance and scale instances if needed. Each worker loads its own model and limits concurrent heavy work with `MAX_CONCURRENT_INFERENCES`. Measured memory locally is about 113 MB idle after warm-up and about 205 MB peak for an 8 MP image, before FFmpeg subprocess memory; a 1 GB AWS instance is workable for low-traffic use with the tuned limits and concurrency 1, while 2 GB is safer for production. A Render Free instance has only 0.1 CPU / 512 MB, so requests are noticeably slower than local CPU and the service sleeps after 15 minutes idle. Use a paid instance for production traffic and set gateway timeouts generously for multi-page PDFs and videos.
- **Fail closed.** Only publish on `data.decision == "allow"` / `status == 1`. Keep the upload pending on `review`, timeouts, or `5xx` errors rather than treating them as approved.

## Project layout

```text
app/
  api.py          FastAPI app factory, request ID middleware, routes
  auth.py         Static bearer/X-API-Key token check
  config.py       Environment settings and validation
  detection.py    NudeNet wrapper, explicit-class-to-reason map, box normalization
  errors.py       Uniform JSON error handlers
  media.py        Image decoding, PDF rendering, video frame extraction, limits
  moderation.py   Threshold policy and result aggregation
  schemas.py      Pydantic response/error models
  main.py         ASGI entry point (uvicorn app.main:app)
tests/            Pytest suite and test fixtures
render.yaml       Native Render web service definition (no Docker)
.python-version   Pins Python 3.12.8
requirements.txt
```

## Licenses

Runtime dependencies are chosen to be friendly to commercial use: NudeNet is MIT (the 320n ONNX model is bundled in the wheel), pypdfium2 is BSD-3-Clause/Apache-2.0 with PDFium under BSD, Pillow is HPND, FastAPI/Uvicorn are MIT/BSD, and the `imageio-ffmpeg` wrapper is BSD-2-Clause. Note that the FFmpeg binary bundled by `imageio-ffmpeg` reports GPL v3 (`ffmpeg -L`); running it server-side as a separate subprocess is generally distinct from distributing it, but review your own distribution/compliance needs and use a system LGPL FFmpeg build if required. Review the dependency licenses and the NudeNet model card yourself before relying on them in production; this is not legal advice.
