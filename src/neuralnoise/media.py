"""Find and fetch the images and videos that Markdown content references.

A web page keeps its images as Markdown images, and gets its videos as Markdown images
at its end (see :func:`neuralnoise.extract.load_web_page`). The figures of a PDF are
Markdown images too, with the image itself in a ``data:`` URL (see
:func:`neuralnoise.extract.load_pdf`). :func:`fetch_media` downloads or decodes one and
turns it into JPEG frames a vision model can read: one frame for an image, a few for an
animation or a video. :func:`strip_media` drops the references.
"""

import asyncio
import io
import logging
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import httpx
from PIL import Image

from neuralnoise.images import MIN_SIDE, decode_data_url, replace_media

logger = logging.getLogger(__name__)

MAX_SIDE = 2048
MAX_VIDEO_SIDE = 1280
MAX_FRAMES = 6
MAX_BYTES = 50 * 1024 * 1024
VIDEO_SUFFIXES = (".mp4", ".m4v", ".mov", ".webm")
DOWNLOAD_TIMEOUT = 60
FFMPEG_TIMEOUT = 120
# Some image hosts refuse a client that does not look like a browser.
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; neuralnoise)"}


def strip_media(content: str) -> str:
    """Remove the image and video references of ``content``."""
    return replace_media(content, lambda _: "")


def is_embedded(url: str) -> bool:
    """Whether ``url`` is a ``data:`` URL: the image itself, not where to get it."""
    return url.startswith("data:")


def strip_embedded_media(content: str) -> str:
    """Remove the images ``content`` embeds as ``data:`` URLs: unread, they are only
    base64 for the agents."""
    return replace_media(content, lambda m: "" if is_embedded(m[2]) else m[0])


def media_name(url: str) -> str:
    """``url`` as the logs show it: a ``data:`` URL can be megabytes long."""
    return "an embedded image" if is_embedded(url) else url


async def download(url: str) -> tuple[bytes, str]:
    """Return the body and the content type of ``url``. The body is empty if the URL
    cannot be read or is larger than ``MAX_BYTES``."""
    body = bytearray()
    try:
        async with (
            httpx.AsyncClient(
                headers=HEADERS, follow_redirects=True, timeout=DOWNLOAD_TIMEOUT
            ) as client,
            client.stream("GET", url) as response,
        ):
            response.raise_for_status()
            async for chunk in response.aiter_bytes():
                body += chunk
                if len(body) > MAX_BYTES:
                    logger.warning("Skipped %s: larger than %d bytes", url, MAX_BYTES)
                    return b"", ""
            return bytes(body), response.headers.get("content-type", "")
    except (httpx.HTTPError, httpx.InvalidURL) as error:
        logger.warning("Skipped %s: %r", url, error)
        return b"", ""


def _jpeg(image: Image.Image) -> bytes:
    frame = image.convert("RGBA")
    frame.thumbnail((MAX_SIDE, MAX_SIDE))
    # On white: the transparent background of a chart would turn black in a JPEG.
    page = Image.new("RGBA", frame.size, "white")
    page.alpha_composite(frame)
    buffer = io.BytesIO()
    page.convert("RGB").save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


def image_frames(data: bytes) -> list[bytes]:
    """Return the image as one JPEG, or an animation as up to ``MAX_FRAMES`` JPEGs
    spread over it. Nothing for an image smaller than ``MIN_SIDE`` or one Pillow
    cannot read (an SVG, for one)."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            if min(image.size) < MIN_SIDE:
                return []
            last = getattr(image, "n_frames", 1) - 1
            indexes = {round(n * last / (MAX_FRAMES - 1)) for n in range(MAX_FRAMES)}
            frames = []
            for index in sorted(indexes):
                image.seek(index)
                frames.append(_jpeg(image))
            return frames
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        logger.warning("Skipped an image that cannot be read: %r", error)
        return []


def _run(*command: str) -> str:
    """Run an FFmpeg command and return what it prints."""
    done = subprocess.run(
        command, capture_output=True, text=True, check=True, timeout=FFMPEG_TIMEOUT
    )
    return done.stdout


def video_frames(data: bytes) -> list[bytes]:
    """Return up to ``MAX_FRAMES`` JPEG frames spread over the video, read with
    FFmpeg. Nothing for a video FFmpeg cannot read."""
    with tempfile.TemporaryDirectory() as folder:
        video = str(Path(folder, "video"))
        Path(video).write_bytes(data)
        try:
            seconds = _run(
                *("ffprobe", "-v", "error", "-show_entries", "format=duration"),
                *("-of", "csv=p=0", video),
            )
            rate = MAX_FRAMES / float(seconds)
            _run(
                *("ffmpeg", "-v", "error", "-i", video),
                *("-vf", f"fps={rate},scale=min({MAX_VIDEO_SIDE}\\,iw):-2"),
                *("-frames:v", str(MAX_FRAMES), "-q:v", "3"),
                str(Path(folder, "frame-%02d.jpg")),
            )
        except (
            OSError,
            subprocess.SubprocessError,
            ValueError,
            ZeroDivisionError,
        ) as error:
            logger.warning("Skipped a video that cannot be read: %r", error)
            return []
        return [path.read_bytes() for path in sorted(Path(folder).glob("frame-*.jpg"))]


async def fetch_media(url: str) -> list[bytes]:
    """Download the image or video at ``url`` and return it as JPEG frames: one for an
    image, several for an animation or a video, none if it is not worth describing or
    cannot be read. An image in a ``data:`` URL is read as is, without the network."""
    if is_embedded(url):
        return await asyncio.to_thread(image_frames, decode_data_url(url))
    # Only web and data URLs: a local path here would send a file from disk to the model.
    if not url.startswith(("http://", "https://")):
        return []
    body, content_type = await download(url)
    if not body:
        return []
    is_video = content_type.startswith("video/") or urlparse(url).path.lower().endswith(
        VIDEO_SUFFIXES
    )
    return await asyncio.to_thread(video_frames if is_video else image_frames, body)
