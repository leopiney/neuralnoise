import asyncio
import base64
import io
import subprocess
from functools import partial
from pathlib import Path

import httpx
import pytest
from PIL import Image

from neuralnoise import media
from neuralnoise.media import (
    MAX_FRAMES,
    MAX_SIDE,
    fetch_media,
    image_frames,
    media_name,
    strip_embedded_media,
    strip_media,
    video_frames,
)


def encoded(image: Image.Image, format: str = "PNG", **options: object) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format, **options)
    return buffer.getvalue()


def decoded(frame: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(frame))
    assert image.format == "JPEG"
    return image


def fake_web(
    monkeypatch: pytest.MonkeyPatch, responses: dict[str, httpx.Response]
) -> list[str]:
    """Answer downloads from ``responses`` by URL (404 otherwise); return the URLs
    requested."""
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        return responses.get(str(request.url), httpx.Response(404))

    client = partial(httpx.AsyncClient, transport=httpx.MockTransport(handler))
    monkeypatch.setattr(httpx, "AsyncClient", client)
    return requested


def test_strip_media_removes_images_and_the_gaps_they_leave() -> None:
    content = 'Before.\n\n![a chart](https://x/chart.png "Title")\n\nAfter ![](https://x/i.png)it.'
    assert strip_media(content) == "Before.\n\nAfter it."


def test_strip_embedded_media_keeps_web_images() -> None:
    content = "A ![](data:image/png;base64,AAAA) B ![c](https://x/c.png)"
    assert strip_embedded_media(content) == "A  B ![c](https://x/c.png)"


def test_media_name_hides_data_urls() -> None:
    assert media_name("data:image/png;base64,AAAA") == "an embedded image"
    assert media_name("https://x/c.png") == "https://x/c.png"


def test_image_becomes_one_jpeg_on_a_white_background() -> None:
    transparent = Image.new("RGBA", (300, 200), (0, 0, 0, 0))

    (frame,) = image_frames(encoded(transparent))

    image = decoded(frame)
    assert image.size == (300, 200)
    assert image.getpixel((150, 100)) == (255, 255, 255)


def test_large_image_is_scaled_down() -> None:
    (frame,) = image_frames(encoded(Image.new("RGB", (MAX_SIDE * 2, MAX_SIDE))))
    assert decoded(frame).size == (MAX_SIDE, MAX_SIDE // 2)


@pytest.mark.parametrize(
    "data",
    [
        encoded(Image.new("RGB", (728, 90))),
        encoded(Image.new("RGB", (32, 32))),
        b"<svg xmlns='http://www.w3.org/2000/svg'/>",
    ],
    ids=["banner", "icon", "not readable"],
)
def test_small_and_unreadable_images_give_no_frames(data: bytes) -> None:
    assert image_frames(data) == []


@pytest.mark.parametrize(("count", "expected"), [(3, 3), (20, MAX_FRAMES)])
def test_animation_becomes_frames_spread_over_it(count: int, expected: int) -> None:
    shades = [Image.new("L", (200, 200), n * 10) for n in range(count)]
    animation = encoded(shades[0], "GIF", save_all=True, append_images=shades[1:])

    frames = image_frames(animation)

    assert len(frames) == expected
    shade = [decoded(frame).convert("L").tobytes()[0] for frame in frames]
    assert shade[0] < shade[-1]


def test_video_becomes_frames(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    source = "testsrc=d=3:s=320x240:r=10"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", source, str(video)], check=True
    )

    frames = video_frames(video.read_bytes())

    assert 1 < len(frames) <= MAX_FRAMES
    assert {decoded(frame).size for frame in frames} == {(320, 240)}


def test_unreadable_video_gives_no_frames() -> None:
    assert video_frames(b"not a video") == []


def test_fetch_media_downloads_an_image(monkeypatch: pytest.MonkeyPatch) -> None:
    chart = encoded(Image.new("RGB", (400, 300)))
    fake_web(monkeypatch, {"https://x/chart.png": httpx.Response(200, content=chart)})

    (frame,) = asyncio.run(fetch_media("https://x/chart.png"))

    assert decoded(frame).size == (400, 300)


def test_fetch_media_decodes_a_data_url_without_the_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested = fake_web(monkeypatch, {})
    chart = base64.b64encode(encoded(Image.new("RGB", (400, 300)))).decode()

    (frame,) = asyncio.run(fetch_media(f"data:image/png;base64,{chart}\n"))

    assert decoded(frame).size == (400, 300)
    assert requested == []


@pytest.mark.parametrize(
    ("url", "content_type"),
    [("https://x/demo.mp4", ""), ("https://x/media/123", "video/webm")],
)
def test_fetch_media_reads_a_video_with_ffmpeg(
    monkeypatch: pytest.MonkeyPatch, url: str, content_type: str
) -> None:
    response = httpx.Response(
        200, content=b"video", headers={"content-type": content_type}
    )
    fake_web(monkeypatch, {url: response})
    monkeypatch.setattr(media, "video_frames", lambda data: [data, data])

    assert asyncio.run(fetch_media(url)) == [b"video", b"video"]


def test_fetch_media_skips_what_it_cannot_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    large = httpx.Response(200, content=b"x" * 100)
    requested = fake_web(monkeypatch, {"https://x/large.png": large})
    monkeypatch.setattr(media, "MAX_BYTES", 10)

    assert asyncio.run(fetch_media("https://x/missing.png")) == []
    assert asyncio.run(fetch_media("https://x/large.png")) == []
    assert requested == ["https://x/missing.png", "https://x/large.png"]


@pytest.mark.parametrize("url", ["/etc/passwd", "file:///etc/passwd", "data:,x", ""])
def test_fetch_media_only_reads_web_urls(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    requested = fake_web(monkeypatch, {})
    assert asyncio.run(fetch_media(url)) == []
    assert requested == []
