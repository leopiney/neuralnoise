import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Self

import pytest
from ag2.config import ModelConfig, ModelProvider
from ag2.context import ConversationContext
from ag2.events import BaseEvent, BinaryInput, ModelMessage, ModelResponse, TextInput

from neuralnoise import images, media
from neuralnoise.extract import extract_content
from neuralnoise.studio.agents import media_describer_agent
from neuralnoise.studio.agents.media_describer_agent import MARKER, MediaDescriber

# What each URL downloads as: its JPEG frames.
MEDIA = {
    "https://x/chart.png": [b"chart"],
    "https://x/ad.png": [b"ad"],
    "https://x/demo.mp4": [b"frame 1", b"frame 2", b"frame 3"],
    "https://y/photo.jpg": [b"photo"],
}


class VisionModel(ModelConfig):
    """A model that answers each request by the first image in it. The requests run
    at the same time, so their order is not fixed."""

    def __init__(self, answers: dict[bytes, str]) -> None:
        self.answers = answers
        self.requests: dict[bytes, list[Any]] = {}

    @property
    def provider(self) -> ModelProvider:
        return ModelProvider.OPENAI

    @property
    def model(self) -> str:
        return "vision"

    def copy(self) -> Self:
        return self

    def create(self) -> Self:
        return self

    async def __call__(
        self, messages: Sequence[BaseEvent], context: ConversationContext, **_: Any
    ) -> ModelResponse:
        parts = list(getattr(messages[-1], "parts", []))
        image = parts[1].data
        self.requests[image] = parts
        message = ModelMessage(self.answers[image])
        await context.send(message)
        return ModelResponse(message)


@pytest.fixture(autouse=True)
def fetched(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace the downloads; return the URLs fetched."""
    urls: list[str] = []

    async def fetch_media(url: str) -> list[bytes]:
        urls.append(url)
        return MEDIA.get(url, [])

    monkeypatch.setattr(media_describer_agent, "fetch_media", fetch_media)
    return urls


def describe(
    content: str, answers: dict[bytes, str], **options: Any
) -> tuple[str, dict[bytes, list[Any]]]:
    """Describe the media of ``content`` with a model that gives ``answers``, by
    image; return the new content and the parts of the request about each image."""
    model = VisionModel(answers)
    describer = MediaDescriber("Describe.", model, **options)
    return asyncio.run(describer.describe(content)), model.requests


def test_images_become_figures_and_the_rest_is_removed() -> None:
    content = (
        "# Document START: https://x\n\n"
        "Intro.\n\n"
        "![Lag per model](https://x/chart.png)\n"
        "The caption.\n\n"
        "![icon](https://x/icon.png)\n\n"
        "![Subscribe](https://x/ad.png)\n\n"
        "Outro.\n\n"
        "# Document END: https://x\n\n"
    )

    described, requests = describe(
        content, {b"chart": "Kimi K3 is 95 days behind.", b"ad": "SKIP."}
    )

    assert described == (
        "# Document START: https://x\n\n"
        "Intro.\n\n"
        '<figure type="image">\nKimi K3 is 95 days behind.\n</figure>\n'
        "The caption.\n\n"
        "Outro.\n\n"
        "# Document END: https://x\n\n"
    )
    # The icon could not be read, so the model was not asked about it.
    assert len(requests) == 2


def test_request_has_the_image_and_the_text_around_it() -> None:
    content = (
        "Before ![a](https://x/ad.png). ![Lag per model](https://x/chart.png) After."
    )

    _, requests = describe(content, {b"ad": "SKIP", b"chart": "A chart."})

    text, image = requests[b"chart"]
    assert isinstance(text, TextInput)
    assert text.content.startswith("This image is at [IT IS HERE] in the document")
    assert 'Its alt text is "Lag per model".' in text.content
    assert f"<document>\nBefore . {MARKER} After.\n</document>" in text.content
    assert "answer only SKIP" in text.content
    assert isinstance(image, BinaryInput)
    assert (image.data, image.media_type) == (b"chart", "image/jpeg")


def test_video_is_described_from_its_frames() -> None:
    content = "The article.\n\n![video](https://x/demo.mp4)"

    described, requests = describe(content, {b"frame 1": "A robot walks."})

    assert (
        described == 'The article.\n\n<figure type="video">\nA robot walks.\n</figure>'
    )
    text, *frames = requests[b"frame 1"]
    assert text.content.startswith(
        "These are 3 frames, in order, of a video that is somewhere in the document"
    )
    assert "alt text" not in text.content
    assert "<document>\nThe article.\n\n\n</document>" in text.content
    assert [frame.data for frame in frames] == MEDIA["https://x/demo.mp4"]


def test_repeated_image_is_described_once(fetched: list[str]) -> None:
    content = "![a](https://x/chart.png) and again ![b](https://x/chart.png)."

    described, _ = describe(content, {b"chart": "A chart."})

    assert described == '<figure type="image">\nA chart.\n</figure> and again .'
    assert fetched == ["https://x/chart.png"]


def test_each_document_has_its_own_limit(fetched: list[str]) -> None:
    content = (
        "# Document START: https://x\n\n"
        "![a](https://x/chart.png) ![b](https://x/ad.png)\n\n"
        "# Document END: https://x\n\n\n\n"
        "# Document START: https://y\n\n"
        "![c](https://y/photo.jpg)\n\n"
        "# Document END: https://y\n\n"
    )

    described, requests = describe(
        content, {b"chart": "First.", b"photo": "Second."}, max_media=1
    )

    assert fetched == ["https://x/chart.png", "https://y/photo.jpg"]
    assert described.count("<figure") == 2
    assert "ad.png" not in described
    # Each request only has the text of its own document.
    assert "https://y" not in requests[b"chart"][0].content
    assert "https://x" not in requests[b"photo"][0].content


def test_content_without_media_is_left_alone() -> None:
    described, requests = describe("Just [text](https://x).", {})
    assert described == "Just [text](https://x)."
    assert requests == {}


def test_pdf_figure_is_described_without_the_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(media_describer_agent, "fetch_media", media.fetch_media)
    monkeypatch.setattr(media, "download", None)
    pdf = Path(__file__).parent / "fixtures" / "figure.pdf"
    content = extract_content(pdf)
    (reference,) = images.MARKDOWN_IMAGE.finditer(content)
    (frame,) = media.image_frames(images.decode_data_url(reference[2]))

    described, requests = describe(content, {frame: "Revenue rises each quarter."})

    assert '<figure type="image">\nRevenue rises each quarter.\n</figure>' in described
    assert "data:" not in described
    text = requests[frame][0].content
    assert "Figure 1: Revenue per quarter." in text
    assert "base64" not in text
