"""The MediaDescriberAgent looks at the images and videos of the sources and writes
what they show, so that the rest of the team, which only reads text, has it. It runs
on its own, before the team, like the ContentCuratorAgent: it turns the Markdown
images of the content into ``<figure>`` blocks."""

import asyncio
import logging
import re
from typing import Any

from ag2 import Agent
from ag2.config import ModelConfig
from ag2.events import ImageInput

from neuralnoise.extract import VIDEO_LABEL
from neuralnoise.images import MARKDOWN_IMAGE, replace_media
from neuralnoise.media import fetch_media, media_name, strip_media
from neuralnoise.studio.agents.state import MEDIA_DESCRIBER

logger = logging.getLogger(__name__)

# Images and videos described per document; the ones after them are dropped.
MAX_MEDIA = 10
# Characters of the document the agent reads before and after an image.
CONTEXT_CHARS = 8000
# Requests to the model at the same time.
CONCURRENCY = 4
# The agent's whole answer for an image that is not part of the content.
SKIP = "SKIP"
MARKER = "[IT IS HERE]"
# The start of each document of the content (see ``extract_source``).
DOCUMENT_START = re.compile(r"(?m)^(?=# Document START: )")


def _request(document: str, reference: re.Match[str], frames: int) -> str:
    """The question about one image or video: where it is in the document, and the
    text of the document around it."""
    alt = reference[1]
    if alt == VIDEO_LABEL:
        # A video's reference is at the end of the page, not where the video plays.
        place, alt = "somewhere in", ""
        text = strip_media(document)[: 2 * CONTEXT_CHARS]
    else:
        place = f"at {MARKER} in"
        before = strip_media(document[: reference.start()])[-CONTEXT_CHARS:]
        after = strip_media(document[reference.end() :])[:CONTEXT_CHARS]
        text = f"{before}{MARKER}{after}"
    subject = (
        "This image is"
        if frames == 1
        else f"These are {frames} frames, in order, of a video that is"
    )
    alt_text = f' Its alt text is "{alt}".' if alt else ""
    return (
        f"{subject} {place} the document below.{alt_text}\n"
        "Describe it for the team. If it is not part of the content of the document, "
        f"answer only {SKIP}.\n\n<document>\n{text}\n</document>"
    )


class MediaDescriber:
    def __init__(
        self, system_prompt: str, config: ModelConfig, max_media: int = MAX_MEDIA
    ) -> None:
        self.max_media = max_media
        self.agent: Agent[Any] = Agent(MEDIA_DESCRIBER, system_prompt, config=config)
        self._slots = asyncio.Semaphore(CONCURRENCY)

    async def _describe(self, document: str, reference: re.Match[str]) -> str:
        """Return the ``<figure>`` block of one image or video, or nothing if it
        cannot be read or is not part of the content."""
        url = reference[2]
        name = media_name(url)
        async with self._slots:
            frames = await fetch_media(url)
            if not frames:
                return ""
            logger.info("Describing %s", name)
            reply = await self.agent.ask(
                _request(document, reference, len(frames)),
                *(ImageInput(data=frame, media_type="image/jpeg") for frame in frames),
            )
        description = (reply.body or "").strip()
        if description.strip(".").upper() in ("", SKIP):
            logger.info("Left out %s: not part of the content", name)
            return ""
        kind = "image" if len(frames) == 1 else "video"
        return f'<figure type="{kind}">\n{description}\n</figure>'

    async def _describe_document(self, document: str) -> str:
        # The first reference to each URL: a page can show the same image twice.
        references = {
            m[2]: m for m in reversed(list(MARKDOWN_IMAGE.finditer(document)))
        }
        first = sorted(references.values(), key=re.Match.start)[: self.max_media]
        figures = await asyncio.gather(*(self._describe(document, m) for m in first))
        by_start = dict(zip((m.start() for m in first), figures, strict=True))
        return replace_media(document, lambda m: by_start.get(m.start(), ""))

    async def describe(self, content: str) -> str:
        """Replace each image and video that ``content`` references with a
        ``<figure>`` block that says what it shows, and remove the ones that are not
        part of the content: ads, logos, icons and the like."""
        documents = DOCUMENT_START.split(content)
        described = await asyncio.gather(
            *(self._describe_document(document) for document in documents)
        )
        return "".join(described)
