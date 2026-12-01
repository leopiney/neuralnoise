"""Extract the content of files, web pages and YouTube videos as Markdown."""

import asyncio
import logging
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import trafilatura
from youtube_transcript_api import YouTubeTranscriptApi

logger = logging.getLogger(__name__)

YOUTUBE_PATH_PREFIXES = ("/shorts/", "/embed/", "/live/")

Source = str | Path


def load_pdf(path: Path) -> str:
    # Imported here: it takes half a second to import.
    import pymupdf4llm

    # The layout model is about 20 times slower and adds nothing for text PDFs.
    pymupdf4llm.use_layout(False)
    return str(pymupdf4llm.to_markdown(str(path)))


def load_web_page(url: str) -> str:
    """Download ``url`` and extract its main content (no menus, ads or footers)."""
    html = trafilatura.fetch_url(url)
    content = (
        trafilatura.extract(html, output_format="markdown", include_comments=False)
        if html
        else None
    )
    if not content:
        raise ValueError(f"Could not read the content of {url}")
    return content


def youtube_video_id(url: str) -> str | None:
    """Return the video id of a YouTube video URL, or None for any other URL."""
    parsed = urlparse(url)
    host = parsed.netloc.removeprefix("www.").removeprefix("m.")
    if host == "youtu.be":
        return parsed.path.strip("/").split("/")[0] or None
    if host != "youtube.com":
        return None
    if parsed.path == "/watch":
        return parse_qs(parsed.query).get("v", [None])[0]
    for prefix in YOUTUBE_PATH_PREFIXES:
        if parsed.path.startswith(prefix):
            return parsed.path.removeprefix(prefix).split("/")[0] or None
    return None


def load_youtube_transcript(video_id: str) -> str:
    transcript = YouTubeTranscriptApi().fetch(video_id)
    return " ".join(snippet.text for snippet in transcript)


def load_document(source: Source) -> str:
    path = Path(source)
    if path.is_file():
        if path.suffix.lower() == ".pdf":
            return load_pdf(path)
        return path.read_text(encoding="utf-8")

    if isinstance(source, str) and source.startswith(("http://", "https://")):
        if video_id := youtube_video_id(source):
            return load_youtube_transcript(video_id)
        return load_web_page(source)

    raise ValueError(f"Invalid input: {source}")


async def _extract_single_source(source: Source) -> str:
    logger.info("Extracting content from %s", source)
    content = await asyncio.to_thread(load_document, source)
    return f"# Document START: {source}\n\n{content.strip()}\n\n# Document END: {source}\n\n"


async def aextract_content(extract_from: Source | Sequence[Source]) -> str:
    """Extract the content of one or more sources, each wrapped in document markers."""
    sources = [extract_from] if isinstance(extract_from, str | Path) else extract_from
    contents = await asyncio.gather(*(_extract_single_source(s) for s in sources))
    return "\n\n".join(contents)


def extract_content(extract_from: Source | Sequence[Source]) -> str:
    """Sync version of :func:`aextract_content`."""
    return asyncio.run(aextract_content(extract_from))
