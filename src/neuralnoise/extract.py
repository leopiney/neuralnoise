"""Extract the text of files, web pages and YouTube videos."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, urlparse

import pymupdf
import requests
from bs4 import BeautifulSoup
from youtube_transcript_api import YouTubeTranscriptApi

if TYPE_CHECKING:
    from crawl4ai.models import CrawlResultContainer

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT_SECONDS = 30
YOUTUBE_PATH_PREFIXES = ("/shorts/", "/embed/", "/live/")

Source = str | Path


@dataclass(frozen=True)
class Document:
    content: str
    title: str | None = None


def load_text(path: Path) -> Document:
    return Document(path.read_text(encoding="utf-8"))


def load_pdf(path: Path) -> Document:
    with pymupdf.open(path) as pdf:
        text = "\n".join(str(page.get_text()) for page in pdf)
        title = (pdf.metadata or {}).get("title") or None
    return Document(text, title)


def parse_html(html: str) -> Document:
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.string if soup.title else None
    return Document(soup.get_text(), title.strip() if title else None)


def download_web_page(url: str) -> Document:
    response = requests.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()
    return parse_html(response.text)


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


def load_youtube_transcript(video_id: str) -> Document:
    transcript = YouTubeTranscriptApi().fetch(video_id)
    return Document(" ".join(snippet.text for snippet in transcript))


async def crawl(url: str, css_selector: str | None) -> CrawlResultContainer:
    from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig

    async with AsyncWebCrawler(config=BrowserConfig(verbose=False)) as crawler:
        return await crawler.arun(
            url, config=CrawlerRunConfig(css_selector=css_selector)
        )


async def load_web_page(url: str, css_selector: str | None = "article") -> Document:
    """Read a web page with Crawl4AI, falling back to a plain download.

    The page is read inside ``css_selector`` first, then as a whole when the
    selector matches nothing.
    """
    result = await crawl(url, css_selector)
    if not result.markdown and css_selector is not None:
        result = await crawl(url, None)

    if not result.success or not result.markdown:
        logger.warning(
            "Crawl4AI could not read %s (%s). Downloading it without a browser.",
            url,
            result.error_message,
        )
        return await asyncio.to_thread(download_web_page, url)

    return Document(str(result.markdown), (result.metadata or {}).get("title"))


async def load_document(source: Source) -> Document:
    path = Path(source)
    if path.is_file():
        loader = load_pdf if path.suffix.lower() == ".pdf" else load_text
        return await asyncio.to_thread(loader, path)

    if isinstance(source, str) and source.startswith(("http://", "https://")):
        if video_id := youtube_video_id(source):
            return await asyncio.to_thread(load_youtube_transcript, video_id)
        return await load_web_page(source)

    raise ValueError(f"Invalid input: {source}")


async def _extract_single_source(source: Source) -> str:
    logger.info("Extracting content from %s", source)
    document = await load_document(source)
    title = f"\n\n# {document.title}\n\n" if document.title else ""
    return (
        f"# Document START: {source}\n\n{title}{document.content.strip()}"
        f"\n\n# Document END: {source}\n\n"
    )


def _as_list(
    extract_from: Source | list[str] | list[Path] | list[Source],
) -> list[Source]:
    return list(extract_from) if isinstance(extract_from, list) else [extract_from]


async def aextract_content(
    extract_from: Source | list[str] | list[Path] | list[Source],
) -> str:
    """Extract the content of one or more sources, each wrapped in document markers."""
    sources = _as_list(extract_from)
    contents = await asyncio.gather(*(_extract_single_source(s) for s in sources))
    return "\n\n".join(contents)


def extract_content(
    extract_from: Source | list[str] | list[Path] | list[Source],
) -> str:
    """Sync version of :func:`aextract_content`."""
    return asyncio.run(aextract_content(extract_from))
