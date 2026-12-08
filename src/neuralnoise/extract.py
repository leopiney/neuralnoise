"""Extract the content of files, web pages and YouTube videos as Markdown.

The call path is async end to end: web pages use Firecrawl's async client, and the
blocking PDF and YouTube libraries run in a worker thread. :func:`extract_content`
is the one sync entry point.
"""

import asyncio
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qs, urldefrag, urljoin, urlparse

from firecrawl import AsyncFirecrawl, FirecrawlError
from firecrawl.types import SearchResultWeb
from youtube_transcript_api import YouTubeTranscriptApi

from neuralnoise.images import decode_data_url, is_figure, replace_media

logger = logging.getLogger(__name__)

YOUTUBE_PATH_PREFIXES = ("/shorts/", "/embed/", "/live/")
# A Markdown link [text](url). Its text can hold an image; an image is not a link.
MARKDOWN_LINK = re.compile(r"(?<!!)\[((?:!\[[^\]]*\]\([^)]*\)|[^\]])*)\]\([^)]*\)")
# The alt text of the Markdown image a video of a web page becomes.
VIDEO_LABEL = "video"

Source = str | Path


class _VideoFinder(HTMLParser):
    """Collects the URL of each <video> of a page: its ``src``, or the ``src`` of its
    first <source>."""

    def __init__(self) -> None:
        super().__init__()
        self.urls: list[str] = []
        self._in_video = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "video":
            self._in_video = True
        elif tag != "source" or not self._in_video:
            return
        if src := dict(attrs).get("src"):
            self.urls.append(src)
            self._in_video = False

    def handle_endtag(self, tag: str) -> None:
        if tag == "video":
            self._in_video = False


def video_urls(html: str, page_url: str) -> list[str]:
    """Return the URL of each video of the page, in order and without repeats."""
    finder = _VideoFinder()
    finder.feed(html)
    urls = (urldefrag(urljoin(page_url, src)).url for src in finder.urls)
    return list(dict.fromkeys(urls))


async def load_web_page(url: str) -> str:
    """Read the main content of ``url`` with Firecrawl, which renders JavaScript and
    gets past bot checks. FIRECRAWL_API_KEY raises the free tier's limits.

    The images of the page stay as Markdown images. Firecrawl's Markdown has no videos,
    so the videos of the page are added at the end, as Markdown images with the alt
    text ``VIDEO_LABEL``. The MediaDescriberAgent replaces both with what they show,
    and :func:`neuralnoise.media.strip_media` removes them."""
    try:
        page = await AsyncFirecrawl().scrape(
            url, formats=["markdown", "html"], only_main_content=True
        )
    except FirecrawlError as error:
        raise ValueError(f"Could not read {url}: {error}") from error
    content: str | None = page.markdown
    if not content:
        raise ValueError(f"Could not read {url}: the page has no content")
    # Link targets are noise for the agents and often half the text.
    content = MARKDOWN_LINK.sub(r"\1", content)
    videos = video_urls(page.html or "", url)
    return content + "".join(f"\n\n![{VIDEO_LABEL}]({video})" for video in videos)


@dataclass(frozen=True)
class WebResult:
    url: str
    title: str
    description: str


async def search_web(query: str, limit: int = 5) -> list[WebResult]:
    """Search the web with Firecrawl and return the top ``limit`` results."""
    try:
        results = await AsyncFirecrawl().search(query, limit=limit)
    except FirecrawlError as error:
        raise ValueError(f"Could not search the web for {query!r}: {error}") from error
    return [
        WebResult(result.url, result.title or "", result.description or "")
        for result in results.web or []
        if isinstance(result, SearchResultWeb)
    ]


def _keep_figure(reference: re.Match[str]) -> str:
    url = reference[2]
    return f"![{reference[1]}]({url})" if is_figure(decode_data_url(url)) else ""


def load_pdf(path: Path) -> str:
    """Read the text of a PDF, with its figures (images and drawn charts) as Markdown
    images that embed them in ``data:`` URLs, for the MediaDescriberAgent. Embedded,
    they need no temporary files and no network. Figures smaller than
    :data:`neuralnoise.images.MIN_SIDE` are dropped."""
    # Imported here: it takes half a second to import.
    import pymupdf4llm

    # The layout model is about 20 times slower and adds nothing for text PDFs.
    pymupdf4llm.use_layout(False)
    content = str(pymupdf4llm.to_markdown(str(path), embed_images=True))
    return replace_media(content, _keep_figure)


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


async def load_document(source: Source) -> str:
    path = Path(source)
    if path.is_file():
        if path.suffix.lower() == ".pdf":
            return await asyncio.to_thread(load_pdf, path)
        return await asyncio.to_thread(path.read_text, encoding="utf-8")

    if isinstance(source, str) and source.startswith(("http://", "https://")):
        if video_id := youtube_video_id(source):
            return await asyncio.to_thread(load_youtube_transcript, video_id)
        return await load_web_page(source)

    raise ValueError(f"Invalid input: {source}")


async def extract_source(source: Source) -> str:
    """Extract the content of one source, wrapped in document markers."""
    logger.info("Extracting content from %s", source)
    content = await load_document(source)
    return f"# Document START: {source}\n\n{content.strip()}\n\n# Document END: {source}\n\n"


async def aextract_content(extract_from: Source | Sequence[Source]) -> str:
    """Extract the content of one or more sources concurrently, each wrapped in
    document markers."""
    sources = [extract_from] if isinstance(extract_from, str | Path) else extract_from
    contents = await asyncio.gather(*(extract_source(s) for s in sources))
    return "\n\n".join(contents)


def extract_content(extract_from: Source | Sequence[Source]) -> str:
    """Sync entry point for :func:`aextract_content` (for the CLI and scripts)."""
    return asyncio.run(aextract_content(extract_from))
