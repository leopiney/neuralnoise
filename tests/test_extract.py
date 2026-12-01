import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import crawl4ai
import pymupdf
import pytest
import requests
from playwright.async_api import Error as BrowserError
from youtube_transcript_api import YouTubeTranscriptApi

from neuralnoise import extract
from neuralnoise.extract import (
    Document,
    aextract_content,
    extract_content,
    load_document,
    parse_html,
    youtube_video_id,
)

HTML = (
    "<html><head><title> Page Title </title></head><body><p>Body text</p></body></html>"
)


def crawl_result(markdown: str | None, success: bool = True) -> Any:
    return SimpleNamespace(
        markdown=markdown,
        success=success,
        metadata={"title": "Crawled"},
        error_message="" if success else "blocked",
    )


def test_text_file(tmp_path: Path) -> None:
    path = tmp_path / "notes.md"
    path.write_text("hello")
    assert asyncio.run(load_document(path)) == Document("hello")
    assert asyncio.run(load_document(str(path))) == Document("hello")


def test_pdf_file(tmp_path: Path) -> None:
    path = tmp_path / "paper.PDF"
    pdf = pymupdf.open()
    pdf.new_page().insert_text((72, 72), "Hello PDF")
    pdf.new_page().insert_text((72, 72), "Second page")
    pdf.set_metadata({"title": "My Paper"})
    pdf.save(path)

    document = asyncio.run(load_document(path))

    assert document.title == "My Paper"
    assert "Hello PDF" in document.content
    assert "Second page" in document.content


def test_parse_html() -> None:
    document = parse_html(HTML)
    assert document.title == "Page Title"
    assert "Body text" in document.content
    assert parse_html("<p>No title</p>").title is None


@pytest.mark.parametrize(
    ("url", "video_id"),
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=1", "dQw4w9WgXcQ"),
        ("https://m.youtube.com/watch?v=abc", "abc"),
        ("https://youtu.be/abc?si=x", "abc"),
        ("https://www.youtube.com/shorts/abc", "abc"),
        ("https://www.youtube.com/embed/abc/", "abc"),
        ("https://www.youtube.com/@channel", None),
        ("https://www.youtube.com/watch", None),
        ("https://example.com/watch?v=abc", None),
    ],
)
def test_youtube_video_id(url: str, video_id: str | None) -> None:
    assert youtube_video_id(url) == video_id


def test_youtube_url_reads_the_transcript(monkeypatch: pytest.MonkeyPatch) -> None:
    fetched: list[str] = []

    def fake_fetch(self: Any, video_id: str) -> list[Any]:
        fetched.append(video_id)
        return [
            SimpleNamespace(text="Never gonna"),
            SimpleNamespace(text="give you up"),
        ]

    monkeypatch.setattr(YouTubeTranscriptApi, "fetch", fake_fetch)
    document = asyncio.run(load_document("https://youtu.be/dQw4w9WgXcQ"))
    assert document == Document("Never gonna give you up")
    assert fetched == ["dQw4w9WgXcQ"]


def test_crawl_retries_without_the_selector(monkeypatch: pytest.MonkeyPatch) -> None:
    selectors: list[str | None] = []

    class FakeCrawler:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *_exc: object) -> None:
            pass

        async def arun(self, url: str, config: Any) -> Any:
            selectors.append(config.css_selector)
            return crawl_result(None if config.css_selector else "# Markdown")

    monkeypatch.setattr(crawl4ai, "AsyncWebCrawler", FakeCrawler)
    result = asyncio.run(extract.crawl("https://example.com/post"))

    assert selectors == ["article", None]
    assert result.markdown == "# Markdown"


def test_web_page_uses_crawl4ai(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_crawl(url: str) -> Any:
        return crawl_result("# Markdown")

    monkeypatch.setattr(extract, "crawl", fake_crawl)
    document = asyncio.run(load_document("https://example.com/post"))
    assert document == Document("# Markdown", "Crawled")


async def unsuccessful_crawl(url: str) -> Any:
    return crawl_result(None, success=False)


async def browser_not_installed(url: str) -> Any:
    raise BrowserError("Executable doesn't exist")


@pytest.mark.parametrize("failing_crawl", [unsuccessful_crawl, browser_not_installed])
def test_web_page_falls_back_to_a_plain_download(
    monkeypatch: pytest.MonkeyPatch, failing_crawl: Any
) -> None:
    def fake_get(url: str, timeout: int) -> Any:
        return SimpleNamespace(text=HTML, raise_for_status=lambda: None)

    monkeypatch.setattr(extract, "crawl", failing_crawl)
    monkeypatch.setattr(requests, "get", fake_get)
    document = asyncio.run(load_document("https://example.com/post"))

    assert document.title == "Page Title"
    assert "Body text" in document.content


@pytest.mark.parametrize("source", ["not-a-file-or-url", Path("/no/such/file.txt")])
def test_invalid_source_raises(source: str | Path) -> None:
    with pytest.raises(ValueError, match="Invalid input"):
        asyncio.run(load_document(source))


def test_extract_content_wraps_each_source(tmp_path: Path) -> None:
    first, second = tmp_path / "a.txt", tmp_path / "b.txt"
    first.write_text("  first body  ")
    second.write_text("second body")

    content = extract_content([str(first), str(second)])

    assert content.index(f"# Document START: {first}") < content.index(
        f"# Document START: {second}"
    )
    assert f"first body\n\n# Document END: {first}" in content
    assert "second body" in content


def test_aextract_content_adds_the_title(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_load(source: str) -> Document:
        return Document("page body", "Page Title")

    monkeypatch.setattr(extract, "load_document", fake_load)
    content = asyncio.run(aextract_content("https://example.com/post"))
    assert content.startswith("# Document START: https://example.com/post")
    assert "# Page Title\n\npage body" in content
