import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from firecrawl import FirecrawlError
from firecrawl.types import Document, SearchResultWeb
from youtube_transcript_api import YouTubeTranscriptApi

from neuralnoise import extract
from neuralnoise.extract import (
    WebResult,
    aextract_content,
    extract_content,
    youtube_video_id,
)

FIXTURES = Path(__file__).parent / "fixtures"


def load_document(source: str | Path) -> str:
    return asyncio.run(extract.load_document(source))


def fake_firecrawl(
    monkeypatch: pytest.MonkeyPatch, method: str = "scrape", **behavior: Any
) -> AsyncMock:
    """Replace Firecrawl; ``behavior`` configures the AsyncMock of its ``method``."""
    client = MagicMock()
    mock = AsyncMock(**behavior)
    setattr(client.return_value, method, mock)
    monkeypatch.setattr(extract, "AsyncFirecrawl", client)
    return mock


def test_search_web_returns_web_results(monkeypatch: pytest.MonkeyPatch) -> None:
    results = SimpleNamespace(
        web=[
            SearchResultWeb(url="https://a.com", title="A", description="About A"),
            SearchResultWeb(url="https://b.com"),
            Document(markdown="a scraped page is not a search result"),
        ]
    )
    search = fake_firecrawl(monkeypatch, "search", return_value=results)

    assert asyncio.run(extract.search_web("rust", limit=3)) == [
        WebResult("https://a.com", "A", "About A"),
        WebResult("https://b.com", "", ""),
    ]
    search.assert_awaited_once_with("rust", limit=3)


def test_search_web_without_results(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_firecrawl(monkeypatch, "search", return_value=SimpleNamespace(web=None))
    assert asyncio.run(extract.search_web("rust")) == []


def test_failed_search_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_firecrawl(
        monkeypatch, "search", side_effect=FirecrawlError("rate limited", 429)
    )
    with pytest.raises(ValueError, match="Could not search the web for 'rust'"):
        asyncio.run(extract.search_web("rust"))


def test_text_file(tmp_path: Path) -> None:
    path = tmp_path / "notes.md"
    path.write_text("hello")
    assert load_document(path) == "hello"
    assert load_document(str(path)) == "hello"


def test_pdf_file_becomes_markdown() -> None:
    content = load_document(FIXTURES / "two_pages.pdf")

    assert "# Rust 2026" in content
    assert "borrow checker" in content
    assert "Second page body." in content


def test_web_page_is_read_with_firecrawl(monkeypatch: pytest.MonkeyPatch) -> None:
    page = SimpleNamespace(
        markdown="# Rust 2026\n\n![logo](https://x/logo.png)A new [borrow checker](https://x/bc)."
    )
    scrape = fake_firecrawl(monkeypatch, return_value=page)

    assert load_document("https://example.com/post") == (
        "# Rust 2026\n\nA new borrow checker."
    )
    scrape.assert_awaited_once_with(
        "https://example.com/post", formats=["markdown"], only_main_content=True
    )


@pytest.mark.parametrize(
    "scrape",
    [
        {"return_value": SimpleNamespace(markdown=None)},
        {"side_effect": FirecrawlError("blocked", 403)},
    ],
)
def test_unreadable_web_page_raises(
    monkeypatch: pytest.MonkeyPatch, scrape: dict[str, Any]
) -> None:
    fake_firecrawl(monkeypatch, **scrape)
    with pytest.raises(ValueError, match=r"Could not read https://example\.com/post"):
        load_document("https://example.com/post")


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
    assert load_document("https://youtu.be/dQw4w9WgXcQ") == "Never gonna give you up"
    assert fetched == ["dQw4w9WgXcQ"]


@pytest.mark.parametrize("source", ["not-a-file-or-url", Path("/no/such/file.txt")])
def test_invalid_source_raises(source: str | Path) -> None:
    with pytest.raises(ValueError, match="Invalid input"):
        load_document(source)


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


def test_aextract_content_accepts_a_single_source(tmp_path: Path) -> None:
    path = tmp_path / "a.txt"
    path.write_text("async body")
    content = asyncio.run(aextract_content(path))
    assert content.startswith(f"# Document START: {path}")
    assert "async body" in content
