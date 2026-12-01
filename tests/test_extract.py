import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import trafilatura
from youtube_transcript_api import YouTubeTranscriptApi

from neuralnoise.extract import (
    aextract_content,
    extract_content,
    load_document,
    youtube_video_id,
)

FIXTURES = Path(__file__).parent / "fixtures"

ARTICLE = """<html><head><title>Page Title</title></head><body>
<nav>Home About Contact</nav>
<article><h1>Rust 2026</h1>
<p>Rust adds a new borrow checker that accepts more programs than ever before.</p>
<h2>Why it matters</h2>
<p>Fewer lifetime annotations means simpler code for everyone who writes Rust.</p>
</article><footer>Copyright 2026</footer></body></html>"""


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


def test_web_page_keeps_the_main_content(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(trafilatura, "fetch_url", lambda url: ARTICLE)

    content = load_document("https://example.com/post")

    assert "# Rust 2026" in content
    assert "## Why it matters" in content
    assert "borrow checker" in content
    assert "Contact" not in content
    assert "Copyright" not in content


@pytest.mark.parametrize("html", [None, "<html></html>"])
def test_unreadable_web_page_raises(
    monkeypatch: pytest.MonkeyPatch, html: str | None
) -> None:
    monkeypatch.setattr(trafilatura, "fetch_url", lambda url: html)
    with pytest.raises(ValueError, match="Could not read the content"):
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
