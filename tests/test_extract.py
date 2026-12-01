import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_community.document_loaders import (
    PyMuPDFLoader,
    TextLoader,
    YoutubeLoader,
)

from neuralnoise.extract import (
    Crawl4AILoader,
    aextract_content,
    extract_content,
    get_best_loader,
)


def test_text_file_uses_text_loader(tmp_path: Path) -> None:
    path = tmp_path / "notes.md"
    path.write_text("hello")
    assert isinstance(get_best_loader(path), TextLoader)
    assert isinstance(get_best_loader(str(path)), TextLoader)


def test_pdf_file_uses_pymupdf_loader(tmp_path: Path) -> None:
    path = tmp_path / "paper.pdf"
    path.write_bytes(b"%PDF-1.4")
    assert isinstance(get_best_loader(path), PyMuPDFLoader)


def test_youtube_url_uses_youtube_loader() -> None:
    loader = get_best_loader("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert isinstance(loader, YoutubeLoader)


def test_web_url_uses_crawl4ai_loader() -> None:
    loader = get_best_loader("https://example.com/post")
    assert isinstance(loader, Crawl4AILoader)
    assert loader.css_selector == "article"


@pytest.mark.parametrize("source", ["not-a-file-or-url", Path("/no/such/file.txt")])
def test_invalid_source_raises(source: str | Path) -> None:
    with pytest.raises(ValueError, match="Invalid input"):
        get_best_loader(source)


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


def _crawl_result(markdown: str | None, metadata: dict[str, Any] | None) -> Any:
    return SimpleNamespace(markdown=markdown, metadata=metadata)


def test_crawl4ai_process_result_adds_source() -> None:
    loader = Crawl4AILoader(url="https://example.com")
    doc = loader._process_result(_crawl_result("# Hi", {"title": "Hi"}))
    assert doc.page_content == "# Hi"
    assert doc.metadata == {"title": "Hi", "source": "https://example.com"}


def test_crawl4ai_process_result_rejects_empty_page() -> None:
    loader = Crawl4AILoader(url="https://example.com")
    with pytest.raises(ValueError, match="No valid content"):
        loader._process_result(_crawl_result(None, None))


def test_crawl4ai_retries_without_selector(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str | None] = []

    async def fake_crawl(url: str, css_selector: str | None = None) -> Any:
        calls.append(css_selector)
        return _crawl_result(None if css_selector else "body", {"title": "T"})

    loader = Crawl4AILoader(url="https://example.com", css_selector="article")
    monkeypatch.setattr(loader, "crawl", fake_crawl)

    docs = asyncio.run(loader.aload())

    assert calls == ["article", None]
    assert docs[0].page_content == "body"


def test_extract_titles_documents(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_crawl(
        self: Crawl4AILoader, url: str, css_selector: str | None = None
    ) -> Any:
        return _crawl_result("page body", {"title": "Page Title"})

    monkeypatch.setattr(Crawl4AILoader, "crawl", fake_crawl)
    content = extract_content("https://example.com/post")
    assert "# Page Title\n\npage body" in content
