import asyncio
import json
from typing import Any

import pytest
from ag2.events import ToolCallEvent
from ag2.testing import TestConfig

from neuralnoise.extract import WebResult
from neuralnoise.studio.agents import content_curator_agent
from neuralnoise.studio.agents.content_curator_agent import ContentCurator

PAGES = {
    "https://a.com": "# Document START: https://a.com\n\nA\n\n",
    "https://b.com": "# Document START: https://b.com\n\nB\n\n",
}


@pytest.fixture(autouse=True)
def fake_web(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace web search and page reading; return the queries searched."""
    queries: list[str] = []

    async def search_web(query: str) -> list[WebResult]:
        queries.append(query)
        if query == "broken":
            raise ValueError("Could not search the web for 'broken'")
        if query == "nothing":
            return []
        return [WebResult(url, f"Title {url}", "About it") for url in PAGES]

    async def extract_source(url: str) -> str:
        if url not in PAGES:
            raise ValueError(f"Could not read {url}")
        return PAGES[url]

    monkeypatch.setattr(content_curator_agent, "search_web", search_web)
    monkeypatch.setattr(content_curator_agent, "extract_source", extract_source)
    return queries


def call(tool: str, **arguments: Any) -> ToolCallEvent:
    return ToolCallEvent(tool, arguments=json.dumps(arguments))


def test_curator_searches_and_returns_the_sources_it_picks(
    fake_web: list[str],
) -> None:
    model = TestConfig(
        call("search_web", query="rust 2026"),
        call("add_source", url="https://a.com"),
        call("add_source", url="https://b.com"),
        "Picked A and B.",
    )
    curator = ContentCurator("Curate.", model)

    content = asyncio.run(curator.curate("Rust in 2026"))

    assert fake_web == ["rust 2026"]
    assert content == PAGES["https://a.com"] + "\n\n" + PAGES["https://b.com"]


def test_curator_without_sources_raises() -> None:
    curator = ContentCurator("Curate.", TestConfig("Found nothing."))
    with pytest.raises(ValueError, match="found no sources about 'Rust'"):
        asyncio.run(curator.curate("Rust"))


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("rust", "1. Title https://a.com\nhttps://a.com\nAbout it"),
        ("nothing", "No results for 'nothing'"),
        ("broken", "Could not search the web for 'broken'"),
    ],
)
def test_search_web_tool(query: str, expected: str) -> None:
    curator = ContentCurator("Curate.", TestConfig("unused"))
    assert expected in asyncio.run(curator.search_web(query))


def test_add_source_tool_rejects_what_it_cannot_add() -> None:
    curator = ContentCurator("Curate.", TestConfig("unused"), max_sources=2)

    def add(url: str) -> str:
        return asyncio.run(curator.add_source(url))

    assert add("/home/me/.ssh/id_rsa") == "/home/me/.ssh/id_rsa is not a web URL."
    assert "Could not read https://c.com. Pick another" in add("https://c.com")
    assert add("https://a.com") == "Added https://a.com. You can add 1 more sources."
    assert add("https://a.com") == "https://a.com is already a source."
    add("https://b.com")
    assert add("https://c.com") == "You already have 2 sources. Stop searching."
    assert list(curator.sources) == ["https://a.com", "https://b.com"]
