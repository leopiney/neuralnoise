"""The ContentCuratorAgent researches a topic on the web and picks the sources of
an episode. It runs on its own, before the rest of the team: its output is the
content the ContentSummarizerAgent reads."""

from typing import Any

from ag2 import Agent
from ag2.config import ModelConfig

from neuralnoise.extract import extract_source, search_web
from neuralnoise.studio.agents.state import CONTENT_CURATOR

MAX_SOURCES = 3


class ContentCurator:
    """Holds the sources the agent picks while it runs."""

    def __init__(
        self, system_prompt: str, config: ModelConfig, max_sources: int = MAX_SOURCES
    ) -> None:
        self.max_sources = max_sources
        self.sources: dict[str, str] = {}
        self.agent: Agent[Any] = Agent(
            CONTENT_CURATOR,
            system_prompt,
            config=config,
            tools=[self.search_web, self.add_source],
        )

    async def search_web(self, query: str) -> str:
        """Search the web and list the results: title, URL and description."""
        try:
            results = await search_web(query)
        except ValueError as error:
            return str(error)
        if not results:
            return f"No results for {query!r}. Try another query."
        return "\n\n".join(
            f"{n}. {result.title}\n{result.url}\n{result.description}"
            for n, result in enumerate(results, 1)
        )

    async def add_source(self, url: str) -> str:
        """Read the web page or YouTube video at ``url`` and add it to the sources
        of the episode."""
        if len(self.sources) >= self.max_sources:
            return f"You already have {self.max_sources} sources. Stop searching."
        if url in self.sources:
            return f"{url} is already a source."
        # Only web URLs: a local path here would send a file from disk to the model.
        if not url.startswith(("http://", "https://")):
            return f"{url} is not a web URL."
        try:
            self.sources[url] = await extract_source(url)
        except ValueError as error:
            return f"{error}. Pick another result."
        left = self.max_sources - len(self.sources)
        return f"Added {url}. You can add {left} more sources."

    async def curate(self, topic: str) -> str:
        """Research ``topic`` and return the content of the sources picked."""
        await self.agent.ask(
            f"Find the best sources for a podcast episode about: {topic}\n\n"
            f"Add at most {self.max_sources} sources."
        )
        if not self.sources:
            raise ValueError(f"The content curator found no sources about {topic!r}")
        return "\n\n".join(self.sources.values())
