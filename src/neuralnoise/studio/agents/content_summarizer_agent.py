"""The ContentSummarizerAgent is the only agent that reads the source content. It
reads it once, at the start, and saves a summary and the facts of the content in the
shared state: that is what the other agents work from. After that it only answers
the questions the ScriptGeneratorAgent has about a detail that is in neither."""

from collections.abc import Awaitable, Callable
from typing import Any

from ag2 import Agent
from ag2.config import ModelConfig
from ag2.network import ChannelInject, ChannelStateInject, Handoff

from neuralnoise.studio.agents.state import (
    CONTENT_ANALYZER,
    CONTENT_SUMMARIZER,
    render,
    save,
    shared_context,
)

ContentExpert = Callable[[str], Awaitable[str]]


def create_content_summarizer_agent(
    system_prompt: str, content: str, config: ModelConfig
) -> Agent[Any]:
    """Create the agent that reads the source content and writes its summary and
    its facts."""

    async def submit_content_summary(
        summary: str,
        facts: list[str],
        state: ChannelStateInject,
        channel: ChannelInject,
    ) -> Handoff:
        """Save the summary and the facts of the content, and hand over to the
        ContentAnalyzerAgent."""
        context = shared_context(state)
        context.content_summary = summary
        context.content_facts = facts
        await save(channel, context, "content_summary", "content_facts")
        return Handoff(
            target=CONTENT_ANALYZER,
            reason="The summary and the facts of the content are ready to analyze.",
        )

    return Agent(
        CONTENT_SUMMARIZER,
        render(system_prompt, {"content": content}),
        config=config,
        tools=[submit_content_summary],
    )


def create_content_expert(
    system_prompt: str, content: str, config: ModelConfig
) -> ContentExpert:
    """Return a function that answers a question about the source content. It asks
    the ContentSummarizerAgent's model outside the conversation of the team, so a
    question takes no turn of it and cannot change who speaks next."""
    expert: Agent[Any] = Agent(
        CONTENT_SUMMARIZER, render(system_prompt, {"content": content}), config=config
    )

    async def answer(question: str) -> str:
        reply = await expert.ask(question)
        return reply.body or ""

    return answer
