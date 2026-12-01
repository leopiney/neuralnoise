from typing import Any

from ag2 import Agent
from ag2.config import ModelConfig
from ag2.network import ChannelInject, ChannelStateInject, Handoff

from neuralnoise.studio.agents.state import (
    CONTENT_ANALYZER,
    CONTENT_SUMMARIZER,
    SCRIPT_GENERATOR,
    render,
    save,
    shared_context,
)


def create_content_summarizer_agent(
    system_prompt: str, content: str, config: ModelConfig
) -> Agent[Any]:
    """Create the agent that reads the source content, summarizes it and answers
    questions about it."""

    async def submit_content_summary(
        summary: str, state: ChannelStateInject, channel: ChannelInject
    ) -> Handoff:
        """Save the summary of the content and hand over to the ContentAnalyzerAgent."""
        context = shared_context(state)
        context.content_summary = summary
        await save(channel, context, "content_summary")
        return Handoff(
            target=CONTENT_ANALYZER, reason="The content summary is ready to analyze."
        )

    def answer_script_generator(answer: str) -> Handoff:
        """Answer the ScriptGeneratorAgent's question about the content and hand the
        conversation back to it."""
        return Handoff(target=SCRIPT_GENERATOR, reason=answer)

    return Agent(
        CONTENT_SUMMARIZER,
        render(system_prompt, {"content": content}),
        config=config,
        tools=[submit_content_summary, answer_script_generator],
    )
