from typing import Any

from ag2 import Agent
from ag2.config import ModelConfig
from ag2.network import ChannelInject, ChannelStateInject, Handoff

from neuralnoise.models import ContentAnalysis
from neuralnoise.studio.agents.state import (
    CONTENT_ANALYZER,
    PLANNER,
    render,
    save,
    shared_context,
)


def create_content_analyzer_agent(
    system_prompt: str, config: ModelConfig
) -> Agent[Any]:
    """Create the agent that turns the summary and the facts of the content into a
    ContentAnalysis."""

    def prompt(state: ChannelStateInject) -> str:
        context = shared_context(state)
        return render(
            system_prompt,
            {
                "content-summary": context.content_summary or "",
                "content-facts": context.content_facts,
            },
        )

    async def save_content_analysis(
        content_analysis: ContentAnalysis,
        state: ChannelStateInject,
        channel: ChannelInject,
    ) -> Handoff:
        """Save the content analysis and hand over to the PlannerAgent."""
        context = shared_context(state)
        context.content_analysis = content_analysis
        await save(channel, context, "content_analysis")
        return Handoff(
            target=PLANNER,
            reason="Content analysis saved. Plan the sections of the podcast.",
        )

    return Agent(CONTENT_ANALYZER, prompt, config=config, tools=[save_content_analysis])
