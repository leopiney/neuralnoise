from typing import Any

from ag2 import Agent
from ag2.config import ModelConfig
from ag2.network import ChannelInject, ChannelStateInject, Handoff

from neuralnoise.models import ContentAnalysis
from neuralnoise.studio.agents.state import (
    CONTENT_ANALYZER,
    PLANNER,
    shared_context,
    update_context,
)


def create_content_analyzer_agent(
    system_prompt: str, config: ModelConfig
) -> Agent[Any]:
    """Create the agent that turns the content summary into a ContentAnalysis."""

    def prompt(state: ChannelStateInject) -> str:
        summary = shared_context(state).content_summary or ""
        return f"{system_prompt}\n\n<content-summary>\n{summary}\n</content-summary>"

    async def save_content_analysis(
        content_analysis: ContentAnalysis, channel: ChannelInject
    ) -> Handoff:
        """Save the content analysis to the shared state and hand over to the
        PlannerAgent."""
        await update_context(
            channel, {"content_analysis": content_analysis.model_dump(mode="json")}
        )
        return Handoff(
            target=PLANNER,
            reason="Content analysis saved. Plan the sections of the podcast.",
        )

    return Agent(CONTENT_ANALYZER, prompt, config=config, tools=[save_content_analysis])
