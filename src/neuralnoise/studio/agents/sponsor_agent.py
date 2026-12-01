from typing import Any

from ag2 import Agent
from ag2.config import ModelConfig
from ag2.network import ChannelInject, ChannelStateInject, Handoff

from neuralnoise.models import PodcastScript, SharedContext
from neuralnoise.studio.agents.state import (
    PLANNER,
    SPONSOR,
    render,
    save,
    shared_context,
)


def _previous_section(context: SharedContext) -> PodcastScript | None:
    """The last section written before the current one, which the ad segues from."""
    earlier = [i for i in context.section_scripts if i < context.current_section_index]
    return context.section_scripts[max(earlier)] if earlier else None


def create_sponsor_agent(system_prompt: str, config: ModelConfig) -> Agent[Any]:
    """Create the agent that writes the sponsor break: an ad read that segues from
    the previous section. The sponsors are in its system prompt."""

    def prompt(state: ChannelStateInject) -> str:
        context = shared_context(state)
        return render(
            system_prompt,
            {
                "execution-plan": context.execution_plans,
                "current-section-index": str(context.current_section_index),
                "previous-section": _previous_section(context),
            },
        )

    async def write_sponsor_segment(
        podcast_script: PodcastScript,
        state: ChannelStateInject,
        channel: ChannelInject,
    ) -> Handoff:
        """Save the sponsor break as the current section and hand over to the
        PlannerAgent."""
        context = shared_context(state)
        index = context.current_section_index
        context.section_scripts[index] = podcast_script.model_copy(
            update={"section_id": index}
        )
        await save(channel, context, "section_scripts")
        return Handoff(
            target=PLANNER,
            reason=f"The sponsor break is written as section {index}. Move on.",
        )

    return Agent(SPONSOR, prompt, config=config, tools=[write_sponsor_segment])
