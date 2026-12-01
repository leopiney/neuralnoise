from collections.abc import Callable
from typing import Any

from ag2 import Agent
from ag2.config import ModelConfig
from ag2.network import ChannelInject, ChannelStateInject, Handoff

from neuralnoise.studio.agents.state import (
    PLANNER,
    POST_PRODUCER,
    SCRIPT_GENERATOR,
    SPONSOR,
    render,
    save,
    shared_context,
)


async def _move_to_section(
    section_index: int, state: ChannelStateInject, channel: ChannelInject
) -> None:
    context = shared_context(state)
    context.current_section_index = section_index
    await save(channel, context, "current_section_index")


def create_planner_agent(
    system_prompt: str, config: ModelConfig, sponsor_break: bool = False
) -> Agent[Any]:
    """Create the agent that plans the sections and decides when the script is
    complete. With ``sponsor_break``, it can also ask the SponsorAgent for an ad
    read."""

    def prompt(state: ChannelStateInject) -> str:
        context = shared_context(state)
        return render(
            system_prompt,
            {
                "content-analysis": context.content_analysis,
                "execution-plan": context.execution_plans,
                "current-section-index": str(context.current_section_index),
                "written-sections": {
                    index: script.section_title
                    for index, script in sorted(context.section_scripts.items())
                },
            },
        )

    async def generate_execution_plan(
        execution_plans: str, state: ChannelStateInject, channel: ChannelInject
    ) -> Handoff:
        """Save the execution plan for the complete podcast, after the content
        analysis, and hand over to the ScriptGeneratorAgent."""
        context = shared_context(state)
        context.execution_plans = execution_plans
        await save(channel, context, "execution_plans")
        return Handoff(target=SCRIPT_GENERATOR, reason=execution_plans)

    async def update_current_section_index(
        section_index: int, state: ChannelStateInject, channel: ChannelInject
    ) -> Handoff:
        """Move to the next section of the plan and ask the ScriptGeneratorAgent to
        write it."""
        await _move_to_section(section_index, state, channel)
        return Handoff(
            target=SCRIPT_GENERATOR,
            reason=f"Execute the plan and write section {section_index}.",
        )

    async def request_sponsor_break(
        section_index: int, state: ChannelStateInject, channel: ChannelInject
    ) -> Handoff:
        """Move to the sponsor break section of the plan and ask the SponsorAgent
        to write the ad read."""
        await _move_to_section(section_index, state, channel)
        return Handoff(
            target=SPONSOR,
            reason=f"Write the sponsor break as section {section_index}.",
        )

    def wrap_up_podcast() -> Handoff:
        """Finish the script once every section of the plan is written and
        approved, including a conclusion section, and hand it to the
        PostProducerAgent."""
        return Handoff(
            target=POST_PRODUCER,
            reason="The script is complete. Write the show notes.",
        )

    tools: list[Callable[..., Any]] = [
        generate_execution_plan,
        update_current_section_index,
        wrap_up_podcast,
    ]
    if sponsor_break:
        tools.append(request_sponsor_break)
    return Agent(PLANNER, prompt, config=config, tools=tools)
