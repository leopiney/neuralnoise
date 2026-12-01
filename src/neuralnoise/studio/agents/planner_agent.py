from typing import Any

from ag2 import Agent
from ag2.config import ModelConfig
from ag2.network import ChannelInject, ChannelStateInject, Finish, Handoff

from neuralnoise.studio.agents.state import (
    PLANNER,
    SCRIPT_GENERATOR,
    render,
    save,
    shared_context,
)


def create_planner_agent(system_prompt: str, config: ModelConfig) -> Agent[Any]:
    """Create the agent that plans the sections and decides when the script is
    complete."""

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
        context = shared_context(state)
        context.current_section_index = section_index
        await save(channel, context, "current_section_index")
        return Handoff(
            target=SCRIPT_GENERATOR,
            reason=f"Execute the plan and write section {section_index}.",
        )

    def wrap_up_podcast() -> Finish:
        """Finish the podcast once every section of the plan is written and
        approved, including a conclusion section."""
        return Finish(summary="The podcast script is complete.")

    return Agent(
        PLANNER,
        prompt,
        config=config,
        tools=[generate_execution_plan, update_current_section_index, wrap_up_podcast],
    )
