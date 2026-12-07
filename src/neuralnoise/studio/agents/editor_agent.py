from typing import Any

from ag2 import Agent
from ag2.config import ModelConfig
from ag2.network import ChannelInject, ChannelStateInject, Handoff

from neuralnoise.studio.agents.state import (
    EDITOR,
    PLANNER,
    SCRIPT_GENERATOR,
    render,
    save,
    shared_context,
)

MAX_FEEDBACK_ROUNDS = 3


def create_editor_agent(system_prompt: str, config: ModelConfig) -> Agent[Any]:
    """Create the agent that reviews each section script and approves it or asks
    for changes."""

    def prompt(state: ChannelStateInject) -> str:
        context = shared_context(state)
        index = context.current_section_index
        return render(
            system_prompt,
            {
                "content-facts": context.content_facts,
                "current-section-index": str(index),
                "section-script": context.section_scripts.get(index),
                "previous-feedback": context.section_feedbacks.get(index, []),
            },
        )

    async def provide_script_feedback(
        section_feedback: str, state: ChannelStateInject, channel: ChannelInject
    ) -> Handoff:
        """Send feedback on the current section to the ScriptGeneratorAgent. A
        section gets at most 3 rounds of feedback; after that it is approved."""
        context = shared_context(state)
        rounds = context.section_feedbacks.setdefault(context.current_section_index, [])
        if len(rounds) >= MAX_FEEDBACK_ROUNDS:
            return mark_section_as_approved()
        rounds.append(section_feedback)
        await save(channel, context, "section_feedbacks")
        return Handoff(target=SCRIPT_GENERATOR, reason=section_feedback)

    def mark_section_as_approved() -> Handoff:
        """Approve the current section and hand over to the PlannerAgent."""
        return Handoff(
            target=PLANNER, reason="Script validated and marked as approved."
        )

    return Agent(
        EDITOR,
        prompt,
        config=config,
        tools=[provide_script_feedback, mark_section_as_approved],
    )
