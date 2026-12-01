from typing import Any

from ag2 import Agent
from ag2.config import ModelConfig
from ag2.network import ChannelInject, ChannelStateInject, Handoff

from neuralnoise.studio.agents.state import (
    EDITOR,
    PLANNER,
    SCRIPT_GENERATOR,
    section_key,
    shared_context,
    to_json,
    update_context,
)

MAX_FEEDBACK_ROUNDS = 3


def create_editor_agent(system_prompt: str, config: ModelConfig) -> Agent[Any]:
    """Create the agent that reviews each section script and approves it or asks
    for changes."""

    def prompt(state: ChannelStateInject) -> str:
        context = shared_context(state)
        index = context.current_section_index
        return (
            f"{system_prompt}\n\n"
            f"<current-section-index>{index}</current-section-index>\n"
            f"<section-script>\n{to_json(context.section_scripts.get(index))}\n</section-script>\n"
            f"<previous-feedback>\n{to_json(context.section_feedbacks.get(index, []))}\n</previous-feedback>"
        )

    async def provide_script_feedback(
        section_feedback: str, state: ChannelStateInject, channel: ChannelInject
    ) -> Handoff:
        """Send feedback on the current section to the ScriptGeneratorAgent. A
        section gets at most 3 rounds of feedback; after that it is approved."""
        context = shared_context(state)
        index = context.current_section_index
        feedbacks = {
            section_key(i): list(items)
            for i, items in context.section_feedbacks.items()
        }
        rounds = feedbacks.setdefault(section_key(index), [])
        if len(rounds) >= MAX_FEEDBACK_ROUNDS:
            return mark_section_as_approved()
        rounds.append(section_feedback)
        await update_context(channel, {"section_feedbacks": feedbacks})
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
