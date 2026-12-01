from typing import Any

from ag2 import Agent
from ag2.config import ModelConfig
from ag2.network import ChannelInject, ChannelStateInject, Handoff

from neuralnoise.models import PodcastScript
from neuralnoise.studio.agents.state import (
    CONTENT_SUMMARIZER,
    EDITOR,
    SCRIPT_GENERATOR,
    render,
    save,
    shared_context,
)


def create_script_generator_agent(
    system_prompt: str, config: ModelConfig
) -> Agent[Any]:
    """Create the agent that writes the script of one section at a time."""

    def prompt(state: ChannelStateInject) -> str:
        context = shared_context(state)
        index = context.current_section_index
        return render(
            system_prompt,
            {
                "execution-plan": context.execution_plans,
                "content-analysis": context.content_analysis,
                "current-section-index": str(index),
                "current-draft": context.section_scripts.get(index),
                "editor-feedback": context.section_feedbacks.get(index, []),
            },
        )

    def ask_content_summarizer_agent(question: str) -> Handoff:
        """Ask the ContentSummarizerAgent for any relevant information to make the
        script more accurate."""
        return Handoff(target=CONTENT_SUMMARIZER, reason=question)

    async def write_podcast_section_script(
        podcast_script: PodcastScript,
        state: ChannelStateInject,
        channel: ChannelInject,
    ) -> Handoff:
        """Save the script of a section and hand it to the EditorAgent for review."""
        context = shared_context(state)
        context.current_section_index = podcast_script.section_id
        context.section_scripts[podcast_script.section_id] = podcast_script
        await save(channel, context, "section_scripts", "current_section_index")
        return Handoff(
            target=EDITOR,
            reason=f"Section {podcast_script.section_id} is written. Please review it.",
        )

    return Agent(
        SCRIPT_GENERATOR,
        prompt,
        config=config,
        tools=[ask_content_summarizer_agent, write_podcast_section_script],
    )
