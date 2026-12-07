from typing import Any

from ag2 import Agent
from ag2.config import ModelConfig
from ag2.network import ChannelInject, ChannelStateInject, Handoff

from neuralnoise.models import PodcastScript
from neuralnoise.studio.agents.content_summarizer_agent import ContentExpert
from neuralnoise.studio.agents.state import (
    EDITOR,
    SCRIPT_GENERATOR,
    previous_section,
    render,
    save,
    shared_context,
)


def create_script_generator_agent(
    system_prompt: str, config: ModelConfig, content_expert: ContentExpert
) -> Agent[Any]:
    """Create the agent that writes the script of one section at a time, from the
    summary and the facts of the content. ``content_expert`` answers its questions
    about what they leave out."""

    def prompt(state: ChannelStateInject) -> str:
        context = shared_context(state)
        index = context.current_section_index
        return render(
            system_prompt,
            {
                "content-summary": context.content_summary or "",
                "content-facts": context.content_facts,
                "content-analysis": context.content_analysis,
                "execution-plan": context.execution_plans,
                "current-section-index": str(index),
                "previous-section": previous_section(context),
                "current-draft": context.section_scripts.get(index),
                "editor-feedback": context.section_feedbacks.get(index, []),
            },
        )

    async def ask_content_summarizer_agent(question: str) -> str:
        """Ask the ContentSummarizerAgent, who has the whole source content, for a
        detail that the summary and the facts do not have. Returns its answer."""
        return await content_expert(question)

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
