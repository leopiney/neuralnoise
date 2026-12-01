from typing import Any

from ag2 import Agent
from ag2.config import ModelConfig
from ag2.network import ChannelInject, ChannelStateInject, Handoff

from neuralnoise.models import PodcastScript
from neuralnoise.studio.agents.state import (
    CONTENT_SUMMARIZER,
    EDITOR,
    SCRIPT_GENERATOR,
    section_key,
    shared_context,
    to_json,
    update_context,
)


def create_script_generator_agent(
    system_prompt: str, config: ModelConfig
) -> Agent[Any]:
    """Create the agent that writes the script of one section at a time."""

    def prompt(state: ChannelStateInject) -> str:
        context = shared_context(state)
        index = context.current_section_index
        return (
            f"{system_prompt}\n\n"
            f"<execution-plan>\n{context.execution_plans}\n</execution-plan>\n"
            f"<content-analysis>\n{to_json(context.content_analysis)}\n</content-analysis>\n"
            f"<current-section-index>{index}</current-section-index>\n"
            f"<current-draft>\n{to_json(context.section_scripts.get(index))}\n</current-draft>\n"
            f"<editor-feedback>\n{to_json(context.section_feedbacks.get(index, []))}\n</editor-feedback>"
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
        scripts = {
            section_key(index): script
            for index, script in shared_context(state).section_scripts.items()
        }
        section_id = podcast_script.section_id
        scripts[section_key(section_id)] = podcast_script.model_dump(mode="json")
        await update_context(
            channel, {"section_scripts": scripts, "current_section_index": section_id}
        )
        return Handoff(
            target=EDITOR, reason=f"Section {section_id} is written. Please review it."
        )

    return Agent(
        SCRIPT_GENERATOR,
        prompt,
        config=config,
        tools=[ask_content_summarizer_agent, write_podcast_section_script],
    )
