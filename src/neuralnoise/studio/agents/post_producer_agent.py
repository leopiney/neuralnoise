from typing import Any

from ag2 import Agent
from ag2.config import ModelConfig
from ag2.network import ChannelInject, ChannelStateInject, Finish

from neuralnoise.models import ShowNotes
from neuralnoise.studio.agents.state import (
    POST_PRODUCER,
    render,
    save,
    shared_context,
)


def create_post_producer_agent(system_prompt: str, config: ModelConfig) -> Agent[Any]:
    """Create the agent that writes the episode's show notes once the script is
    finished, and ends the run."""

    def prompt(state: ChannelStateInject) -> str:
        context = shared_context(state)
        sections = [script for _, script in sorted(context.section_scripts.items())]
        return render(system_prompt, {"script": sections})

    async def publish_show_notes(
        show_notes: ShowNotes, state: ChannelStateInject, channel: ChannelInject
    ) -> Finish:
        """Save the show notes of the episode and finish the podcast."""
        context = shared_context(state)
        context.show_notes = show_notes
        await save(channel, context, "show_notes")
        return Finish(summary="The podcast script and show notes are complete.")

    return Agent(POST_PRODUCER, prompt, config=config, tools=[publish_show_notes])
