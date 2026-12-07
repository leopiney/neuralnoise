"""Shared state of a podcast-writing run.

The agents talk in an ag2 workflow channel. Each agent only sees a short window of
the conversation, so everything the next agent needs lives in the channel's context
variables as a :class:`SharedContext`: tools write it with :func:`save`, and prompts
show it with :func:`render`.
"""

from typing import Any

from ag2.network.workflow_helpers import set_context
from pydantic import TypeAdapter

from neuralnoise.models import PodcastScript, SharedContext

CONTENT_CURATOR = "ContentCuratorAgent"
MEDIA_DESCRIBER = "MediaDescriberAgent"
CONTENT_SUMMARIZER = "ContentSummarizerAgent"
CONTENT_ANALYZER = "ContentAnalyzerAgent"
PLANNER = "PlannerAgent"
SCRIPT_GENERATOR = "ScriptGeneratorAgent"
EDITOR = "EditorAgent"
SPONSOR = "SponsorAgent"
POST_PRODUCER = "PostProducerAgent"

AGENT_NAMES = (
    CONTENT_CURATOR,
    MEDIA_DESCRIBER,
    CONTENT_SUMMARIZER,
    CONTENT_ANALYZER,
    PLANNER,
    SCRIPT_GENERATOR,
    EDITOR,
    SPONSOR,
    POST_PRODUCER,
)

_ANY = TypeAdapter(Any)


def shared_context(state: Any) -> SharedContext:
    """Read the shared state from a workflow channel state (``WorkflowState``)."""
    return SharedContext.model_validate(getattr(state, "context_vars", None) or {})


async def save(channel: Any, context: SharedContext, *fields: str) -> None:
    """Write ``fields`` of ``context`` to the workflow ``channel``."""
    values = context.model_dump(mode="json", include=set(fields))
    for key, value in values.items():
        await set_context(channel, key, value)


def previous_section(context: SharedContext) -> PodcastScript | None:
    """The last section written before the current one, which the current one
    continues from."""
    earlier = [i for i in context.section_scripts if i < context.current_section_index]
    return context.section_scripts[max(earlier)] if earlier else None


def render(system_prompt: str, sections: dict[str, Any]) -> str:
    """Append each section to the prompt as ``<tag>value</tag>``. Callers put the
    sections that stay the same for the whole run first, so that the start of the
    prompt is the same on every turn and the provider can cache it."""
    blocks = [
        f"<{tag}>\n{value if isinstance(value, str) else _ANY.dump_json(value, indent=2).decode()}\n</{tag}>"
        for tag, value in sections.items()
    ]
    return "\n\n".join([system_prompt, *blocks])
