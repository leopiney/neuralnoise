"""Shared state of a podcast-writing run.

The agents talk in an ag2 workflow channel. Each agent only sees a short window of
the conversation, so everything the next agent needs (summary, analysis, plan,
scripts, feedback) lives in the channel's context variables. Tools write it with
:func:`update_context`; prompts read it back through :func:`shared_context`.
"""

import json
from typing import Any

from ag2.network import EV_CONTEXT_SET

from neuralnoise.models import SharedContext

CONTENT_SUMMARIZER = "ContentSummarizerAgent"
CONTENT_ANALYZER = "ContentAnalyzerAgent"
PLANNER = "PlannerAgent"
SCRIPT_GENERATOR = "ScriptGeneratorAgent"
EDITOR = "EditorAgent"


async def update_context(channel: Any, values: dict[str, Any]) -> None:
    """Set workflow context variables on ``channel`` (an ag2 ``Channel``).

    ``values`` must be JSON-serialisable (use ``model_dump(mode="json")``).
    """
    await channel.send("", event_type=EV_CONTEXT_SET, event_data={"set": values})


def shared_context(state: Any) -> SharedContext:
    """Read the shared state from a workflow channel state (``WorkflowState``)."""
    context_vars = getattr(state, "context_vars", None) or {}
    return SharedContext.model_validate(context_vars)


def section_key(index: int) -> str:
    """Context variables are JSON, so section indices are stored as strings."""
    return str(index)


def to_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)
