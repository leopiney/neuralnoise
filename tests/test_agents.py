from typing import Any

import pytest
from autogen import ConversableAgent, SwarmResult

from neuralnoise.models import SharedContext
from neuralnoise.studio.agents.content_analyzer_agent import (
    create_content_analyzer_agent,
)
from neuralnoise.studio.agents.editor_agent import create_editor_agent
from neuralnoise.studio.agents.planner_agent import create_planner_agent
from neuralnoise.studio.agents.script_generator_agent import (
    create_script_generator_agent,
)

LLM_CONFIG: dict[str, Any] = {"config_list": [{"model": "gpt-4o", "api_key": "test"}]}

ANALYSIS: dict[str, Any] = {
    "title": "T",
    "summary": "S",
    "key_points": ["k"],
    "tone": "casual",
    "target_audience": "devs",
    "potential_segments": [
        {"topic": "intro", "duration": 1.5, "discussion_points": ["hello"]}
    ],
    "controversial_topics": [],
}

SCRIPT: dict[str, Any] = {
    "section_id": 2,
    "section_title": "Intro",
    "segments": [
        {"id": 1, "speaker": "speaker1", "content": "Hi", "type": "narrative"}
    ],
}


def _context(**overrides: Any) -> dict[str, Any]:
    return SharedContext(**overrides).model_dump()


def _call(agent: ConversableAgent, tool: str, **kwargs: Any) -> SwarmResult:
    result = agent.function_map[tool](**kwargs)
    assert isinstance(result, SwarmResult)
    return result


def _state(result: SwarmResult) -> SharedContext:
    return SharedContext.model_validate(result.context_variables)


def test_content_analyzer_saves_validated_analysis() -> None:
    agent = create_content_analyzer_agent("Analyze in ${language}", LLM_CONFIG, "es")
    assert agent.system_message == "Analyze in es"

    result = _call(
        agent,
        "save_content_analysis",
        content_analysis=ANALYSIS,
        context_variables=_context(),
    )

    assert result.agent == "PlannerAgent"
    assert _state(result).content_analysis == ANALYSIS


def test_content_analyzer_reports_missing_analysis() -> None:
    agent = create_content_analyzer_agent("sys", LLM_CONFIG, "en")
    result = _call(
        agent, "save_content_analysis", content_analysis={}, context_variables={}
    )
    assert result.agent is None
    assert "Missing content_analysis" in result.values


def test_planner_tools() -> None:
    agent = create_planner_agent("sys", LLM_CONFIG)

    plan = _call(
        agent,
        "generate_execution_plan",
        execution_plans="1. intro",
        context_variables=_context(),
    )
    assert plan.agent == "ScriptGeneratorAgent"
    assert _state(plan).execution_plans == "1. intro"

    moved = _call(
        agent,
        "update_current_section_index",
        section_index=3,
        context_variables=_context(),
    )
    assert _state(moved).current_section_index == 3

    done = _call(agent, "wrap_up_podcast", context_variables=_context())
    assert done.agent is None


def test_editor_collects_feedback_per_section() -> None:
    agent = create_editor_agent("sys", LLM_CONFIG)

    first = _call(
        agent,
        "provide_script_feedback",
        section_feedback="shorter",
        context_variables=_context(current_section_index=1),
    )
    second = _call(
        agent,
        "provide_script_feedback",
        section_feedback="funnier",
        context_variables=first.context_variables,
    )

    assert second.agent == "ScriptGeneratorAgent"
    assert _state(second).section_feedbacks == {1: ["shorter", "funnier"]}

    approved = _call(agent, "mark_section_as_approved", context_variables=_context())
    assert approved.agent == "PlannerAgent"


@pytest.mark.parametrize("as_model", [False, True])
def test_script_generator_saves_section(as_model: bool) -> None:
    from neuralnoise.models import PodcastScript

    agent = create_script_generator_agent("sys", LLM_CONFIG)
    script: Any = PodcastScript.model_validate(SCRIPT) if as_model else SCRIPT

    result = _call(
        agent,
        "write_podcast_section_script",
        podcast_script=script,
        context_variables=_context(),
    )

    assert result.agent == "EditorAgent"
    saved = _state(result).section_scripts[2]
    assert saved["section_title"] == "Intro"
    assert saved["segments"][0]["blank_duration"] is None


def test_script_generator_asks_summarizer() -> None:
    agent = create_script_generator_agent("sys", LLM_CONFIG)
    result = _call(
        agent,
        "ask_content_summarizer_agent",
        question="Who said it?",
        context_variables={"k": "v"},
    )
    assert result.agent == "ContentSummarizerAgent"
    assert "Who said it?" in result.values
    assert result.context_variables == {"k": "v"}
