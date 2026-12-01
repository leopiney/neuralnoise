"""The agents run their real ag2 workflow here, with scripted models (TestConfig)."""

import json
from collections.abc import Mapping
from typing import Any

import pytest
from ag2.config import ModelConfig
from ag2.events import BaseEvent, ToolCallEvent
from ag2.testing import TestConfig, TrackingConfig

from neuralnoise.models import ContentAnalysis, PodcastScript
from neuralnoise.prompt_manager import PromptManager
from neuralnoise.studio.agents.agents_manager import (
    AgentsManager,
    AgentTurnError,
    WorkflowResult,
)
from neuralnoise.studio.agents.editor_agent import MAX_FEEDBACK_ROUNDS
from neuralnoise.studio.agents.state import (
    CONTENT_ANALYZER,
    CONTENT_SUMMARIZER,
    EDITOR,
    PLANNER,
    SCRIPT_GENERATOR,
)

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


def script(section_id: int, title: str, line: str = "Hi") -> dict[str, Any]:
    return {
        "section_id": section_id,
        "section_title": title,
        "segments": [
            {"id": 1, "speaker": "speaker1", "content": line, "type": "narrative"}
        ],
    }


def turn(tool: str, **arguments: Any) -> list[ToolCallEvent | str]:
    """One agent turn: call ``tool``, then reply with a short message."""
    return [ToolCallEvent(tool, arguments=json.dumps(arguments)), f"called {tool}"]


def scripted(*turns: list[ToolCallEvent | str] | str) -> TrackingConfig:
    """A scripted model that also records what every call was given."""
    events: list[BaseEvent | str] = []
    for item in turns:
        events.extend([item] if isinstance(item, str) else item)
    return TrackingConfig(TestConfig(*events, persistent=True))


def prompts_of(config: TrackingConfig) -> list[str]:
    return ["\n".join(call.prompt) for call in config.calls]


def run(configs: Mapping[str, ModelConfig], **kwargs: Any) -> WorkflowResult:
    manager = AgentsManager(configs, PromptManager(), timeout=20, **kwargs)
    return manager.run("The source content.", "Write a podcast.")


def happy_path() -> dict[str, TrackingConfig]:
    return {
        CONTENT_SUMMARIZER: scripted(
            turn("submit_content_summary", summary="A summary."),
            turn("answer_script_generator", answer="Alice wrote it."),
        ),
        CONTENT_ANALYZER: scripted(
            turn("save_content_analysis", content_analysis=ANALYSIS)
        ),
        PLANNER: scripted(
            turn("generate_execution_plan", execution_plans="0. Intro\n1. Outro"),
            turn("update_current_section_index", section_index=1),
            # No handoff: the planner's message goes to the script generator, whose
            # reply without a handoff comes back to the planner.
            "Everything is written.",
            turn("wrap_up_podcast"),
        ),
        SCRIPT_GENERATOR: scripted(
            turn("ask_content_summarizer_agent", question="Who wrote it?"),
            turn("write_podcast_section_script", podcast_script=script(0, "Intro")),
            turn(
                "write_podcast_section_script",
                podcast_script=script(0, "Intro", "Shorter hi"),
            ),
            turn("write_podcast_section_script", podcast_script=script(1, "Outro")),
            "Nothing left to write.",
        ),
        EDITOR: scripted(
            turn("provide_script_feedback", section_feedback="Make it shorter."),
            turn("mark_section_as_approved"),
            turn("mark_section_as_approved"),
        ),
    }


def test_agents_write_the_script_through_handoffs() -> None:
    configs = happy_path()
    result = run(configs)

    assert result.close_reason == "finished"
    state = result.state
    assert state.content_summary == "A summary."
    assert state.content_analysis == ContentAnalysis.model_validate(ANALYSIS)
    assert state.execution_plans == "0. Intro\n1. Outro"
    assert state.section_scripts == {
        0: PodcastScript.model_validate(script(0, "Intro", "Shorter hi")),
        1: PodcastScript.model_validate(script(1, "Outro")),
    }
    assert state.section_feedbacks == {0: ["Make it shorter."]}
    assert state.current_section_index == 1

    speakers = [entry["speaker"] for entry in result.transcript]
    assert speakers == [
        "Producer",
        CONTENT_SUMMARIZER,
        CONTENT_ANALYZER,
        PLANNER,
        SCRIPT_GENERATOR,
        CONTENT_SUMMARIZER,
        SCRIPT_GENERATOR,
        EDITOR,
        SCRIPT_GENERATOR,
        EDITOR,
        PLANNER,
        SCRIPT_GENERATOR,
        EDITOR,
        PLANNER,
        SCRIPT_GENERATOR,
        PLANNER,
    ]
    assert result.transcript[0]["text"] == "Write a podcast."


def test_agent_prompts_show_the_shared_state() -> None:
    configs = happy_path()
    run(configs)

    summarizer_prompt = prompts_of(configs[CONTENT_SUMMARIZER])[0]
    assert "<content>\nThe source content.\n</content>" in summarizer_prompt

    assert "A summary." in prompts_of(configs[CONTENT_ANALYZER])[0]

    planner_prompts = prompts_of(configs[PLANNER])
    assert '"title": "T"' in planner_prompts[0]
    assert '"0": "Intro"' in planner_prompts[-1]

    editor_prompts = prompts_of(configs[EDITOR])
    assert '"content": "Hi"' in editor_prompts[0]
    assert "Make it shorter." in editor_prompts[2]

    writer_prompts = prompts_of(configs[SCRIPT_GENERATOR])
    assert "0. Intro" in writer_prompts[0]
    assert any("Make it shorter." in prompt for prompt in writer_prompts)


def test_editor_approves_after_max_feedback_rounds() -> None:
    rounds = MAX_FEEDBACK_ROUNDS + 1
    configs: dict[str, ModelConfig] = {
        CONTENT_SUMMARIZER: scripted(turn("submit_content_summary", summary="S")),
        CONTENT_ANALYZER: scripted(
            turn("save_content_analysis", content_analysis=ANALYSIS)
        ),
        PLANNER: scripted(
            turn("generate_execution_plan", execution_plans="0. Intro"),
            turn("wrap_up_podcast"),
        ),
        SCRIPT_GENERATOR: scripted(
            *[
                turn("write_podcast_section_script", podcast_script=script(0, "Intro"))
                for _ in range(rounds)
            ]
        ),
        EDITOR: scripted(
            *[
                turn("provide_script_feedback", section_feedback=f"Fix {n}.")
                for n in range(rounds)
            ]
        ),
    }

    result = run(configs)

    assert result.close_reason == "finished"
    assert result.state.section_feedbacks == {
        0: [f"Fix {n}." for n in range(MAX_FEEDBACK_ROUNDS)]
    }
    assert [e["speaker"] for e in result.transcript][-2:] == [EDITOR, PLANNER]


def test_turn_without_handoffs_stops_at_max_turns() -> None:
    idle = TestConfig("Thinking.", persistent=False)
    configs: dict[str, ModelConfig] = dict.fromkeys(
        [CONTENT_SUMMARIZER, CONTENT_ANALYZER, SCRIPT_GENERATOR, EDITOR], idle
    )
    configs[PLANNER] = TestConfig("Still thinking.")

    result = run(configs, max_turns=4)

    assert result.close_reason == "max_turns"
    assert result.state.section_scripts == {}


def test_failed_turn_raises() -> None:
    configs: dict[str, ModelConfig] = {
        name: TestConfig("unused")
        for name in [CONTENT_ANALYZER, PLANNER, SCRIPT_GENERATOR, EDITOR]
    }
    configs[CONTENT_SUMMARIZER] = TestConfig(ConnectionError("API is down"))

    with pytest.raises(
        AgentTurnError, match="ContentSummarizerAgent failed: API is down"
    ) as error:
        run(configs)
    assert isinstance(error.value.__cause__, ConnectionError)


def test_one_config_serves_every_agent() -> None:
    config = TestConfig("unused")
    agents = AgentsManager(config, PromptManager()).create_agents("content")
    assert {agent.name for agent in agents} == {
        CONTENT_SUMMARIZER,
        CONTENT_ANALYZER,
        PLANNER,
        SCRIPT_GENERATOR,
        EDITOR,
    }
    assert all(agent.config is config for agent in agents)
