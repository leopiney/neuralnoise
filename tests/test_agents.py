"""The agents run their real ag2 workflow here, with scripted models (TestConfig)."""

import json
from pathlib import Path
from typing import Any

import pytest
from ag2 import Context
from ag2.config import ModelConfig
from ag2.events import BaseEvent, ModelResponse, ToolCallEvent
from ag2.testing import TestClient, TestConfig

from neuralnoise.models import PodcastScript
from neuralnoise.prompt_manager import PromptManager, PromptType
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


def saved(section: dict[str, Any]) -> dict[str, Any]:
    """A script as the agents store it: validated, with defaults filled in."""
    return PodcastScript.model_validate(section).model_dump(mode="json")


def turn(tool: str, **arguments: Any) -> list[ToolCallEvent | str]:
    """One agent turn: call ``tool``, then reply with a short message."""
    return [ToolCallEvent(tool, arguments=json.dumps(arguments)), f"called {tool}"]


class RecordingConfig(TestConfig):
    """A scripted model that also records the system prompt of every call."""

    def __init__(self, *turns: Any) -> None:
        super().__init__(*turns, persistent=True)
        self.prompts: list[str] = []

    def create(self) -> TestClient:
        inner = super().create()
        prompts = self.prompts

        class Recording(TestClient):
            def __init__(self) -> None:
                pass

            async def __call__(
                self, messages: Any, context: Context, **kwargs: Any
            ) -> ModelResponse:
                prompts.append("\n".join(context.prompt))
                return await inner(messages, context, **kwargs)

        return Recording()


def scripted(*turns: list[ToolCallEvent | str] | str) -> RecordingConfig:
    events: list[BaseEvent | str] = []
    for item in turns:
        events.extend([item] if isinstance(item, str) else item)
    return RecordingConfig(*events)


@pytest.fixture
def prompts(tmp_path: Path) -> PromptManager:
    for name in [
        "content_summarizer.system.xml",
        "content_analyzer.system.xml",
        "planner.system.xml",
        "script_generation.system.xml",
        "editor.system.xml",
    ]:
        (tmp_path / name).write_text(f"<{name}>")
    return PromptManager(prompts_dir=tmp_path)


def run(
    configs: dict[str, ModelConfig], prompts: PromptManager, **kwargs: Any
) -> WorkflowResult:
    manager = AgentsManager(configs, prompts, timeout=20, **kwargs)
    return manager.run("The source content.", "Write a podcast.")


def happy_path() -> dict[str, RecordingConfig]:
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


def test_agents_write_the_script_through_handoffs(prompts: PromptManager) -> None:
    configs = happy_path()
    result = run(dict(configs), prompts)

    assert result.close_reason == "finished"
    state = result.state
    assert state.content_summary == "A summary."
    assert state.content_analysis == ANALYSIS
    assert state.execution_plans == "0. Intro\n1. Outro"
    assert state.section_scripts == {
        0: saved(script(0, "Intro", "Shorter hi")),
        1: saved(script(1, "Outro")),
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


def test_agent_prompts_show_the_shared_state(prompts: PromptManager) -> None:
    configs = happy_path()
    run(dict(configs), prompts)

    summarizer_prompt = configs[CONTENT_SUMMARIZER].prompts[0]
    assert "<content>\nThe source content.\n</content>" in summarizer_prompt

    assert "A summary." in configs[CONTENT_ANALYZER].prompts[0]

    planner_prompts = configs[PLANNER].prompts
    assert '"title": "T"' in planner_prompts[0]
    assert '"0": "Intro"' in planner_prompts[-1]

    editor_prompts = configs[EDITOR].prompts
    assert '"content": "Hi"' in editor_prompts[0]
    assert "Make it shorter." in editor_prompts[2]

    writer_prompts = configs[SCRIPT_GENERATOR].prompts
    assert "0. Intro" in writer_prompts[0]
    assert any("Make it shorter." in prompt for prompt in writer_prompts)


def test_editor_approves_after_max_feedback_rounds(prompts: PromptManager) -> None:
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

    result = run(configs, prompts)

    assert result.close_reason == "finished"
    assert result.state.section_feedbacks == {
        0: [f"Fix {n}." for n in range(MAX_FEEDBACK_ROUNDS)]
    }
    assert [e["speaker"] for e in result.transcript][-2:] == [EDITOR, PLANNER]


def test_turn_without_handoffs_stops_at_max_turns(prompts: PromptManager) -> None:
    idle = TestConfig("Thinking.", persistent=False)
    configs: dict[str, ModelConfig] = dict.fromkeys(
        [CONTENT_SUMMARIZER, CONTENT_ANALYZER, SCRIPT_GENERATOR, EDITOR], idle
    )
    configs[PLANNER] = TestConfig("Still thinking.")

    result = run(configs, prompts, max_turns=4)

    assert result.close_reason == "max_turns"
    assert result.state.section_scripts == {}


def test_failed_turn_raises(prompts: PromptManager) -> None:
    configs: dict[str, ModelConfig] = {
        name: TestConfig("unused")
        for name in [CONTENT_ANALYZER, PLANNER, SCRIPT_GENERATOR, EDITOR]
    }
    configs[CONTENT_SUMMARIZER] = TestConfig(ConnectionError("API is down"))

    with pytest.raises(
        AgentTurnError, match="ContentSummarizerAgent failed: API is down"
    ) as error:
        run(configs, prompts)
    assert isinstance(error.value.__cause__, ConnectionError)


def test_one_config_serves_every_agent(prompts: PromptManager) -> None:
    config = TestConfig("unused")
    agents = AgentsManager(config, prompts).create_agents("content")
    assert {agent.name for agent in agents} == {
        CONTENT_SUMMARIZER,
        CONTENT_ANALYZER,
        PLANNER,
        SCRIPT_GENERATOR,
        EDITOR,
    }
    assert all(agent.config is config for agent in agents)


def test_bundled_prompts_cover_every_agent() -> None:
    manager = PromptManager()
    for prompt_type in PromptType:
        assert manager.get_prompt(prompt_type)
