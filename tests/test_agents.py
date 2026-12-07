"""The agents run their real ag2 workflow here, with scripted models (TestConfig)."""

import json
from collections.abc import Mapping
from typing import Any

import pytest
from ag2.config import ModelConfig
from ag2.events import BaseEvent, ToolCallEvent
from ag2.testing import TestConfig, TrackingConfig

from neuralnoise.models import ContentAnalysis, PodcastScript, ShowNotes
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
    POST_PRODUCER,
    SCRIPT_GENERATOR,
    SPONSOR,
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


FACTS = ["The chart shows a 351-day lag.", "It came out in 2024."]

NOTES: dict[str, Any] = {
    "title": "Episode",
    "description": "About it.",
    "chapters": ["Intro", "Outro"],
    "key_takeaways": ["One"],
    "tags": ["ai"],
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


def messages_of(config: TrackingConfig) -> list[str]:
    """What each call to the model was given besides the prompt, as text."""
    return [repr(call.messages) for call in config.calls]


def run(
    configs: Mapping[str, ModelConfig],
    prompt_manager: PromptManager | None = None,
    **kwargs: Any,
) -> WorkflowResult:
    prompts = prompt_manager or PromptManager()
    manager = AgentsManager(configs, prompts, timeout=20, **kwargs)
    return manager.run("The source content.", "Write a podcast.")


def post_producer() -> TrackingConfig:
    return scripted(turn("publish_show_notes", show_notes=NOTES))


def happy_path() -> dict[str, TrackingConfig]:
    return {
        CONTENT_SUMMARIZER: scripted(
            turn("submit_content_summary", summary="A summary.", facts=FACTS),
            # Its answer to the script generator's question, outside the workflow.
            "Alice wrote it.",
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
            # A question and the section in one turn: the question is no handoff.
            [
                ToolCallEvent(
                    "ask_content_summarizer_agent",
                    arguments=json.dumps({"question": "Who wrote it?"}),
                ),
                *turn(
                    "write_podcast_section_script", podcast_script=script(0, "Intro")
                ),
            ],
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
        POST_PRODUCER: post_producer(),
    }


def test_agents_write_the_script_through_handoffs() -> None:
    configs = happy_path()
    result = run(configs)

    assert result.close_reason == "finished"
    state = result.state
    assert state.content_summary == "A summary."
    assert state.content_facts == FACTS
    assert state.content_analysis == ContentAnalysis.model_validate(ANALYSIS)
    assert state.execution_plans == "0. Intro\n1. Outro"
    assert state.section_scripts == {
        0: PodcastScript.model_validate(script(0, "Intro", "Shorter hi")),
        1: PodcastScript.model_validate(script(1, "Outro")),
    }
    assert state.section_feedbacks == {0: ["Make it shorter."]}
    assert state.current_section_index == 1
    assert state.show_notes == ShowNotes.model_validate(NOTES)

    speakers = [entry["speaker"] for entry in result.transcript]
    assert speakers == [
        "Producer",
        CONTENT_SUMMARIZER,
        CONTENT_ANALYZER,
        PLANNER,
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
        POST_PRODUCER,
    ]
    assert result.transcript[0]["text"] == "Write a podcast."


def test_agent_prompts_show_the_shared_state() -> None:
    configs = happy_path()
    run(configs)

    summarizer_prompt = prompts_of(configs[CONTENT_SUMMARIZER])[0]
    assert "<content>\nThe source content.\n</content>" in summarizer_prompt

    analyzer_prompt = prompts_of(configs[CONTENT_ANALYZER])[0]
    assert "<content-summary>\nA summary.\n</content-summary>" in analyzer_prompt
    assert "351-day lag" in analyzer_prompt

    planner_prompts = prompts_of(configs[PLANNER])
    assert '"title": "T"' in planner_prompts[0]
    assert '"0": "Intro"' in planner_prompts[-1]

    editor_prompts = prompts_of(configs[EDITOR])
    assert '"content": "Hi"' in editor_prompts[0]
    assert "Make it shorter." in editor_prompts[2]
    assert all("351-day lag" in prompt for prompt in editor_prompts)

    writer_prompts = prompts_of(configs[SCRIPT_GENERATOR])
    assert "0. Intro" in writer_prompts[0]
    assert any("Make it shorter." in prompt for prompt in writer_prompts)
    assert all("A summary." in prompt for prompt in writer_prompts)
    assert all("351-day lag" in prompt for prompt in writer_prompts)
    assert "<previous-section>\nnull\n</previous-section>" in writer_prompts[0]
    outro_prompt = next(
        prompt for prompt in writer_prompts if "<current-section-index>\n1\n" in prompt
    )
    previous = outro_prompt.rsplit("<previous-section>\n", 1)[1]
    assert '"content": "Shorter hi"' in previous.split("</previous-section>")[0]

    post_producer_prompt = prompts_of(configs[POST_PRODUCER])[0]
    assert '"content": "Shorter hi"' in post_producer_prompt
    assert post_producer_prompt.index('"Intro"') < post_producer_prompt.index('"Outro"')


def test_script_generator_gets_content_answers_within_its_turn() -> None:
    configs = happy_path()
    result = run(configs)

    summarizer = configs[CONTENT_SUMMARIZER]
    # The content is read twice: for the summary and for the one question.
    assert len(summarizer.calls) == 3
    question = summarizer.calls[-1]
    assert "<content>\nThe source content.\n</content>" in "\n".join(question.prompt)
    assert not question.tools
    assert "Who wrote it?" in messages_of(summarizer)[-1]

    # The answer comes back as the result of the tool, and the section written in
    # the same turn goes to the editor.
    writer_turn = messages_of(configs[SCRIPT_GENERATOR])[1]
    assert "Alice wrote it." in writer_turn
    routing = [entry["routing"] for entry in result.transcript]
    assert "ask_content_summarizer_agent" not in repr(routing)
    assert routing[4]["tool"] == "write_podcast_section_script"


def test_editor_approves_after_max_feedback_rounds() -> None:
    rounds = MAX_FEEDBACK_ROUNDS + 1
    configs: dict[str, ModelConfig] = {
        CONTENT_SUMMARIZER: scripted(
            turn("submit_content_summary", summary="S", facts=[])
        ),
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
        POST_PRODUCER: post_producer(),
    }

    result = run(configs)

    assert result.close_reason == "finished"
    assert result.state.section_feedbacks == {
        0: [f"Fix {n}." for n in range(MAX_FEEDBACK_ROUNDS)]
    }
    assert [e["speaker"] for e in result.transcript][-3:] == [
        EDITOR,
        PLANNER,
        POST_PRODUCER,
    ]


def test_turn_without_handoffs_stops_at_max_turns() -> None:
    idle = TestConfig("Thinking.", persistent=False)
    configs: dict[str, ModelConfig] = dict.fromkeys(
        [CONTENT_SUMMARIZER, CONTENT_ANALYZER, SCRIPT_GENERATOR, EDITOR, POST_PRODUCER],
        idle,
    )
    configs[PLANNER] = TestConfig("Still thinking.")

    result = run(configs, max_turns=4)

    assert result.close_reason == "max_turns"
    assert result.state.section_scripts == {}


def test_failed_turn_raises() -> None:
    configs: dict[str, ModelConfig] = {
        name: TestConfig("unused")
        for name in [CONTENT_ANALYZER, PLANNER, SCRIPT_GENERATOR, EDITOR, POST_PRODUCER]
    }
    configs[CONTENT_SUMMARIZER] = TestConfig(ConnectionError("API is down"))

    with pytest.raises(
        AgentTurnError, match="ContentSummarizerAgent failed: API is down"
    ) as error:
        run(configs)
    assert isinstance(error.value.__cause__, ConnectionError)


@pytest.mark.parametrize("sponsor_break", [False, True])
def test_one_config_serves_every_agent(sponsor_break: bool) -> None:
    config = TestConfig("unused")
    manager = AgentsManager(config, PromptManager(), sponsor_break=sponsor_break)
    agents = manager.create_agents("content")
    expected = {
        CONTENT_SUMMARIZER,
        CONTENT_ANALYZER,
        PLANNER,
        SCRIPT_GENERATOR,
        EDITOR,
        POST_PRODUCER,
    }
    assert {agent.name for agent in agents} == (
        expected | {SPONSOR} if sponsor_break else expected
    )
    assert all(agent.config is config for agent in agents)


def test_sponsor_agent_writes_the_sponsor_break() -> None:
    configs: dict[str, TrackingConfig] = {
        CONTENT_SUMMARIZER: scripted(
            turn("submit_content_summary", summary="S", facts=[])
        ),
        CONTENT_ANALYZER: scripted(
            turn("save_content_analysis", content_analysis=ANALYSIS)
        ),
        PLANNER: scripted(
            turn(
                "generate_execution_plan",
                execution_plans="0. Intro\n1. Sponsor break\n2. Outro",
            ),
            turn("request_sponsor_break", section_index=1),
            turn("update_current_section_index", section_index=2),
            turn("wrap_up_podcast"),
        ),
        SCRIPT_GENERATOR: scripted(
            turn("write_podcast_section_script", podcast_script=script(0, "Intro")),
            turn("write_podcast_section_script", podcast_script=script(2, "Outro")),
        ),
        EDITOR: scripted(
            turn("mark_section_as_approved"), turn("mark_section_as_approved")
        ),
        # A wrong section_id: the sponsor break is saved as the current section.
        SPONSOR: scripted(
            turn(
                "write_sponsor_segment",
                podcast_script=script(7, "Sponsor break", "Thanks, Acme!"),
            )
        ),
        POST_PRODUCER: post_producer(),
    }

    result = run(
        configs, PromptManager(sponsors="Acme sells rockets"), sponsor_break=True
    )

    assert result.close_reason == "finished"
    assert result.state.section_scripts[1] == PodcastScript.model_validate(
        script(1, "Sponsor break", "Thanks, Acme!")
    )
    assert sorted(result.state.section_scripts) == [0, 1, 2]
    speakers = [entry["speaker"] for entry in result.transcript]
    assert speakers[speakers.index(SPONSOR) - 1 : speakers.index(SPONSOR) + 2] == [
        PLANNER,
        SPONSOR,
        PLANNER,
    ]

    sponsor_prompt = prompts_of(configs[SPONSOR])[0]
    assert "Acme sells rockets" in sponsor_prompt
    assert "<previous-section>" in sponsor_prompt
    assert '"section_title": "Intro"' in sponsor_prompt
