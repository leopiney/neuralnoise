import json
from pathlib import Path
from typing import Any, ClassVar

import pytest
from ag2.config import OpenAIConfig
from pydub import AudioSegment

from neuralnoise.models import PodcastScript, SharedContext, Speaker, StudioConfig
from neuralnoise.prompt_manager import PromptType
from neuralnoise.studio import generate as generate_module
from neuralnoise.studio import studio as studio_module
from neuralnoise.studio.agents.agents_manager import WorkflowResult
from neuralnoise.studio.generate import generate_podcast_episode
from neuralnoise.studio.studio import PodcastStudio


class FakeAgentsManager:
    sections: ClassVar[dict[int, PodcastScript]] = {
        n: PodcastScript(section_id=n, section_title=f"S{n}", segments=[])
        for n in (10, 2)
    }

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.calls: list[tuple[str, str]] = []

    def run(self, content: str, initial_message: str) -> WorkflowResult:
        self.calls.append((content, initial_message))
        return WorkflowResult(
            state=SharedContext(section_scripts=self.sections),
            transcript=[{"speaker": "Producer", "text": initial_message}],
            close_reason="finished",
        )


@pytest.fixture
def studio(
    tmp_path: Path, studio_config: StudioConfig, monkeypatch: pytest.MonkeyPatch
) -> PodcastStudio:
    monkeypatch.setattr(studio_module, "AgentsManager", FakeAgentsManager)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    return PodcastStudio(work_dir=tmp_path / "work", config=studio_config)


def test_studio_prepares_prompts_and_agents(studio: PodcastStudio) -> None:
    manager = studio.agents_manager
    assert isinstance(manager, FakeAgentsManager)
    config = manager.kwargs["config"]
    assert isinstance(config, OpenAIConfig)
    assert config.model == "gpt-4o"
    assert "Test Show" in manager.kwargs["prompt_manager"].get_prompt(
        PromptType.USER_MESSAGE
    )


def test_generate_script_runs_the_agents(studio: PodcastStudio) -> None:
    script = studio.generate_script("Some content")

    assert set(script["sections"]) == {"2", "10"}
    assert script["messages"][0]["speaker"] == "Producer"
    assert (studio.work_dir / "final_state.json").exists()
    manager = studio.agents_manager
    assert isinstance(manager, FakeAgentsManager)
    content, message = manager.calls[0]
    assert content == "Some content"
    assert "Test Show" in message


def test_generate_script_fails_without_sections(
    studio: PodcastStudio, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(FakeAgentsManager, "sections", {})
    with pytest.raises(RuntimeError, match="did not write any section"):
        studio.generate_script("Some content")


def test_generate_podcast_from_script(
    studio: PodcastStudio, monkeypatch: pytest.MonkeyPatch
) -> None:
    spoken: list[tuple[str, str, Path]] = []

    def fake_tts(text: str, speaker: Speaker, output_path: Path) -> AudioSegment:
        spoken.append((text, speaker.name, output_path))
        return AudioSegment.silent(duration=1000)

    monkeypatch.setattr(studio_module, "generate_audio_segment", fake_tts)
    script = {
        "sections": {
            "10": {"segments": [{"id": 1, "speaker": "speaker2", "content": "Bye"}]},
            "9": {
                "segments": [
                    {
                        "id": 1,
                        "speaker": "speaker1",
                        "content": "¡Hola!",
                        "blank_duration": 0.5,
                    }
                ]
            },
        }
    }

    podcast = studio.generate_podcast_from_script(script)

    assert [(text, name) for text, name, _ in spoken] == [
        ("Hola!", "Zach"),
        ("Bye", "Emily"),
    ]
    assert spoken[0][2].name.startswith("9_1_")
    assert len(podcast) == 2500


class FakeStudio:
    def __init__(self, work_dir: Path, config: StudioConfig) -> None:
        self.work_dir = work_dir
        self.generated: list[str] = []

    def generate_script(self, content: str) -> dict[str, Any]:
        self.generated.append(content)
        return {"sections": {}, "messages": None}

    def generate_podcast_from_script(self, script: dict[str, Any]) -> AudioSegment:
        return AudioSegment.silent(duration=10)


@pytest.fixture
def fake_studio(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(generate_module, "PodcastStudio", FakeStudio)


@pytest.mark.usefixtures("fake_studio")
def test_generate_episode_only_script_from_config_file(
    tmp_path: Path, studio_config: StudioConfig
) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(studio_config.model_dump_json())

    result = generate_podcast_episode(
        "ep", "content", config=str(config_path), only_script=True
    )

    assert result is None
    script_path = tmp_path / "output" / "ep" / "script.json"
    assert json.loads(script_path.read_text()) == {"sections": {}, "messages": None}


@pytest.mark.usefixtures("fake_studio")
def test_generate_episode_exports_audio_from_cached_script(
    tmp_path: Path, studio_config: StudioConfig
) -> None:
    output_dir = tmp_path / "output" / "ep"
    output_dir.mkdir(parents=True)
    (output_dir / "script.json").write_text('{"sections": {}}')

    podcast = generate_podcast_episode("ep", "content", config=studio_config)

    assert podcast is not None
    assert (output_dir / "output.wav").exists()
