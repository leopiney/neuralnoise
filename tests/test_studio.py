import json
from pathlib import Path
from typing import Any

import pytest
from autogen import ChatResult
from pydub import AudioSegment

from neuralnoise.models import SharedContext, Speaker, StudioConfig
from neuralnoise.studio import generate as generate_module
from neuralnoise.studio import studio as studio_module
from neuralnoise.studio.generate import generate_podcast_episode
from neuralnoise.studio.studio import ChatResultEncoder, PodcastStudio


def test_chat_result_encoder() -> None:
    chat = ChatResult(chat_history=[{"content": "hi"}], summary="s", cost={})
    encoded = json.loads(json.dumps({"chat": chat}, cls=ChatResultEncoder))
    assert encoded == {
        "chat": {"chat_history": [{"content": "hi"}], "summary": "s", "cost": {}}
    }
    with pytest.raises(TypeError):
        json.dumps({"x": object()}, cls=ChatResultEncoder)


class FakeAgentsManager:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.messages: list[str] = []

    def run_swarm_chat(self, message: str) -> tuple[ChatResult, SharedContext, None]:
        self.messages.append(message)
        state = SharedContext(section_scripts={1: {"segments": []}})
        return ChatResult(chat_history=[], summary="done"), state, None


@pytest.fixture
def studio(
    tmp_path: Path, studio_config: StudioConfig, monkeypatch: pytest.MonkeyPatch
) -> PodcastStudio:
    monkeypatch.setattr(studio_module, "AgentsManager", FakeAgentsManager)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    return PodcastStudio(work_dir=tmp_path / "work", config=studio_config)


def test_studio_prepares_prompts_and_agents(studio: PodcastStudio) -> None:
    assert isinstance(studio.agents_manager, FakeAgentsManager)
    llm = studio.agents_manager.kwargs["llm_config"]["config_list"][0]
    assert llm["api_key"] == "sk-test"
    assert studio.language == "English"


def test_generate_script_runs_the_swarm(studio: PodcastStudio) -> None:
    script = studio.generate_script("Some content")

    assert script["sections"] == {"1": {"segments": []}}
    assert script["messages"]["summary"] == "done"
    assert (studio.work_dir / "final_state.json").exists()
    manager = studio.agents_manager
    assert isinstance(manager, FakeAgentsManager)
    assert str(studio.work_dir / "content.md") in manager.messages[0]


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
            "2": {"segments": [{"id": 1, "speaker": "speaker2", "content": "Bye"}]},
            "1": {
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
    assert spoken[0][2].name.startswith("1_1_")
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
def test_generate_episode_requires_config() -> None:
    with pytest.raises(ValueError, match="No studio configuration"):
        generate_podcast_episode("ep", "content")


@pytest.mark.usefixtures("fake_studio")
def test_generate_episode_only_script_from_config_file(
    tmp_path: Path, studio_config: StudioConfig
) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(studio_config.model_dump_json())

    result = generate_podcast_episode(
        "ep", "content", config_path=config_path, only_script=True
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
