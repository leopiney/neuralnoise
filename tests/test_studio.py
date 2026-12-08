import json
from pathlib import Path
from typing import Any, ClassVar

import pytest
from mutagen.id3 import ID3
from pydub import AudioSegment

from neuralnoise.extract import extract_content
from neuralnoise.llm import AnyLLMConfig
from neuralnoise.models import (
    DEFAULT_LLM_MODEL,
    AudioSettings,
    LLMSettings,
    PodcastScript,
    SharedContext,
    ShowNotes,
    Speaker,
    Sponsor,
    StudioConfig,
)
from neuralnoise.prompt_manager import PromptType
from neuralnoise.studio import generate as generate_module
from neuralnoise.studio import studio as studio_module
from neuralnoise.studio.agents.agents_manager import WorkflowResult
from neuralnoise.studio.agents.state import (
    AGENT_NAMES,
    CONTENT_CURATOR,
    EDITOR,
    MEDIA_DESCRIBER,
)
from neuralnoise.studio.generate import generate_podcast_episode
from neuralnoise.studio.studio import (
    PodcastStudio,
    create_prompt_manager,
    curate_content,
    describe_media,
    model_configs,
)
from neuralnoise.utils import package_root

NOTES = ShowNotes(
    title="Episode",
    description="About it.",
    chapters=["Intro"],
    key_takeaways=["One"],
    tags=["ai"],
)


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
            state=SharedContext(section_scripts=self.sections, show_notes=NOTES),
            transcript=[{"speaker": "Producer", "text": initial_message}],
            close_reason="finished",
        )


@pytest.fixture
def studio(
    tmp_path: Path, studio_config: StudioConfig, monkeypatch: pytest.MonkeyPatch
) -> PodcastStudio:
    monkeypatch.setattr(studio_module, "AgentsManager", FakeAgentsManager)
    return PodcastStudio(work_dir=tmp_path / "work", config=studio_config)


def test_studio_prepares_prompts_and_agents(studio: PodcastStudio) -> None:
    manager = studio.agents_manager
    assert isinstance(manager, FakeAgentsManager)
    configs = manager.kwargs["config"]
    assert set(configs) == set(AGENT_NAMES)
    assert {config.model for config in configs.values()} == {DEFAULT_LLM_MODEL}
    assert "Test Show" in manager.kwargs["prompt_manager"].get_prompt(
        PromptType.USER_MESSAGE
    )
    assert manager.kwargs["sponsor_break"] is False


def test_studio_with_sponsors_adds_a_sponsor_break(
    tmp_path: Path, studio_config: StudioConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(studio_module, "AgentsManager", FakeAgentsManager)
    studio_config.sponsors = [
        Sponsor(name="Acme", about="Rockets", call_to_action="acme.com/nn")
    ]
    studio = PodcastStudio(work_dir=tmp_path, config=studio_config)

    manager = studio.agents_manager
    assert isinstance(manager, FakeAgentsManager)
    assert manager.kwargs["sponsor_break"] is True
    assert "acme.com/nn" in studio.prompt_manager.get_prompt(PromptType.SPONSOR)


def test_curate_content_runs_the_curator(
    tmp_path: Path, studio_config: StudioConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    curators: list[tuple[str, str, str]] = []

    class FakeCurator:
        def __init__(self, system_prompt: str, config: AnyLLMConfig) -> None:
            self.system_prompt = system_prompt
            self.model = config.model

        async def curate(self, topic: str) -> str:
            curators.append((self.system_prompt, topic, self.model))
            return f"sources about {topic}"

    monkeypatch.setattr(studio_module, "ContentCurator", FakeCurator)
    studio_config.llm.agent_models = {CONTENT_CURATOR: "gemini:gemini-3.8-flash"}
    config_path = tmp_path / "config.json"
    config_path.write_text(studio_config.model_dump_json())

    assert curate_content("Rust", config_path) == "sources about Rust"
    system_prompt, topic, model = curators[0]
    assert topic == "Rust"
    assert model == "gemini:gemini-3.8-flash"
    assert "Test Show" in system_prompt


class FakeDescriber:
    seen: ClassVar[list[tuple[str, str, str]]] = []

    def __init__(self, system_prompt: str, config: AnyLLMConfig) -> None:
        self.system_prompt = system_prompt
        self.model = config.model

    async def describe(self, content: str) -> str:
        self.seen.append((self.system_prompt, content, self.model))
        return content.replace("![a](https://x/a.png)", "<figure>A chart.</figure>")


def test_describe_media_uses_the_describer(
    studio_config: StudioConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(studio_module, "MediaDescriber", FakeDescriber)
    studio_config.llm.agent_models = {MEDIA_DESCRIBER: "gemini:gemini-3.8-flash"}

    content = describe_media("Text ![a](https://x/a.png)", studio_config)

    assert content == "Text <figure>A chart.</figure>"
    system_prompt, _, model = FakeDescriber.seen[-1]
    assert model == "gemini:gemini-3.8-flash"
    assert "the eyes of a podcast team" in system_prompt


def test_describe_media_turned_off_removes_the_media(
    studio_config: StudioConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(studio_module, "MediaDescriber", None)
    studio_config.describe_media = False

    assert describe_media("Text ![a](https://x/a.png).", studio_config) == "Text ."


def test_describe_media_turned_off_removes_pdf_figures(
    studio_config: StudioConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(studio_module, "MediaDescriber", None)
    studio_config.describe_media = False
    content = extract_content(Path(__file__).parent / "fixtures" / "figure.pdf")

    stripped = describe_media(content, studio_config)

    assert "Figure 1: Revenue per quarter." in stripped
    assert "![" not in stripped
    assert "data:" not in stripped


def test_model_configs_override_the_model_per_agent() -> None:
    settings = LLMSettings(
        model="openai:gpt-6-luna", agent_models={EDITOR: "openai:gpt-6.2-sol"}
    )

    configs = model_configs(settings)

    assert configs[EDITOR].model == "openai:gpt-6.2-sol"
    assert configs[CONTENT_CURATOR].model == "openai:gpt-6-luna"


def test_model_configs_reject_unknown_agents() -> None:
    settings = LLMSettings(agent_models={"EditorBot": "openai:gpt-6.2-sol"})
    with pytest.raises(ValueError, match="EditorBot"):
        model_configs(settings)


def test_generate_script_runs_the_agents(studio: PodcastStudio) -> None:
    script = studio.generate_script("Some content")

    assert set(script["sections"]) == {"2", "10"}
    assert script["show_notes"]["title"] == "Episode"
    assert script["messages"][0]["speaker"] == "Producer"
    assert (studio.work_dir / "final_state.json").exists()
    manager = studio.agents_manager
    assert isinstance(manager, FakeAgentsManager)
    content, message = manager.calls[0]
    assert content == "Some content"
    assert "Test Show" in message


def test_generate_script_drops_embedded_images(studio: PodcastStudio) -> None:
    studio.generate_script("A ![](data:image/png;base64,AAAA) B ![c](https://x/c.png)")

    manager = studio.agents_manager
    assert isinstance(manager, FakeAgentsManager)
    content, _ = manager.calls[0]
    assert content == "A  B ![c](https://x/c.png)"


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
    sections = studio.record_sections(script)
    assert [len(section) for section in sections] == [1500, 1000]


class FakeStudio:
    # The real mixing, on the fake recordings below.
    mix = PodcastStudio.mix

    def __init__(self, work_dir: Path, config: StudioConfig) -> None:
        self.work_dir = work_dir
        self.config = config
        self.generated: list[str] = []

    def generate_script(self, content: str) -> dict[str, Any]:
        self.generated.append(content)
        return {
            "sections": {},
            "show_notes": NOTES.model_dump(),
            "messages": None,
        }

    def record_sections(self, script: dict[str, Any]) -> list[AudioSegment]:
        return [AudioSegment.silent(duration=1000), AudioSegment.silent(duration=2000)]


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
    output_dir = tmp_path / "output" / "ep"
    script = json.loads((output_dir / "script.json").read_text())
    assert script["show_notes"]["title"] == "Episode"
    assert (output_dir / "show_notes.md").read_text() == NOTES.to_markdown()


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


FORMAT_PROMPTS = (PromptType.PLANNER, PromptType.SCRIPT_GENERATOR, PromptType.EDITOR)


def format_prompts(config: StudioConfig, format: str) -> dict[PromptType, str]:
    config = config.model_copy(deep=True)
    config.show.format = format  # type: ignore[assignment]
    manager = create_prompt_manager(config)
    return {prompt_type: manager.get_prompt(prompt_type) for prompt_type in PromptType}


def test_prompts_follow_the_episode_format(studio_config: StudioConfig) -> None:
    by_format = {
        format: format_prompts(studio_config, format)
        for format in ("conversation", "interview", "narrative")
    }

    for prompt_type in FORMAT_PROMPTS:
        prompts = {
            format: prompts[prompt_type] for format, prompts in by_format.items()
        }
        assert len(set(prompts.values())) == 3, prompt_type
        for format, prompt in prompts.items():
            assert f'format="{format}"' in prompt
            others = {"conversation", "interview", "narrative"} - {format}
            assert not any(f'format="{other}"' in prompt for other in others)
    narrative = by_format["narrative"][PromptType.SCRIPT_GENERATOR]
    assert "single narrator, speaker1" in narrative
    assert '"speaker": "speaker2"' not in narrative
    assert (
        '"speaker": "speaker2"'
        in by_format["conversation"][PromptType.SCRIPT_GENERATOR]
    )


def test_narrative_prompts_name_the_only_speaker(studio_config: StudioConfig) -> None:
    config = studio_config.model_copy(deep=True)
    config.show.format = "narrative"
    config.speakers = {"narrator": config.speakers["speaker1"]}

    prompt = create_prompt_manager(config).get_prompt(PromptType.SCRIPT_GENERATOR)

    assert "single narrator, narrator" in prompt
    assert "speaker1" not in prompt and "speaker2" not in prompt


def test_script_with_an_unknown_speaker_fails_before_tts(
    studio: PodcastStudio, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        studio_module,
        "generate_audio_segment",
        lambda text, *_, **__: calls.append(text),
    )
    script = {
        "sections": {
            "0": {"segments": [{"id": 1, "speaker": "speaker1", "content": "Hi"}]},
            "1": {"segments": [{"id": 1, "speaker": "speaker3", "content": "Who?"}]},
        }
    }

    with pytest.raises(ValueError, match=r"speakers \['speaker3'\]"):
        studio.generate_podcast_from_script(script)
    assert calls == []


def test_two_speaker_config_and_cached_script_keep_working(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A configuration and a script.json written before episode formats existed."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(studio_module, "AgentsManager", FakeAgentsManager)
    spoken: list[str] = []

    def fake_tts(text: str, speaker: Speaker, output_path: Path) -> AudioSegment:
        spoken.append(speaker.name)
        return AudioSegment.silent(duration=100)

    monkeypatch.setattr(studio_module, "generate_audio_segment", fake_tts)
    config = json.loads((package_root / "default_config.json").read_text())
    del config["show"]["format"]
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    output_dir = tmp_path / "output" / "old"
    output_dir.mkdir(parents=True)
    segments = [
        {"id": 1, "speaker": "speaker1", "content": "Hi", "type": "narrative"},
        {"id": 2, "speaker": "speaker2", "content": "Hey", "type": "reaction"},
    ]
    (output_dir / "script.json").write_text(
        json.dumps({"sections": {"0": {"section_id": 0, "segments": segments}}})
    )

    podcast = generate_podcast_episode("old", "content", config=str(config_path))

    assert podcast is not None
    assert spoken == ["Zach", "Emily"]
    assert StudioConfig.model_validate(config).show.format == "conversation"


@pytest.mark.usefixtures("fake_studio")
def test_generate_episode_tags_the_mp3_with_the_show_notes(
    tmp_path: Path, studio_config: StudioConfig
) -> None:
    output_dir = tmp_path / "output" / "ep"
    output_dir.mkdir(parents=True)
    notes = NOTES.model_copy(update={"chapters": ["Intro", "Deep dive", "Unused"]})
    script = {"sections": {}, "show_notes": notes.model_dump()}
    (output_dir / "script.json").write_text(json.dumps(script))

    generate_podcast_episode("ep", "content", config=studio_config, format="mp3")

    tags = ID3(output_dir / "output.mp3")
    assert tags.version == (2, 3, 0)
    assert tags["TIT2"].text == ["Episode"]
    assert tags.getall("COMM")[0].text == ["About it."]
    chapters = [
        (chap.sub_frames["TIT2"].text[0], chap.start_time, chap.end_time)
        for chap in sorted(tags.getall("CHAP"), key=lambda chap: chap.start_time)
    ]
    assert chapters == [("Intro", 0, 1000), ("Deep dive", 1000, 3000)]
    assert tags.getall("CTOC")[0].child_element_ids == ["chp1", "chp2"]


@pytest.mark.usefixtures("fake_studio")
def test_mp3_chapters_include_the_music(
    tmp_path: Path, studio_config: StudioConfig
) -> None:
    output_dir = tmp_path / "output" / "ep"
    output_dir.mkdir(parents=True)
    notes = NOTES.model_copy(update={"chapters": ["Intro", "Deep dive"]})
    script = {"sections": {}, "show_notes": notes.model_dump()}
    (output_dir / "script.json").write_text(json.dumps(script))
    for name, duration in (("intro", 500), ("outro", 700), ("sting", 200)):
        AudioSegment.silent(duration=duration).export(tmp_path / f"{name}.wav", "wav")
    studio_config.audio = AudioSettings(
        intro=Path("intro.wav"),
        outro=Path("outro.wav"),
        section_transition=Path("sting.wav"),
    )

    podcast = generate_podcast_episode(
        "ep", "content", config=studio_config, format="mp3"
    )

    assert podcast is not None
    assert len(podcast) == 500 + 1000 + 200 + 2000 + 700
    chapters = sorted(
        (chap.start_time, chap.end_time)
        for chap in ID3(output_dir / "output.mp3").getall("CHAP")
    )
    assert chapters == [(0, 1500), (1500, 4400)]


@pytest.mark.usefixtures("fake_studio")
def test_generate_episode_leaves_an_mp3_without_show_notes_untagged(
    tmp_path: Path, studio_config: StudioConfig
) -> None:
    output_dir = tmp_path / "output" / "ep"
    output_dir.mkdir(parents=True)
    (output_dir / "script.json").write_text('{"sections": {}}')

    generate_podcast_episode("ep", "content", config=studio_config, format="ogg")
    generate_podcast_episode("ep", "content", config=studio_config, format="mp3")

    assert (output_dir / "output.ogg").exists()
    assert "TIT2" not in ID3(output_dir / "output.mp3")
