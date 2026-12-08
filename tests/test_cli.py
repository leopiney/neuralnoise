import json
import shutil
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from neuralnoise import cli, tts
from neuralnoise.models import StudioConfig
from neuralnoise.utils import package_root

runner = CliRunner()


@pytest.fixture(autouse=True)
def in_tmp_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    # Set, then deleted, so the teardown also removes a key `nn init` saved.
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ELEVENLABS_API_KEY"):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)
    return tmp_path


@pytest.fixture
def config_file(in_tmp_dir: Path) -> Path:
    path = in_tmp_dir / "neuralnoise.json"
    path.write_text((package_root / "default_config.json").read_text())
    return path


def test_list_without_output_folder() -> None:
    result = runner.invoke(cli.app, ["list"])
    assert result.exit_code == 0
    assert "does not exist" in result.output


def test_list_with_empty_output_folder(in_tmp_dir: Path) -> None:
    (in_tmp_dir / "output").mkdir()
    result = runner.invoke(cli.app, ["list"])
    assert "No episodes found in the 'output' folder." in result.output


def test_list_shows_episodes(in_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (in_tmp_dir / "output" / "no-audio").mkdir(parents=True)
    good = in_tmp_dir / "output" / "good"
    good.mkdir()
    (good / "output.wav").write_bytes(b"")
    broken = in_tmp_dir / "output" / "broken"
    broken.mkdir()
    (broken / "output.mp3").write_bytes(b"")

    lengths = {"output.wav": 90.0, "output.mp3": -1.0}
    monkeypatch.setattr(cli, "get_audio_length", lambda path: lengths[path.name])

    result = runner.invoke(cli.app, ["list"])

    assert result.exit_code == 0
    assert "good" in result.output
    assert "1.50" in result.output
    assert "No audio file" in result.output
    assert "broken" not in result.output


def test_list_finds_every_format(
    in_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for extension in ("wav", "mp3", "ogg"):
        episode = in_tmp_dir / "output" / f"ep-{extension}"
        episode.mkdir(parents=True)
        (episode / f"output.{extension}").write_bytes(b"")
    monkeypatch.setattr(cli, "get_audio_length", lambda path: 60.0)

    result = runner.invoke(cli.app, ["list"])

    for extension in ("wav", "mp3", "ogg"):
        assert f"output.{extension}" in result.output
    assert "No audio file" not in result.output


def test_list_with_only_invalid_audio(
    in_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = in_tmp_dir / "output" / "broken"
    broken.mkdir(parents=True)
    (broken / "output.mp3").write_bytes(b"")
    monkeypatch.setattr(cli, "get_audio_length", lambda path: -1.0)

    result = runner.invoke(cli.app, ["list"])
    assert "No valid episodes found." in result.output


def test_get_audio_length_of_undecodable_file(in_tmp_dir: Path) -> None:
    path = in_tmp_dir / "bad.mp3"
    path.write_bytes(b"not audio")
    assert cli.get_audio_length(path) == -1.0


@pytest.mark.usefixtures("config_file")
def test_generate_requires_input() -> None:
    result = runner.invoke(cli.app, ["generate", "--name", "ep"])
    assert result.exit_code == 1
    assert "No input provided" in result.output


@pytest.mark.usefixtures("config_file")
def test_generate_reports_unreadable_sources() -> None:
    result = runner.invoke(cli.app, ["generate", "--name", "ep", "not-a-source"])
    assert result.exit_code == 1
    assert "Invalid input: not-a-source" in result.output


@pytest.mark.usefixtures("config_file")
def test_generate_extracts_then_reuses_content(
    in_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, str, StudioConfig, str, bool]] = []

    def fake_generate(
        name: str, content: str, config: StudioConfig, format: str, only_script: bool
    ) -> None:
        calls.append((name, content, config, format, only_script))

    monkeypatch.setattr(cli, "extract_content", lambda inputs: f"from {inputs}")
    monkeypatch.setattr(
        cli, "describe_media", lambda content, config: f"{content}, with {config}"
    )
    monkeypatch.setattr(cli, "generate_podcast_episode", fake_generate)

    first = runner.invoke(cli.app, ["generate", "--name", "ep", "a.txt"])
    assert first.exit_code == 0, first.output
    second = runner.invoke(
        cli.app,
        ["generate", "--name", "ep", "--only-script", "--format", "mp3", "b.txt"],
    )
    assert second.exit_code == 0, second.output

    content = "from ['a.txt'], with neuralnoise.json"
    assert (in_tmp_dir / "output" / "ep" / "content.md").read_text() == content
    config = load(in_tmp_dir / "neuralnoise.json")
    assert calls == [
        ("ep", content, config, "wav", False),
        ("ep", content, config, "mp3", True),
    ]
    assert config.audio is None


@pytest.mark.usefixtures("config_file")
def test_generate_rejects_unknown_formats(monkeypatch: pytest.MonkeyPatch) -> None:
    generate = MagicMock()
    monkeypatch.setattr(cli, "generate_podcast_episode", generate)

    result = runner.invoke(
        cli.app, ["generate", "--name", "ep", "--format", "flac", "a.txt"]
    )

    assert result.exit_code == 2
    generate.assert_not_called()


@pytest.mark.usefixtures("config_file")
def test_generate_curates_content_about_a_topic(
    in_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    curated: list[tuple[str, Path]] = []

    def fake_curate(topic: str, config: Path) -> str:
        curated.append((topic, config))
        return f"sources about {topic}"

    monkeypatch.setattr(cli, "extract_content", lambda inputs: f"from {inputs}")
    monkeypatch.setattr(cli, "curate_content", fake_curate)
    monkeypatch.setattr(cli, "generate_podcast_episode", MagicMock())

    result = runner.invoke(
        cli.app, ["generate", "--name", "ep", "--topic", "Rust", "a.txt"]
    )

    assert result.exit_code == 0, result.output
    assert curated == [("Rust", Path("neuralnoise.json"))]
    assert (in_tmp_dir / "output" / "ep" / "content.md").read_text() == (
        "from ['a.txt']\n\nsources about Rust"
    )


def test_generate_fails_fast_on_missing_audio_files(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extract = MagicMock()
    monkeypatch.setattr(cli, "extract_content", extract)
    config = load(config_file).model_dump(mode="json")
    config["audio"] = {"intro": "music/intro.mp3"}
    config_file.write_text(json.dumps(config))

    result = runner.invoke(cli.app, ["generate", "--name", "ep", "a.txt"])

    assert result.exit_code == 1
    assert "Audio files not found: music/intro.mp3" in result.output
    extract.assert_not_called()


def test_generate_music_options_override_the_config(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    generate = MagicMock()
    monkeypatch.setattr(cli, "extract_content", lambda inputs: "content")
    monkeypatch.setattr(cli, "describe_media", lambda content, config: content)
    monkeypatch.setattr(cli, "generate_podcast_episode", generate)
    config = load(config_file).model_dump(mode="json")
    config["audio"] = {"outro_prompt": "Piano", "music_volume_db": -12}
    config_file.write_text(json.dumps(config))
    (config_file.parent / "outro.wav").write_bytes(b"")

    options = ["--intro-prompt", "Synth jingle", "--outro", "outro.wav"]
    result = runner.invoke(cli.app, ["generate", "--name", "ep", "a.txt", *options])

    assert result.exit_code == 0, result.output
    audio = generate.call_args.kwargs["config"].audio
    assert audio.intro_prompt == "Synth jingle"
    assert audio.outro == Path("outro.wav")
    assert audio.outro_prompt == "Piano"
    assert audio.music_volume_db == -12


def test_generate_fails_fast_on_a_missing_music_option(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extract = MagicMock()
    monkeypatch.setattr(cli, "extract_content", extract)

    result = runner.invoke(
        cli.app, ["generate", "--name", "ep", "a.txt", "--intro", "intro.mp3"]
    )

    assert result.exit_code == 1
    assert "Audio files not found: intro.mp3" in result.output
    extract.assert_not_called()


def test_generate_without_config() -> None:
    result = runner.invoke(cli.app, ["generate", "--name", "ep", "a.txt"])
    assert result.exit_code == 1
    assert "Create one with `nn init`" in result.output


def load(path: Path) -> StudioConfig:
    return StudioConfig.model_validate_json(path.read_text())


def test_init_without_terminal_asks_nothing(in_tmp_dir: Path) -> None:
    result = runner.invoke(
        cli.app,
        ["init", "--set", "show.name=Rust Weekly", "--set", "show.min_segments=3"],
    )

    assert result.exit_code == 0, result.output
    config = load(in_tmp_dir / "neuralnoise.json")
    assert (config.show.name, config.show.min_segments) == ("Rust Weekly", 3)
    assert config.speakers["speaker1"].name == "Zach"
    assert "Missing OPENAI_API_KEY" in result.output
    assert "Missing ELEVENLABS_API_KEY" in result.output
    assert "Next: nn generate --name <episode> <url|file>" in result.output
    assert not (in_tmp_dir / ".env").exists()


def test_init_asks_the_questions_and_the_keys(
    in_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "_in_terminal", lambda: True)
    # The model is answered with --set; Enter takes a question's default.
    answers = ["Tech Tonic", "", "Spanish", "interview", "Ana", "", "", "", "", ""]
    keys = ["sk-ant-test", ""]
    result = runner.invoke(
        cli.app,
        ["init", "-o", "shows/tech.json", "--set", "llm.model=anthropic:claude-x"],
        input="\n".join(answers + keys) + "\n",
    )

    assert result.exit_code == 0, result.output
    config = load(in_tmp_dir / "shows" / "tech.json")
    assert (config.show.name, config.show.language) == ("Tech Tonic", "Spanish")
    assert config.llm.model == "anthropic:claude-x"
    assert config.show.format == "interview"
    assert config.speakers["speaker1"].name == "Ana"
    assert config.speakers["speaker2"].name == "Emily"
    assert (in_tmp_dir / ".env").read_text() == "ANTHROPIC_API_KEY=sk-ant-test\n"
    assert "Missing ANTHROPIC_API_KEY" not in result.output
    assert "Missing ELEVENLABS_API_KEY" in result.output
    assert "--config shows/tech.json" in result.output


@pytest.mark.usefixtures("config_file")
def test_init_does_not_overwrite() -> None:
    result = runner.invoke(cli.app, ["init", "--yes"])
    assert result.exit_code == 1
    assert "pass --force" in result.output

    forced = runner.invoke(cli.app, ["init", "--yes", "--force"])
    assert forced.exit_code == 0, forced.output


@pytest.mark.parametrize(
    "assignment",
    ["show.min_segments=many", "llm.model=gpt-6", "show.name.short=x", "show.name"],
)
def test_init_rejects_invalid_answers(in_tmp_dir: Path, assignment: str) -> None:
    result = runner.invoke(cli.app, ["init", "--set", assignment])
    assert result.exit_code == 1
    assert "Invalid configuration" in result.output
    assert not (in_tmp_dir / "neuralnoise.json").exists()


def test_init_copies_the_prompts(in_tmp_dir: Path) -> None:
    result = runner.invoke(cli.app, ["init", "--prompts"])
    assert result.exit_code == 0, result.output
    assert (in_tmp_dir / "prompts" / "planner.system.xml").exists()
    assert load(in_tmp_dir / "neuralnoise.json").prompts_dir == Path("prompts")

    again = runner.invoke(cli.app, ["init", "--prompts", "--force"])
    assert "already exists; keeping its prompts" in again.output


def test_init_reports_prompt_copy_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: Any) -> None:
        raise PermissionError("denied")

    monkeypatch.setattr(shutil, "copytree", fail)
    result = runner.invoke(cli.app, ["init", "--prompts"])
    assert result.exit_code == 1
    assert "denied" in result.output


def test_voices_needs_the_elevenlabs_key() -> None:
    result = runner.invoke(cli.app, ["voices"])
    assert result.exit_code == 1
    assert "ELEVENLABS_API_KEY" in result.output


def test_voices_lists_the_account_voices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-key")
    searches: list[str | None] = []

    def fake_list_voices(search: str | None) -> list[tts.Voice]:
        searches.append(search)
        return [tts.Voice("v1", "Alice", "premade", "female")] if search else []

    monkeypatch.setattr(cli, "list_voices", fake_list_voices)

    found = runner.invoke(cli.app, ["voices", "--search", "ali"])
    assert found.exit_code == 0, found.output
    assert "v1" in found.output
    assert "Alice" in found.output
    assert "No voices found." in runner.invoke(cli.app, ["voices"]).output
    assert searches == ["ali", None]


def test_init_sets_the_episode_format(in_tmp_dir: Path) -> None:
    result = runner.invoke(cli.app, ["init", "--set", "show.format=narrative"])

    assert result.exit_code == 0, result.output
    assert load(in_tmp_dir / "neuralnoise.json").show.format == "narrative"
    saved = json.loads((in_tmp_dir / "neuralnoise.json").read_text())
    assert saved["show"]["format"] == "narrative"


def test_init_rejects_an_unknown_format(in_tmp_dir: Path) -> None:
    result = runner.invoke(cli.app, ["init", "--set", "show.format=debate"])
    assert result.exit_code == 1
    assert "Invalid configuration" in result.output
