import shutil
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from neuralnoise import cli

runner = CliRunner()


@pytest.fixture(autouse=True)
def in_tmp_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return tmp_path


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


def test_init_copies_default_prompts(in_tmp_dir: Path) -> None:
    result = runner.invoke(cli.app, ["init", "-o", "my-prompts"])
    assert result.exit_code == 0
    assert (in_tmp_dir / "my-prompts" / "planner.system.xml").exists()

    again = runner.invoke(cli.app, ["init", "-o", "my-prompts"])
    assert "already exists" in again.output


def test_init_reports_copy_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: Any) -> None:
        raise PermissionError("denied")

    monkeypatch.setattr(shutil, "copytree", fail)
    result = runner.invoke(cli.app, ["init"])
    assert result.exit_code == 1
    assert "denied" in result.output


def test_generate_requires_input() -> None:
    result = runner.invoke(cli.app, ["generate", "--name", "ep"])
    assert result.exit_code == 1
    assert "No input provided" in result.output


def test_generate_reports_unreadable_sources() -> None:
    result = runner.invoke(cli.app, ["generate", "--name", "ep", "not-a-source"])
    assert result.exit_code == 1
    assert "Invalid input: not-a-source" in result.output


def test_generate_extracts_then_reuses_content(
    in_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, str, Path, bool]] = []

    def fake_generate(name: str, content: str, config: Path, only_script: bool) -> None:
        calls.append((name, content, config, only_script))

    monkeypatch.setattr(cli, "extract_content", lambda inputs: f"from {inputs}")
    monkeypatch.setattr(cli, "generate_podcast_episode", fake_generate)

    first = runner.invoke(cli.app, ["generate", "--name", "ep", "a.txt"])
    assert first.exit_code == 0, first.output
    second = runner.invoke(
        cli.app, ["generate", "--name", "ep", "--only-script", "b.txt"]
    )
    assert second.exit_code == 0, second.output

    assert (in_tmp_dir / "output" / "ep" / "content.md").read_text() == (
        "from ['a.txt']"
    )
    assert calls == [
        ("ep", "from ['a.txt']", Path("config/config_elevenlabs.json"), False),
        ("ep", "from ['a.txt']", Path("config/config_elevenlabs.json"), True),
    ]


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
    assert curated == [("Rust", Path("config/config_elevenlabs.json"))]
    assert (in_tmp_dir / "output" / "ep" / "content.md").read_text() == (
        "from ['a.txt']\n\nsources about Rust"
    )
