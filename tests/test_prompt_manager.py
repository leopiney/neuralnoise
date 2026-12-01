from pathlib import Path

from neuralnoise.prompt_manager import PromptManager, PromptType


def test_loads_every_bundled_prompt() -> None:
    manager = PromptManager()
    for prompt_type in PromptType:
        assert manager.get_prompt(prompt_type), prompt_type


def test_substitutes_variables_and_keeps_unknown_placeholders(tmp_path: Path) -> None:
    (tmp_path / "planner.system.xml").write_text("Speak ${language} about ${topic}.")
    manager = PromptManager(tmp_path, language="Spanish")
    assert manager.get_prompt(PromptType.PLANNER) == "Speak Spanish about ${topic}."


def test_missing_prompt_file_gives_empty_prompt(tmp_path: Path) -> None:
    assert PromptManager(tmp_path).get_prompt(PromptType.EDITOR) == ""
