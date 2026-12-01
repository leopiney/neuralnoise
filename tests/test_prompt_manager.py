from pathlib import Path

from neuralnoise.prompt_manager import PromptManager, PromptType


def test_is_a_singleton() -> None:
    assert PromptManager(language="en") is PromptManager(language="es")


def test_second_construction_keeps_first_configuration() -> None:
    PromptManager(language="en")
    assert PromptManager(language="es").language == "en"


def test_loads_every_bundled_prompt() -> None:
    manager = PromptManager()
    for prompt_type in PromptType:
        assert manager.prompts[prompt_type], prompt_type


def test_get_prompt_substitutes_language_and_keeps_unknown_placeholders(
    tmp_path: Path,
) -> None:
    (tmp_path / "planner.system.xml").write_text("Speak ${language} about ${topic}.")
    manager = PromptManager(prompts_dir=tmp_path, language="Spanish")

    assert manager.get_prompt(PromptType.PLANNER) == "Speak Spanish about ${topic}."
    assert (
        manager.get_prompt(PromptType.PLANNER, topic="AI", language="French")
        == "Speak French about AI."
    )


def test_missing_prompt_file_gives_empty_prompt(tmp_path: Path) -> None:
    manager = PromptManager(prompts_dir=tmp_path)
    assert manager.get_prompt(PromptType.EDITOR) == ""


def test_update_prompt_and_update_prompts(tmp_path: Path) -> None:
    (tmp_path / "editor.system.xml").write_text("${show} ${language}")
    (tmp_path / "planner.system.xml").write_text("${speakers}")
    manager = PromptManager(prompts_dir=tmp_path, language="en")

    manager.update_prompt(PromptType.EDITOR, show="Show A")
    assert manager.prompts[PromptType.EDITOR] == "Show A en"

    manager.update_prompts(speakers="Zach & Emily")
    assert manager.prompts[PromptType.PLANNER] == "Zach & Emily"
