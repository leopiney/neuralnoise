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


FORMATS = (
    "Hello.\n"
    '  <format-instructions format="narrative">One voice.</format-instructions>\n'
    '  <format-instructions format="interview">\n    Ask.\n  </format-instructions>\n'
    "Bye."
)


def test_keeps_only_the_instructions_of_the_format(tmp_path: Path) -> None:
    (tmp_path / "planner.system.xml").write_text(FORMATS)
    prompt = PromptManager(tmp_path, format="interview").get_prompt(PromptType.PLANNER)
    assert prompt == (
        'Hello.\n  <format-instructions format="interview">\n'
        "    Ask.\n  </format-instructions>\nBye."
    )


def test_keeps_every_format_without_a_format_variable(tmp_path: Path) -> None:
    (tmp_path / "planner.system.xml").write_text(FORMATS)
    assert PromptManager(tmp_path).get_prompt(PromptType.PLANNER) == FORMATS
