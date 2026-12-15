"""The agent skill in skills/neuralnoise against the code: the commands and options of the
Typer app, and the example configurations. Nothing is mocked: it only reads files."""

import re
from pathlib import Path

import pytest
import typer.main

from neuralnoise import cli
from neuralnoise.models import StudioConfig

SKILL_DIR = Path(__file__).parents[1] / "skills" / "neuralnoise"
SKILL = SKILL_DIR / "SKILL.md"
EXAMPLES = sorted((SKILL_DIR / "examples").glob("*.json"))


def registered_commands() -> dict[str, list[str]]:
    """Each command of ``nn`` and its options' first names (``--name``, ``--set``...)."""
    group = typer.main.get_group(cli.app)
    return {
        name: [param.opts[0] for param in command.params if param.opts[0][:2] == "--"]
        for name, command in group.commands.items()
    }


def documented_commands(text: str) -> set[str]:
    return set(re.findall(r"\bnn ([a-z][a-z-]*)", text))


def test_skill_has_frontmatter() -> None:
    text = SKILL.read_text()
    frontmatter = re.match(r"---\n(.*?)\n---\n", text, re.DOTALL)
    assert frontmatter
    assert re.search(r"^name: neuralnoise$", frontmatter[1], re.MULTILINE)
    assert re.search(r"^description: .*podcast", frontmatter[1], re.MULTILINE)


def test_skill_names_only_registered_commands() -> None:
    unknown = documented_commands(SKILL.read_text()) - set(registered_commands())
    assert not unknown, f"SKILL.md names commands nn does not have: {unknown}"


def test_skill_documents_every_command_and_option() -> None:
    text = SKILL.read_text()
    missing = set(registered_commands()) - documented_commands(text)
    assert not missing, f"SKILL.md does not document: {missing}"
    for name, options in registered_commands().items():
        for option in options:
            assert f"`{option}`" in text, (
                f"SKILL.md does not document nn {name} {option}"
            )


def test_documented_commands_reads_commands_only() -> None:
    assert documented_commands("Run `nn generate --name x`, then nn list.") == {
        "generate",
        "list",
    }
    assert documented_commands("`nn --help` and `nn <command>`") == set()


def test_skill_has_examples() -> None:
    assert len(EXAMPLES) >= 2


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.name)
def test_example_config_is_valid(path: Path) -> None:
    config = StudioConfig.model_validate_json(path.read_text())
    assert config.speakers
