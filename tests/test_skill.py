"""The agent skill in skills/neuralnoise against the code: the commands and options of the
Typer app, and the example configurations. Nothing is mocked: it only reads files."""

import re
from pathlib import Path
from typing import Any

import pytest
import typer.main
import yaml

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


def frontmatter(text: str) -> dict[str, Any]:
    """The YAML frontmatter of a skill, parsed the way skill installers parse it."""
    match = re.match(r"---\n(.*?)\n---\n", text, re.DOTALL)
    assert match, "SKILL.md does not start with a --- frontmatter block"
    data = yaml.safe_load(match[1])
    assert isinstance(data, dict)
    return data


def test_skill_frontmatter_is_valid_yaml() -> None:
    data = frontmatter(SKILL.read_text())
    assert data["name"] == "neuralnoise"
    assert isinstance(data["description"], str)
    assert "podcast" in data["description"]
    assert all(isinstance(value, str) and value for value in data.values())


def test_frontmatter_rejects_unquoted_colons() -> None:
    with pytest.raises(yaml.YAMLError):
        frontmatter("---\nname: x\ndescription: a show: its style\n---\n")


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
