import re
from enum import StrEnum
from pathlib import Path
from string import Template

from neuralnoise.utils import package_root

# A block of instructions for one episode format: ``<format-instructions
# format="narrative">...</format-instructions>``.
FORMAT_BLOCK = re.compile(
    r'[ \t]*<format-instructions format="(?P<format>[^"]*)">.*?</format-instructions>\n?',
    re.DOTALL,
)


class PromptType(StrEnum):
    """The prompts of the podcast studio, named after their file."""

    CONTENT_CURATOR = "content_curator.system.xml"
    MEDIA_DESCRIBER = "media_describer.system.xml"
    CONTENT_SUMMARIZER = "content_summarizer.system.xml"
    CONTENT_ANALYZER = "content_analyzer.system.xml"
    PLANNER = "planner.system.xml"
    SCRIPT_GENERATOR = "script_generation.system.xml"
    EDITOR = "editor.system.xml"
    SPONSOR = "sponsor.system.xml"
    POST_PRODUCER = "post_producer.system.xml"
    USER_MESSAGE = "user_proxy.message.xml"


class PromptManager:
    """Loads every prompt from ``prompts_dir`` (default: the bundled prompts) and
    fills in ``${name}`` placeholders from ``variables``. Unknown placeholders are
    kept, and a missing prompt file gives an empty prompt. With a ``format``
    variable, the format instruction blocks of the other formats are removed."""

    def __init__(self, prompts_dir: Path | None = None, **variables: object) -> None:
        prompts_dir = Path(prompts_dir or package_root / "prompts")
        self.format = variables.get("format")
        self.prompts = {
            prompt_type: self._for_format(
                Template(path.read_text(encoding="utf-8")).safe_substitute(variables)
            )
            if (path := prompts_dir / prompt_type.value).exists()
            else ""
            for prompt_type in PromptType
        }

    def _for_format(self, prompt: str) -> str:
        if self.format is None:
            return prompt
        return FORMAT_BLOCK.sub(
            lambda block: block[0] if block["format"] == self.format else "", prompt
        )

    def get_prompt(self, prompt_type: PromptType) -> str:
        return self.prompts[prompt_type]
