from enum import StrEnum
from pathlib import Path
from string import Template

from neuralnoise.utils import package_root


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
    kept, and a missing prompt file gives an empty prompt."""

    def __init__(self, prompts_dir: Path | None = None, **variables: object) -> None:
        prompts_dir = Path(prompts_dir or package_root / "prompts")
        self.prompts = {
            prompt_type: Template(path.read_text(encoding="utf-8")).safe_substitute(
                variables
            )
            if (path := prompts_dir / prompt_type.value).exists()
            else ""
            for prompt_type in PromptType
        }

    def get_prompt(self, prompt_type: PromptType) -> str:
        return self.prompts[prompt_type]
