from collections.abc import Iterator

import pytest

from neuralnoise.models import StudioConfig
from neuralnoise.prompt_manager import PromptManager


@pytest.fixture(autouse=True)
def reset_prompt_manager() -> Iterator[None]:
    """PromptManager is a process-wide singleton; give each test a fresh one."""
    PromptManager._instance = None
    yield
    PromptManager._instance = None


@pytest.fixture
def studio_config() -> StudioConfig:
    return StudioConfig.model_validate(
        {
            "show": {"name": "Test Show", "about": "About it", "language": "English"},
            "speakers": {
                "speaker1": {
                    "name": "Zach",
                    "about": "Host",
                    "settings": {"provider": "openai", "voice_id": "alloy"},
                },
                "speaker2": {
                    "name": "Emily",
                    "about": "Co-host",
                    "settings": {"provider": "openai", "voice_id": "nova"},
                },
            },
        }
    )
