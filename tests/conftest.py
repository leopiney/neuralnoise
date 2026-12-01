import pytest

from neuralnoise.models import StudioConfig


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
