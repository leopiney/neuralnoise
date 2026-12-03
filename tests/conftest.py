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
                    "settings": {
                        "provider": "elevenlabs",
                        "voice_id": "bIHbv24MWmeRgasZH58o",
                    },
                },
                "speaker2": {
                    "name": "Emily",
                    "about": "Co-host",
                    "settings": {
                        "provider": "elevenlabs",
                        "voice_id": "cgSgspJ2msm6clMCkdW9",
                    },
                },
            },
        }
    )
