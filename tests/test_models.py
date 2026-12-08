from typing import Any

import pytest
from pydantic import ValidationError

from neuralnoise.models import (
    ElevenLabsSpeakerSettings,
    KokoroSpeakerSettings,
    QwenSpeakerSettings,
    SharedContext,
    Show,
    ShowNotes,
    StudioConfig,
    VoiceSettings,
)
from neuralnoise.utils import package_root

DEFAULT_CONFIG = package_root / "default_config.json"


def test_default_config_is_valid() -> None:
    config = StudioConfig.model_validate_json(DEFAULT_CONFIG.read_text())
    assert config.show.name
    assert set(config.speakers) == {"speaker1", "speaker2"}


def test_show_defaults_segments() -> None:
    show = Show(name="n", about="a", language="English")
    assert (show.min_segments, show.max_segments) == (4, 10)


@pytest.mark.parametrize("stability", [-0.1, 1.1])
def test_voice_settings_bounds(stability: float) -> None:
    with pytest.raises(ValidationError):
        VoiceSettings(stability=stability, similarity_boost=0.5)


def test_shared_context_section_keys_are_ints_in_python_and_strings_in_json() -> None:
    context = SharedContext.model_validate({"section_feedbacks": {"2": ["Shorter."]}})
    assert context.section_feedbacks == {2: ["Shorter."]}
    assert context.model_dump(mode="json")["section_feedbacks"] == {"2": ["Shorter."]}


def test_show_notes_markdown() -> None:
    notes = ShowNotes(
        title="Rust in 2026",
        description="What changed.",
        chapters=["Intro", "Sponsor break", "Wrap-up"],
        key_takeaways=["It is fast.", "It is safe."],
        tags=["rust", "programming"],
    )
    assert notes.to_markdown() == (
        "# Rust in 2026\n\nWhat changed.\n\n"
        "## Chapters\n\n1. Intro\n2. Sponsor break\n3. Wrap-up\n\n"
        "## Key takeaways\n\n- It is fast.\n- It is safe.\n\n"
        "Tags: rust, programming\n"
    )


def test_studio_config_has_no_sponsors_by_default() -> None:
    config = StudioConfig.model_validate_json(DEFAULT_CONFIG.read_text())
    assert config.sponsors == []


def speaker_settings(config: StudioConfig, name: str) -> object:
    return config.speakers[name].settings


def test_default_config_speakers_use_elevenlabs() -> None:
    config = StudioConfig.model_validate_json(DEFAULT_CONFIG.read_text())
    settings = speaker_settings(config, "speaker1")
    assert isinstance(settings, ElevenLabsSpeakerSettings)
    assert settings.voice_settings is not None


def config_with_settings(settings: dict[str, object]) -> StudioConfig:
    host = {"name": "Zach", "about": "Host", "settings": settings}
    return StudioConfig.model_validate(
        {
            "show": {"name": "n", "about": "a", "language": "English"},
            "speakers": {"speaker1": host, "speaker2": host},
        }
    )


def test_speaker_settings_without_provider_are_elevenlabs() -> None:
    config = config_with_settings({"voice_id": "v1"})
    assert speaker_settings(config, "speaker1") == ElevenLabsSpeakerSettings(
        voice_id="v1"
    )


@pytest.mark.parametrize(
    ("provider", "kind", "voice"),
    [
        ("kokoro", KokoroSpeakerSettings, "af_heart"),
        ("qwen", QwenSpeakerSettings, "ryan"),
    ],
)
def test_speaker_settings_pick_the_provider(
    provider: str, kind: type[object], voice: str
) -> None:
    config = config_with_settings({"provider": provider})
    settings = speaker_settings(config, "speaker1")
    assert isinstance(settings, kind)
    values = settings.model_dump()  # type: ignore[attr-defined]
    assert (values["voice"], values["device"]) == (voice, "auto")
    # It reloads from its own JSON.
    assert StudioConfig.model_validate_json(config.model_dump_json()) == config


@pytest.mark.parametrize("provider", ["piper", "openai"])
def test_unknown_provider_lists_the_valid_providers(provider: str) -> None:
    with pytest.raises(ValidationError) as error:
        config_with_settings({"provider": provider, "voice_id": "v1"})

    message = str(error.value)
    assert f"'{provider}'" in message
    assert "'elevenlabs', 'kokoro', 'qwen'" in message


@pytest.mark.parametrize(
    "settings",
    [
        {"provider": "kokoro", "speed": 0},
        {"provider": "elevenlabs"},
        "not settings",
    ],
)
def test_invalid_speaker_settings_are_rejected(settings: object) -> None:
    with pytest.raises(ValidationError):
        config_with_settings(settings)  # type: ignore[arg-type]


def narrator_config(format: str) -> dict[str, Any]:
    return {
        "show": {
            "name": "Tales",
            "about": "Stories",
            "language": "English",
            "format": format,
        },
        "speakers": {
            "narrator": {
                "name": "Ana",
                "about": "Narrator",
                "settings": {"voice_id": "v"},
            }
        },
    }


def test_show_is_a_conversation_by_default() -> None:
    assert Show(name="n", about="a", language="English").format == "conversation"


def test_narrative_show_with_a_single_speaker_is_valid() -> None:
    config = StudioConfig.model_validate(narrator_config("narrative"))
    assert config.show.format == "narrative"
    assert list(config.speakers) == ["narrator"]


@pytest.mark.parametrize("format", ["conversation", "interview"])
def test_dialogue_formats_need_two_speakers(format: str) -> None:
    with pytest.raises(ValidationError, match="needs at least 2 speaker"):
        StudioConfig.model_validate(narrator_config(format))


def test_unknown_format_is_rejected() -> None:
    with pytest.raises(ValidationError):
        StudioConfig.model_validate(narrator_config("debate"))
