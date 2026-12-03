from pathlib import Path

import pytest
from pydantic import ValidationError

from neuralnoise.models import (
    SharedContext,
    Show,
    ShowNotes,
    StudioConfig,
    VoiceSettings,
)

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


@pytest.mark.parametrize(
    "path", sorted(CONFIG_DIR.glob("*.json")), ids=lambda p: p.name
)
def test_bundled_configs_are_valid(path: Path) -> None:
    config = StudioConfig.model_validate_json(path.read_text())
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
    config = StudioConfig.model_validate_json(
        (CONFIG_DIR / "config_elevenlabs.json").read_text()
    )
    assert config.sponsors == []
