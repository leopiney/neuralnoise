from pathlib import Path

import pytest
from pydantic import ValidationError

from neuralnoise.models import (
    SharedContext,
    Show,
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


def test_render_uses_title_and_capitalised_field_names() -> None:
    show = Show(name="My Show", about="Stuff", language="English")
    rendered = show.render("Show", ["name", "min_segments"])
    assert "Show:" in rendered
    assert "Name: My Show" in rendered
    assert "Min Segments: 4" in rendered
    assert "About" not in rendered


def test_render_defaults_to_all_fields() -> None:
    rendered = Show(name="n", about="a", language="es").render("Show")
    for label in ("Name", "About", "Language", "Min Segments", "Max Segments"):
        assert label in rendered


def test_studio_config_render_helpers(studio_config: StudioConfig) -> None:
    assert "Name: Test Show" in studio_config.render_show_details()
    speakers = studio_config.render_speakers_details()
    assert "speaker1:" in speakers
    assert "Name: Emily" in speakers
    assert "Settings" not in speakers


@pytest.mark.parametrize("stability", [-0.1, 1.1])
def test_voice_settings_bounds(stability: float) -> None:
    with pytest.raises(ValidationError):
        VoiceSettings(stability=stability, similarity_boost=0.5)


def test_shared_context_defaults_are_independent() -> None:
    first, second = SharedContext(), SharedContext()
    first.errors.append("boom")
    assert second.errors == []
    assert first.current_section_index == 0
    assert first.is_complete is False
