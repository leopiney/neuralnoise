"""Music and transitions mixed around the voices, with tone files that pydub
generates in the test, so no TTS call or network is needed."""

import re
from pathlib import Path

import pytest
from pydub import AudioSegment
from pydub.generators import Sine

from neuralnoise.models import AudioSettings, Speaker, StudioConfig
from neuralnoise.studio import studio as studio_module
from neuralnoise.studio.audio import ShowAudio, load_show_audio
from neuralnoise.studio.studio import PodcastStudio

VOICE = Sine(220).to_audio_segment(duration=1000, volume=-10)
SCRIPT = {
    "sections": {
        "1": {"segments": [{"id": 1, "speaker": "speaker1", "content": "Hi"}]},
        "2": {
            "segments": [
                {
                    "id": 1,
                    "speaker": "speaker2",
                    "content": "So",
                    "blank_duration": 0.5,
                },
                {"id": 2, "speaker": "speaker1", "content": "Bye"},
            ]
        },
    }
}


@pytest.fixture(autouse=True)
def fake_tts(monkeypatch: pytest.MonkeyPatch) -> None:
    def tts(text: str, speaker: Speaker, output_path: Path) -> AudioSegment:
        return VOICE

    monkeypatch.setattr(studio_module, "generate_audio_segment", tts)


def tone(path: Path, frequency: int, duration: int) -> Path:
    Sine(frequency).to_audio_segment(duration=duration).export(path, format="wav")
    return path


def record(tmp_path: Path, config: StudioConfig) -> AudioSegment:
    return PodcastStudio(tmp_path / "work", config).generate_podcast_from_script(SCRIPT)


def test_without_audio_the_episode_is_the_voices(
    tmp_path: Path, studio_config: StudioConfig
) -> None:
    podcast = record(tmp_path, studio_config)

    # The voices and the silence, normalized, as before the audio section existed.
    expected = VOICE + VOICE + AudioSegment.silent(duration=500) + VOICE
    assert podcast.raw_data == expected.normalize().raw_data
    assert (
        record(
            tmp_path, studio_config.model_copy(update={"audio": AudioSettings()})
        ).raw_data
        == podcast.raw_data
    )


def test_intro_outro_and_transitions(
    tmp_path: Path, studio_config: StudioConfig
) -> None:
    voices = record(tmp_path, studio_config)
    studio_config.audio = AudioSettings(
        intro=tone(tmp_path / "intro.wav", 440, 3000),
        outro=tone(tmp_path / "outro.wav", 660, 4000),
        section_transition=tone(tmp_path / "sting.wav", 880, 500),
        fade_in_ms=1000,
        fade_out_ms=1000,
    )

    podcast = record(tmp_path, studio_config)

    assert len(podcast) == len(voices) + 3000 + 4000 + 500
    # Faded in from silence and out to silence at both ends.
    for music in (podcast[:3000], podcast[-4000:]):
        assert music[:50].dBFS < music[1500:2000].dBFS - 20
        assert music[-50:].dBFS < music[1500:2000].dBFS - 20
    # Played at the music volume, -6 dB below the tone.
    assert podcast[1500:2000].dBFS == pytest.approx(-3 - 6, abs=0.5)
    # The voices are unchanged, and the transition sits between the two sections.
    assert podcast[3000:4000].raw_data == voices[:1000].raw_data
    assert podcast[4500:5500].raw_data == voices[1000:2000].raw_data


def test_transition_only(tmp_path: Path, studio_config: StudioConfig) -> None:
    voices = record(tmp_path, studio_config)
    studio_config.audio = AudioSettings(
        section_transition=tone(tmp_path / "sting.wav", 880, 300)
    )

    assert len(record(tmp_path, studio_config)) == len(voices) + 300


def test_fades_longer_than_the_clip(tmp_path: Path) -> None:
    settings = AudioSettings(intro=tone(tmp_path / "intro.wav", 440, 200))

    show_audio = load_show_audio(settings)

    assert show_audio.intro is not None
    assert len(show_audio.intro) == 200


def test_missing_files_fail_before_any_tts_call(
    tmp_path: Path, studio_config: StudioConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def tts(text: str, speaker: Speaker, output_path: Path) -> AudioSegment:
        raise AssertionError("TTS called")

    monkeypatch.setattr(studio_module, "generate_audio_segment", tts)
    missing = tmp_path / "missing" / "outro.mp3"
    studio_config.audio = AudioSettings(
        intro=tone(tmp_path / "intro.wav", 440, 100), outro=missing
    )

    with pytest.raises(FileNotFoundError, match=re.escape(str(missing))):
        record(tmp_path, studio_config)


def test_empty_show_audio_keeps_the_voices() -> None:
    assert ShowAudio().mix(VOICE, [500]) == VOICE
