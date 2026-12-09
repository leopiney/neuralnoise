"""Text to speech, with a mocked ElevenLabs client standing in for the service and
fake ``kokoro``, ``qwen_tts`` and ``torch`` modules and a fake Hugging Face Hub
(``conftest.py``) standing in for the local engines."""

import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import elevenlabs.client
import pytest
from fakes import FakeHub, FakeKokoro, FakeQwen, local_config
from pydantic import ValidationError
from pydub import AudioSegment

from neuralnoise import tts
from neuralnoise.models import ElevenLabsSpeakerSettings, Speaker, StudioConfig
from neuralnoise.studio.generate import generate_podcast_episode
from neuralnoise.tts.elevenlabs import MAX_RETRIES, ElevenLabsProvider


def speaker(**settings: Any) -> Speaker:
    return Speaker.model_validate(
        {
            "name": "Zach",
            "about": "Host",
            "settings": {"voice_id": "voice-1", **settings},
        }
    )


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = MagicMock()
    client.return_value.text_to_speech.convert.return_value = iter([b"mp", b"3"])
    monkeypatch.setattr(elevenlabs.client, "ElevenLabs", client)
    return client


def elevenlabs_speech(content: str, voice: Speaker) -> bytes:
    settings = voice.settings
    assert isinstance(settings, ElevenLabsSpeakerSettings)
    return ElevenLabsProvider().synthesize(content, settings)


def test_speech_with_voice_settings(client: MagicMock) -> None:
    voice = {"stability": 0.4, "similarity_boost": 0.6}

    audio = elevenlabs_speech("Hello", speaker(voice_settings=voice))

    assert audio == b"mp3"
    call = client.return_value.text_to_speech.convert.call_args
    assert call.args == ("voice-1",)
    assert call.kwargs["text"] == "Hello"
    assert call.kwargs["model_id"] == "eleven_v4"
    assert call.kwargs["output_format"] == "mp3_44100_128"
    assert call.kwargs["request_options"] == {"max_retries": MAX_RETRIES}
    # Settings left out are not sent, so the voice keeps its own.
    sent = call.kwargs["voice_settings"].model_dump(exclude_none=True)
    assert sent == voice


def test_speech_without_voice_settings(client: MagicMock) -> None:
    elevenlabs_speech("Hello", speaker(voice_model="eleven_v4_turbo"))

    call = client.return_value.text_to_speech.convert.call_args
    assert call.kwargs["model_id"] == "eleven_v4_turbo"
    assert call.kwargs["voice_settings"] is None


def test_compose_music(client: MagicMock) -> None:
    client.return_value.music.compose.return_value = iter([b"mu", b"sic"])

    assert tts.compose_music("Upbeat synth jingle", 8000) == b"music"
    call = client.return_value.music.compose.call_args
    assert call.kwargs["prompt"] == "Upbeat synth jingle"
    assert call.kwargs["music_length_ms"] == 8000
    assert call.kwargs["force_instrumental"] is True
    assert call.kwargs["output_format"] == "mp3_44100_128"


def test_other_providers_are_rejected() -> None:
    with pytest.raises(ValidationError):
        speaker(provider="openai")


def test_generate_audio_segment_is_cached(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, client: MagicMock
) -> None:
    silence = AudioSegment.silent(duration=100)
    monkeypatch.setattr(AudioSegment, "from_file", lambda _path, format: silence)
    output = tmp_path / "segment"

    assert tts.generate_audio_segment("Hi", speaker(), output) is silence
    tts.generate_audio_segment("Hi", speaker(), output)

    [cached] = tmp_path.iterdir()
    assert cached.name.startswith("segment_elevenlabs_")
    assert cached.suffix == ".mp3"
    assert cached.read_bytes() == b"mp3"
    client.return_value.text_to_speech.convert.assert_called_once()


def test_list_voices(client: MagicMock) -> None:
    voice = MagicMock(
        voice_id="v1",
        category="premade",
        labels={"gender": "female", "accent": "british"},
    )
    voice.name = "Alice"
    unlabeled = MagicMock(voice_id="v2", category=None, labels=None)
    unlabeled.name = None
    client.return_value.voices.search.return_value.voices = [voice, unlabeled]

    assert tts.list_voices("ali") == [
        tts.Voice("v1", "Alice", "premade", "female, british"),
        tts.Voice("v2", "", "", ""),
    ]
    client.return_value.voices.search.assert_called_once_with(
        search="ali", page_size=100
    )


def test_segment_cache_key_has_provider_model_and_voice(
    kokoro: FakeKokoro,
    client: MagicMock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    silence = AudioSegment.silent(duration=100)
    monkeypatch.setattr(AudioSegment, "from_file", lambda _path, format: silence)

    def record(**settings: Any) -> None:
        tts.generate_audio_segment("Hi", speaker(**settings), tmp_path / "1_1_abc")

    record(provider="kokoro", voice="af_heart")
    record(provider="kokoro", voice="af_heart", device="cpu")  # Same audio.
    record(provider="kokoro", voice="am_michael")
    record()
    record(voice_id="voice-2")

    names = sorted(path.name for path in tmp_path.iterdir() if path.is_file())
    assert len(names) == 4
    assert [name.split("_")[3] for name in names] == [
        "elevenlabs",
        "elevenlabs",
        "kokoro",
        "kokoro",
    ]
    assert len(kokoro.spoken) == 2
    assert client.return_value.text_to_speech.convert.call_count == 2


def test_cached_elevenlabs_mp3_clips_are_still_used(
    tmp_path: Path, client: MagicMock
) -> None:
    legacy = tmp_path / "1_1_abc.mp3"
    AudioSegment.silent(duration=300).export(legacy, format="mp3")

    audio = tts.generate_audio_segment("Hi", speaker(), tmp_path / "1_1_abc")

    assert 250 < len(audio) < 400
    client.return_value.text_to_speech.convert.assert_not_called()
    assert not legacy.exists()
    assert tts.segment_path(tmp_path / "1_1_abc", speaker().settings).exists()


def test_list_voices_of_a_local_provider_can_be_searched(kokoro: FakeKokoro) -> None:
    voices = tts.list_voices("heart", provider="kokoro")
    assert voices == [tts.Voice("af_heart", "Heart", "American English", "female")]


def episode_from_cached_script(config: StudioConfig, tmp_path: Path) -> AudioSegment:
    output_dir = tmp_path / "output" / "ep"
    output_dir.mkdir(parents=True)
    segments = [
        {"id": 1, "speaker": "speaker1", "content": "Hi", "type": "narrative"},
        {"id": 2, "speaker": "speaker2", "content": "Hello", "type": "reaction"},
    ]
    script = {"sections": {"1": {"segments": segments}}}
    (output_dir / "script.json").write_text(json.dumps(script))

    podcast = generate_podcast_episode("ep", "content", config=config)

    assert podcast is not None
    assert (output_dir / "output.wav").exists()
    for segment in (output_dir / "segments").iterdir():
        assert len(AudioSegment.from_file(segment, format="wav")) == 100
    return podcast


@pytest.fixture
def no_elevenlabs_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)


@pytest.mark.usefixtures("no_elevenlabs_key")
def test_episode_with_kokoro_needs_no_elevenlabs_key(
    kokoro: FakeKokoro, client: MagicMock, tmp_path: Path, studio_config: StudioConfig
) -> None:
    config = local_config(studio_config, "kokoro", voice="am_michael")

    podcast = episode_from_cached_script(config, tmp_path)

    assert len(podcast) == 200
    assert [text for text, _, _ in kokoro.spoken] == ["Hi", "Hello"]
    assert len(kokoro.models) == 1  # The model loads once.
    client.assert_not_called()


@pytest.mark.usefixtures("no_elevenlabs_key")
def test_episode_with_qwen_needs_no_elevenlabs_key(
    qwen: FakeQwen, client: MagicMock, tmp_path: Path, studio_config: StudioConfig
) -> None:
    config = local_config(studio_config, "qwen", voice="serena")

    podcast = episode_from_cached_script(config, tmp_path)

    assert len(podcast) == 200
    assert [call["text"] for call in qwen.spoken] == ["Hi", "Hello"]
    assert len(qwen.loaded) == 1
    client.assert_not_called()


@pytest.mark.usefixtures("no_elevenlabs_key")
def test_episode_with_a_missing_extra_fails_before_any_segment(
    monkeypatch: pytest.MonkeyPatch,
    hub: FakeHub,
    tmp_path: Path,
    studio_config: StudioConfig,
) -> None:
    monkeypatch.setitem(sys.modules, "qwen_tts", None)
    config = local_config(studio_config, "qwen")

    with pytest.raises(tts.MissingExtraError, match=r"neuralnoise\[qwen\]"):
        episode_from_cached_script(config, tmp_path)

    assert not (tmp_path / "output" / "ep" / "segments").exists()
    assert hub.downloads == []
