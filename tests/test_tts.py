"""Text to speech, with a mocked ElevenLabs client standing in for the service."""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import elevenlabs.client
import pytest
from pydantic import ValidationError
from pydub import AudioSegment

from neuralnoise import tts
from neuralnoise.models import Speaker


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


def test_speech_with_voice_settings(client: MagicMock) -> None:
    voice = {"stability": 0.4, "similarity_boost": 0.6}

    audio = tts.synthesize_speech("Hello", speaker(voice_settings=voice))

    assert audio == b"mp3"
    call = client.return_value.text_to_speech.convert.call_args
    assert call.args == ("voice-1",)
    assert call.kwargs["text"] == "Hello"
    assert call.kwargs["model_id"] == "eleven_v4"
    assert call.kwargs["output_format"] == "mp3_44100_128"
    assert call.kwargs["request_options"] == {"max_retries": tts.MAX_RETRIES}
    # Settings left out are not sent, so the voice keeps its own.
    sent = call.kwargs["voice_settings"].model_dump(exclude_none=True)
    assert sent == voice


def test_speech_without_voice_settings(client: MagicMock) -> None:
    tts.synthesize_speech("Hello", speaker(voice_model="eleven_v4_turbo"))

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
    monkeypatch.setattr(AudioSegment, "from_mp3", lambda _path: silence)
    output = tmp_path / "segment.mp3"

    assert tts.generate_audio_segment("Hi", speaker(), output) is silence
    tts.generate_audio_segment("Hi", speaker(), output)

    assert output.read_bytes() == b"mp3"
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
