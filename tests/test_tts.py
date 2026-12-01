"""The TTS providers, with mocked SDK clients standing in for the real services."""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import elevenlabs.client
import pytest
from pydub import AudioSegment

from neuralnoise import tts
from neuralnoise.models import Speaker


def speaker(provider: str, **settings: Any) -> Speaker:
    return Speaker.model_validate(
        {
            "name": "Zach",
            "about": "Host",
            "settings": {"provider": provider, "voice_id": "voice-1", **settings},
        }
    )


@pytest.mark.parametrize("with_settings", [True, False])
def test_elevenlabs(monkeypatch: pytest.MonkeyPatch, with_settings: bool) -> None:
    client = MagicMock()
    client.return_value.text_to_speech.convert.return_value = [b"mp3"]
    monkeypatch.setattr(elevenlabs.client, "ElevenLabs", client)
    voice = {"stability": 0.4, "similarity_boost": 0.6, "speaker_boost": True}
    settings = {"voice_settings": voice} if with_settings else {}

    audio = tts.generate_audio_segment_elevenlabs(
        "Hello", speaker("elevenlabs", **settings)
    )

    assert audio == [b"mp3"]
    call = client.return_value.text_to_speech.convert.call_args
    assert call.args == ("voice-1",)
    assert call.kwargs["text"] == "Hello"
    assert call.kwargs["model_id"] == "eleven_multilingual_v2"
    voice_settings = call.kwargs["voice_settings"]
    if with_settings:
        assert (voice_settings.stability, voice_settings.similarity_boost) == (0.4, 0.6)
        assert voice_settings.use_speaker_boost is True
    else:
        assert voice_settings is None


def test_openai(monkeypatch: pytest.MonkeyPatch) -> None:
    client = MagicMock()
    client.return_value.audio.speech.create.return_value.content = b"openai-mp3"
    monkeypatch.setattr(tts, "OpenAI", client)

    audio = tts.generate_audio_segment_openai(
        "Hello", speaker("openai", voice_model="tts-1")
    )

    assert audio == [b"openai-mp3"]
    client.return_value.audio.speech.create.assert_called_once_with(
        model="tts-1", voice="voice-1", input="Hello"
    )


def test_generate_audio_segment_is_cached(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider = MagicMock(return_value=[b"au", b"dio"])
    silence = AudioSegment.silent(duration=100)
    monkeypatch.setitem(tts.TTS_PROVIDERS, "openai", provider)
    monkeypatch.setattr(AudioSegment, "from_mp3", lambda _path: silence)
    output = tmp_path / "segment.mp3"

    assert tts.generate_audio_segment("Hi", speaker("openai"), output) is silence
    tts.generate_audio_segment("Hi", speaker("openai"), output)

    assert output.read_bytes() == b"audio"
    provider.assert_called_once()
