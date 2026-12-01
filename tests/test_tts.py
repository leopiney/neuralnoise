"""The TTS providers, with fake SDK clients standing in for the real services."""

import base64
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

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


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)


def test_elevenlabs_converts_with_voice_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    class FakeTextToSpeech:
        def convert(self, voice_id: str, **kwargs: Any) -> bytes:
            calls.append((voice_id, kwargs))
            return b"mp3"

    class FakeElevenLabs:
        def __init__(self, **_kwargs: Any) -> None:
            self.text_to_speech = FakeTextToSpeech()

    monkeypatch.setattr(tts, "ElevenLabs", FakeElevenLabs)
    voice = {"stability": 0.4, "similarity_boost": 0.6, "speaker_boost": True}
    audio = tts.generate_audio_segment_elevenlabs(
        "Hello", speaker("elevenlabs", voice_settings=voice)
    )

    assert audio == b"mp3"
    voice_id, kwargs = calls[0]
    assert voice_id == "voice-1"
    assert kwargs["text"] == "Hello"
    assert kwargs["model_id"] == "eleven_multilingual_v2"
    settings = kwargs["voice_settings"]
    assert (settings.stability, settings.similarity_boost) == (0.4, 0.6)
    assert settings.use_speaker_boost is True


def test_elevenlabs_without_voice_settings() -> None:
    assert tts._elevenlabs_voice_settings(speaker("elevenlabs")) is None


def test_openai_returns_the_audio_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    requests: list[dict[str, Any]] = []

    class FakeSpeech:
        def create(self, **kwargs: Any) -> Any:
            requests.append(kwargs)
            return SimpleNamespace(content=b"openai-mp3")

    class FakeOpenAI:
        def __init__(self, **_kwargs: Any) -> None:
            self.audio = SimpleNamespace(speech=FakeSpeech())

    monkeypatch.setattr(tts, "OpenAI", FakeOpenAI)
    audio = tts.generate_audio_segment_openai(
        "Hello", speaker("openai", voice_model="tts-1")
    )

    assert audio == b"openai-mp3"
    assert requests == [{"model": "tts-1", "voice": "voice-1", "input": "Hello"}]


def test_hume_continues_from_the_previous_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contexts: list[Any] = []

    class FakeTts:
        async def synthesize_json(self, **kwargs: Any) -> Any:
            contexts.append(kwargs["context"])
            generation = SimpleNamespace(
                generation_id=f"gen-{len(contexts)}",
                audio=base64.b64encode(b"hume-audio").decode(),
            )
            return SimpleNamespace(generations=[generation])

    class FakeHume:
        def __init__(self, **_kwargs: Any) -> None:
            self.tts = FakeTts()

    monkeypatch.setattr(tts, "AsyncHumeClient", FakeHume)
    monkeypatch.setattr(tts, "hume_speaker_last_generation_id", {})
    voice = speaker("hume")

    assert tts.generate_audio_segment_hume("One", voice) == b"hume-audio"
    tts.generate_audio_segment_hume("Two", voice)

    assert contexts[0] is None
    assert contexts[1].generation_id == "gen-1"


def test_generate_audio_segment_saves_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    generated: list[str] = []
    silence = AudioSegment.silent(duration=100)

    def fake_tts(content: str, voice: Speaker) -> bytes:
        generated.append(content)
        return b"audio"

    monkeypatch.setitem(tts.TTS_PROVIDERS, "openai", fake_tts)
    monkeypatch.setattr(AudioSegment, "from_mp3", lambda _path: silence)
    output = tmp_path / "segment.mp3"

    assert tts.generate_audio_segment("Hi", speaker("openai"), output) is silence
    tts.generate_audio_segment("Hi", speaker("openai"), output)
    tts.generate_audio_segment("Hi", speaker("openai"), output, overwrite=True)

    assert output.read_bytes() == b"audio"
    assert generated == ["Hi", "Hi"]
