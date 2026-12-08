"""Text to speech, with a mocked ElevenLabs client standing in for the service and a
fake ``piper_tts`` module standing in for the Piper engine."""

import json
import sys
import types
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import MagicMock

import elevenlabs.client
import pytest
from pydantic import ValidationError
from pydub import AudioSegment

from neuralnoise import tts
from neuralnoise.models import ElevenLabsSpeakerSettings, Speaker, StudioConfig
from neuralnoise.studio.generate import generate_podcast_episode
from neuralnoise.tts.elevenlabs import MAX_RETRIES, ElevenLabsProvider
from neuralnoise.tts.piper import load_voice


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

    assert (tmp_path / "segment.mp3").read_bytes() == b"mp3"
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


class FakePiperVoice:
    """Speaks every text as 0.1 s of silence, and records how it was asked."""

    loaded: ClassVar[list[Path]] = []
    calls: ClassVar[list[tuple[str, Any]]] = []

    @classmethod
    def load(cls, model_path: Path) -> "FakePiperVoice":
        cls.loaded.append(model_path)
        return cls()

    def synthesize_wav(
        self, text: str, wav_file: wave.Wave_write, syn_config: Any
    ) -> None:
        self.calls.append((text, syn_config))
        wav_file.setframerate(22050)
        wav_file.setsampwidth(2)
        wav_file.setnchannels(1)
        wav_file.writeframes(b"\0\0" * 2205)


@pytest.fixture
def piper(monkeypatch: pytest.MonkeyPatch) -> Iterator[type[FakePiperVoice]]:
    module = types.ModuleType("piper_tts")
    module.PiperVoice = FakePiperVoice  # type: ignore[attr-defined]
    module.SynthesisConfig = lambda **kwargs: kwargs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "piper_tts", module)
    monkeypatch.setattr(FakePiperVoice, "loaded", [])
    monkeypatch.setattr(FakePiperVoice, "calls", [])
    load_voice.cache_clear()
    yield FakePiperVoice
    load_voice.cache_clear()


def piper_speaker(**settings: Any) -> Speaker:
    return speaker(provider="piper", model_path="voices/en.onnx", **settings)


def test_piper_speech_is_a_cached_wav(
    piper: type[FakePiperVoice], tmp_path: Path
) -> None:
    voice = piper_speaker(speaker_id=2, length_scale=1.2)

    first = tts.generate_audio_segment("Hi", voice, tmp_path / "1")
    tts.generate_audio_segment("Hi", voice, tmp_path / "1")
    tts.generate_audio_segment("Bye", voice, tmp_path / "2")

    assert len(first) == 100
    assert sorted(path.name for path in tmp_path.iterdir()) == ["1.wav", "2.wav"]
    # The model loads once, and each text is spoken once.
    assert piper.loaded == [Path("voices/en.onnx")]
    assert piper.calls == [
        ("Hi", {"speaker_id": 2, "length_scale": 1.2}),
        ("Bye", {"speaker_id": 2, "length_scale": 1.2}),
    ]


def test_piper_without_the_extra_names_the_install_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "piper_tts", None)
    load_voice.cache_clear()

    with pytest.raises(ImportError, match=r"pip install 'neuralnoise\[piper\]'"):
        tts.generate_audio_segment("Hi", piper_speaker(), tmp_path / "1")


def test_piper_settings_need_a_model() -> None:
    with pytest.raises(ValidationError, match="model_path"):
        speaker(provider="piper")


def test_episode_with_piper_needs_no_elevenlabs_key(
    piper: type[FakePiperVoice],
    client: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    studio_config: StudioConfig,
) -> None:
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    config = studio_config.model_dump()
    for name in ("speaker1", "speaker2"):
        config["speakers"][name]["settings"] = {
            "provider": "piper",
            "model_path": f"{name}.onnx",
        }
    output_dir = tmp_path / "output" / "ep"
    output_dir.mkdir(parents=True)
    segments = [
        {"id": 1, "speaker": "speaker1", "content": "Hi", "type": "narrative"},
        {"id": 2, "speaker": "speaker2", "content": "Hello", "type": "reaction"},
    ]
    script = {"sections": {"1": {"segments": segments}}}
    (output_dir / "script.json").write_text(json.dumps(script))

    podcast = generate_podcast_episode(
        "ep", "content", config=StudioConfig.model_validate(config)
    )

    assert podcast is not None
    assert len(podcast) == 200
    assert (output_dir / "output.wav").exists()
    assert piper.loaded == [Path("speaker1.onnx"), Path("speaker2.onnx")]
    client.assert_not_called()
