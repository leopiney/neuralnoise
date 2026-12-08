"""Text to speech. Each provider of ``SpeakerSettings`` has an engine here: ElevenLabs,
the default, and Kokoro and Qwen3-TTS, which run on this machine with models from the
Hugging Face Hub."""

import hashlib
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Protocol, TypeVar

from pydub import AudioSegment

from neuralnoise.models import Speaker, SpeakerSettings
from neuralnoise.tts import elevenlabs
from neuralnoise.tts.elevenlabs import ElevenLabsProvider, Voice, compose_music
from neuralnoise.tts.kokoro import KokoroProvider
from neuralnoise.tts.local import MissingExtraError, TTSSetupError
from neuralnoise.tts.qwen import QwenProvider

__all__ = [
    "PROVIDERS",
    "MissingExtraError",
    "TTSSetupError",
    "Voice",
    "check_providers",
    "compose_music",
    "generate_audio_segment",
    "list_voices",
]

SettingsT_contra = TypeVar("SettingsT_contra", contravariant=True)


class TTSProvider(Protocol[SettingsT_contra]):
    audio_format: str
    """The format of the audio ``synthesize`` returns, as pydub names it."""

    def check(self) -> None:
        """Raise ``TTSSetupError`` when the engine is not installed."""
        ...

    def synthesize(self, content: str, settings: SettingsT_contra) -> bytes:
        """Speak ``content`` with the voice of ``settings``."""
        ...


class LocalProvider(TTSProvider[SettingsT_contra], Protocol):
    def list_voices(self, model_id: str | None) -> list[Voice]:
        """The voices of the model ``model_id``, or of the default model."""
        ...


LOCAL_PROVIDERS: dict[str, LocalProvider[Any]] = {
    "kokoro": KokoroProvider(),
    "qwen": QwenProvider(),
}
PROVIDERS: dict[str, TTSProvider[Any]] = {
    "elevenlabs": ElevenLabsProvider(),
    **LOCAL_PROVIDERS,
}


def check_providers(speakers: Iterable[Speaker]) -> None:
    """Raise ``TTSSetupError`` when the engine of a speaker is not installed, so an
    episode fails before its first line is recorded."""
    for provider in sorted({speaker.settings.provider for speaker in speakers}):
        PROVIDERS[provider].check()


def list_voices(
    search: str | None = None,
    provider: str = "elevenlabs",
    model_id: str | None = None,
) -> list[Voice]:
    """The voices of ``provider``: the ones of the ElevenLabs account, or the ones of a
    local model, downloaded first if needed. ``search`` keeps the matching names."""
    if provider == "elevenlabs":
        return elevenlabs.list_voices(search)
    engine = LOCAL_PROVIDERS[provider]
    engine.check()
    voices = engine.list_voices(model_id)
    if search:
        needle = search.lower()
        voices = [v for v in voices if needle in f"{v.voice_id} {v.name}".lower()]
    return voices


def segment_path(output_path: Path, settings: SpeakerSettings) -> Path:
    """``output_path`` with the provider, a hash of the voice settings and the audio
    format added, so another provider, model or voice records the line again."""
    provider = PROVIDERS[settings.provider]
    voice = settings.model_dump_json(exclude={"device"})
    digest = hashlib.md5(voice.encode("utf-8")).hexdigest()[:10]
    name = f"{output_path.name}_{settings.provider}_{digest}.{provider.audio_format}"
    return output_path.with_name(name)


def generate_audio_segment(
    content: str, speaker: Speaker, output_path: Path
) -> AudioSegment:
    """Generate the audio of ``content`` once, caching it at ``segment_path``.

    An ElevenLabs clip cached by an earlier version, at ``output_path`` with an .mp3
    suffix, is taken over by the first ElevenLabs voice that asks for it."""
    settings = speaker.settings
    provider = PROVIDERS[settings.provider]
    path = segment_path(output_path, settings)
    legacy = output_path.with_suffix(".mp3")
    if not path.exists() and settings.provider == "elevenlabs" and legacy.exists():
        legacy.rename(path)
    if not path.exists():
        path.write_bytes(provider.synthesize(content, settings))
    return AudioSegment.from_file(str(path), format=provider.audio_format)
