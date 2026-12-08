"""Text to speech. Each provider of ``SpeakerSettings`` has an engine here:
ElevenLabs, the default, and Piper, which runs offline."""

from pathlib import Path
from typing import Any, Protocol, TypeVar

from pydub import AudioSegment

from neuralnoise.models import Speaker
from neuralnoise.tts.elevenlabs import (
    ElevenLabsProvider,
    Voice,
    compose_music,
    list_voices,
)
from neuralnoise.tts.piper import PiperProvider

__all__ = ["Voice", "compose_music", "generate_audio_segment", "list_voices"]

SettingsT_contra = TypeVar("SettingsT_contra", contravariant=True)


class TTSProvider(Protocol[SettingsT_contra]):
    audio_format: str
    """The format of the audio ``synthesize`` returns, as pydub names it."""

    def synthesize(self, content: str, settings: SettingsT_contra) -> bytes:
        """Speak ``content`` with the voice of ``settings``."""
        ...


PROVIDERS: dict[str, TTSProvider[Any]] = {
    "elevenlabs": ElevenLabsProvider(),
    "piper": PiperProvider(),
}


def generate_audio_segment(
    content: str, speaker: Speaker, output_path: Path
) -> AudioSegment:
    """Generate the audio of ``content`` once, caching it in ``output_path`` with the
    provider's audio format as its suffix."""
    provider = PROVIDERS[speaker.settings.provider]
    output_path = output_path.with_suffix(f".{provider.audio_format}")
    if not output_path.exists():
        output_path.write_bytes(provider.synthesize(content, speaker.settings))
    return AudioSegment.from_file(str(output_path), format=provider.audio_format)
