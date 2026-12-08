"""Text to speech with ElevenLabs. The API key is read from ``ELEVENLABS_API_KEY``."""

import os
from pathlib import Path
from typing import NamedTuple

from pydub import AudioSegment

from neuralnoise.models import Speaker

MAX_RETRIES = 5


class Voice(NamedTuple):
    voice_id: str
    name: str
    category: str
    labels: str
    """Gender, age, accent and the like, comma separated."""


def list_voices(search: str | None = None) -> list[Voice]:
    """The voices of the ElevenLabs account: its own and the ones it saved."""
    from elevenlabs.client import ElevenLabs

    client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))
    page = client.voices.search(search=search, page_size=100)
    return [
        Voice(
            voice.voice_id,
            voice.name or "",
            voice.category or "",
            ", ".join((voice.labels or {}).values()),
        )
        for voice in page.voices
    ]


def synthesize_speech(content: str, speaker: Speaker) -> bytes:
    """Speak ``content`` with the voice of ``speaker`` and return the mp3 audio."""
    # Imported here: the elevenlabs client takes about two seconds to import.
    from elevenlabs import VoiceSettings
    from elevenlabs.client import ElevenLabs

    settings = speaker.settings
    voice_settings = settings.voice_settings
    client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))
    audio = client.text_to_speech.convert(
        settings.voice_id,
        text=content,
        model_id=settings.voice_model,
        voice_settings=VoiceSettings(**voice_settings.model_dump(exclude_none=True))
        if voice_settings
        else None,
        output_format="mp3_44100_128",
        # The SDK retries rate limits and server errors with exponential backoff.
        request_options={"max_retries": MAX_RETRIES},
    )
    return b"".join(audio)


def compose_music(prompt: str, length_ms: int) -> bytes:
    """Compose instrumental music from ``prompt`` with the ElevenLabs Music API and
    return the mp3 audio."""
    # Imported here: the elevenlabs client takes about two seconds to import.
    from elevenlabs.client import ElevenLabs

    client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))
    audio = client.music.compose(
        prompt=prompt,
        music_length_ms=length_ms,
        force_instrumental=True,
        output_format="mp3_44100_128",
        request_options={"max_retries": MAX_RETRIES},
    )
    return b"".join(audio)


def generate_audio_segment(
    content: str, speaker: Speaker, output_path: Path
) -> AudioSegment:
    """Generate the audio of ``content`` once, caching it as an mp3 in ``output_path``."""
    if not output_path.exists():
        output_path.write_bytes(synthesize_speech(content, speaker))
    return AudioSegment.from_mp3(str(output_path))
