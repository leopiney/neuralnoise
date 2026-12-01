import os
from collections.abc import Callable, Iterable
from pathlib import Path

from openai import OpenAI
from pydub import AudioSegment

from neuralnoise.models import Speaker


def generate_audio_segment_elevenlabs(
    content: str, speaker: Speaker
) -> Iterable[bytes]:
    # Imported here: the elevenlabs client takes about two seconds to import.
    from elevenlabs import VoiceSettings
    from elevenlabs.client import ElevenLabs

    settings = speaker.settings.voice_settings
    client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))
    return client.text_to_speech.convert(
        speaker.settings.voice_id,
        text=content,
        model_id=speaker.settings.voice_model,
        voice_settings=VoiceSettings(
            stability=settings.stability,
            similarity_boost=settings.similarity_boost,
            style=settings.style,
            use_speaker_boost=settings.speaker_boost,
        )
        if settings
        else None,
        output_format="mp3_44100_128",
    )


def generate_audio_segment_openai(content: str, speaker: Speaker) -> Iterable[bytes]:
    # The SDK retries rate limits and server errors with exponential backoff.
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), max_retries=5)
    audio = client.audio.speech.create(
        model=speaker.settings.voice_model,
        voice=speaker.settings.voice_id,
        input=content,
    )
    return [audio.content]


TTS_PROVIDERS: dict[str, Callable[[str, Speaker], Iterable[bytes]]] = {
    "elevenlabs": generate_audio_segment_elevenlabs,
    "openai": generate_audio_segment_openai,
}


def generate_audio_segment(
    content: str, speaker: Speaker, output_path: Path
) -> AudioSegment:
    """Generate the audio of ``content`` once, caching it as an mp3 in ``output_path``."""
    if not output_path.exists():
        audio = TTS_PROVIDERS[speaker.settings.provider](content, speaker)
        output_path.write_bytes(b"".join(audio))
    return AudioSegment.from_mp3(str(output_path))
