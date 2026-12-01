import asyncio
import base64
import logging
import os
import time
from collections.abc import Iterator
from pathlib import Path

import backoff
from elevenlabs import VoiceSettings, save
from elevenlabs.client import ElevenLabs
from hume import AsyncHumeClient
from hume.tts import (
    PostedContextWithGenerationId,
    PostedUtterance,
    PostedUtteranceVoiceWithId,
)
from openai import APIError, OpenAI, RateLimitError
from pydub import AudioSegment

from neuralnoise.models import Speaker

logger = logging.getLogger(__name__)


def _elevenlabs_voice_settings(speaker: Speaker) -> VoiceSettings | None:
    settings = speaker.settings.voice_settings
    if settings is None:
        return None
    return VoiceSettings(
        stability=settings.stability,
        similarity_boost=settings.similarity_boost,
        style=settings.style,
        use_speaker_boost=settings.speaker_boost,
    )


def generate_audio_segment_elevenlabs(
    content: str,
    speaker: Speaker,
) -> bytes | Iterator[bytes]:
    client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))
    return client.text_to_speech.convert(
        speaker.settings.voice_id,
        text=content,
        model_id=speaker.settings.voice_model,
        voice_settings=_elevenlabs_voice_settings(speaker),
        output_format="mp3_44100_128",
    )


hume_speaker_last_generation_id: dict[str, str] = {}


async def _generate_audio_segment_hume_async(
    content: str,
    speaker: Speaker,
) -> bytes:
    client = AsyncHumeClient(api_key=os.getenv("HUME_API_KEY"))

    context = None

    if speaker.name in hume_speaker_last_generation_id:
        generation_id = hume_speaker_last_generation_id[speaker.name]
        context = PostedContextWithGenerationId(
            generation_id=generation_id,
        )

    speech = await client.tts.synthesize_json(
        utterances=[
            PostedUtterance(
                voice=PostedUtteranceVoiceWithId(
                    id=speaker.settings.voice_id,
                ),
                text=content,
            )
        ],
        context=context,
    )

    hume_speaker_last_generation_id[speaker.name] = speech.generations[0].generation_id
    audio_data = base64.b64decode(speech.generations[0].audio)

    return audio_data


def generate_audio_segment_hume(
    content: str,
    speaker: Speaker,
) -> bytes:
    """Generate audio using Hume AI's TTS service."""
    # Run the async function in a synchronous context
    return asyncio.run(_generate_audio_segment_hume_async(content, speaker))


@backoff.on_exception(backoff.expo, (RateLimitError, APIError), max_tries=5)
def generate_audio_segment_openai(
    content: str,
    speaker: Speaker,
) -> bytes | Iterator[bytes]:
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    try:
        audio = client.audio.speech.create(
            model=speaker.settings.voice_model,
            voice=speaker.settings.voice_id,
            input=content,
        )
        return audio.content
    except RateLimitError as e:
        logger.warning("Rate limit reached: %s. Retrying...", e)
        raise
    except APIError as e:
        logger.warning("API error occurred: %s. Retrying...", e)
        raise
    finally:
        time.sleep(0.5)


TTS_PROVIDERS = {
    "elevenlabs": generate_audio_segment_elevenlabs,
    "openai": generate_audio_segment_openai,
    "hume": generate_audio_segment_hume,
}


def generate_audio_segment(
    content: str,
    speaker: Speaker,
    output_path: Path,
    overwrite: bool = False,
) -> AudioSegment:
    if not output_path.exists() or overwrite:
        tts_function = TTS_PROVIDERS[speaker.settings.provider]
        audio = tts_function(content, speaker)

        save(audio, str(output_path))

    audio_segment = AudioSegment.from_mp3(str(output_path))
    return audio_segment
