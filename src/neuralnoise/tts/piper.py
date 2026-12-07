"""Text to speech with Piper, offline on this machine. It is an optional extra:
``pip install 'neuralnoise[piper]'``."""

import io
import wave
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from neuralnoise.models import PiperSpeakerSettings

if TYPE_CHECKING:
    from piper_tts import PiperVoice

INSTALL = "pip install 'neuralnoise[piper]'"


@cache
def load_voice(model_path: Path) -> "PiperVoice":
    """The voice of ``model_path``, loaded once: loading the model takes a while."""
    # Imported here: Piper is an optional extra and loads onnxruntime.
    try:
        from piper_tts import PiperVoice
    except ImportError as error:
        raise ImportError(f"The piper TTS provider needs Piper: {INSTALL}") from error
    return PiperVoice.load(model_path)


class PiperProvider:
    audio_format = "wav"

    def synthesize(self, content: str, settings: PiperSpeakerSettings) -> bytes:
        voice = load_voice(settings.model_path)  # Fails first without the extra.
        from piper_tts import SynthesisConfig

        config = SynthesisConfig(
            speaker_id=settings.speaker_id, length_scale=settings.length_scale
        )
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_file:
            voice.synthesize_wav(content, wav_file, syn_config=config)
        return buffer.getvalue()
