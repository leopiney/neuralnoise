"""Text to speech with Qwen3-TTS CustomVoice models, on this machine. It is an
optional extra, ``pip install 'neuralnoise[qwen]'``, and its model downloads from the
Hugging Face Hub on first use. It is heavy: a GPU is recommended."""

import json
import logging
from functools import cache
from pathlib import Path
from typing import Any

from neuralnoise.models import QwenSpeakerSettings
from neuralnoise.tts.elevenlabs import Voice
from neuralnoise.tts.local import (
    MissingExtraError,
    TTSSetupError,
    fetch_model,
    require_extra,
    select_device,
    wav_bytes,
)

logger = logging.getLogger(__name__)

EXTRA = "qwen"
MODULES = ("qwen_tts", "torch", "numpy", "huggingface_hub")
DEFAULT_MODEL = QwenSpeakerSettings.model_fields["model_id"].default
MODEL_FILES = ["*.json", "*.txt", "*.safetensors", "speech_tokenizer/*"]


def speakers(model_dir: Path) -> list[str]:
    """The speakers of the model, from its config.json."""
    config = json.loads((model_dir / "config.json").read_text())
    return sorted(config.get("talker_config", {}).get("spk_id", {}))


@cache
def load_model(model_dir: Path, device: str) -> Any:
    """The model, loaded once on ``device``: loading it takes a while."""
    try:
        import torch
        from qwen_tts import Qwen3TTSModel
    except ImportError as error:
        raise MissingExtraError(
            f"The qwen TTS provider needs its extra: pip install 'neuralnoise[{EXTRA}]'"
        ) from error
    device = select_device(device)
    if device == "cpu":
        logger.warning(
            "Qwen3-TTS runs on the CPU, which is slow (about ten seconds per second "
            "of speech). A GPU is recommended: set the speaker's device to use one."
        )
    # bfloat16 halves the memory: the 0.6B model fits in 4 GB of RAM on the CPU.
    on_cpu_or_cuda = device == "cpu" or device.startswith("cuda")
    dtype = torch.bfloat16 if on_cpu_or_cuda else torch.float32
    return Qwen3TTSModel.from_pretrained(str(model_dir), device_map=device, dtype=dtype)


class QwenProvider:
    audio_format = "wav"

    def check(self) -> None:
        require_extra(EXTRA, MODULES)

    def synthesize(self, content: str, settings: QwenSpeakerSettings) -> bytes:
        model_dir = fetch_model(settings.model_id, settings.revision, MODEL_FILES)
        if settings.voice.lower() not in speakers(model_dir):
            raise TTSSetupError(
                f"{settings.model_id} has no Qwen3-TTS speaker {settings.voice!r}: "
                "`nn voices --provider qwen` lists them."
            )
        model = load_model(model_dir, settings.device)
        wavs, sample_rate = model.generate_custom_voice(
            text=content,
            speaker=settings.voice,
            language=settings.language,
            instruct=settings.instruct,
        )
        return wav_bytes(wavs[:1], sample_rate)

    def list_voices(self, model_id: str | None) -> list[Voice]:
        model_dir = fetch_model(model_id or DEFAULT_MODEL, None, ["config.json"])
        return [
            Voice(name, name.replace("_", " ").title(), "Qwen3-TTS", "")
            for name in speakers(model_dir)
        ]
