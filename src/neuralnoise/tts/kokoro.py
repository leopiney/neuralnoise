"""Text to speech with Kokoro (hexgrad/Kokoro-82M), on this machine. It is an optional
extra, ``pip install 'neuralnoise[kokoro]'``, and its model downloads from the
Hugging Face Hub on first use."""

import sys
from functools import cache
from pathlib import Path
from typing import Any

from neuralnoise.models import KokoroSpeakerSettings
from neuralnoise.tts.elevenlabs import Voice
from neuralnoise.tts.local import (
    MissingExtraError,
    TTSSetupError,
    fetch_model,
    require_extra,
    select_device,
    wav_bytes,
)

EXTRA = "kokoro"
MODULES = ("kokoro", "torch", "numpy", "huggingface_hub")
DEFAULT_MODEL = KokoroSpeakerSettings.model_fields["model_id"].default
SAMPLE_RATE = 24000
LANGUAGES = {
    "a": "American English",
    "b": "British English",
    "e": "Spanish",
    "f": "French",
    "h": "Hindi",
    "i": "Italian",
    "j": "Japanese",
    "p": "Brazilian Portuguese",
    "z": "Mandarin Chinese",
}
GENDERS = {"f": "female", "m": "male"}
ESPEAK_HELP = (
    "Kokoro could not load espeak-ng, which it needs for {language}: install it "
    "(apt install espeak-ng, brew install espeak-ng, or the .msi of "
    "https://github.com/espeak-ng/espeak-ng/releases on Windows) and run again."
)


def _python_note() -> str:
    if sys.version_info >= (3, 13):
        return ". kokoro 0.9.4 needs Python < 3.13: use Python 3.11 or 3.12"
    return ""


def _import_kokoro(language: str) -> Any:
    try:
        import kokoro
    except ImportError as error:
        raise MissingExtraError(
            f"The kokoro TTS provider needs its extra: pip install "
            f"'neuralnoise[{EXTRA}]'{_python_note()}"
        ) from error
    # misaki, Kokoro's phonemizer, loads the espeak-ng library on import.
    except (OSError, RuntimeError) as error:
        raise TTSSetupError(ESPEAK_HELP.format(language=language)) from error
    return kokoro


@cache
def load_pipeline(model_dir: Path, model_id: str, lang_code: str, device: str) -> Any:
    """The Kokoro pipeline of a language, loaded once: loading the model takes a
    while."""
    language = LANGUAGES.get(lang_code, lang_code)
    kokoro = _import_kokoro(language)
    model_file = next(model_dir.glob("*.pth"))
    model = kokoro.KModel(
        repo_id=model_id, config=str(model_dir / "config.json"), model=str(model_file)
    )
    try:
        return kokoro.KPipeline(
            lang_code=lang_code,
            repo_id=model_id,
            model=model.to(select_device(device)).eval(),
        )
    except RuntimeError as error:
        # phonemizer: "espeak not installed on your system".
        if "espeak" in str(error).lower():
            raise TTSSetupError(ESPEAK_HELP.format(language=language)) from error
        raise


class KokoroProvider:
    audio_format = "wav"

    def check(self) -> None:
        require_extra(EXTRA, MODULES, _python_note())

    def synthesize(self, content: str, settings: KokoroSpeakerSettings) -> bytes:
        voice_file = f"voices/{settings.voice}.pt"
        model_dir = fetch_model(
            settings.model_id, settings.revision, ["config.json", "*.pth", voice_file]
        )
        if not (model_dir / voice_file).exists():
            raise TTSSetupError(
                f"{settings.model_id} has no Kokoro voice {settings.voice!r}: "
                "`nn voices --provider kokoro` lists them."
            )
        pipeline = load_pipeline(
            model_dir, settings.model_id, settings.voice[0], settings.device
        )
        results = pipeline(
            content, voice=str(model_dir / voice_file), speed=settings.speed
        )
        return wav_bytes(
            [result.audio for result in results if result.audio is not None],
            SAMPLE_RATE,
        )

    def list_voices(self, model_id: str | None) -> list[Voice]:
        model_dir = fetch_model(model_id or DEFAULT_MODEL, None, ["voices/*.pt"])
        return [
            Voice(
                path.stem,
                path.stem.partition("_")[2].replace("_", " ").title(),
                LANGUAGES.get(path.stem[0], ""),
                GENDERS.get(path.stem[1:2], ""),
            )
            for path in sorted(model_dir.glob("voices/*.pt"))
        ]
