"""What the local engines share: checking their extra is installed, downloading their
model from the Hugging Face Hub, picking a torch device and writing WAV audio.

The engines' packages are optional extras, so everything here imports them lazily."""

import io
import logging
import wave
from collections.abc import Sequence
from importlib.util import find_spec
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class TTSSetupError(RuntimeError):
    """A TTS engine that cannot run: an extra or a system library is missing, or its
    model did not download. The message says how to fix it."""


class MissingExtraError(TTSSetupError):
    pass


def require_extra(extra: str, modules: Sequence[str], note: str = "") -> None:
    """Raise ``MissingExtraError`` with the ``pip install`` command of ``extra`` when
    one of its ``modules`` is not installed. The modules are looked up, not imported:
    torch alone takes seconds to import."""
    if missing := [module for module in modules if find_spec(module) is None]:
        raise MissingExtraError(
            f"The {extra} TTS provider is not installed (missing "
            f"{', '.join(missing)}): pip install 'neuralnoise[{extra}]'{note}"
        )


def fetch_model(model_id: str, revision: str | None, patterns: Sequence[str]) -> Path:
    """The folder of the model in the Hugging Face cache, with the files matching
    ``patterns``. They download on first use; once cached they load without a
    connection, so a branch such as main is not updated until the cache is cleared."""
    from huggingface_hub import constants, snapshot_download
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

    allow = list(patterns)
    try:
        path = Path(
            snapshot_download(
                model_id, revision=revision, allow_patterns=allow, local_files_only=True
            )
        )
        if all(any(path.glob(pattern)) for pattern in allow):
            return path
    except LocalEntryNotFoundError:
        pass

    name = f"{model_id}@{revision or 'main'}"
    logger.info("Downloading %s from the Hugging Face Hub (first use only)", name)
    try:
        return Path(
            snapshot_download(model_id, revision=revision, allow_patterns=allow)
        )
    # OSError covers the connection errors and offline mode (HF_HUB_OFFLINE=1).
    except (HfHubHTTPError, LocalEntryNotFoundError, OSError) as error:
        raise TTSSetupError(
            f"Could not download the model {name} from the Hugging Face Hub: {error}. "
            "A model needs a connection on first use (and HF_TOKEN if it is gated or "
            f"private); then it loads offline from the cache, {constants.HF_HUB_CACHE}. "
            "Check the speaker's model_id and revision."
        ) from error


def select_device(device: str) -> str:
    """``device``, or for ``auto`` the GPU when torch finds one and else the CPU."""
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def wav_bytes(chunks: Sequence[Any], sample_rate: int) -> bytes:
    """Mono 16-bit WAV audio of ``chunks``, float samples between -1 and 1."""
    import numpy as np

    samples = [np.asarray(chunk, dtype=np.float32).reshape(-1) for chunk in chunks]
    joined = np.concatenate(samples) if samples else np.zeros(0, dtype=np.float32)
    pcm = (np.clip(joined, -1.0, 1.0) * 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())
    return buffer.getvalue()
