"""Qwen3-TTS, with fake ``qwen_tts`` and ``torch`` modules and a fake Hugging Face Hub
(``fakes.py``) standing in for the engine and the service."""

import logging
import sys
from typing import Any

import pytest
from fakes import FakeHub, FakeQwen, FakeTorch

from neuralnoise.models import QwenSpeakerSettings
from neuralnoise.tts import Voice
from neuralnoise.tts.local import MissingExtraError, TTSSetupError
from neuralnoise.tts.qwen import QwenProvider


def settings(**values: Any) -> QwenSpeakerSettings:
    return QwenSpeakerSettings.model_validate({"provider": "qwen", **values})


def test_qwen_speaks_with_the_configured_speaker(qwen: FakeQwen, hub: FakeHub) -> None:
    voice = settings(voice="Serena", language="english", instruct="Calm")

    audio = QwenProvider().synthesize("Hello", voice)

    assert audio.startswith(b"RIFF")
    assert qwen.spoken == [
        {
            "text": "Hello",
            "speaker": "Serena",
            "language": "english",
            "instruct": "Calm",
        }
    ]
    [(model_id, revision, _)] = hub.downloads
    assert (model_id, revision) == ("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", None)


def test_qwen_picks_the_gpu_when_there_is_one(qwen: FakeQwen, torch: FakeTorch) -> None:
    torch.gpu = True
    QwenProvider().synthesize("Hi", settings())

    [(_, device, dtype)] = qwen.loaded
    assert (device, dtype) == ("cuda", "bfloat16")


def test_qwen_on_the_cpu_warns_it_is_slow(
    qwen: FakeQwen, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        QwenProvider().synthesize("Hi", settings())

    [(_, device, dtype)] = qwen.loaded
    assert (device, dtype) == ("cpu", "bfloat16")
    assert "runs on the CPU, which is slow" in caplog.text


def test_qwen_uses_the_configured_device(
    qwen: FakeQwen, torch: FakeTorch, caplog: pytest.LogCaptureFixture
) -> None:
    torch.gpu = True
    with caplog.at_level(logging.WARNING):
        QwenProvider().synthesize("Hi", settings(device="mps"))

    [(_, device, dtype)] = qwen.loaded
    assert (device, dtype) == ("mps", "float32")
    assert "CPU" not in caplog.text


def test_qwen_rejects_an_unknown_speaker(qwen: FakeQwen) -> None:
    with pytest.raises(
        TTSSetupError, match=r"no Qwen3-TTS speaker 'nobody'.*nn voices"
    ):
        QwenProvider().synthesize("Hi", settings(voice="nobody"))
    assert qwen.loaded == []


def test_qwen_without_the_extra_names_the_pip_install_command(
    monkeypatch: pytest.MonkeyPatch, hub: FakeHub, torch: FakeTorch
) -> None:
    monkeypatch.setitem(sys.modules, "qwen_tts", None)

    with pytest.raises(MissingExtraError, match=r"pip install 'neuralnoise\[qwen\]'"):
        QwenProvider().check()
    with pytest.raises(MissingExtraError, match=r"pip install 'neuralnoise\[qwen\]'"):
        QwenProvider().synthesize("Hi", settings())


def test_qwen_lists_the_speakers_of_the_model(qwen: FakeQwen, hub: FakeHub) -> None:
    assert QwenProvider().list_voices(None) == [
        Voice("ryan", "Ryan", "Qwen3-TTS", ""),
        Voice("serena", "Serena", "Qwen3-TTS", ""),
        Voice("uncle_fu", "Uncle Fu", "Qwen3-TTS", ""),
    ]
    # Only the config, not the weights.
    assert hub.downloads[0][2] == ("config.json",)
