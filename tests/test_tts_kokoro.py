"""Kokoro, with fake ``kokoro`` and ``torch`` modules and a fake Hugging Face Hub
(``fakes.py``) standing in for the engine and the service."""

import sys
from typing import Any

import pytest
from fakes import FailingImport, FakeHub, FakeKokoro, FakeTorch

from neuralnoise.models import KokoroSpeakerSettings
from neuralnoise.tts import Voice
from neuralnoise.tts.kokoro import KokoroProvider
from neuralnoise.tts.local import MissingExtraError, TTSSetupError


def settings(**values: Any) -> KokoroSpeakerSettings:
    return KokoroSpeakerSettings.model_validate({"provider": "kokoro", **values})


def test_kokoro_speaks_with_the_downloaded_voice(
    kokoro: FakeKokoro, hub: FakeHub
) -> None:
    audio = KokoroProvider().synthesize("Hola", settings(voice="ef_dora", speed=1.2))

    assert audio.startswith(b"RIFF")
    [(text, voice, speed)] = kokoro.spoken
    assert (text, voice.endswith("voices/ef_dora.pt"), speed) == ("Hola", True, 1.2)
    [model] = kokoro.models
    assert model["repo_id"] == "hexgrad/Kokoro-82M"
    assert model["model"].endswith("kokoro-v1_0.pth")
    assert (model["lang_code"], model["device"]) == ("e", "cpu")
    # Only what this voice needs: not the other voices, nor the samples.
    [(_, _, patterns)] = hub.downloads
    assert patterns == ("config.json", "*.pth", "voices/ef_dora.pt")


def test_kokoro_uses_the_configured_device(
    kokoro: FakeKokoro, torch: FakeTorch
) -> None:
    torch.gpu = True
    KokoroProvider().synthesize("Hi", settings())
    KokoroProvider().synthesize("Hi", settings(device="cpu"))

    assert [model["device"] for model in kokoro.models] == ["cuda", "cpu"]


def test_kokoro_rejects_an_unknown_voice(kokoro: FakeKokoro) -> None:
    with pytest.raises(TTSSetupError, match=r"no Kokoro voice 'xx_nobody'.*nn voices"):
        KokoroProvider().synthesize("Hi", settings(voice="xx_nobody"))


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("espeak not installed on your system"),
        OSError("libespeak-ng.so.1: cannot open shared object file"),
    ],
)
def test_kokoro_without_espeak_ng_says_how_to_install_it(
    kokoro: FakeKokoro, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    if isinstance(error, OSError):
        # misaki loads the library when kokoro is imported.
        monkeypatch.delitem(sys.modules, "kokoro")
        monkeypatch.setattr(sys, "meta_path", [FailingImport("kokoro", error)])
    else:
        kokoro.pipeline_error = error

    with pytest.raises(TTSSetupError) as raised:
        KokoroProvider().synthesize("Hola", settings(voice="ef_dora"))

    message = str(raised.value)
    assert "espeak-ng" in message
    assert "Spanish" in message
    assert "apt install espeak-ng" in message


def test_kokoro_reraises_other_pipeline_errors(kokoro: FakeKokoro) -> None:
    kokoro.pipeline_error = RuntimeError("CUDA out of memory")
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        KokoroProvider().synthesize("Hi", settings())


def test_kokoro_without_the_extra_names_the_pip_install_command(
    monkeypatch: pytest.MonkeyPatch, hub: FakeHub
) -> None:
    monkeypatch.setitem(sys.modules, "kokoro", None)

    with pytest.raises(MissingExtraError, match=r"pip install 'neuralnoise\[kokoro\]'"):
        KokoroProvider().check()
    with pytest.raises(MissingExtraError, match=r"pip install 'neuralnoise\[kokoro\]'"):
        KokoroProvider().synthesize("Hi", settings())


def test_kokoro_on_python_3_13_explains_it_is_not_supported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "kokoro", None)
    monkeypatch.setattr(sys, "version_info", (3, 13, 0))

    with pytest.raises(MissingExtraError, match=r"needs Python < 3.13"):
        KokoroProvider().check()


def test_kokoro_lists_the_voices_of_the_model(kokoro: FakeKokoro, hub: FakeHub) -> None:
    assert KokoroProvider().list_voices(None) == [
        Voice("af_heart", "Heart", "American English", "female"),
        Voice("am_michael", "Michael", "American English", "male"),
        Voice("ef_dora", "Dora", "Spanish", "female"),
    ]
    assert hub.downloads == [("hexgrad/Kokoro-82M", None, ("voices/*.pt",))]
