"""What the local engines share, with a fake Hugging Face Hub (``fakes.py``) standing
in for the service."""

import io
import sys
import wave

import pytest
from fakes import FakeHub, FakeTorch

from neuralnoise.tts.local import (
    MissingExtraError,
    TTSSetupError,
    fetch_model,
    require_extra,
    select_device,
    wav_bytes,
)

KOKORO = "hexgrad/Kokoro-82M"


def test_model_downloads_on_first_use_into_the_cache(hub: FakeHub) -> None:
    path = fetch_model(KOKORO, None, ["config.json", "voices/af_heart.pt"])

    assert path.is_relative_to(hub.cache)
    assert sorted(p.name for p in path.rglob("*") if p.is_file()) == [
        "af_heart.pt",
        "config.json",
    ]
    assert hub.downloads == [(KOKORO, None, ("config.json", "voices/af_heart.pt"))]


def test_cached_model_loads_offline(hub: FakeHub) -> None:
    first = fetch_model(KOKORO, "v1", ["config.json"])
    hub.online = False

    assert fetch_model(KOKORO, "v1", ["config.json"]) == first
    assert len(hub.downloads) == 1


def test_files_missing_from_the_cache_are_downloaded(hub: FakeHub) -> None:
    fetch_model(KOKORO, None, ["voices/*.pt"])
    path = fetch_model(KOKORO, None, ["config.json", "*.pth"])

    assert (path / "kokoro-v1_0.pth").exists()
    assert len(hub.downloads) == 2


def test_model_download_failure_says_how_to_fix_it(hub: FakeHub) -> None:
    hub.online = False

    with pytest.raises(TTSSetupError) as error:
        fetch_model(KOKORO, "v1.0", ["config.json"])

    message = str(error.value)
    assert "Could not download the model hexgrad/Kokoro-82M@v1.0" in message
    assert "connection error" in message
    assert "connection on first use" in message
    assert "HF_TOKEN" in message
    assert "model_id and revision" in message


def test_unknown_model_fails_to_download(hub: FakeHub) -> None:
    with pytest.raises(TTSSetupError, match=r"nobody/nothing@main.*Not Found"):
        fetch_model("nobody/nothing", None, ["config.json"])


def test_require_extra_names_the_pip_install_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "kokoro", None)

    require_extra("kokoro", ["json"])
    with pytest.raises(MissingExtraError) as error:
        require_extra("kokoro", ["json", "kokoro"], ". A note")

    assert str(error.value) == (
        "The kokoro TTS provider is not installed (missing kokoro): "
        "pip install 'neuralnoise[kokoro]'. A note"
    )


@pytest.mark.parametrize(("gpu", "expected"), [(True, "cuda"), (False, "cpu")])
def test_auto_device_is_the_gpu_when_there_is_one(
    torch: FakeTorch, gpu: bool, expected: str
) -> None:
    torch.gpu = gpu
    assert select_device("auto") == expected
    assert select_device("cuda:1") == "cuda:1"


def test_wav_bytes_joins_the_chunks() -> None:
    audio = wav_bytes([[0.5, -2.0], [1.0]], 24000)

    with wave.open(io.BytesIO(audio)) as wav_file:
        assert wav_file.getframerate() == 24000
        assert wav_file.getnchannels() == 1
        frames = wav_file.readframes(3)
    assert [
        int.from_bytes(frames[i : i + 2], "little", signed=True) for i in (0, 2, 4)
    ] == [
        16383,
        -32767,
        32767,
    ]
    assert len(wav_bytes([], 24000)) == 44  # A header and no samples.
