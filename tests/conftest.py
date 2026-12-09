from collections.abc import Iterator
from pathlib import Path

import huggingface_hub
import pytest
from fakes import FakeHub, FakeKokoro, FakeQwen, FakeTorch

from neuralnoise.models import StudioConfig
from neuralnoise.tts.kokoro import load_pipeline
from neuralnoise.tts.qwen import load_model


@pytest.fixture
def studio_config() -> StudioConfig:
    return StudioConfig.model_validate(
        {
            "show": {"name": "Test Show", "about": "About it", "language": "English"},
            "speakers": {
                "speaker1": {
                    "name": "Zach",
                    "about": "Host",
                    "settings": {
                        "provider": "elevenlabs",
                        "voice_id": "bIHbv24MWmeRgasZH58o",
                    },
                },
                "speaker2": {
                    "name": "Emily",
                    "about": "Co-host",
                    "settings": {
                        "provider": "elevenlabs",
                        "voice_id": "cgSgspJ2msm6clMCkdW9",
                    },
                },
            },
        }
    )


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeHub:
    fake = FakeHub(tmp_path / "hf-cache")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake.snapshot_download)
    return fake


@pytest.fixture
def torch(monkeypatch: pytest.MonkeyPatch) -> FakeTorch:
    return FakeTorch(monkeypatch)


@pytest.fixture
def kokoro(
    monkeypatch: pytest.MonkeyPatch, hub: FakeHub, torch: FakeTorch
) -> Iterator[FakeKokoro]:
    engine = FakeKokoro(monkeypatch)
    yield engine
    load_pipeline.cache_clear()


@pytest.fixture
def qwen(
    monkeypatch: pytest.MonkeyPatch, hub: FakeHub, torch: FakeTorch
) -> Iterator[FakeQwen]:
    engine = FakeQwen(monkeypatch)
    yield engine
    load_model.cache_clear()
