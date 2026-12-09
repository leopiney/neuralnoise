"""Fakes of the local TTS engines and of the Hugging Face Hub, for the fixtures of
``conftest.py``."""

import importlib.abc
import importlib.machinery
import importlib.util
import json
import sys
import types
from collections.abc import Iterator
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, ClassVar

import pytest
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

from neuralnoise.models import StudioConfig
from neuralnoise.tts.kokoro import load_pipeline
from neuralnoise.tts.qwen import load_model


class FakeHub:
    """The Hugging Face Hub, with a few repos of tiny files, and its cache in a
    temporary folder. ``online`` False fails every download, like no connection."""

    REPOS: ClassVar[dict[str, dict[str, str]]] = {
        "hexgrad/Kokoro-82M": {
            "config.json": "{}",
            "kokoro-v1_0.pth": "weights",
            "voices/af_heart.pt": "voice",
            "voices/am_michael.pt": "voice",
            "voices/ef_dora.pt": "voice",
            "samples/af_heart_0.wav": "not needed",
        },
        "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice": {
            "config.json": json.dumps(
                {"talker_config": {"spk_id": {"ryan": 1, "serena": 2, "uncle_fu": 3}}}
            ),
            "model.safetensors": "weights",
            "vocab.json": "{}",
            "merges.txt": "",
            "speech_tokenizer/model.safetensors": "weights",
            "README.md": "not needed",
        },
    }

    def __init__(self, cache: Path) -> None:
        self.cache = cache
        self.online = True
        self.downloads: list[tuple[str, str | None, tuple[str, ...]]] = []

    def snapshot_download(
        self,
        repo_id: str,
        revision: str | None = None,
        allow_patterns: list[str] | None = None,
        local_files_only: bool = False,
    ) -> str:
        snapshot = self.cache / repo_id / (revision or "main")
        if local_files_only:
            if not snapshot.exists():
                raise LocalEntryNotFoundError("Not in the cache")
            return str(snapshot)
        if not self.online:
            raise LocalEntryNotFoundError("Cannot reach the Hub: connection error")
        if repo_id not in self.REPOS:
            raise HfHubHTTPError(f"404 Client Error: Repository Not Found: {repo_id}")
        patterns = tuple(allow_patterns or ["*"])
        self.downloads.append((repo_id, revision, patterns))
        for name, content in self.REPOS[repo_id].items():
            if any(fnmatch(name, pattern) for pattern in patterns):
                (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
                (snapshot / name).write_text(content)
        snapshot.mkdir(parents=True, exist_ok=True)
        return str(snapshot)


class FailingImport(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Makes importing the module ``name`` raise ``error``."""

    def __init__(self, name: str, error: Exception) -> None:
        self.name = name
        self.error = error

    def find_spec(
        self, fullname: str, *args: Any
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname != self.name:
            return None
        return importlib.machinery.ModuleSpec(fullname, self)

    def exec_module(self, module: types.ModuleType) -> None:
        raise self.error


def fake_module(name: str, **attributes: Any) -> types.ModuleType:
    # With a spec, which importlib.util.find_spec reads to tell an installed module.
    module = importlib.util.module_from_spec(importlib.machinery.ModuleSpec(name, None))
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


class FakeTorch:
    """torch, with or without a GPU."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.gpu = False
        cuda = types.SimpleNamespace(is_available=lambda: self.gpu)
        module = fake_module("torch", cuda=cuda, bfloat16="bfloat16", float32="float32")
        monkeypatch.setitem(sys.modules, "torch", module)


class FakeKokoro:
    """kokoro: each text is 0.1 s of silence, spoken in two chunks."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.models: list[dict[str, Any]] = []
        self.spoken: list[tuple[str, str, float]] = []
        self.pipeline_error: Exception | None = None
        engine = self

        class KModel:
            def __init__(self, **kwargs: Any) -> None:
                engine.models.append(kwargs)

            def to(self, device: str) -> "KModel":
                engine.models[-1]["device"] = device
                return self

            def eval(self) -> "KModel":
                return self

        class KPipeline:
            def __init__(self, lang_code: str, repo_id: str, model: KModel) -> None:
                if engine.pipeline_error:
                    raise engine.pipeline_error
                engine.models[-1]["lang_code"] = lang_code

            def __call__(
                self, text: str, voice: str, speed: float
            ) -> Iterator[types.SimpleNamespace]:
                engine.spoken.append((text, voice, speed))
                yield types.SimpleNamespace(audio=[0.0] * 1200)
                yield types.SimpleNamespace(audio=None)
                yield types.SimpleNamespace(audio=[0.0] * 1200)

        monkeypatch.setitem(
            sys.modules,
            "kokoro",
            fake_module("kokoro", KModel=KModel, KPipeline=KPipeline),
        )
        load_pipeline.cache_clear()


class FakeQwen:
    """qwen_tts: each text is 0.1 s of silence at 24 kHz."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.loaded: list[tuple[str, str, str]] = []
        self.spoken: list[dict[str, Any]] = []
        engine = self

        class Qwen3TTSModel:
            @classmethod
            def from_pretrained(
                cls, path: str, device_map: str, dtype: str
            ) -> "Qwen3TTSModel":
                engine.loaded.append((path, device_map, dtype))
                return cls()

            def generate_custom_voice(
                self, **kwargs: Any
            ) -> tuple[list[list[float]], int]:
                engine.spoken.append(kwargs)
                return [[0.0] * 2400], 24000

        monkeypatch.setitem(
            sys.modules,
            "qwen_tts",
            fake_module("qwen_tts", Qwen3TTSModel=Qwen3TTSModel),
        )
        load_model.cache_clear()


def local_config(
    studio_config: StudioConfig, provider: str, **settings: Any
) -> StudioConfig:
    """``studio_config`` with both hosts on a local ``provider``."""
    config = studio_config.model_dump()
    for name in config["speakers"]:
        config["speakers"][name]["settings"] = {"provider": provider, **settings}
    return StudioConfig.model_validate(config)
