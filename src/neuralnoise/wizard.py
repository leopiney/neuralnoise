"""What ``nn init`` asks, and how the answers become a configuration file.

Every answer is a dotted key of the configuration (``show.name``,
``speakers.speaker1.settings.voice_id``...) and its value, so the questions and
``nn init --set key=value`` fill the configuration the same way.
"""

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from neuralnoise.llm import api_key_names
from neuralnoise.models import StudioConfig
from neuralnoise.utils import package_root

ELEVENLABS_API_KEY = "ELEVENLABS_API_KEY"


@dataclass(frozen=True, slots=True)
class Question:
    key: str
    text: str
    provider: str | None = None
    """Asked only when the host's voice provider is this one."""
    default: str | None = None
    """The answer to suggest, when the default configuration has none."""


def _host_questions(
    host: str, ordinal: str, kokoro_voice: str, qwen_voice: str
) -> tuple[Question, ...]:
    settings = f"speakers.{host}.settings"
    return (
        Question(f"speakers.{host}.name", f"{ordinal} host's name"),
        Question(f"speakers.{host}.about", f"About the {ordinal.lower()} host"),
        Question(
            f"{settings}.provider",
            f"{ordinal} host's voice provider: elevenlabs, or kokoro or qwen to run "
            "on this machine",
        ),
        Question(
            f"{settings}.voice_id",
            f"{ordinal} host's ElevenLabs voice ID (`nn voices` lists them)",
            provider="elevenlabs",
        ),
        Question(
            f"{settings}.voice",
            f"{ordinal} host's Kokoro voice (`nn voices --provider kokoro` lists them)",
            provider="kokoro",
            default=kokoro_voice,
        ),
        Question(
            f"{settings}.voice",
            f"{ordinal} host's Qwen3-TTS speaker (`nn voices --provider qwen` lists "
            "them)",
            provider="qwen",
            default=qwen_voice,
        ),
    )


QUESTIONS = (
    Question("show.name", "Podcast name"),
    Question("show.about", "What is the show about?"),
    Question("show.language", "Language of the episodes"),
    Question("show.format", "Episode format: conversation, interview or narrative"),
    Question("llm.model", "LLM for the agents, as provider:model"),
    *_host_questions("speaker1", "First", "am_michael", "ryan"),
    *_host_questions("speaker2", "Second", "af_heart", "serena"),
)


def _host_provider(answers: Mapping[str, str], key: str) -> str:
    host_settings = key.rpartition(".settings.")[0]
    provider: str = answers.get(f"{host_settings}.settings.provider") or get_value(
        default_config(), f"{host_settings}.settings.provider"
    )
    return provider


def questions(answers: Mapping[str, str]) -> list[Question]:
    """The questions ``answers`` leaves open. A host is asked for a voice of its own
    provider only."""
    return [
        question
        for question in QUESTIONS
        if question.key not in answers
        and (
            question.provider is None
            or question.provider == _host_provider(answers, question.key)
        )
    ]


def default_config() -> dict[str, Any]:
    """The configuration ``nn init`` starts from."""
    config: dict[str, Any] = json.loads(
        (package_root / "default_config.json").read_text()
    )
    return config


def get_value(config: Mapping[str, Any], key: str) -> Any:
    value: Any = config
    for part in key.split("."):
        value = value[part]
    return value


def set_value(config: dict[str, Any], key: str, value: str) -> None:
    *parents, last = key.split(".")
    node = config
    try:
        for part in parents:
            node = node.setdefault(part, {})
        node[last] = value
    except (AttributeError, TypeError) as error:
        # A parent is a value ("show.name.x"), not a section.
        raise ValueError(f"Cannot set {key}: {'.'.join(parents)} is a value") from error


def parse_assignments(assignments: list[str]) -> dict[str, str]:
    """``["show.name=Rust Weekly"]`` as ``{"show.name": "Rust Weekly"}``."""
    answers = {}
    for assignment in assignments:
        key, separator, value = assignment.partition("=")
        if not separator or not key.strip():
            raise ValueError(f"Expected key=value, got {assignment!r}")
        answers[key.strip()] = value
    return answers


def build_config(answers: Mapping[str, str]) -> StudioConfig:
    """The default configuration with ``answers`` filled in.

    Raises ``ValueError`` (a pydantic ``ValidationError`` included) when an answer
    does not fit the configuration.
    """
    config = default_config()
    # A local host's voice, when not given: each host gets its own.
    voices = {q.key: q.default for q in questions(answers) if q.provider and q.default}
    for key, value in {**voices, **answers}.items():
        set_value(config, key, value)
    studio_config = StudioConfig.model_validate(config)
    for model in models(studio_config):
        api_key_names(model)  # Fails on a model any-llm cannot run.
    return studio_config


def models(config: StudioConfig) -> list[str]:
    return sorted({config.llm.model, *config.llm.agent_models.values()})


def uses_elevenlabs(config: StudioConfig) -> bool:
    """Whether a host speaks with ElevenLabs, or ElevenLabs composes the music."""
    audio = config.audio
    composes = audio is not None and bool(
        (audio.intro_prompt and not audio.intro)
        or (audio.outro_prompt and not audio.outro)
    )
    speakers = config.speakers.values()
    return composes or any(s.settings.provider == "elevenlabs" for s in speakers)


def missing_api_keys(config: StudioConfig) -> list[tuple[str, ...]]:
    """The API keys ``config`` needs that are not in the environment, each as the
    names it can go by."""
    needed = [api_key_names(model) for model in models(config)]
    if uses_elevenlabs(config):
        needed.append((ELEVENLABS_API_KEY,))
    return [
        names
        for names in dict.fromkeys(needed)
        if names and not any(os.getenv(name) for name in names)
    ]


def save_api_key(env_file: Path, name: str, value: str) -> None:
    """Add the key to ``env_file`` (the ``.env`` the CLI loads) and to this process."""
    text = env_file.read_text() if env_file.exists() else ""
    if text and not text.endswith("\n"):
        text += "\n"
    env_file.write_text(f"{text}{name}={value}\n")
    os.environ[name] = value
