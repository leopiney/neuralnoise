from pathlib import Path

import pytest

from neuralnoise.wizard import (
    ELEVENLABS_API_KEY,
    build_config,
    missing_api_keys,
    questions,
    save_api_key,
)


@pytest.fixture(autouse=True)
def no_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("OPENAI_API_KEY", ELEVENLABS_API_KEY):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)


def test_missing_api_keys_of_every_model(monkeypatch: pytest.MonkeyPatch) -> None:
    config = build_config(
        {
            "llm.model": "ollama:llama4",
            "llm.agent_models.EditorAgent": "gemini:gemini-3.8-flash",
        }
    )
    monkeypatch.setenv("GOOGLE_API_KEY", "set")
    assert missing_api_keys(config) == [(ELEVENLABS_API_KEY,)]

    monkeypatch.delenv("GOOGLE_API_KEY")
    assert missing_api_keys(config) == [
        ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        (ELEVENLABS_API_KEY,),
    ]


def test_save_api_key_appends_to_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("FIRECRAWL_API_KEY=fc")
    monkeypatch.setenv("GOOGLE_API_KEY", "")

    save_api_key(env_file, "OPENAI_API_KEY", "sk-1")
    save_api_key(env_file, ELEVENLABS_API_KEY, "el-1")

    assert env_file.read_text() == (
        "FIRECRAWL_API_KEY=fc\nOPENAI_API_KEY=sk-1\nELEVENLABS_API_KEY=el-1\n"
    )
    assert missing_api_keys(build_config({})) == []


def local_hosts(provider: str, *hosts: str) -> dict[str, str]:
    return {f"speakers.{host}.settings.provider": provider for host in hosts}


@pytest.mark.parametrize("provider", ["kokoro", "qwen"])
def test_no_elevenlabs_key_when_no_speaker_uses_it(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-1")
    one_local_host = build_config(local_hosts(provider, "speaker1"))
    assert missing_api_keys(one_local_host) == [(ELEVENLABS_API_KEY,)]

    both_local_hosts = build_config(local_hosts(provider, "speaker1", "speaker2"))
    assert missing_api_keys(both_local_hosts) == []


def test_composed_music_needs_the_elevenlabs_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-1")
    answers = local_hosts("kokoro", "speaker1", "speaker2")

    composed = build_config({**answers, "audio.intro_prompt": "Upbeat jingle"})
    assert missing_api_keys(composed) == [(ELEVENLABS_API_KEY,)]

    from_a_file = build_config(
        {**answers, "audio.intro_prompt": "Jingle", "audio.intro": "intro.mp3"}
    )
    assert missing_api_keys(from_a_file) == []


def test_questions_follow_the_host_provider() -> None:
    def asked(answers: dict[str, str]) -> list[tuple[str, str | None]]:
        return [
            (question.key, question.provider)
            for question in questions(answers)
            if question.key.startswith("speakers.speaker1.settings")
        ]

    assert asked({}) == [
        ("speakers.speaker1.settings.provider", None),
        ("speakers.speaker1.settings.voice_id", "elevenlabs"),
    ]
    assert asked(local_hosts("qwen", "speaker1")) == [
        ("speakers.speaker1.settings.voice", "qwen"),
    ]
    assert [q.key for q in questions(local_hosts("kokoro", "speaker1"))][-1] == (
        "speakers.speaker2.settings.voice_id"
    )


@pytest.mark.parametrize(
    ("provider", "voices"),
    [("kokoro", ["am_michael", "af_heart"]), ("qwen", ["ryan", "serena"])],
)
def test_local_hosts_get_a_voice_each(provider: str, voices: list[str]) -> None:
    config = build_config(local_hosts(provider, "speaker1", "speaker2"))

    settings = [config.speakers[host].settings for host in ("speaker1", "speaker2")]
    assert [s.provider for s in settings] == [provider, provider]
    assert [s.model_dump()["voice"] for s in settings] == voices

    chosen = build_config(
        {
            **local_hosts(provider, "speaker1"),
            "speakers.speaker1.settings.voice": "chosen",
        }
    )
    assert chosen.speakers["speaker1"].settings.model_dump()["voice"] == "chosen"
