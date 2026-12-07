from pathlib import Path

import pytest

from neuralnoise.wizard import (
    ELEVENLABS_API_KEY,
    QUESTIONS,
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


PIPER_HOST = {
    "speakers.speaker1.settings.provider": "piper",
    "speakers.speaker1.settings.model_path": "en.onnx",
}


def test_no_elevenlabs_key_when_no_speaker_uses_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-1")
    one_piper_host = build_config(PIPER_HOST)
    assert missing_api_keys(one_piper_host) == [(ELEVENLABS_API_KEY,)]

    both_piper_hosts = build_config(
        {**PIPER_HOST, **{k.replace("1", "2"): v for k, v in PIPER_HOST.items()}}
    )
    assert missing_api_keys(both_piper_hosts) == []


def test_questions_skip_the_voice_id_of_other_providers() -> None:
    assert questions({}) == list(QUESTIONS)
    asked = [question.key for question in questions(PIPER_HOST)]
    assert "speakers.speaker1.settings.voice_id" not in asked
    assert "speakers.speaker2.settings.voice_id" in asked
