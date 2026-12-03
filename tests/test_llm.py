"""An ag2 agent on AnyLLMConfig, with a mocked HTTP transport standing in for OpenAI:
the request ag2 builds, any-llm's provider and the OpenAI SDK are all real."""

import asyncio
import json
from typing import Any

import httpx
import pytest
from ag2 import Agent
from ag2.config import ModelProvider
from any_llm import AnyLLM
from any_llm.types.completion import ChatCompletion
from pydantic import BaseModel

from neuralnoise.llm import DEFAULT_MAX_RETRIES, AnyLLMConfig, api_key_names

MODEL = "openai:gpt-6-luna"

ADD_CALL = {
    "id": "call-1",
    "type": "function",
    "function": {"name": "add", "arguments": '{"a": 2, "b": 3}'},
}


def completion(message: dict[str, Any], finish_reason: str = "stop") -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-6-luna",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", **message},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


class FakeOpenAI:
    """Answers each chat request with the next answer, and records the requests."""

    def __init__(self, *answers: dict[str, Any]) -> None:
        self.answers = list(answers)
        self.requests: list[dict[str, Any]] = []
        self.clients: list[dict[str, Any]] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        return httpx.Response(200, json=self.answers.pop(0))


def fake_openai(
    monkeypatch: pytest.MonkeyPatch, *answers: dict[str, Any]
) -> FakeOpenAI:
    fake = FakeOpenAI(*answers)
    create = AnyLLM.create

    def create_with_transport(provider: str, **kwargs: Any) -> AnyLLM:
        fake.clients.append({"provider": provider, **kwargs})
        transport = httpx.MockTransport(fake.handle)
        return create(
            provider, http_client=httpx.AsyncClient(transport=transport), **kwargs
        )

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(AnyLLM, "create", create_with_transport)
    return fake


def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def test_agent_calls_tools_through_any_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = fake_openai(
        monkeypatch,
        completion({"content": None, "tool_calls": [ADD_CALL]}, "tool_calls"),
        completion({"content": "The sum is 5."}),
    )
    agent = Agent("Calculator", "You add.", config=AnyLLMConfig(MODEL), tools=[add])

    async def ask() -> tuple[str | None, str | None]:
        reply = await agent.ask("What is 2 + 3?")
        return await reply.content(), reply.response.provider

    assert asyncio.run(ask()) == ("The sum is 5.", "openai")

    assert fake.clients[0]["max_retries"] == DEFAULT_MAX_RETRIES
    first, second = fake.requests
    assert first["model"] == "gpt-6-luna"
    assert "temperature" not in first
    assert first["messages"] == [
        {"role": "system", "content": "You add."},
        {"role": "user", "content": "What is 2 + 3?"},
    ]
    assert first["tools"][0]["function"]["name"] == "add"
    assert second["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "call-1",
        "content": "5",
    }


class Answer(BaseModel):
    text: str


def test_structured_output_and_temperature(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = fake_openai(monkeypatch, completion({"content": '{"text": "Hi"}'}))
    config = AnyLLMConfig(MODEL, temperature=0.2)
    agent = Agent("Writer", "Answer in JSON.", config=config, response_schema=Answer)

    async def ask() -> object:
        return await (await agent.ask("Say hi")).content()

    assert asyncio.run(ask()) == Answer(text="Hi")
    (request,) = fake.requests
    assert request["temperature"] == 0.2
    assert request["response_format"]["type"] == "json_schema"
    assert request["response_format"]["json_schema"]["name"] == "Answer"


class StubLLM:
    """A provider that answers every request with a canned completion."""

    def __init__(self, answer: dict[str, Any]) -> None:
        self.answer = answer

    async def acompletion(self, **_: Any) -> ChatCompletion:
        return ChatCompletion.model_validate(self.answer)


def stub_provider(
    monkeypatch: pytest.MonkeyPatch, answer: dict[str, Any]
) -> list[dict[str, Any]]:
    clients: list[dict[str, Any]] = []

    def create(provider: str, **kwargs: Any) -> StubLLM:
        clients.append({"provider": provider, **kwargs})
        return StubLLM(answer)

    monkeypatch.setattr(AnyLLM, "create", create)
    return clients


def test_reasoning_and_no_retries_for_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    answer = completion({"content": "Hi", "reasoning": {"content": "Say hi back."}})
    clients = stub_provider(monkeypatch, answer)
    agent = Agent("Greeter", "Greet.", config=AnyLLMConfig("ollama:llama4"))

    async def ask() -> tuple[str | None, str | None]:
        reply = await agent.ask("Hello")
        return await reply.content(), reply.response.provider

    assert asyncio.run(ask()) == ("Hi", "ollama")
    # Ollama's SDK cannot retry, and any-llm rejects max_retries for it.
    assert clients == [{"provider": "ollama", "max_retries": None}]


def test_completion_without_choices(monkeypatch: pytest.MonkeyPatch) -> None:
    stub_provider(monkeypatch, {**completion({"content": "Hi"}), "choices": []})
    agent = Agent("Greeter", "Greet.", config=AnyLLMConfig(MODEL))

    async def ask() -> str | None:
        return (await agent.ask("Hello")).response.finish_reason

    assert asyncio.run(ask()) is None


def test_config() -> None:
    config = AnyLLMConfig("gemini:gemini-3.8-flash")
    assert config.provider is ModelProvider.OPENAI
    assert config.copy() == config
    assert config.copy() is not config


@pytest.mark.parametrize(
    ("model", "names"),
    [
        ("openai:gpt-6-luna", ("OPENAI_API_KEY",)),
        ("gemini:gemini-3.8-flash", ("GEMINI_API_KEY", "GOOGLE_API_KEY")),
        ("ollama:llama4", ()),
    ],
)
def test_api_key_names(model: str, names: tuple[str, ...]) -> None:
    assert api_key_names(model) == names


@pytest.mark.parametrize("model", ["gpt-6", "nope:model"])
def test_api_key_names_rejects_unknown_models(model: str) -> None:
    with pytest.raises(ValueError, match=r"model|provider"):
        api_key_names(model)
