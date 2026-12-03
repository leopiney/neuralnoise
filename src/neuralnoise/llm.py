"""The agents' model router: every chat call goes through any-llm.

A model is an any-llm model name, ``<provider>:<model>``: ``openai:gpt-6.1-terra``,
``anthropic:claude-sonnet-5-5``, ``gemini:gemini-3.8-flash``, ``ollama:llama4``, and
so on (https://mozilla-ai.github.io/any-llm/providers/). any-llm reads each
provider's API key from its usual environment variable (``OPENAI_API_KEY``,
``ANTHROPIC_API_KEY``, ``GEMINI_API_KEY``...).

ag2 builds the request in the OpenAI Chat Completions format, which any-llm takes
and translates for the provider; the answer comes back in the same format.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from itertools import chain
from typing import TYPE_CHECKING, Any, Self, cast

from ag2.config import ModelConfig, ModelProvider
from ag2.config.openai.mappers import (
    convert_messages,
    normalize_usage,
    response_proto_to_schema,
    tool_to_api,
)
from ag2.context import ConversationContext
from ag2.events import (
    BaseEvent,
    ModelMessage,
    ModelReasoning,
    ModelResponse,
    ToolCallEvent,
    ToolCallsEvent,
    Usage,
)
from ag2.response import ResponseProto
from ag2.tools.schemas import ToolSchema
from fast_depends.library.serializer import SerializerProto
from openai.types.chat import ChatCompletionMessageFunctionToolCall

if TYPE_CHECKING:
    from any_llm.types.completion import ChatCompletion

DEFAULT_MAX_RETRIES = 5


@dataclass(frozen=True, slots=True)
class AnyLLMConfig(ModelConfig):
    """An ag2 ``ModelConfig`` that runs the agent on any model any-llm supports."""

    model: str
    max_retries: int = DEFAULT_MAX_RETRIES
    """Retries on rate limits and server errors, for the providers whose SDK retries."""
    temperature: float | None = None

    @property
    def provider(self) -> ModelProvider:
        # ag2 has no member for a router; the requests are in the OpenAI format.
        return ModelProvider.OPENAI

    def copy(self) -> Self:
        return replace(self)

    def create(self) -> "AnyLLMClient":
        return AnyLLMClient(self)


class AnyLLMClient:
    """An ag2 ``LLMClient`` that sends each turn to the provider through any-llm."""

    def __init__(self, config: AnyLLMConfig) -> None:
        self.config = config

    async def __call__(
        self,
        messages: Sequence[BaseEvent],
        context: ConversationContext,
        *,
        tools: Iterable[ToolSchema],
        response_schema: ResponseProto[Any] | None,
        serializer: SerializerProto,
    ) -> ModelResponse:
        # Imported here: any-llm takes a few seconds to import.
        from any_llm import AnyLLM

        prompt: Iterable[str] = context.prompt
        if response_schema and response_schema.system_prompt:
            prompt = chain(prompt, (response_schema.system_prompt,))

        options: dict[str, Any] = {}
        if self.config.temperature is not None:
            options["temperature"] = self.config.temperature
        if response_format := response_proto_to_schema(response_schema):
            options["response_format"] = response_format
        if api_tools := [tool_to_api(tool) for tool in tools]:
            options["tools"] = api_tools

        provider, model = AnyLLM.split_model_provider(self.config.model)
        # A provider whose SDK cannot retry (Ollama, for one) rejects max_retries.
        retries = AnyLLM.get_provider_class(provider).MAX_RETRIES_SUPPORT
        llm = AnyLLM.create(
            provider,
            max_retries=None if retries == "unsupported" else self.config.max_retries,
        )
        # ag2 types the messages as OpenAI TypedDicts, which are plain dicts.
        api_messages: list[Any] = convert_messages(prompt, messages, serializer)
        completion = await llm.acompletion(
            model=model, messages=api_messages, **options
        )
        # Not streamed, so the answer is a whole completion.
        return await _model_response(
            cast("ChatCompletion", completion), context, str(provider)
        )


async def _model_response(
    completion: "ChatCompletion", context: ConversationContext, provider: str
) -> ModelResponse:
    message: ModelMessage | None = None
    calls: list[ToolCallEvent] = []
    finish_reason: str | None = None

    # A completion can arrive with no choices: a content filter answers that way.
    if completion.choices:
        choice = completion.choices[0]
        finish_reason = choice.finish_reason
        if (reasoning := choice.message.reasoning) and reasoning.content:
            await context.send(ModelReasoning(reasoning.content))
        if content := choice.message.content:
            message = ModelMessage(content)
            await context.send(message)
        calls = [
            ToolCallEvent(
                id=call.id, name=call.function.name, arguments=call.function.arguments
            )
            for call in choice.message.tool_calls or ()
            # ag2 sends function tools only.
            if isinstance(call, ChatCompletionMessageFunctionToolCall)
        ]

    return ModelResponse(
        message=message,
        tool_calls=ToolCallsEvent(calls),
        usage=normalize_usage(completion.usage) if completion.usage else Usage(),
        model=completion.model,
        provider=provider,
        finish_reason=finish_reason,
        response_id=completion.id,
    )


def api_key_names(model: str) -> tuple[str, ...]:
    """The environment variables that hold the API key of ``model``'s provider; any one
    of them will do. A local provider (Ollama, for one) needs none.

    Raises ``ValueError`` for a model name that is not ``<provider>:<model>`` with a
    provider any-llm supports.
    """
    from any_llm import AnyLLM, UnsupportedProviderError

    try:
        provider, _ = AnyLLM.split_model_provider(model)
        names = AnyLLM.get_provider_class(provider).ENV_API_KEY_NAME
    except UnsupportedProviderError as error:
        raise ValueError(str(error)) from error
    # any-llm writes alternatives as "GEMINI_API_KEY/GOOGLE_API_KEY", and no key as "None".
    return tuple(name for name in str(names).split("/") if name not in ("", "None"))
