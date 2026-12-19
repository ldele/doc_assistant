"""The streaming answer path's chat model for an OpenAI-compatible server (ADR-060).

Apart from ``compatible`` because this is the half that needs LangChain: what is sent, what is read
and what never leaves are that module's, and this one only gives them the shape the answer path
streams.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field, SecretStr

from doc_assistant.providers.compatible import Usage, stream_chat
from doc_assistant.providers.providers import Endpoint

_ROLES = {"human": "user", "ai": "assistant", "system": "system"}


def _as_messages(messages: list[BaseMessage]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for m in messages:
        role = _ROLES.get(m.type, "user")
        content = m.content if isinstance(m.content, str) else str(m.content)
        out.append({"role": role, "content": content})
    return out


class CompatibleChatModel(BaseChatModel):
    """The streaming answer path's chat model for a compatible server.

    ``model`` carries the model name, as ``ChatAnthropic`` and ``OllamaLLM`` do, so the controller
    records it without knowing which adapter ran. The key is held as a ``SecretStr`` and sent only
    to ``address``.
    """

    provider_id: str
    name_shown: str
    address: str
    model: str
    api_key: SecretStr | None = Field(default=None, repr=False)

    @property
    def _llm_type(self) -> str:
        return "openai-compatible"

    def _endpoint(self) -> Endpoint:
        key = self.api_key.get_secret_value() if self.api_key is not None else None
        return Endpoint(self.provider_id, self.name_shown, self.address, key)

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        for event in stream_chat(self._endpoint(), self.model, _as_messages(messages)):
            if isinstance(event, Usage):
                yield ChatGenerationChunk(
                    message=AIMessageChunk(
                        content="",
                        usage_metadata={
                            "input_tokens": event.prompt_tokens,
                            "output_tokens": event.completion_tokens,
                            "total_tokens": event.prompt_tokens + event.completion_tokens,
                        },
                    )
                )
                continue
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=event))
            if run_manager is not None:
                run_manager.on_llm_new_token(event, chunk=chunk)
            yield chunk

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        text: list[str] = []
        usage: Usage | None = None
        for event in stream_chat(self._endpoint(), self.model, _as_messages(messages)):
            if isinstance(event, Usage):
                usage = event
            else:
                text.append(event)
        message = AIMessage(content="".join(text))
        if usage is not None:
            message.usage_metadata = {
                "input_tokens": usage.prompt_tokens,
                "output_tokens": usage.completion_tokens,
                "total_tokens": usage.prompt_tokens + usage.completion_tokens,
            }
        return ChatResult(generations=[ChatGeneration(message=message)])
