from collections.abc import Callable
from typing import Protocol

from agent_harness.core.types import (
    Message,
    ModelResponse,
    ToolDefinition,
)


class BaseModelClient(Protocol):
    """模型客户端需要遵守的接口。"""

    async def generate(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> ModelResponse:
        """接收消息和工具说明，返回一次模型响应。"""
        ...

    async def generate_stream(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> ModelResponse:
        """逐段通知文本，并在结束时返回完整响应。"""
        ...