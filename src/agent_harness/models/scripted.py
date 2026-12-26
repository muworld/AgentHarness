from collections.abc import Callable
from copy import deepcopy

from agent_harness.core.types import (
    Message,
    ModelResponse,
    ToolDefinition,
)


class ScriptedModelClient:
    """按预设顺序返回响应的模拟模型。"""

    def __init__(self, responses: list[ModelResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    async def generate(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> ModelResponse:
        # 保存本次请求，方便测试时检查
        self.calls.append(
            {
                "messages": deepcopy(messages),
                "tools": deepcopy(tools),
            }
        )

        if not self._responses:
            raise RuntimeError("模拟模型的预设响应已经用完")

        return self._responses.pop(0)

    async def generate_stream(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> ModelResponse:
        """用预设响应模拟一次流式调用。"""

        response = await self.generate(messages, tools)

        if response.content and on_text is not None:
            on_text(response.content)

        return response