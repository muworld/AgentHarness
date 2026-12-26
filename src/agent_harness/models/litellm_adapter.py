import json
from collections.abc import Callable

from litellm import acompletion

from agent_harness.core.types import (
    Message,
    ModelResponse,
    ToolCall,
    ToolDefinition,
)


def to_litellm_message(message: Message) -> dict:
    """把项目内部消息转换为 LiteLLM 格式。"""
    result = {
        "role": message.role,
        "content": message.content,
    }

    if message.tool_calls:
        result["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(
                        call.args,
                        ensure_ascii=False,
                    ),
                },
            }
            for call in message.tool_calls
        ]

    if message.tool_call_id:
        result["tool_call_id"] = message.tool_call_id

    return result


def to_litellm_tool(tool: ToolDefinition) -> dict:
    """把项目内部工具说明转换为 LiteLLM 格式。"""
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


class LiteLLMClient:
    """通过 LiteLLM 调用真实模型。"""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.api_base = api_base

    async def generate(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> ModelResponse:
        request = {
            "model": self.model,
            "messages": [
                to_litellm_message(message)
                for message in messages
            ],
        }

        if tools:
            request["tools"] = [
                to_litellm_tool(tool)
                for tool in tools
            ]

        if self.api_key:
            request["api_key"] = self.api_key

        if self.api_base:
            request["api_base"] = self.api_base

        response = await acompletion(**request)

        choice = response.choices[0]
        response_message = choice.message

        tool_calls = []

        for call in response_message.tool_calls or []:
            tool_calls.append(
                ToolCall(
                    id=call.id,
                    name=call.function.name,
                    args=json.loads(call.function.arguments),
                )
            )

        usage = response.usage

        return ModelResponse(
            content=response_message.content,
            tool_calls=tool_calls,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            finish_reason=choice.finish_reason,
        )

    async def generate_stream(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> ModelResponse:
        """接收流式响应，最终返回完整的模型结果。"""

        request = {
            "model": self.model,
            "messages": [
                to_litellm_message(message)
                for message in messages
            ],
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        if tools:
            request["tools"] = [
                to_litellm_tool(tool)
                for tool in tools
            ]

        if self.api_key:
            request["api_key"] = self.api_key

        if self.api_base:
            request["api_base"] = self.api_base

        stream = await acompletion(**request)

        text_parts: list[str] = []

        # 每个 index 对应一次独立的工具调用。
        tool_parts: dict[int, dict[str, str]] = {}

        input_tokens = 0
        output_tokens = 0
        finish_reason = None

        async for chunk in stream:
            # 用量可能在最后一个 choices 为空的块中。
            usage = getattr(chunk, "usage", None)

            if usage is not None:
                input_tokens = getattr(usage, "prompt_tokens", 0) or 0
                output_tokens = getattr(usage, "completion_tokens", 0) or 0

            if not chunk.choices:
                continue

            choice = chunk.choices[0]
            delta = choice.delta

            if choice.finish_reason is not None:
                finish_reason = choice.finish_reason

            # 收集文本，并通知调用方。
            if delta.content:
                text_parts.append(delta.content)

                if on_text is not None:
                    on_text(delta.content)

            # 按 index 组装工具调用。
            for call in delta.tool_calls or []:
                index = call.index

                if index is None:
                    raise ValueError("工具调用分片缺少 index")

                if index not in tool_parts:
                    tool_parts[index] = {
                        "id": "",
                        "name": "",
                        "arguments": "",
                    }

                parts = tool_parts[index]

                if call.id:
                    parts["id"] += call.id

                if call.function:
                    if call.function.name:
                        parts["name"] += call.function.name

                    if call.function.arguments:
                        parts["arguments"] += call.function.arguments

        # 只有整轮响应结束后才解析工具参数。
        tool_calls = []

        for index in sorted(tool_parts):
            parts = tool_parts[index]

            if not parts["id"] or not parts["name"]:
                raise ValueError(
                    f"工具调用 {index} 缺少 ID 或工具名称"
                )

            try:
                args = json.loads(parts["arguments"])
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"工具调用 {index} 的参数不是完整 JSON"
                ) from exc

            if not isinstance(args, dict):
                raise TypeError(
                    f"工具调用 {index} 的参数必须是 JSON 对象"
                )

            tool_calls.append(
                ToolCall(
                    id=parts["id"],
                    name=parts["name"],
                    args=args,
                )
            )

        return ModelResponse(
            content="".join(text_parts) or None,
            tool_calls=tool_calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            finish_reason=finish_reason,
        )
