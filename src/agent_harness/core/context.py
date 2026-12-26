import json
from importlib.resources import files

from agent_harness.core.state import AgentState
from agent_harness.core.types import Message


class ContextError(ValueError):
    """消息不完整或超出上下文预算。"""


class ContextManager:
    """为模型整理消息，不修改原始状态。"""

    def __init__(
        self,
        max_tool_chars: int = 1000,
        max_context_tokens: int = 8192,
        reserved_output_tokens: int = 1024,
    ) -> None:
        if max_tool_chars < 1:
            raise ValueError("max_tool_chars 必须大于 0")
        if reserved_output_tokens < 0 or max_context_tokens <= reserved_output_tokens:
            raise ValueError("上下文预算必须大于非负的输出预留量")

        self.max_tool_chars = max_tool_chars
        self.max_context_tokens = max_context_tokens
        self.reserved_output_tokens = reserved_output_tokens

    def truncate_tool_result(self, content: str) -> str:
        if len(content) <= self.max_tool_chars:
            return content
        return content[: self.max_tool_chars] + "\n\n[工具结果已截断，后续内容未展示]"

    def estimate_tokens(self, messages: list[Message]) -> int:
        """按 UTF-8 字节长度估算，实际 Token 和工具定义需另计。"""
        payload = [message.model_dump(exclude_none=True) for message in messages]
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        return len(encoded.encode("utf-8")) + 8 * len(messages)

    def build(self, state: AgentState) -> list[Message]:
        """加载系统提示，校验工具消息，并在预算内复制消息。"""
        prompt = files("agent_harness").joinpath("prompts", "system.md").read_text(
            encoding="utf-8"
        ).strip()
        if not prompt:
            raise ContextError("系统提示词为空")

        result = [Message(role="system", content=prompt)]
        pending: set[str] = set()
        seen_calls: set[str] = set()
        for message in state["messages"]:
            if message.role == "tool":
                call_id = message.tool_call_id
                if not call_id or call_id not in pending:
                    raise ContextError("工具结果没有对应的待处理工具调用")
                pending.remove(call_id)
            else:
                if pending:
                    raise ContextError("工具调用缺少对应的工具结果")
                if message.tool_calls:
                    if message.role != "assistant":
                        raise ContextError("只有助手消息可以包含工具调用")
                    ids = [call.id for call in message.tool_calls]
                    if any(not call_id or call_id in seen_calls for call_id in ids):
                        raise ContextError("工具调用 ID 为空或重复")
                    if len(set(ids)) != len(ids):
                        raise ContextError("工具调用 ID 重复")
                    pending.update(ids)
                    seen_calls.update(ids)

            copy = message.model_copy(deep=True)
            if copy.role == "tool" and copy.content is not None:
                copy.content = self.truncate_tool_result(copy.content)
            result.append(copy)

        if pending:
            raise ContextError("工具调用缺少对应的工具结果")

        estimated = self.estimate_tokens(result)
        input_budget = self.max_context_tokens - self.reserved_output_tokens
        if estimated > input_budget:
            raise ContextError(
                f"估算输入为 {estimated} Token，超过输入预算 {input_budget}；"
                "请缩短消息或调整预算"
            )
        return result
