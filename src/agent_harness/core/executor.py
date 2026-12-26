from pydantic import ValidationError

from agent_harness.core.types import ReadDocument, ToolCall, ToolResult
from agent_harness.tools.registry import ToolRegistry


class ToolExecutor:
    """查找、校验并执行工具。"""

    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry

    async def execute(self, call: ToolCall) -> ToolResult:
        tool = self.registry.get(call.name)

        if tool is None:
            return ToolResult(
                call_id=call.id,
                content=f"未找到工具：{call.name}",
                is_error=True,
            )

        try:
            args = tool.args_schema.model_validate(call.args)
        except ValidationError as exc:
            return ToolResult(
                call_id=call.id,
                content=f"工具参数错误：{exc}",
                is_error=True,
            )

        try:
            content = await tool.execute(**args.model_dump())
        # 已注册的工具可能抛出各自的异常，统一返回带调用 ID 的失败结果。
        except Exception as exc:  # noqa: BLE001
            return ToolResult(
                call_id=call.id,
                content=f"工具执行失败：{exc}",
                is_error=True,
            )

        if isinstance(content, ReadDocument):
            return ToolResult(
                call_id=call.id,
                content=content.content,
                source_path=content.path,
            )

        return ToolResult(call_id=call.id, content=content)
