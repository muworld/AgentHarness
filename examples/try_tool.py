import asyncio

from agent_harness.core.executor import ToolExecutor
from agent_harness.core.types import ToolCall
from agent_harness.tools.calculator import AddTool
from agent_harness.tools.registry import ToolRegistry


async def main():
    registry = ToolRegistry()
    registry.register(AddTool())

    executor = ToolExecutor(registry)

    call = ToolCall(
        id="call_001",
        name="add",
        args={"a": 2, "b": 3},
    )

    result = await executor.execute(call)

    print("可用工具：", registry.list_tools())
    print("调用结果：", result.content)
    print("是否出错：", result.is_error)


if __name__ == "__main__":
    asyncio.run(main())