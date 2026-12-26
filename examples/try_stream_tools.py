import asyncio
from types import SimpleNamespace as Object
from unittest.mock import patch

from agent_harness.core.executor import ToolExecutor
from agent_harness.core.types import Message
from agent_harness.models.litellm_adapter import LiteLLMClient
from agent_harness.tools.calculator import AddTool
from agent_harness.tools.registry import ToolRegistry


def tool_chunk(index, call_id=None, name=None, arguments=None):
    """构造一个包含工具调用分片的模拟响应块。"""

    call = Object(
        index=index,
        id=call_id,
        function=Object(
            name=name,
            arguments=arguments,
        ),
    )

    return Object(
        choices=[
            Object(
                delta=Object(
                    content=None,
                    tool_calls=[call],
                ),
                finish_reason=None,
            )
        ]
    )


async def fake_stream():
    """模拟两个工具的参数交错到达。"""

    yield tool_chunk(
        index=0,
        call_id="call_0",
        name="add",
        arguments='{"a": 123,',
    )

    yield tool_chunk(
        index=1,
        call_id="call_1",
        name="add",
        arguments='{"a": 10,',
    )

    yield tool_chunk(index=0, arguments='"b": 456}')
    yield tool_chunk(index=1, arguments='"b": 20}')


async def fake_acompletion(**kwargs):
    """替代真正的 LiteLLM 请求，不访问网络。"""

    return fake_stream()


async def main():
    registry = ToolRegistry()
    registry.register(AddTool())

    executor = ToolExecutor(registry)
    model = LiteLLMClient(model="example/model")

    # 临时替换适配器中的 acompletion。
    with patch(
        "agent_harness.models.litellm_adapter.acompletion",
        fake_acompletion,
    ):
        response = await model.generate_stream(
            messages=[
                Message(role="user", content="请执行两次加法。")
            ],
            tools=registry.get_schemas(),
        )

    print("流结束，组装完成：")

    for call in response.tool_calls:
        print(f"{call.id}: {call.name}({call.args})")

    print("\n开始执行工具：")

    for call in response.tool_calls:
        result = await executor.execute(call)
        print(f"{result.call_id}: {result.content}")


if __name__ == "__main__":
    asyncio.run(main())