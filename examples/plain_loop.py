import asyncio
import os

from dotenv import load_dotenv

from agent_harness.config import Settings
from agent_harness.core.executor import ToolExecutor
from agent_harness.core.types import Message
from agent_harness.models.litellm_adapter import LiteLLMClient
from agent_harness.tools.calculator import AddTool
from agent_harness.tools.registry import ToolRegistry


async def main():
    # 1. 加载配置并创建模型客户端
    load_dotenv()

    settings = Settings()
    api_key = os.getenv("DASHSCOPE_API_KEY")

    if not api_key:
        raise RuntimeError("请先设置 DASHSCOPE_API_KEY")

    model = LiteLLMClient(
        model=settings.model,
        api_key=api_key,
        api_base=settings.api_base,
    )

    # 2. 注册工具并创建执行器
    registry = ToolRegistry()
    registry.register(AddTool())

    executor = ToolExecutor(registry)

    # 3. 准备初始消息
    messages = [
        Message(
            role="system",
            content="你是一个助手。遇到加法计算时，请使用 add 工具。",
        ),
        Message(
            role="user",
            content="先计算 123 加 456，再把结果加上 789。",
        ),
    ]

    # 4. 模型和工具交替执行
    max_steps = 6

    for step in range(1, max_steps + 1):
        print(f"\n[第 {step} 步] 请求模型")

        response = await model.generate(
            messages=messages,
            tools=registry.get_schemas(),
        )

        # 保存助手的完整响应，下一轮模型需要看到它
        messages.append(
            Message(
                role="assistant",
                content=response.content,
                tool_calls=response.tool_calls,
            )
        )

        # 没有工具请求，说明本次循环可以结束
        if not response.tool_calls:
            print("\n最终回答：")
            print(response.content)
            return

        # 同一轮可能包含多个工具请求
        for call in response.tool_calls:
            print(f"调用工具：{call.name}，参数：{call.args}")

            result = await executor.execute(call)

            print(f"工具结果：{result.content}")

            # 将结果与原来的工具请求 ID 关联
            messages.append(
                Message(
                    role="tool",
                    content=result.content,
                    tool_call_id=result.call_id,
                )
            )

    print(f"\n达到最大请求次数 {max_steps}，任务停止。")


if __name__ == "__main__":
    asyncio.run(main())