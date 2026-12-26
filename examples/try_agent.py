import asyncio

from agent_harness.config import Settings
from agent_harness.core.agent import Agent
from agent_harness.core.types import ModelResponse
from agent_harness.models.scripted import ScriptedModelClient
from agent_harness.tools.registry import ToolRegistry


async def main():
    config = Settings()

    model = ScriptedModelClient(
        responses=[
            ModelResponse(content="你好，我是 Agent。"),
        ]
    )

    tools = ToolRegistry()

    agent = Agent(
        config=config,
        model=model,
        tools=tools,
    )

    result = await agent.run("你好")

    print("运行状态：", result.status)
    print("回答：", result.answer)
    print("模型请求次数：", result.model_calls)
    print("运行 ID：", result.run_id)


if __name__ == "__main__":
    asyncio.run(main())