import asyncio

from agent_harness.config import Settings
from agent_harness.core.agent import Agent
from agent_harness.core.types import ModelResponse
from agent_harness.models.scripted import ScriptedModelClient
from agent_harness.tools.registry import ToolRegistry


async def main():
    model = ScriptedModelClient(
        responses=[
            ModelResponse(content="你好，我是 Agent。"),
        ]
    )

    agent = Agent(
        config=Settings(),
        model=model,
        tools=ToolRegistry(),
    )

    async for event in agent.stream("你好"):
        if event.event_type == "token_delta":
            print(
                f"[{event.event_type}] {event.data['text']}"
            )
        else:
            print(
                f"[{event.event_type}] "
                f"step={event.step}"
            )


if __name__ == "__main__":
    asyncio.run(main())