import asyncio
import os

from dotenv import load_dotenv

from agent_harness.config import Settings
from agent_harness.core.types import Message
from agent_harness.models.litellm_adapter import LiteLLMClient


async def main():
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

    response = await model.generate(
        [Message(role="user", content="你好，请用一句话介绍自己。")]
    )

    print(response.content)
    print(f"输入 Token：{response.input_tokens}")
    print(f"输出 Token：{response.output_tokens}")


if __name__ == "__main__":
    asyncio.run(main())