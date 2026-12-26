import asyncio
import os

from dotenv import load_dotenv

from agent_harness.config import Settings
from agent_harness.core.types import Message
from agent_harness.models.litellm_adapter import LiteLLMClient


def show_text(text: str) -> None:
    """每收到一段文本就显示出来。"""

    print(text, end="", flush=True)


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

    print("模型回答：")

    response = await model.generate_stream(
        messages=[
            Message(
                role="user",
                content="请用三句话解释什么是 Agent。",
            )
        ],
        on_text=show_text,
    )

    print("\n\n响应结束")
    print(f"输入 Token：{response.input_tokens}")
    print(f"输出 Token：{response.output_tokens}")


if __name__ == "__main__":
    asyncio.run(main())