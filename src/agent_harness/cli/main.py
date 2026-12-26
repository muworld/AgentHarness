import asyncio
import os
from contextlib import aclosing
from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv

from agent_harness.config import Settings
from agent_harness.core.agent import Agent
from agent_harness.core.events import JsonlEventLogger, print_event
from agent_harness.models.litellm_adapter import LiteLLMClient
from agent_harness.tools.calculator import AddTool
from agent_harness.tools.filesystem import ReadFileTool, SearchTextTool
from agent_harness.tools.registry import ToolRegistry

NotesDirectory = Annotated[
    Path | None,
    typer.Option("--notes-dir", exists=True, file_okay=False, help="允许读取的笔记目录。"),
]

app = typer.Typer()


@app.callback()
def main() -> None:
    """AgentHarness 命令行。"""


def build_registry(notes_dir: Path | None = None) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(AddTool())
    if notes_dir is not None:
        registry.register(SearchTextTool(notes_dir))
        registry.register(ReadFileTool(notes_dir))
    return registry


def build_agent(model_override: str | None, notes_dir: Path | None = None) -> Agent:
    load_dotenv()
    settings = Settings()
    model_name = model_override or settings.model

    if model_name.startswith("deepseek/"):
        key_name = "DEEPSEEK_API_KEY"
        api_base = None
    elif model_name.startswith("openai/qwen"):
        key_name = "DASHSCOPE_API_KEY"
        api_base = settings.api_base
    else:
        typer.echo(f"当前 CLI 未配置该模型的接入方式：{model_name}", err=True)
        raise typer.Exit(code=2)

    api_key = os.getenv(key_name)
    if not api_key:
        typer.echo(f"请先在 .env 中配置 {key_name}。", err=True)
        raise typer.Exit(code=2)

    return Agent(
        config=settings,
        model=LiteLLMClient(
            model=model_name,
            api_key=api_key,
            api_base=api_base,
        ),
        tools=build_registry(notes_dir),
    )


async def show_stream(
    agent: Agent, question: str, *, defer_answer: bool = False
) -> None:
    logger = JsonlEventLogger("logs/agent.jsonl")

    async with aclosing(agent.stream(question)) as events:
        async for event in events:
            if not defer_answer or event.event_type != "token_delta":
                print_event(event)
            logger(event)

            if (
                defer_answer
                and event.event_type == "run_finished"
                and event.data.get("status") == "completed"
            ):
                typer.echo(event.data["answer"])

            if event.event_type in {"run_finished", "run_failed"}:
                error = event.data.get("error") or event.data.get("message")
                if error:
                    typer.echo(error, err=True)


@app.command()
def chat(
    model: str | None = typer.Option(None, "--model"),
    notes_dir: NotesDirectory = None,
) -> None:
    """启动终端交互，每个问题独立运行。"""
    agent = build_agent(model, notes_dir)
    typer.echo("输入 exit 或 quit 退出。")

    while True:
        try:
            question = typer.prompt("You").strip()
        except (KeyboardInterrupt, EOFError, typer.Abort):
            return

        if question.lower() in {"exit", "quit"}:
            return
        if not question:
            continue

        try:
            asyncio.run(show_stream(agent, question, defer_answer=notes_dir is not None))
        except KeyboardInterrupt:
            typer.echo("\n当前任务已中断。")


@app.command()
def run(
    question: str,
    model: str | None = typer.Option(None, "--model"),
    notes_dir: NotesDirectory = None,
) -> None:
    """运行一个问题，完成后输出答案。"""
    agent = build_agent(model, notes_dir)
    result = asyncio.run(agent.run(question))

    if result.status != "completed":
        typer.echo(result.error or f"任务结束：{result.status}", err=True)
        raise typer.Exit(code=1)

    typer.echo(result.answer or "")


@app.command()
def tools(notes_dir: NotesDirectory = None) -> None:
    """列出可用工具。"""
    for tool in build_registry(notes_dir).get_schemas():
        typer.echo(f"{tool.name}  {tool.description}")


if __name__ == "__main__":
    app()
