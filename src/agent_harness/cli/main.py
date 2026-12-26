import asyncio
import os
import sys
from contextlib import aclosing
from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv, set_key
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from agent_harness.cli.model_picker import free_model_table, select_free_model
from agent_harness.cli.terminal_menu import select_index
from agent_harness.config import Settings
from agent_harness.core.agent import Agent
from agent_harness.core.events import JsonlEventLogger, print_event
from agent_harness.models import bailian
from agent_harness.models.litellm_adapter import LiteLLMClient
from agent_harness.tools.calculator import AddTool
from agent_harness.tools.filesystem import ReadFileTool, SearchTextTool
from agent_harness.tools.registry import ToolRegistry

NotesDirectory = Annotated[
    Path | None,
    typer.Option("--notes-dir", exists=True, file_okay=False, help="允许读取的笔记目录。"),
]

app = typer.Typer()


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
    """AgentHarness 命令行。"""
    if ctx.invoked_subcommand is not None:
        return

    console = Console()
    if not sys.stdin.isatty() or not console.is_terminal:
        typer.echo(ctx.get_help())
        return

    commands = (
        ("chat", "开始对话"),
        ("run", "执行单次任务"),
        ("tools", "查看可用工具"),
        ("models", "浏览百炼模型"),
        ("quota", "查询额度"),
        ("exit", "退出程序"),
    )

    def render(selected: int) -> Panel:
        menu = Table.grid(padding=(0, 1))
        menu.add_column(width=1)
        menu.add_column(min_width=7)
        menu.add_column()
        for index, (name, description) in enumerate(commands):
            active = index == selected
            menu.add_row(
                Text("›" if active else " ", style="bold cyan"),
                Text(name, style="bold cyan" if active else "default"),
                Text(description, style="default" if active else "dim"),
            )

        return Panel.fit(
            Group(menu, Text(), Text("↑↓ 移动   Enter 确认   Esc 退出", style="dim")),
            title="选择命令", title_align="left", padding=(1, 2), border_style="grey46",
        )

    cursor = 0
    while True:
        selected = select_index(console, len(commands), render, initial=cursor)
        if selected is None:
            return
        cursor = selected
        name, _ = commands[selected]
        if name == "exit":
            return
        try:
            args = []
            if name == "run":
                question = typer.prompt("请输入任务").strip()
                if not question:
                    typer.echo("请输入任务内容。")
                    continue
                args = ["--", question]
            elif name == "models":
                args = ["--select"]
        except (EOFError, KeyboardInterrupt, typer.Abort):
            continue

        command = ctx.command.get_command(ctx, name)
        try:
            command.main(args=args, prog_name=f"{ctx.command_path} {name}", standalone_mode=False)
        except (KeyboardInterrupt, typer.Exit, typer.Abort):
            continue
        except typer.BadParameter as exc:
            typer.echo(exc.format_message(), err=True)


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
    elif model_name.startswith(("bailian/", "openai/qwen")):
        provider, model_code = model_name.split("/", 1)
        if provider == "bailian" and not bailian.MODEL_CODE.fullmatch(model_code):
            raise typer.BadParameter("请输入有效的百炼模型 Code。", param_hint="--model")
        key_name = "DASHSCOPE_API_KEY"
        api_base = settings.api_base
        model_name = f"openai/{model_code}"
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


def bailian_catalog() -> list[bailian.CatalogModel]:
    load_dotenv()
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        typer.echo("请先在 .env 中配置 DASHSCOPE_API_KEY。", err=True)
        raise typer.Exit(code=2)
    try:
        return bailian.list_models(Settings().bailian_workspace_id, api_key)
    except bailian.BailianError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc


@app.command()
def models(
    select: bool | None = typer.Option(None, "--select/--list", help="选择默认模型或只显示列表。"),
) -> None:
    """查看百炼模型免费额度并更换默认模型。"""
    catalog = bailian_catalog()
    if not catalog:
        typer.echo("百炼目录未返回符合条件的模型。")
        return

    current_model = Settings().model
    current_bailian = current_model
    if current_bailian.startswith("openai/qwen"):
        current_bailian = current_bailian.replace("openai/", "bailian/", 1)

    try:
        balances = bailian.free_quota_balances()
    except bailian.BailianError as exc:
        typer.echo(f"暂时无法查看免费额度：{exc}", err=True)
        raise typer.Exit(code=1) from exc

    options = sorted(
        (
            (f"bailian/{item.model}", balance.remaining)
            for item in catalog
            if (balance := balances.get(item.model)) is not None
            and balance.remaining is not None and balance.remaining > 0
        ),
        key=lambda item: (-item[1], item[0]),
    )
    if not options:
        typer.echo("当前支持工具调用的百炼文本模型没有剩余免费额度。")
        return

    console = Console()
    typer.echo(f"当前默认模型：{current_model}")
    interactive = sys.stdin.isatty() and console.is_terminal
    if select is None:
        select = interactive
    if not select:
        console.print(free_model_table(options, current_bailian))
        return
    if not interactive:
        typer.echo("选择默认模型需要交互式终端，仅查看请使用 harness models --list。", err=True)
        raise typer.Exit(code=2)

    model = select_free_model(console, options, current_bailian)
    if model is None:
        return

    try:
        set_key(Path(".env"), "AGENT_MODEL", model, quote_mode="never")
    except OSError as exc:
        typer.echo("无法保存默认模型，请检查 .env 的写入权限。", err=True)
        raise typer.Exit(code=1) from exc
    os.environ["AGENT_MODEL"] = model
    typer.echo(f"已将默认模型设为 {model}，保存到 .env。")


@app.command()
def quota(
    model: str | None = typer.Argument(None, help="百炼模型 Code，省略时查看有余额的模型。"),
) -> None:
    """查看百炼模型的剩余免费额度、到期时间和用完即停状态。"""
    if model is not None:
        model = model.removeprefix("bailian/")
        if model.startswith("openai/qwen"):
            model = model.removeprefix("openai/")
    try:
        typer.echo(bailian.free_quota(model) or "百炼未返回匹配的免费额度记录。")
    except bailian.BailianError as exc:
        typer.echo(f"{exc}\n百炼免费额度页面：{bailian.QUOTA_URL}", err=True)
        raise typer.Exit(code=1) from exc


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
    pick_model: bool = typer.Option(False, "--pick-model", help="从百炼目录中选择本次会话的模型。"),
) -> None:
    """启动终端交互，每个问题独立运行。"""
    if pick_model:
        if model is not None:
            raise typer.BadParameter("请选择 --model 或 --pick-model 其中一项。")
        catalog = bailian_catalog()
        if not catalog:
            typer.echo("百炼目录未返回可选择的模型。", err=True)
            raise typer.Exit(code=1)
        for index, item in enumerate(catalog, start=1):
            typer.echo(f"{index}. {item.model}  {item.name or ''}".rstrip())
        index = typer.prompt("模型编号", type=int)
        while not 1 <= index <= len(catalog):
            typer.echo(f"请输入 1 到 {len(catalog)} 之间的编号。", err=True)
            index = typer.prompt("模型编号", type=int)
        model = f"bailian/{catalog[index - 1].model}"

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
