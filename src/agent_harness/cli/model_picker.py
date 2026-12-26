from collections.abc import Sequence

from rich import box
from rich.console import Console, Group
from rich.table import Table
from rich.text import Text

from agent_harness.cli.terminal_menu import KEY_HINT, select_index


def free_model_table(
    options: Sequence[tuple[str, int]], current: str, selected: str | None = None
) -> Table:
    table = Table(box=box.SIMPLE_HEAD, header_style="bold cyan")
    if selected is not None:
        table.add_column("", width=1)
    table.add_column("模型", overflow="fold")
    table.add_column("剩余免费额度", justify="right", no_wrap=True)
    table.add_column("状态", no_wrap=True)
    for model, remaining in options:
        cells = (model, f"{remaining:,} Token", "当前默认" if model == current else "")
        if selected is not None:
            cells = (">" if model == selected else "", *cells)
        table.add_row(*cells, style="bold cyan" if model == selected else None)
    return table


def select_free_model(console: Console, options: Sequence[tuple[str, int]], current: str) -> str | None:
    initial = next((index for index, (model, _) in enumerate(options) if model == current), 0)
    start = 0

    def render(cursor: int) -> Group:
        nonlocal start
        page_size = max(1, console.height - 7)
        start = min(start, cursor, max(0, len(options) - page_size))
        start = max(start, cursor - page_size + 1)
        page = options[start : start + page_size]
        return Group(
            Text(f"选择默认模型  {cursor + 1}/{len(options)}", style="bold"),
            free_model_table(page, current, options[cursor][0]),
            Text(KEY_HINT, style="dim"),
        )

    selected = select_index(console, len(options), render, initial=initial)
    return options[selected][0] if selected is not None else None
