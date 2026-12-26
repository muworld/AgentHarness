import re
from collections.abc import Callable
from contextlib import nullcontext

import typer
from rich.console import Console, RenderableType
from rich.live import Live

# Typer returns Windows extended keys or POSIX escape sequences. A POSIX
# read can contain several keys, so process them in order.
KEYS = re.compile(r"\x1b(?:\[[0-9;]*[A-Za-z~]|O[A-Za-z])?|[\x00\xe0].|[\r\n]")
UP = {"\xe0H", "\x00H", "\x1b[A", "\x1bOA"}
DOWN = {"\xe0P", "\x00P", "\x1b[B", "\x1bOB"}
KEY_HINT = "↑↓ 移动 · Enter 确认 · Esc 返回"


def select_index(
    console: Console, size: int, render: Callable[[int], RenderableType], *, initial: int = 0
) -> int | None:
    cursor = initial
    view = render(cursor)
    live = None if console.is_dumb_terminal else Live(
        view, console=console, auto_refresh=False, transient=True,
    )
    with live if live is not None else nullcontext():
        if live is None:
            console.print(view)

        while True:
            try:
                keys = typer.getchar()
            except (KeyboardInterrupt, EOFError):
                return None
            if not keys:
                return None

            previous = cursor
            for key in KEYS.findall(keys):
                if key in UP:
                    cursor = max(0, cursor - 1)
                elif key in DOWN:
                    cursor = min(size - 1, cursor + 1)
                elif key in {"\r", "\n"}:
                    return cursor
                elif key == "\x1b":
                    return None
            if cursor != previous:
                view = render(cursor)
                if live is None:
                    console.print(view)
                else:
                    live.update(view, refresh=True)
