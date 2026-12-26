import asyncio
import json
from itertools import islice
from pathlib import Path

from pydantic import BaseModel, Field

from agent_harness.core.types import ReadDocument

MAX_FILE_BYTES = 64 * 1024
MAX_BODY_CHARS = 800


def read_note(root: Path, path: str) -> ReadDocument:
    relative = Path(path)
    if relative.drive or relative.root or relative.parent != Path("."):
        raise ValueError("请提供笔记目录中的 Markdown 文件名")

    target = (root / relative).resolve()
    if not target.is_relative_to(root) or target.suffix.lower() != ".md":
        raise ValueError("只能读取笔记目录内的 Markdown 文件")

    if not target.is_file():
        raise ValueError("找不到该笔记")

    with target.open("rb") as file:
        raw = file.read(MAX_FILE_BYTES + 1)

    if len(raw) > MAX_FILE_BYTES:
        raise ValueError("笔记超过 64 KiB")
    content = raw.decode("utf-8-sig")

    return ReadDocument(
        path=target.relative_to(root).as_posix(),
        content=content,
    )


class ReadFileArgs(BaseModel):
    path: str = Field(min_length=1, max_length=240)


class ReadFileTool:
    name = "read_file"
    description = "按文件名读取 Markdown 笔记，以获取可引用的资料。"
    args_schema = ReadFileArgs

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    async def execute(self, path: str) -> ReadDocument:
        document = await asyncio.to_thread(read_note, self.root, path)
        if len(document.content) > MAX_BODY_CHARS:
            document.content = (
                document.content[:MAX_BODY_CHARS]
                + "\n[正文已截断，仅展示开头]"
            )
        return document


class SearchTextArgs(BaseModel):
    query: str = Field(min_length=1, max_length=100)


class SearchTextTool:
    name = "search_text"
    description = "用关键词搜索本地笔记，返回候选文件名和片段。"
    args_schema = SearchTextArgs

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def search(self, query: str) -> str:
        keyword = query.strip().casefold()
        if not keyword:
            raise ValueError("搜索词不能为空")

        hits = []
        for entry in islice(self.root.iterdir(), 200):
            if entry.suffix.lower() != ".md":
                continue

            try:
                note = read_note(self.root, entry.name)
            except (OSError, ValueError):
                continue

            for line in note.content.splitlines():
                if keyword in line.casefold():
                    hits.append({"path": note.path, "snippet": line[:100]})
                    break

            if len(hits) == 4:
                break

        return json.dumps(hits, ensure_ascii=False)

    async def execute(self, query: str) -> str:
        return await asyncio.to_thread(self.search, query)