import re
import shutil
import subprocess
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from math import ceil
from time import sleep
from typing import Literal

import httpx
from pydantic import BaseModel, Field, PositiveInt, ValidationError

MODEL_CODE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
WORKSPACE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,62}")
QUOTA_URL = "https://bailian.console.aliyun.com/cn-beijing/costing-balance/free-quota"
CATALOG_RETRIES = 2
MAX_CATALOG_RETRY_WAIT = 5


class BailianError(RuntimeError):
    """A Bailian catalog or quota lookup could not be completed."""


class CatalogModel(BaseModel):
    model: str
    name: str | None = None


class CatalogPage(BaseModel):
    total: int = Field(ge=0)
    page_no: PositiveInt
    page_size: PositiveInt
    models: list[CatalogModel]


class CatalogResponse(BaseModel):
    success: bool
    output: CatalogPage | None = None


class ModelQuota(BaseModel):
    model: str
    remaining: int | None = Field(default=None, ge=0)


class FreeQuotaResponse(BaseModel):
    items: list[ModelQuota]


def retry_after_seconds(header: str | None) -> int | None:
    if not header:
        return None
    try:
        return max(0, int(header))
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(header)
        except (TypeError, ValueError, OverflowError):
            return None
        if retry_at.tzinfo is None:
            return None
        return max(0, ceil((retry_at - datetime.now(UTC)).total_seconds()))


def list_models(workspace_id: str, api_key: str) -> list[CatalogModel]:
    """List the Beijing catalog's text models that advertise tool calling."""
    if not WORKSPACE_ID.fullmatch(workspace_id):
        raise BailianError("请在 .env 中配置有效的 AGENT_BAILIAN_WORKSPACE_ID。")

    url = f"https://{workspace_id}.cn-beijing.maas.aliyuncs.com/api/v1/models"
    models: dict[str, CatalogModel] = {}
    retries_remaining = CATALOG_RETRIES
    with httpx.Client(timeout=10) as client:
        page_no = 1
        while True:
            try:
                response = client.get(
                    url,
                    headers={"Authorization": f"Bearer {api_key}"},
                    params={
                        "page_no": page_no,
                        "page_size": 20,
                        "capabilities": "TG",
                        "features": "function-calling",
                        "supports": "inference",
                    },
                )
                if response.status_code == 429:
                    retry_after = retry_after_seconds(response.headers.get("Retry-After"))
                    delay = retry_after if retry_after is not None else 2 ** (
                        CATALOG_RETRIES - retries_remaining
                    )
                    if retries_remaining == 0 or delay > MAX_CATALOG_RETRY_WAIT:
                        hint = "请稍后重试。"
                        if retry_after:
                            hint = f"请至少等待 {retry_after} 秒后再重试。"
                        raise BailianError(f"百炼模型列表请求暂时受限（HTTP 429）。{hint}")
                    retries_remaining -= 1
                    sleep(delay)
                    continue

                response.raise_for_status()
                result = CatalogResponse.model_validate_json(response.content)
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                message = f"百炼模型列表查询失败（HTTP {status}）。"
                if status in {401, 403}:
                    message += "请检查 API Key 和北京业务空间的访问权限。"
                raise BailianError(message) from exc
            except httpx.RequestError as exc:
                raise BailianError("无法连接百炼模型列表，请检查网络后重试。") from exc
            except ValidationError as exc:
                raise BailianError("百炼模型列表返回了无法识别的数据。") from exc

            page = result.output
            if not result.success or page is None or page.page_no != page_no:
                raise BailianError("百炼未返回预期的模型列表页。")
            models.update(
                (item.model, item) for item in page.models if MODEL_CODE.fullmatch(item.model)
            )
            if not page.models or page_no * page.page_size >= page.total:
                break
            page_no += 1

    return [models[code] for code in sorted(models)]


def free_quota(model: str | None = None) -> str:
    """Read free-tier balances with the official CLI's console login."""
    return _query_free_quota(model, output="text", all_statuses=model is not None)


def free_quota_balances() -> dict[str, ModelQuota]:
    """Read active free-tier balances in one CLI invocation."""
    raw = _query_free_quota(None, output="json", all_statuses=False)
    try:
        response = FreeQuotaResponse.model_validate_json(raw)
    except ValidationError as exc:
        raise BailianError("百炼官方 CLI 返回了无法识别的免费额度数据。") from exc
    return {item.model: item for item in response.items}


def _query_free_quota(
    model: str | None, *, output: Literal["text", "json"], all_statuses: bool
) -> str:
    if model is not None and not MODEL_CODE.fullmatch(model):
        raise BailianError("请输入百炼模型 Code，例如 qwen-plus 或 bailian/qwen-plus。")

    executable = shutil.which("bl")
    if executable is None:
        raise BailianError("未找到百炼官方 CLI（bl），请安装后重新打开终端。")

    args = [executable, "benefit", "free-tier", "--all", "--output", output]
    if model is not None:
        args.extend(["--model", model])
    if all_statuses:
        args.extend(["--quota-status", "all"])
    try:
        result = subprocess.run(
            args, capture_output=True, stdin=subprocess.DEVNULL,
            encoding="utf-8", errors="replace", timeout=45, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise BailianError("查询百炼免费额度超时，请稍后重试。") from exc
    except OSError as exc:
        raise BailianError("无法启动百炼官方 CLI，请检查安装。") from exc

    if result.returncode == 3:
        raise BailianError("百炼控制台尚未登录或会话已失效。请运行 bl auth login --console。")
    if result.returncode:
        raise BailianError(
            f"百炼免费额度查询失败（bl 退出码 {result.returncode}）。"
            "请检查官方 CLI 版本，并用 bl auth login --console 登录。"
        )
    return result.stdout.strip()
