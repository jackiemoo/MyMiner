from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from datetime import datetime, timezone
import os
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import click
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from loguru import logger
from starlette.concurrency import run_in_threadpool

from mineru.cli.common import image_suffixes, pdf_suffixes, read_fn
from mineru.utils.check_sys_env import is_mac_environment
from mineru.utils.guess_suffix_or_lang import guess_suffix_by_path
from mineru.version import __version__

from .service import run_vlm_layout_atom_parse

VLM_BACKEND_OPTIONS = Literal[
    "auto-engine",
    "http-client",
    "vllm-engine",
    "lmdeploy-engine",
]
FALLBACK_BACKEND_OPTIONS = Literal["none", "ocr", "qwen"]
CHAR_SCORE_RETRY_MODEL_OPTIONS = Literal["inner_vlm", "fallback_model", "native"]
DOCX_SUFFIXES = ["docx"]
CUSTOM_API_PROTOCOL_VERSION = "1.0"

log_level = os.getenv("MINERU_LOG_LEVEL", "INFO").upper()
logger.remove()
logger.add(sys.stderr, level=log_level)


TASK_PENDING = "pending"
TASK_PROCESSING = "processing"
TASK_COMPLETED = "completed"
TASK_FAILED = "failed"
TERMINAL_STATUSES = {TASK_COMPLETED, TASK_FAILED}


def env_flag_enabled(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in ("1", "true", "yes", "on")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_custom_max_concurrent_requests(default: int = 3) -> int:
    value = os.getenv("VLM_LAYOUT_API_MAX_CONCURRENT_REQUESTS")
    if value is None:
        return default
    try:
        resolved = int(value)
    except ValueError as exc:
        raise ValueError(
            "Invalid VLM_LAYOUT_API_MAX_CONCURRENT_REQUESTS value: "
            f"{value}. Expected a positive integer."
        ) from exc
    if resolved <= 0:
        raise ValueError(
            "Invalid VLM_LAYOUT_API_MAX_CONCURRENT_REQUESTS value: "
            f"{value}. Expected a positive integer."
        )
    return resolved


def get_custom_max_queue_size(default: int = 0) -> int:
    value = os.getenv("VLM_LAYOUT_API_MAX_QUEUE_SIZE")
    if value is None:
        return default
    try:
        resolved = int(value)
    except ValueError as exc:
        raise ValueError(
            "Invalid VLM_LAYOUT_API_MAX_QUEUE_SIZE value: "
            f"{value}. Expected a non-negative integer."
        ) from exc
    if resolved < 0:
        raise ValueError(
            "Invalid VLM_LAYOUT_API_MAX_QUEUE_SIZE value: "
            f"{value}. Expected a non-negative integer."
        )
    return resolved


def get_custom_wait_timeout_seconds(default: int = 0) -> int:
    value = os.getenv("VLM_LAYOUT_API_SYNC_WAIT_TIMEOUT_SECONDS")
    if value is None:
        return default
    try:
        resolved = int(value)
    except ValueError as exc:
        raise ValueError(
            "Invalid VLM_LAYOUT_API_SYNC_WAIT_TIMEOUT_SECONDS value: "
            f"{value}. Expected a non-negative integer."
        ) from exc
    if resolved < 0:
        raise ValueError(
            "Invalid VLM_LAYOUT_API_SYNC_WAIT_TIMEOUT_SECONDS value: "
            f"{value}. Expected a non-negative integer."
        )
    return resolved


@dataclass
class CustomParseTask:
    task_id: str
    status: str
    created_at: str
    submit_order: int = 0
    started_at: str | None = None
    completed_at: str | None = None
    error: str | None = None
    result_items: list[dict[str, Any]] | None = None
    runner: Any = None

    def to_status_payload(
        self,
        request: Request,
        queued_ahead: int | None = None,
    ) -> dict[str, Any]:
        payload = {
            "task_id": self.task_id,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "error": self.error,
            "status_url": str(request.url_for("get_custom_task_status", task_id=self.task_id)),
        }
        if queued_ahead is not None:
            payload["queued_ahead"] = queued_ahead
        return payload


class CustomTaskWaitAbortedError(RuntimeError):
    """同步等待任务结果时的中断异常。"""


class CustomQueueFullError(RuntimeError):
    """排队长度达到上限时抛出。"""


class CustomVLMTaskManager:
    def __init__(self, fastapi_app: FastAPI):
        self.app = fastapi_app
        self.tasks: dict[str, CustomParseTask] = {}
        self.task_events: dict[str, asyncio.Event] = {}
        self.queue: asyncio.Queue[str] = asyncio.Queue()
        self.dispatcher_task: asyncio.Task[Any] | None = None
        self.active_tasks: set[asyncio.Task[Any]] = set()
        self.manager_wakeup = asyncio.Event()
        self.last_worker_error: str | None = None
        self.is_shutting_down = False
        self._next_submit_order = 1
        self._request_semaphore = asyncio.Semaphore(
            int(getattr(self.app.state, "custom_max_concurrent_requests", 1))
        )

    async def start(self) -> None:
        self.is_shutting_down = False
        self.last_worker_error = None
        self.manager_wakeup = asyncio.Event()
        if self.dispatcher_task is None or self.dispatcher_task.done():
            self.dispatcher_task = asyncio.create_task(
                self._dispatcher_loop(),
                name="mineru-custom-vlm-task-dispatcher",
            )

    async def shutdown(self) -> None:
        self.is_shutting_down = True
        self._wake_waiters()
        if self.dispatcher_task is not None:
            self.dispatcher_task.cancel()
            with suppress(asyncio.CancelledError):
                await self.dispatcher_task
            self.dispatcher_task = None

        pending = list(self.active_tasks)
        for processor in pending:
            processor.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self.active_tasks.clear()

    def is_enabled(self) -> bool:
        return bool(getattr(self.app.state, "custom_queue_enabled", False))

    def get(self, task_id: str) -> CustomParseTask | None:
        return self.tasks.get(task_id)

    def is_healthy(self) -> bool:
        if not self.is_enabled():
            return True
        if self.dispatcher_task is None:
            return False
        if self.dispatcher_task.done() and not self.is_shutting_down:
            return False
        return self.last_worker_error is None

    def get_stats(self) -> dict[str, int]:
        stats = {
            TASK_PENDING: 0,
            TASK_PROCESSING: 0,
            TASK_COMPLETED: 0,
            TASK_FAILED: 0,
        }
        for task in self.tasks.values():
            if task.status in stats:
                stats[task.status] += 1
        return stats

    def get_queued_ahead(self, task_id: str) -> int | None:
        task = self.tasks.get(task_id)
        if task is None:
            return None
        if task.status != TASK_PENDING:
            return 0

        return sum(
            1
            for other_task in self.tasks.values()
            if (
                other_task.task_id != task_id
                and other_task.status == TASK_PENDING
                and 0 < other_task.submit_order < task.submit_order
            )
        )

    def build_status_payload(
        self,
        task: CustomParseTask,
        request: Request,
    ) -> dict[str, Any]:
        return task.to_status_payload(
            request,
            queued_ahead=self.get_queued_ahead(task.task_id),
        )

    async def submit(self, task: CustomParseTask) -> None:
        max_queue_size = int(getattr(self.app.state, "custom_max_queue_size", 0))
        pending_count = self.get_stats()[TASK_PENDING]
        if max_queue_size > 0 and pending_count >= max_queue_size:
            raise CustomQueueFullError(
                f"custom_vlm_layout_api queue is full: pending={pending_count}, max_queue_size={max_queue_size}"
            )

        task.submit_order = self._next_submit_order
        self._next_submit_order += 1
        self.tasks[task.task_id] = task
        self.task_events[task.task_id] = asyncio.Event()
        await self.queue.put(task.task_id)

    async def wait_for_terminal_state(self, task_id: str) -> CustomParseTask:
        task = self.tasks.get(task_id)
        if task is None:
            raise CustomTaskWaitAbortedError("Task not found")
        if task.status in TERMINAL_STATUSES:
            return task

        task_event = self.task_events.get(task_id)
        if task_event is None:
            raise CustomTaskWaitAbortedError("Task wait handle is unavailable")

        wait_timeout_seconds = int(getattr(self.app.state, "custom_wait_timeout_seconds", 0))
        event_wait_task = asyncio.create_task(task_event.wait())
        manager_wait_task = asyncio.create_task(self.manager_wakeup.wait())
        timeout_wait_task = None
        wait_targets = {event_wait_task, manager_wait_task}
        if wait_timeout_seconds > 0:
            timeout_wait_task = asyncio.create_task(asyncio.sleep(wait_timeout_seconds))
            wait_targets.add(timeout_wait_task)

        done: set[asyncio.Task[Any]] = set()
        pending: set[asyncio.Task[Any]] = set()
        try:
            done, pending = await asyncio.wait(
                wait_targets,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            for waiter in pending:
                waiter.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            for waiter in done:
                with suppress(asyncio.CancelledError):
                    waiter.result()

        if timeout_wait_task is not None and timeout_wait_task in done:
            raise CustomTaskWaitAbortedError(
                f"Timed out waiting for queued task after {wait_timeout_seconds} seconds"
            )

        task = self.tasks.get(task_id)
        if task is None:
            if self.is_shutting_down:
                raise CustomTaskWaitAbortedError("Task manager is shutting down")
            raise CustomTaskWaitAbortedError("Task was removed before completion")
        if task.status in TERMINAL_STATUSES:
            return task
        if self.is_shutting_down:
            raise CustomTaskWaitAbortedError("Task manager is shutting down")
        raise CustomTaskWaitAbortedError(
            self.last_worker_error or "Task manager became unavailable while waiting"
        )

    def _wake_waiters(self) -> None:
        self.manager_wakeup.set()
        for task_event in self.task_events.values():
            task_event.set()

    def _signal_task_event(self, task_id: str) -> None:
        task_event = self.task_events.get(task_id)
        if task_event is not None:
            task_event.set()

    async def _dispatcher_loop(self) -> None:
        try:
            while True:
                task_id = await self.queue.get()
                processor = asyncio.create_task(
                    self._process_task(task_id),
                    name=f"mineru-custom-vlm-task-{task_id}",
                )
                self.active_tasks.add(processor)
                processor.add_done_callback(self._on_processor_done)
                self.queue.task_done()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.last_worker_error = str(exc)
            self._wake_waiters()
            logger.exception("Custom VLM task dispatcher crashed")
            raise

    def _on_processor_done(self, processor: asyncio.Task[Any]) -> None:
        self.active_tasks.discard(processor)
        if processor.cancelled():
            return
        exception = processor.exception()
        if exception is not None:
            logger.error(f"Custom VLM task processor crashed: {exception}")
            self.last_worker_error = str(exception)

    async def _process_task(self, task_id: str) -> None:
        task = self.tasks.get(task_id)
        if task is None:
            return

        try:
            async with self._request_semaphore:
                await self._run_task(task)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            task.status = TASK_FAILED
            task.error = str(exc)
            task.completed_at = utc_now_iso()
            self._signal_task_event(task_id)
            logger.exception(f"Custom VLM task failed: {task_id}")

    async def _run_task(self, task: CustomParseTask) -> None:
        if task.runner is None:
            raise RuntimeError("Task runner is not initialized")

        task.status = TASK_PROCESSING
        task.started_at = utc_now_iso()
        task.error = None
        task.result_items = await task.runner()
        task.status = TASK_COMPLETED
        task.completed_at = utc_now_iso()
        self._signal_task_event(task.task_id)


def get_custom_task_manager(request: Request) -> CustomVLMTaskManager:
    task_manager = getattr(request.app.state, "custom_task_manager", None)
    if task_manager is None:
        raise HTTPException(status_code=503, detail="Custom task manager is not initialized")
    return task_manager


async def startup_app_state(app: FastAPI) -> None:
    task_manager = CustomVLMTaskManager(app)
    await task_manager.start()
    app.state.custom_task_manager = task_manager


async def shutdown_app_state(app: FastAPI) -> None:
    task_manager = getattr(app.state, "custom_task_manager", None)
    if task_manager is not None:
        await task_manager.shutdown()
    app.state.custom_task_manager = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    await startup_app_state(app)
    try:
        yield
    finally:
        await shutdown_app_state(app)


def create_app() -> FastAPI:
    if is_mac_environment():
        max_concurrent_requests = 1
    else:
        max_concurrent_requests = get_custom_max_concurrent_requests(default=3)
    max_queue_size = get_custom_max_queue_size(default=0)
    wait_timeout_seconds = get_custom_wait_timeout_seconds(default=0)
    queue_enabled = env_flag_enabled("VLM_LAYOUT_API_ENABLE_QUEUE", default=True)

    app = FastAPI(
        title="MinerU Custom VLM Layout API",
        version=__version__,
        description="VLM-layout + atom-score + VLM-markdown 自定义解析服务",
        lifespan=lifespan,
    )
    app.add_middleware(GZipMiddleware, minimum_size=1000)
    app.state.custom_max_concurrent_requests = max_concurrent_requests
    app.state.custom_max_queue_size = max_queue_size
    app.state.custom_wait_timeout_seconds = wait_timeout_seconds
    app.state.custom_queue_enabled = queue_enabled
    app.state.custom_task_manager = None
    logger.info(
        "custom_vlm_layout_api queue config: enabled={}, max_concurrent_requests={}, max_queue_size={}, sync_wait_timeout_seconds={}",
        queue_enabled,
        max_concurrent_requests,
        max_queue_size,
        wait_timeout_seconds,
    )
    return app


app = create_app()


def _normalize_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip()
    if not normalized:
        return None
    if normalized.lower() in {"string", "none", "null", "undefined"}:
        return None
    return normalized


def _parse_lang_list(lang_list: str | None) -> list[str]:
    normalized = _normalize_optional_text(lang_list)
    if not normalized:
        return []

    try:
        parsed = json.loads(normalized)
    except json.JSONDecodeError:
        parsed = None

    if isinstance(parsed, list):
        resolved: list[str] = []
        for item in parsed:
            item_text = _normalize_optional_text(str(item) if item is not None else None)
            if item_text:
                resolved.append(item_text)
        return resolved

    separators = [",", "\n", "\r", "\t", " "]
    candidate = normalized
    for separator in separators:
        candidate = candidate.replace(separator, ",")
    return [part for part in (_normalize_optional_text(item) for item in candidate.split(",")) if part]


@app.get("/healthz")
async def healthz(request: Request) -> dict[str, Any]:
    task_manager = getattr(request.app.state, "custom_task_manager", None)
    if task_manager is None or not task_manager.is_healthy():
        return {
            "status": "unhealthy",
            "version": __version__,
            "protocol_version": CUSTOM_API_PROTOCOL_VERSION,
            "queue_enabled": bool(getattr(request.app.state, "custom_queue_enabled", False)),
            "error": (
                "Custom task manager is not initialized"
                if task_manager is None
                else task_manager.last_worker_error or "Custom task dispatcher is not running"
            ),
        }

    stats = task_manager.get_stats()
    return {
        "status": "healthy",
        "version": __version__,
        "protocol_version": CUSTOM_API_PROTOCOL_VERSION,
        "queue_enabled": bool(getattr(request.app.state, "custom_queue_enabled", False)),
        "queued_tasks": stats[TASK_PENDING],
        "processing_tasks": stats[TASK_PROCESSING],
        "completed_tasks": stats[TASK_COMPLETED],
        "failed_tasks": stats[TASK_FAILED],
        "max_concurrent_requests": int(getattr(request.app.state, "custom_max_concurrent_requests", 1)),
        "max_queue_size": int(getattr(request.app.state, "custom_max_queue_size", 0)),
        "sync_wait_timeout_seconds": int(getattr(request.app.state, "custom_wait_timeout_seconds", 0)),
    }


async def _parse_request_impl(
    files: list[UploadFile],
    lang: str | None,
    lang_list: str | None,
    formula_enable: bool,
    table_enable: bool,
    vlm_backend: VLM_BACKEND_OPTIONS,
    vlm_model_path: str | None,
    vlm_server_url: str | None,
    text_score_threshold: float,
    table_score_threshold: float,
    equation_score_threshold: float,
    char_score_threshold: float,
    char_score_retry_scale: float,
    char_score_retry_model: CHAR_SCORE_RETRY_MODEL_OPTIONS,
    char_score_retry_chars: str | None,
    char_score_retry_dump_enable: bool,
    enable_fallback: bool,
    fallback_backend: FALLBACK_BACKEND_OPTIONS,
    fallback_model_url: str | None,
    fallback_api_key: str | None,
    fallback_model_name: str | None,
    fallback_timeout: float,
    fallback_max_completion_tokens: int,
    fallback_temperature: float,
    fallback_max_concurrency: int,
    page_fallback_enable: bool,
    page_atom_score_threshold: float,
    save_block_crops: bool,
    crop_dump_dir: str | None,
    enable_native_resize_preprocess: bool,
    min_image_edge: int,
    max_image_edge_ratio: float,
    debug: bool,
    return_md: bool,
    return_middle_json: bool,
) -> list[dict[str, Any]]:
    tmp_dir = tempfile.mkdtemp(prefix="mineru_custom_vlm_layout_api_")
    try:
        pdf_file_names: list[str] = []
        pdf_bytes_list: list[bytes] = []
        file_suffix_list: list[str] = []
        for file in files:
            file_path = Path(tmp_dir) / (file.filename or "unnamed.pdf")
            with open(file_path, "wb") as f:
                f.write(await file.read())

            file_suffix = guess_suffix_by_path(file_path)
            if file_suffix not in (pdf_suffixes + image_suffixes + DOCX_SUFFIXES):
                raise HTTPException(status_code=400, detail=f"Unsupported file type: {file_suffix}")
            try:
                pdf_bytes = read_fn(file_path, file_suffix=file_suffix)
            except Exception as exc:  # noqa
                raise HTTPException(status_code=400, detail=f"Failed to load file: {exc}") from exc
            pdf_file_names.append(file_path.stem)
            pdf_bytes_list.append(pdf_bytes)
            file_suffix_list.append(file_suffix)

        if not pdf_bytes_list:
            raise HTTPException(status_code=400, detail="No valid files to parse")

        normalized_lang = _normalize_optional_text(lang)
        parsed_lang_list = _parse_lang_list(lang_list)

        if parsed_lang_list:
            resolved_lang_list = parsed_lang_list
        elif normalized_lang:
            resolved_lang_list = [normalized_lang]
        else:
            resolved_lang_list = ["ch"]
        if len(resolved_lang_list) != len(pdf_file_names):
            resolved_lang_list = [resolved_lang_list[0] if resolved_lang_list else "ch"] * len(pdf_file_names)

        normalized_vlm_model_path = _normalize_optional_text(vlm_model_path)
        normalized_vlm_server_url = _normalize_optional_text(vlm_server_url)
        normalized_fallback_backend = _normalize_optional_text(fallback_backend) or "none"
        normalized_fallback_model_url = _normalize_optional_text(fallback_model_url)
        normalized_fallback_api_key = _normalize_optional_text(fallback_api_key)
        normalized_fallback_model_name = _normalize_optional_text(fallback_model_name)
        normalized_char_score_retry_model = _normalize_optional_text(char_score_retry_model) or "inner_vlm"
        normalized_crop_dump_dir = _normalize_optional_text(crop_dump_dir)

        if enable_fallback and normalized_fallback_backend == "qwen" and not normalized_fallback_model_url:
            raise HTTPException(
                status_code=400,
                detail="启用 qwen fallback 时必须提供 `fallback_model_url`。",
            )
        if normalized_char_score_retry_model == "fallback_model" and not normalized_fallback_model_url:
            raise HTTPException(
                status_code=400,
                detail="字符级低分重识别使用 fallback_model 时必须提供 `fallback_model_url`。",
            )

        try:
            parse_results = await run_in_threadpool(
                run_vlm_layout_atom_parse,
                pdf_file_names=pdf_file_names,
                pdf_bytes_list=pdf_bytes_list,
                file_suffix_list=file_suffix_list,
                lang_list=resolved_lang_list,
                formula_enable=formula_enable,
                table_enable=table_enable,
                vlm_backend=vlm_backend,
                vlm_model_path=normalized_vlm_model_path,
                vlm_server_url=normalized_vlm_server_url,
                text_score_threshold=text_score_threshold,
                table_score_threshold=table_score_threshold,
                equation_score_threshold=equation_score_threshold,
                char_score_threshold=char_score_threshold,
                char_score_retry_scale=char_score_retry_scale,
                char_score_retry_model=normalized_char_score_retry_model,
                char_score_retry_chars=char_score_retry_chars,
                char_score_retry_dump_enable=char_score_retry_dump_enable,
                enable_fallback=enable_fallback,
                fallback_backend=normalized_fallback_backend,
                fallback_model_url=normalized_fallback_model_url,
                fallback_api_key=normalized_fallback_api_key,
                fallback_model_name=normalized_fallback_model_name,
                fallback_timeout=fallback_timeout,
                fallback_max_completion_tokens=fallback_max_completion_tokens,
                fallback_temperature=fallback_temperature,
                fallback_max_concurrency=fallback_max_concurrency,
                page_fallback_enable=page_fallback_enable,
                page_atom_score_threshold=page_atom_score_threshold,
                save_block_crops=save_block_crops,
                crop_dump_dir=normalized_crop_dump_dir,
                enable_native_resize_preprocess=enable_native_resize_preprocess,
                min_image_edge=min_image_edge,
                max_image_edge_ratio=max_image_edge_ratio,
                debug=debug,
                return_md=return_md,
                return_middle_json=return_middle_json,
            )
        except ValueError as exc:
            logger.warning(f"custom vlm layout parse bad request: {exc}")
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:  # noqa
            logger.exception(exc)
            raise HTTPException(status_code=500, detail=f"custom vlm layout parse failed: {exc}") from exc

        response_items: list[dict[str, Any]] = []
        for item in parse_results:
            response_items.append(
                {
                    "file_name": item.file_name,
                    "markdown": item.md,
                    "middle_json": item.middle_json,
                    "stats": item.stats,
                    "debug_blocks": item.debug_blocks,
                }
            )
        return response_items
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.post("/custom/vlm_layout_atom_parse")
async def custom_vlm_layout_atom_parse(
    http_request: Request,
    files: list[UploadFile] = File(..., description="上传 pdf、图片或 docx 文件"),
    lang: str | None = Form("", description="默认语言，适用于单文件或批量统一语言"),
    lang_list: str | None = Form("", description="每个文件对应语言，支持 JSON 数组或逗号分隔"),
    formula_enable: bool = Form(True),
    table_enable: bool = Form(True),
    vlm_backend: VLM_BACKEND_OPTIONS = Form(
        "http-client",
        description="VLM 后端，可选：auto-engine / http-client / vllm-engine / lmdeploy-engine",
    ),
    vlm_model_path: str | None = Form(""),
    vlm_server_url: str | None = Form("http://127.0.0.1:8001"),
    text_score_threshold: float = Form(0.8),
    table_score_threshold: float = Form(0.7),
    equation_score_threshold: float = Form(0.5),
    char_score_threshold: float = Form(0.9, description="字符级 atom score 阈值，文本块任一字符低于该值会触发放大重识别"),
    char_score_retry_scale: float = Form(2.0, description="字符低分触发后 block 图片的额外放大倍数"),
    char_score_retry_model: CHAR_SCORE_RETRY_MODEL_OPTIONS = Form(
        "inner_vlm",
        description="字符低分重识别模型，可选：inner_vlm / fallback_model / native",
    ),
    char_score_retry_chars: str | None = Form(
        "0,O,o,1,I,l",
        description="字符低分重试触发字符集合，使用英文逗号分隔；为空表示任意有效低分字符都触发",
    ),
    char_score_retry_dump_enable: bool = Form(False, description="是否保存字符低分重识别的临时放大图到 /tmp/char_score_retry_image"),
    enable_fallback: bool = Form(False),
    fallback_backend: FALLBACK_BACKEND_OPTIONS = Form(
        "none",
        description="fallback 后端，可选：none / ocr / qwen",
    ),
    fallback_model_url: str | None = Form(""),
    fallback_api_key: str | None = Form(""),
    fallback_model_name: str | None = Form(""),
    fallback_timeout: float = Form(900.0),
    fallback_max_completion_tokens: int = Form(2048),
    fallback_temperature: float = Form(0.0),
    fallback_max_concurrency: int = Form(4),
    page_fallback_enable: bool = Form(False, description="是否启用整页 fallback"),
    page_atom_score_threshold: float = Form(0.6, description="整页 atom 平均分阈值，低于该值触发整页 fallback"),
    save_block_crops: bool = Form(False),
    crop_dump_dir: str | None = Form(""),
    enable_native_resize_preprocess: bool = Form(True, description="是否启用与原生一致的 block resize 预处理"),
    min_image_edge: int = Form(28, description="block 最短边最小值，小于该值会等比放大"),
    max_image_edge_ratio: float = Form(50.0, description="block 最大长宽比，超过该值会白底补齐"),
    debug: bool = Form(False),
    return_md: bool = Form(True),
    return_middle_json: bool = Form(False),
) -> JSONResponse:
    task_manager = get_custom_task_manager(http_request)
    queue_enabled = bool(getattr(http_request.app.state, "custom_queue_enabled", False))
    should_queue = queue_enabled and vlm_backend == "http-client"

    if not should_queue:
        response_items = await _parse_request_impl(
            files=files,
            lang=lang,
            lang_list=lang_list,
            formula_enable=formula_enable,
            table_enable=table_enable,
            vlm_backend=vlm_backend,
            vlm_model_path=vlm_model_path,
            vlm_server_url=vlm_server_url,
            text_score_threshold=text_score_threshold,
            table_score_threshold=table_score_threshold,
            equation_score_threshold=equation_score_threshold,
            char_score_threshold=char_score_threshold,
            char_score_retry_scale=char_score_retry_scale,
            char_score_retry_model=char_score_retry_model,
            char_score_retry_chars=char_score_retry_chars,
            char_score_retry_dump_enable=char_score_retry_dump_enable,
            enable_fallback=enable_fallback,
            fallback_backend=fallback_backend,
            fallback_model_url=fallback_model_url,
            fallback_api_key=fallback_api_key,
            fallback_model_name=fallback_model_name,
            fallback_timeout=fallback_timeout,
            fallback_max_completion_tokens=fallback_max_completion_tokens,
            fallback_temperature=fallback_temperature,
            fallback_max_concurrency=fallback_max_concurrency,
            page_fallback_enable=page_fallback_enable,
            page_atom_score_threshold=page_atom_score_threshold,
            save_block_crops=save_block_crops,
            crop_dump_dir=crop_dump_dir,
            enable_native_resize_preprocess=enable_native_resize_preprocess,
            min_image_edge=min_image_edge,
            max_image_edge_ratio=max_image_edge_ratio,
            debug=debug,
            return_md=return_md,
            return_middle_json=return_middle_json,
        )
        return JSONResponse(status_code=200, content={"code": 0, "message": "success", "results": response_items})

    task = CustomParseTask(
        task_id=str(uuid4()),
        status=TASK_PENDING,
        created_at=utc_now_iso(),
    )

    async def _runner() -> list[dict[str, Any]]:
        return await _parse_request_impl(
            files=files,
            lang=lang,
            lang_list=lang_list,
            formula_enable=formula_enable,
            table_enable=table_enable,
            vlm_backend=vlm_backend,
            vlm_model_path=vlm_model_path,
            vlm_server_url=vlm_server_url,
            text_score_threshold=text_score_threshold,
            table_score_threshold=table_score_threshold,
            equation_score_threshold=equation_score_threshold,
            char_score_threshold=char_score_threshold,
            char_score_retry_scale=char_score_retry_scale,
            char_score_retry_model=char_score_retry_model,
            char_score_retry_chars=char_score_retry_chars,
            char_score_retry_dump_enable=char_score_retry_dump_enable,
            enable_fallback=enable_fallback,
            fallback_backend=fallback_backend,
            fallback_model_url=fallback_model_url,
            fallback_api_key=fallback_api_key,
            fallback_model_name=fallback_model_name,
            fallback_timeout=fallback_timeout,
            fallback_max_completion_tokens=fallback_max_completion_tokens,
            fallback_temperature=fallback_temperature,
            fallback_max_concurrency=fallback_max_concurrency,
            page_fallback_enable=page_fallback_enable,
            page_atom_score_threshold=page_atom_score_threshold,
            save_block_crops=save_block_crops,
            crop_dump_dir=crop_dump_dir,
            enable_native_resize_preprocess=enable_native_resize_preprocess,
            min_image_edge=min_image_edge,
            max_image_edge_ratio=max_image_edge_ratio,
            debug=debug,
            return_md=return_md,
            return_middle_json=return_middle_json,
        )

    task.runner = _runner

    try:
        await task_manager.submit(task)
    except CustomQueueFullError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc

    try:
        task = await task_manager.wait_for_terminal_state(task.task_id)
    except CustomTaskWaitAbortedError as exc:
        return JSONResponse(
            status_code=503,
            content={
                **task_manager.build_status_payload(task, http_request),
                "message": "Task manager became unavailable while waiting for result",
                "error": str(exc),
            },
        )

    if task.status == TASK_FAILED:
        return JSONResponse(
            status_code=409,
            content={
                **task_manager.build_status_payload(task, http_request),
                "message": "Task execution failed",
            },
        )

    return JSONResponse(
        status_code=200,
        content={
            **task_manager.build_status_payload(task, http_request),
            "code": 0,
            "message": "success",
            "results": task.result_items or [],
        },
    )


@app.get("/custom/tasks/{task_id}", name="get_custom_task_status")
async def get_custom_task_status(task_id: str, request: Request):
    task_manager = get_custom_task_manager(request)
    task = task_manager.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")
    return task_manager.build_status_payload(task, request)


@click.command(context_settings=dict(ignore_unknown_options=True, allow_extra_args=True))
@click.version_option(__version__, "--version", "-v", help="display the version and exit")
@click.option("--host", type=str, default="0.0.0.0", help="service host")
@click.option("--port", type=int, default=8002, help="service port")
@click.option("--workers", type=int, default=1, show_default=True, help="uvicorn worker 进程数")
@click.option("--reload", is_flag=True, default=False, help="enable reload mode")
def main(host: str, port: int, workers: int, reload: bool) -> None:
    if workers < 1:
        raise click.BadParameter("workers 必须大于等于 1", param_hint="--workers")
    if reload and workers > 1:
        raise click.BadParameter("开启 --reload 时不支持同时设置多个 worker", param_hint="--workers")

    uvicorn.run(
        "mineru.custom_vlm_layout_api.app:app",
        host=host,
        port=port,
        workers=workers,
        reload=reload,
    )


if __name__ == "__main__":
    main()
