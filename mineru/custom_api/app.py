from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import click
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from mineru.cli.common import image_suffixes, pdf_suffixes, read_fn
from mineru.utils.guess_suffix_or_lang import guess_suffix_by_path
from mineru.version import __version__

from .service import run_pipeline_vlm_parse

log_level = os.getenv("MINERU_LOG_LEVEL", "INFO").upper()
logger.remove()
logger.add(sys.stderr, level=log_level)


def create_app() -> FastAPI:
    app = FastAPI(
        title="MinerU Custom API",
        version=__version__,
        description="pipeline-layout + vlm-content + score-fallback 自定义解析服务",
    )
    app.add_middleware(GZipMiddleware, minimum_size=1000)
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


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/custom/pipeline_vlm_parse")
async def custom_pipeline_vlm_parse(
    files: list[UploadFile] = File(..., description="上传 pdf 或图片文件"),
    lang: str | None = Form(None, description="默认语言，适用于单文件或批量统一语言"),
    lang_list: list[str] | None = Form(None, description="每个文件对应语言"),
    parse_method: str = Form("auto"),
    formula_enable: bool = Form(True),
    table_enable: bool = Form(True),
    vlm_backend: str = Form("auto-engine"),
    vlm_model_path: str | None = Form(None),
    vlm_server_url: str | None = Form(None),
    pipeline_score_threshold: float | None = Form(None),
    fallback_score_threshold: float | None = Form(None),
    score_threshold: float | None = Form(None),
    enable_fallback: bool = Form(False),
    fallback_model_url: str | None = Form(None),
    fallback_api_key: str | None = Form(None),
    fallback_model_name: str | None = Form(None),
    fallback_timeout: float = Form(60.0),
    fallback_backend: str | None = Form(None, description="兼容旧参数，当前已废弃"),
    fallback_model_path: str | None = Form(None, description="兼容旧参数，当前已废弃"),
    fallback_server_url: str | None = Form(None, description="兼容旧参数，等价于 fallback_model_url"),
    enable_table_region_merge: bool = Form(True),
    save_block_crops: bool = Form(False),
    crop_dump_dir: str | None = Form(None),
    debug: bool = Form(False),
    return_md: bool = Form(True),
    return_middle_json: bool = Form(False),
) -> JSONResponse:
    tmp_dir = tempfile.mkdtemp(prefix="mineru_custom_api_")
    try:
        pdf_file_names: list[str] = []
        pdf_bytes_list: list[bytes] = []

        for file in files:
            file_path = Path(tmp_dir) / (file.filename or "unnamed.pdf")
            with open(file_path, "wb") as f:
                f.write(await file.read())

            file_suffix = guess_suffix_by_path(file_path)
            if file_suffix not in (pdf_suffixes + image_suffixes):
                raise HTTPException(status_code=400, detail=f"Unsupported file type: {file_suffix}")

            try:
                pdf_bytes = read_fn(file_path)
            except Exception as exc:  # noqa
                raise HTTPException(status_code=400, detail=f"Failed to load file: {exc}") from exc

            pdf_file_names.append(file_path.stem)
            pdf_bytes_list.append(pdf_bytes)

        if not pdf_bytes_list:
            raise HTTPException(status_code=400, detail="No valid files to parse")

        if lang_list:
            resolved_lang_list = lang_list
        elif lang:
            resolved_lang_list = [lang]
        else:
            resolved_lang_list = ["ch"]

        if len(resolved_lang_list) != len(pdf_file_names):
            resolved_lang_list = [resolved_lang_list[0] if resolved_lang_list else "ch"] * len(pdf_file_names)

        resolved_score_threshold = (
            pipeline_score_threshold
            if pipeline_score_threshold is not None
            else (score_threshold if score_threshold is not None else 0.3)
        )
        resolved_fallback_score_threshold = (
            fallback_score_threshold
            if fallback_score_threshold is not None
            else resolved_score_threshold
        )
        normalized_vlm_model_path = _normalize_optional_text(vlm_model_path)
        normalized_vlm_server_url = _normalize_optional_text(vlm_server_url)
        normalized_fallback_model_url = _normalize_optional_text(fallback_model_url) or _normalize_optional_text(fallback_server_url)
        normalized_fallback_api_key = _normalize_optional_text(fallback_api_key)
        normalized_fallback_model_name = _normalize_optional_text(fallback_model_name)
        normalized_fallback_model_path = _normalize_optional_text(fallback_model_path)
        normalized_crop_dump_dir = _normalize_optional_text(crop_dump_dir)

        if vlm_backend.strip() in {"vllm-engine", "transformers", "lmdeploy-engine", "vlm-vllm-engine", "vlm-transformers", "vlm-lmdeploy-engine"} and not normalized_vlm_model_path:
            raise HTTPException(
                status_code=400,
                detail="当前 vlm_backend 需要本地模型目录，但 `vlm_model_path` 为空或仍是 Swagger 默认占位值 `string`。请传入真实本地模型路径，或改用 `vlm-http-client + vlm_server_url`。",
            )
        if enable_fallback and not normalized_fallback_model_url:
            raise HTTPException(
                status_code=400,
                detail="启用 fallback 时必须提供 `fallback_model_url`（或兼容旧参数 `fallback_server_url`）。",
            )
        if fallback_backend:
            logger.warning("fallback_backend 参数已废弃，当前固定使用 OpenAI 兼容 fallback 服务")
        if normalized_fallback_model_path:
            logger.warning("fallback_model_path 参数已废弃，当前版本不会使用该参数: {}", normalized_fallback_model_path)

        try:
            parse_results = await run_in_threadpool(
                run_pipeline_vlm_parse,
                pdf_file_names=pdf_file_names,
                pdf_bytes_list=pdf_bytes_list,
                lang_list=resolved_lang_list,
                parse_method=parse_method,
                formula_enable=formula_enable,
                table_enable=table_enable,
                vlm_backend=vlm_backend,
                vlm_model_path=normalized_vlm_model_path,
                vlm_server_url=normalized_vlm_server_url,
                pipeline_score_threshold=resolved_score_threshold,
                fallback_score_threshold=resolved_fallback_score_threshold,
                enable_fallback=enable_fallback,
                fallback_model_url=normalized_fallback_model_url,
                fallback_api_key=normalized_fallback_api_key,
                fallback_model_name=normalized_fallback_model_name,
                fallback_timeout=fallback_timeout,
                enable_table_region_merge=enable_table_region_merge,
                save_block_crops=save_block_crops,
                crop_dump_dir=normalized_crop_dump_dir,
                debug=debug,
                return_md=return_md,
                return_middle_json=return_middle_json,
            )
        except ValueError as exc:
            logger.warning(f"custom parse bad request: {exc}")
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa
            logger.exception(exc)
            raise HTTPException(status_code=500, detail=f"custom parse failed: {exc}") from exc

        response_items: list[dict[str, Any]] = []
        for item in parse_results:
            response_items.append(
                {
                    "file_name": item.file_name,
                    "md": item.md,
                    "markdown": item.md,
                    "middle_json": item.middle_json,
                    "stats": item.stats,
                    "debug_blocks": item.debug_blocks,
                }
            )

        return JSONResponse(
            status_code=200,
            content={
                "code": 0,
                "message": "success",
                "results": response_items,
            },
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@click.command(context_settings=dict(ignore_unknown_options=True, allow_extra_args=True))
@click.version_option(__version__, "--version", "-v", help="display the version and exit")
@click.option("--host", type=str, default="0.0.0.0", help="service host")
@click.option("--port", type=int, default=8001, help="service port")
@click.option("--reload", is_flag=True, default=False, help="enable reload mode")
def main(host: str, port: int, reload: bool) -> None:
    uvicorn.run(
        "mineru.custom_api.app:app",
        host=host,
        port=port,
        reload=reload,
    )


if __name__ == "__main__":
    main()
