from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from difflib import SequenceMatcher
import html
import inspect
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any
import unicodedata
from uuid import uuid4

import cv2
import numpy as np
import pypdfium2 as pdfium
from PIL import Image
from loguru import logger

from mineru_vl_utils import MinerUClient
from mineru.backend.office.docx_analyze import office_docx_analyze
from mineru.backend.office.office_middle_json_mkcontent import union_make as office_union_make
from mineru.backend.pipeline.model_init import AtomModelSingleton, MFR_MODEL
from mineru.backend.pipeline.model_list import AtomicModel
from mineru.backend.vlm.model_output_to_middle_json import result_to_middle_json as vlm_result_to_middle_json
from mineru.backend.vlm.vlm_analyze import ModelSingleton as VLMModelSingleton
from mineru.backend.vlm.vlm_middle_json_mkcontent import union_make as vlm_union_make
from mineru.data.data_reader_writer import DummyDataWriter
from mineru.utils.config_reader import get_device
from mineru.utils.engine_utils import get_vlm_engine
from mineru.utils.enum_class import MakeMode, ModelPath, ContentType, ImageType, BlockType
from mineru.utils.models_download_utils import auto_download_and_get_model_root_path
from mineru.utils.pdf_image_tools import load_images_from_pdf_doc
from mineru.utils.pdfium_guard import close_pdfium_document, open_pdfium_document

from .fallback_runner import OpenAIFallbackRunner
from .schemas import DocumentParseResult, FallbackConfig, InferTarget
from .prompts import OCR_PROMPT

DEFAULT_MIN_IMAGE_EDGE = 28
DEFAULT_MAX_IMAGE_EDGE_RATIO = 50.0
DEFAULT_CHAR_SCORE_THRESHOLD = 0.9
DEFAULT_CHAR_SCORE_RETRY_SCALE = 2.0
DEFAULT_CHAR_SCORE_RETRY_MODEL = "inner_vlm"
DEFAULT_CHAR_SCORE_RETRY_CHARS = "0,O,o,1,I,l"
CHAR_SCORE_RETRY_NATIVE_MODEL = "native"
CHAR_SCORE_RETRY_EXTERNAL_MODEL = "fallback_model"
CHAR_SCORE_RETRY_LEGACY_MODEL_ALIASES = {"qwen": CHAR_SCORE_RETRY_EXTERNAL_MODEL}
CHAR_SCORE_RETRY_EXTERNAL_MODELS = {CHAR_SCORE_RETRY_EXTERNAL_MODEL}
CHAR_SCORE_RETRY_MODELS = {DEFAULT_CHAR_SCORE_RETRY_MODEL, CHAR_SCORE_RETRY_NATIVE_MODEL, *CHAR_SCORE_RETRY_EXTERNAL_MODELS}
MAX_LOW_CHAR_DEBUG_ITEMS = 20
CHAR_SCORE_RETRY_DEBUG_DUMP_DIR = Path("/tmp/char_score_retry_image")
LINE_RETRY_MIN_MATCH_SCORE = 0.62
LINE_RETRY_MIN_MATCH_GAP = 0.05
IGNORED_LOW_CHAR_SCORE_CHARS = set(
    " \t\r\n"
    ".,;:!?，。；：！？、"
    "'\"`“”‘’"
    "()[]{}（）【】《》<>"
    "/\\|"
    "-_—–~·•…"
    "+=*#@&%^$"
)
SKIP_ATOM_SCORE_BLOCK_TYPES = {"footer", "page_number", "page_footnote"}
QWEN_FALLBACK_TEXT_BLOCK_TYPES = {"header", "text", "title", "ref_text", "list", "index", "image", "image_body"}
AGREEMENT_TEXT_BLOCK_TYPES = {"text", "title", "ref_text", "list", "index", "header"}
MAX_AGREEMENT_FINAL_PENALTY = 0.2
MAX_AGREEMENT_ATOM_PENALTY = 0.2
PAGE_LOW_CONFIDENCE_THRESHOLD = 0.5
PAGE_LOW_CONFIDENCE_PENALTY = 0.01
SEAL_DETECT_TARGET_BLOCK_TYPES = {"image", "image_body"}
SEAL_DETECT_MIN_COVER_RATIO = 0.12
SEAL_DETECT_STRONG_SCORE_THRESHOLD = 0.75
SEAL_DETECT_STRONG_MIN_COVER_RATIO = 0.06
SEAL_DETECT_CPU_BATCH_SIZE = 2
SEAL_DETECT_ACCEL_BATCH_SIZE = 8


def run_vlm_layout_atom_parse(
    pdf_file_names: list[str],
    pdf_bytes_list: list[bytes],
    lang_list: list[str],
    file_suffix_list: list[str] | None = None,
    formula_enable: bool = True,
    table_enable: bool = True,
    vlm_backend: str = "auto-engine",
    vlm_model_path: str | None = None,
    vlm_server_url: str | None = None,
    text_score_threshold: float = 0.8,
    table_score_threshold: float = 0.7,
    equation_score_threshold: float = 0.5,
    char_score_threshold: float = DEFAULT_CHAR_SCORE_THRESHOLD,
    char_score_retry_scale: float = DEFAULT_CHAR_SCORE_RETRY_SCALE,
    char_score_retry_model: str = DEFAULT_CHAR_SCORE_RETRY_MODEL,
    char_score_retry_chars: str | None = DEFAULT_CHAR_SCORE_RETRY_CHARS,
    char_score_retry_dump_enable: bool = False,
    enable_fallback: bool = False,
    fallback_backend: str = "none",
    fallback_model_url: str | None = None,
    fallback_api_key: str | None = None,
    fallback_model_name: str | None = None,
    fallback_timeout: float = 900.0,
    fallback_max_completion_tokens: int = 2048,
    fallback_temperature: float = 0.0,
    fallback_max_concurrency: int = 4,
    page_fallback_enable: bool = False,
    page_atom_score_threshold: float = 0.6,
    debug: bool = False,
    return_md: bool = True,
    return_middle_json: bool = True,
    save_block_crops: bool = False,
    crop_dump_dir: str | None = None,
    text_preserve_min_ratio: float = 0.55,
    table_preserve_min_ratio: float = 0.6,
    enable_native_resize_preprocess: bool = True,
    min_image_edge: int = DEFAULT_MIN_IMAGE_EDGE,
    max_image_edge_ratio: float = DEFAULT_MAX_IMAGE_EDGE_RATIO,
    vlm_kwargs: dict[str, Any] | None = None,
) -> list[DocumentParseResult]:
    """
    执行新链路: c
    VLM layout -> block裁图 -> VLM block识别 + atom score -> fallback -> VLM版面组装 -> markdown
    """
    vlm_kwargs = vlm_kwargs or {}
    fallback_backend = str(fallback_backend or "none").strip().lower()
    char_score_threshold = _validate_char_score_threshold(char_score_threshold)
    char_score_retry_scale = _validate_char_score_retry_scale(char_score_retry_scale)
    char_score_retry_model = _normalize_char_score_retry_model(char_score_retry_model)
    char_score_retry_char_set = _parse_char_score_retry_chars(char_score_retry_chars)
    normalized_suffix_list = [
        str(item or "").strip().lower() for item in (file_suffix_list or [])
    ]
    if normalized_suffix_list and len(normalized_suffix_list) != len(pdf_file_names):
        raise ValueError("file_suffix_list 长度必须与 pdf_file_names 一致")
    has_non_docx_input = any(
        suffix != "docx" for suffix in (normalized_suffix_list or ["pdf"] * len(pdf_file_names))
    )
    if fallback_backend not in {"none", "ocr", "qwen"}:
        raise ValueError(f"不支持的 fallback_backend: `{fallback_backend}`。当前支持: none / ocr / qwen")
    fallback_runner = None
    needs_external_fallback_runner = (
        (enable_fallback and fallback_backend == "qwen")
        or char_score_retry_model in CHAR_SCORE_RETRY_EXTERNAL_MODELS
    )
    if needs_external_fallback_runner:
        if not fallback_model_url:
            raise ValueError(
                "当 fallback_backend=qwen 且 enable_fallback=true，"
                "或 char_score_retry_model 使用 fallback_model 时，必须提供 fallback_model_url"
            )
        fallback_runner = OpenAIFallbackRunner(
            FallbackConfig(
                model_url=fallback_model_url,
                api_key=fallback_api_key,
                model_name=fallback_model_name,
                timeout=float(fallback_timeout),
                max_completion_tokens=int(fallback_max_completion_tokens),
                temperature=float(fallback_temperature),
                max_concurrency=int(fallback_max_concurrency),
            )
        )
    predictor = None
    normalized_backend = None
    if has_non_docx_input:
        normalized_backend = _normalize_vlm_backend(vlm_backend)
        logger.info(
            "custom vlm_layout_atom_parse init vlm predictor, backend={}, model_path={}, server_url={}, model_source={}, fallback_enabled={}, fallback_backend={}, fallback_model_url={}, fallback_model_name={}, char_score_threshold={}, char_score_retry_scale={}, char_score_retry_model={}, char_score_retry_chars={}",
            normalized_backend,
            vlm_model_path,
            vlm_server_url if normalized_backend.endswith("client") else None,
            os.getenv("MINERU_MODEL_SOURCE", "huggingface"),
            enable_fallback,
            fallback_backend,
            fallback_model_url,
            fallback_model_name,
            char_score_threshold,
            char_score_retry_scale,
            char_score_retry_model,
            _format_char_score_retry_chars(char_score_retry_char_set),
        )
        if normalized_backend.endswith("client") and not vlm_server_url:
            raise ValueError("当 vlm_backend 为 http-client 或 vlm-http-client 时，必须提供 vlm_server_url")

        try:
            if normalized_backend == "http-client":
                predictor = _build_http_client_predictor(
                    server_url=vlm_server_url,
                    vlm_kwargs=vlm_kwargs,
                )
            else:
                predictor = VLMModelSingleton().get_model(
                    backend=normalized_backend,
                    model_path=vlm_model_path,
                    server_url=vlm_server_url if normalized_backend.endswith("client") else None,
                    **vlm_kwargs,
                )
        except Exception as exc:
            raise _wrap_model_init_error(
                exc=exc,
                normalized_backend=normalized_backend,
                vlm_model_path=vlm_model_path,
                vlm_server_url=vlm_server_url if normalized_backend.endswith("client") else None,
            ) from exc

    request_crop_dir = _prepare_crop_dump_dir(crop_dump_dir) if save_block_crops else None
    results: list[DocumentParseResult] = []
    try:
        for index, (file_name, pdf_bytes, lang) in enumerate(zip(pdf_file_names, pdf_bytes_list, lang_list)):
            file_suffix = normalized_suffix_list[index] if index < len(normalized_suffix_list) else "pdf"
            if file_suffix == "docx":
                results.append(
                    _parse_docx_with_office_backend(
                        file_name=file_name,
                        file_bytes=pdf_bytes,
                        return_md=return_md,
                        return_middle_json=return_middle_json,
                    )
                )
                continue

            middle_json, images_list = _build_vlm_middle_json(
                pdf_bytes=pdf_bytes,
                predictor=predictor,
            )

            stats, debug_blocks, page_md_overrides = _replace_content_with_vlm_and_atom(
                middle_json=middle_json,
                images_list=images_list,
                predictor=predictor,
                file_name=file_name,
                lang=lang,
                text_score_threshold=text_score_threshold,
                table_score_threshold=table_score_threshold,
                equation_score_threshold=equation_score_threshold,
                char_score_threshold=char_score_threshold,
                char_score_retry_scale=char_score_retry_scale,
                char_score_retry_model=char_score_retry_model,
                char_score_retry_chars=char_score_retry_chars,
                char_score_retry_char_set=char_score_retry_char_set,
                char_score_retry_dump_enable=char_score_retry_dump_enable,
                enable_fallback=enable_fallback,
                fallback_backend=fallback_backend,
                fallback_runner=fallback_runner,
                fallback_max_concurrency=fallback_max_concurrency,
                page_fallback_enable=page_fallback_enable,
                page_atom_score_threshold=page_atom_score_threshold,
                debug=debug,
                save_block_crops=save_block_crops,
                crop_dump_dir=request_crop_dir,
                text_preserve_min_ratio=text_preserve_min_ratio,
                table_preserve_min_ratio=table_preserve_min_ratio,
                enable_native_resize_preprocess=enable_native_resize_preprocess,
                min_image_edge=min_image_edge,
                max_image_edge_ratio=max_image_edge_ratio,
                formula_enable=formula_enable,
                table_enable=table_enable,
            )
            if save_block_crops and request_crop_dir:
                _write_doc_summary(
                    base_dir=request_crop_dir,
                    file_name=file_name,
                    middle_json=middle_json,
                    stats=stats,
                )

            md = None
            if return_md:
                md = _build_markdown_with_page_overrides(
                    pdf_info_list=middle_json["pdf_info"],
                    page_md_overrides=page_md_overrides,
                    img_bucket_path="images",
                )

            results.append(
                DocumentParseResult(
                    file_name=file_name,
                    md=md,
                    middle_json=middle_json if return_middle_json else None,
                    stats=stats,
                    debug_blocks=debug_blocks if debug else None,
                )
            )

        return results
    finally:
        if predictor is not None and normalized_backend == "http-client":
            _cleanup_custom_predictor(predictor)


def _parse_docx_with_office_backend(
    file_name: str,
    file_bytes: bytes,
    return_md: bool,
    return_middle_json: bool,
) -> DocumentParseResult:
    middle_json, _infer_result = office_docx_analyze(
        file_bytes,
        image_writer=DummyDataWriter(),
    )

    md = None
    if return_md:
        md = office_union_make(
            middle_json["pdf_info"],
            MakeMode.MM_MD,
            img_buket_path="images",
        )

    return DocumentParseResult(
        file_name=file_name,
        md=md,
        middle_json=middle_json if return_middle_json else None,
        stats={
            "total_targets": 0,
            "vlm_used": 0,
            "fallback_used": 0,
            "pipeline_original_used": 0,
            "text_preserved": 0,
            "table_preserved": 0,
            "noise_suppressed": 0,
            "resized_count": 0,
            "padded_for_ratio_count": 0,
            "upscaled_for_min_edge_count": 0,
            "final_confidence_avg": 0.0,
            "backend": "office-docx",
            "target_block_types": [],
            "target_block_type_counts": {},
            "page_block_summary": _summarize_page_blocks(middle_json),
            "filtered_blocks": [],
        },
        debug_blocks=None,
    )


def _build_vlm_middle_json(
    pdf_bytes: bytes,
    predictor,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pdf_doc = None
    try:
        pdf_doc = open_pdfium_document(pdfium.PdfDocument, pdf_bytes)
        images_list = load_images_from_pdf_doc(
            pdf_doc,
            image_type=ImageType.PIL,
            pdf_bytes=pdf_bytes,
        )
        images_pil_list = [image_dict["img_pil"] for image_dict in images_list]
        model_output_blocks_list = predictor.batch_layout_detect(images=images_pil_list)
        model_output_blocks_list = _sanitize_layout_detect_blocks(model_output_blocks_list)
        middle_json = vlm_result_to_middle_json(
            model_output_blocks_list,
            images_list,
            pdf_doc,
            DummyDataWriter(),
        )
        return middle_json, images_list
    finally:
        close_pdfium_document(pdf_doc)


def _build_http_client_predictor(
    server_url: str | None,
    vlm_kwargs: dict[str, Any],
) -> MinerUClient:
    http_kwargs = dict(vlm_kwargs)
    max_concurrency = int(http_kwargs.pop("max_concurrency", 100))
    http_timeout = int(http_kwargs.pop("http_timeout", 900))
    server_headers = http_kwargs.pop("server_headers", None)
    max_retries = int(http_kwargs.pop("max_retries", 3))
    retry_backoff_factor = float(http_kwargs.pop("retry_backoff_factor", 0.5))
    if http_kwargs:
        logger.warning("http-client predictor 忽略未使用的参数: {}", sorted(http_kwargs.keys()))

    return MinerUClient(
        backend="http-client",
        server_url=server_url,
        max_concurrency=max_concurrency,
        http_timeout=http_timeout,
        server_headers=server_headers,
        max_retries=max_retries,
        retry_backoff_factor=retry_backoff_factor,
    )


def _sanitize_layout_detect_blocks(model_output_blocks_list: Any) -> Any:
    if isinstance(model_output_blocks_list, list):
        return [_sanitize_layout_detect_blocks(item) for item in model_output_blocks_list]
    if isinstance(model_output_blocks_list, dict):
        sanitized = {}
        for key, value in model_output_blocks_list.items():
            if key == "content" and value is None:
                sanitized[key] = ""
            else:
                sanitized[key] = _sanitize_layout_detect_blocks(value)
        return sanitized
    return model_output_blocks_list


def _cleanup_custom_predictor(predictor: Any) -> None:
    candidates = [predictor, getattr(predictor, "client", None)]
    seen_ids: set[int] = set()
    for candidate in candidates:
        if candidate is None:
            continue
        candidate_id = id(candidate)
        if candidate_id in seen_ids:
            continue
        seen_ids.add(candidate_id)
        for method_name in ("aclose", "close", "shutdown"):
            method = getattr(candidate, method_name, None)
            if not callable(method):
                continue
            try:
                result = method()
                if inspect.isawaitable(result):
                    asyncio.run(result)
            except Exception as exc:
                logger.debug("释放 http-client predictor 资源失败: {}", exc)
            break

    if hasattr(predictor, "client"):
        predictor.client = None


def _normalize_vlm_backend(vlm_backend: str) -> str:
    backend = vlm_backend.strip()
    if backend.startswith("vlm-"):
        backend = backend[4:]
    elif backend.startswith("hybrid-"):
        backend = backend[7:]

    if backend == "pipeline":
        backend = "auto-engine"
    if backend == "auto-engine":
        backend = get_vlm_engine("auto", is_async=False)
    elif backend == "http-client":
        backend = "http-client"
    elif backend in {"vllm-engine", "lmdeploy-engine", "transformers", "mlx-engine"}:
        backend = backend
    else:
        raise ValueError(
            f"不支持的 vlm_backend: `{vlm_backend}`。"
            " 可选值示例: auto-engine / vlm-auto-engine / http-client / vlm-http-client / vllm-engine / lmdeploy-engine / transformers / mlx-engine"
        )
    if backend.endswith("async-engine"):
        raise ValueError(f"backend `{backend}` 不支持同步 batch_content_extract，请使用非 async 引擎")
    return backend


def _validate_char_score_threshold(value: float) -> float:
    try:
        threshold = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("char_score_threshold 必须是 0 到 1 之间的数字") from exc
    if not math.isfinite(threshold) or threshold < 0.0 or threshold > 1.0:
        raise ValueError("char_score_threshold 必须是 0 到 1 之间的数字")
    return threshold


def _validate_char_score_retry_scale(value: float) -> float:
    try:
        scale = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("char_score_retry_scale 必须是不小于 1.0 的数字") from exc
    if not math.isfinite(scale) or scale < 1.0:
        raise ValueError("char_score_retry_scale 必须是不小于 1.0 的数字")
    return scale


def _normalize_char_score_retry_model(value: str | None) -> str:
    model = str(value or DEFAULT_CHAR_SCORE_RETRY_MODEL).strip().lower()
    if not model:
        model = DEFAULT_CHAR_SCORE_RETRY_MODEL
    model = CHAR_SCORE_RETRY_LEGACY_MODEL_ALIASES.get(model, model)
    if model not in CHAR_SCORE_RETRY_MODELS:
        raise ValueError(
            f"不支持的 char_score_retry_model: `{value}`。当前支持: "
            f"{' / '.join(sorted(CHAR_SCORE_RETRY_MODELS))}"
        )
    return model


def _parse_char_score_retry_chars(value: str | None) -> set[str]:
    text = str(value or "").strip()
    if not text:
        return set()
    retry_chars: set[str] = set()
    for raw_item in text.split(","):
        item = raw_item.strip()
        if item:
            retry_chars.add(item)
    return retry_chars


def _format_char_score_retry_chars(retry_chars: set[str]) -> str:
    if not retry_chars:
        return ""
    return ",".join(sorted(retry_chars))


def _matches_char_score_retry_chars(char_value: str, retry_chars: set[str]) -> bool:
    if not retry_chars:
        return True
    if char_value in retry_chars:
        return True
    return any(char in retry_chars for char in char_value)


def _wrap_model_init_error(
    exc: Exception,
    normalized_backend: str,
    vlm_model_path: str | None,
    vlm_server_url: str | None,
) -> ValueError:
    message = str(exc)
    if (
        "snapshot folder" in message
        or "Please check your internet connection" in message
        or "Failed to download model" in message
    ):
        return ValueError(
            "VLM 模型初始化失败：当前后端需要可用的 VLM 模型，但未找到本地模型，且离线环境下无法自动下载。"
            f" 当前 backend={normalized_backend}。"
            " 你可以使用以下任一方式修复："
            " 1) 在请求中传入 `vlm_model_path` 指向本地 VLM 模型目录；"
            " 2) 设置环境变量 `MINERU_MODEL_SOURCE=local`，并在 `~/mineru.json` 中配置 `models-dir.vlm`；"
            " 3) 改用 `vlm_backend=vlm-http-client` 并提供 `vlm_server_url`。"
            f" 当前入参: vlm_model_path={vlm_model_path}, vlm_server_url={vlm_server_url}。"
            f" 原始错误: {message}"
        )
    return ValueError(message)


def _replace_content_with_vlm_and_atom(
    middle_json: dict[str, Any],
    images_list: list[dict[str, Any]],
    predictor,
    file_name: str,
    lang: str,
    text_score_threshold: float,
    table_score_threshold: float,
    equation_score_threshold: float,
    char_score_threshold: float,
    char_score_retry_scale: float,
    char_score_retry_model: str,
    char_score_retry_chars: str | None,
    char_score_retry_char_set: set[str],
    char_score_retry_dump_enable: bool,
    enable_fallback: bool,
    fallback_backend: str,
    fallback_runner: OpenAIFallbackRunner | None,
    fallback_max_concurrency: int,
    page_fallback_enable: bool,
    page_atom_score_threshold: float,
    debug: bool,
    save_block_crops: bool,
    crop_dump_dir: str | None,
    text_preserve_min_ratio: float,
    table_preserve_min_ratio: float,
    enable_native_resize_preprocess: bool,
    min_image_edge: int,
    max_image_edge_ratio: float,
    formula_enable: bool,
    table_enable: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[int, str]]:
    replace_started_at = time.perf_counter()
    collect_started_at = time.perf_counter()
    targets, passthrough_blocks = _collect_vlm_targets(middle_json)
    page_block_summary = _summarize_page_blocks(middle_json)
    collected_target_count = len(targets)
    target_block_types = [target.block_type for target in targets]
    collect_elapsed_ms = (time.perf_counter() - collect_started_at) * 1000.0
    logger.info(
        "custom vlm layout collected targets: total={}, types={}, passthrough={}, elapsed_ms={:.2f}",
        len(targets),
        target_block_types,
        len(passthrough_blocks),
        collect_elapsed_ms,
    )
    if not targets:
        return (
            {
                "total_targets": 0,
                "collected_target_count": collected_target_count,
                "seal_filtered_count": 0,
                "seal_filter_elapsed_ms": 0.0,
                "vlm_used": 0,
                "fallback_used": 0,
                "pipeline_original_used": 0,
                "text_preserved": 0,
                "table_preserved": 0,
                "noise_suppressed": 0,
                "resized_count": 0,
                "padded_for_ratio_count": 0,
                "upscaled_for_min_edge_count": 0,
                "final_confidence_avg": 0.0,
                "confidence_fusion_weights": {
                    "pipeline_score_raw": 0.35,
                    "atom_score": 0.45,
                    "quality_score": 0.20,
                },
                "confidence_fusion_mode": "conservative_cap_by_atom",
                "fallback_model_name": fallback_runner.resolved_model_name if fallback_runner else None,
                "fallback_max_concurrency": int(fallback_max_concurrency),
                "page_fallback_enable": bool(page_fallback_enable),
                "page_atom_score_threshold": float(page_atom_score_threshold),
                "page_fallback_used": 0,
                "page_fallback_pages": [],
                "page_atom_score_avg": 0.0,
                "page_atom_score_avg_map": {},
                "fallback_batch_elapsed_ms": 0.0,
                "fallback_avg_elapsed_ms": 0.0,
                "fallback_max_elapsed_ms": 0.0,
                "page_fallback_elapsed_ms": 0.0,
                "page_fallback_avg_elapsed_ms": 0.0,
                "page_fallback_max_elapsed_ms": 0.0,
                "char_score_threshold": float(char_score_threshold),
                "char_score_retry_scale": float(char_score_retry_scale),
                "char_score_retry_model": char_score_retry_model,
                "char_score_retry_chars": _format_char_score_retry_chars(char_score_retry_char_set),
                "char_score_retry_candidates": 0,
                "char_score_retry_used": 0,
                "char_score_retry_success": 0,
                "char_score_retry_failed": 0,
                "char_score_retry_elapsed_ms": 0.0,
                "char_score_retry_dump_enable": bool(char_score_retry_dump_enable),
                "char_score_retry_debug_dump_dir": str(CHAR_SCORE_RETRY_DEBUG_DUMP_DIR),
                "crop_dump_dir": crop_dump_dir,
                "save_block_crops": save_block_crops,
                "target_block_types": [],
                "target_block_type_counts": {},
                "included_types": [],
                "excluded_types": [],
                "skip_atom_score_block_types": sorted(SKIP_ATOM_SCORE_BLOCK_TYPES),
                "qwen_fallback_text_block_types": sorted(QWEN_FALLBACK_TEXT_BLOCK_TYPES),
                "page_block_summary": page_block_summary,
                "filtered_blocks": [],
                "passthrough_types": sorted({str(item.get("block_type", "")) for item in passthrough_blocks if item.get("block_type")}),
                "passthrough_blocks": passthrough_blocks,
                "enable_native_resize_preprocess": enable_native_resize_preprocess,
                "min_image_edge": int(min_image_edge),
                "max_image_edge_ratio": float(max_image_edge_ratio),
                "by_type": {},
            },
            [],
            {},
        )

    filtered_blocks: list[dict[str, Any]] = []
    filtered_debug_blocks: list[dict[str, Any]] = []

    prepare_started_at = time.perf_counter()
    prepared_images = [
        _prepare_block_image(
            image_dict=images_list[target.page_idx],
            bbox=target.bbox,
            vlm_type=target.vlm_type,
            min_image_edge=min_image_edge,
            max_image_edge_ratio=max_image_edge_ratio,
            enable_native_resize_preprocess=enable_native_resize_preprocess,
        )
        for target in targets
    ]
    prepare_elapsed_ms = (time.perf_counter() - prepare_started_at) * 1000.0
    logger.info(
        "custom vlm layout prepared block images: total={}, elapsed_ms={:.2f}",
        len(prepared_images),
        prepare_elapsed_ms,
    )
    seal_filter_started_at = time.perf_counter()
    targets, prepared_images, filtered_blocks, filtered_debug_blocks = _filter_seal_targets(
        targets=targets,
        prepared_images=prepared_images,
    )
    seal_filter_elapsed_ms = (time.perf_counter() - seal_filter_started_at) * 1000.0
    target_block_types = [target.block_type for target in targets]
    logger.info(
        "custom vlm layout seal filter finished: collected={}, filtered={}, remaining={}, elapsed_ms={:.2f}",
        collected_target_count,
        len(filtered_blocks),
        len(targets),
        seal_filter_elapsed_ms,
    )
    if not targets:
        return (
            {
                "total_targets": 0,
                "collected_target_count": collected_target_count,
                "seal_filtered_count": len(filtered_blocks),
                "seal_filter_elapsed_ms": seal_filter_elapsed_ms,
                "vlm_used": 0,
                "fallback_used": 0,
                "pipeline_original_used": 0,
                "text_preserved": 0,
                "table_preserved": 0,
                "noise_suppressed": 0,
                "resized_count": 0,
                "padded_for_ratio_count": 0,
                "upscaled_for_min_edge_count": 0,
                "final_confidence_avg": 0.0,
                "confidence_fusion_weights": {
                    "pipeline_score_raw": 0.35,
                    "atom_score": 0.45,
                    "quality_score": 0.20,
                },
                "confidence_fusion_mode": "conservative_cap_by_atom",
                "fallback_model_name": fallback_runner.resolved_model_name if fallback_runner else None,
                "fallback_max_concurrency": int(fallback_max_concurrency),
                "page_fallback_enable": bool(page_fallback_enable),
                "page_atom_score_threshold": float(page_atom_score_threshold),
                "page_fallback_used": 0,
                "page_fallback_pages": [],
                "page_atom_score_avg": 0.0,
                "page_atom_score_avg_map": {},
                "fallback_batch_elapsed_ms": 0.0,
                "fallback_avg_elapsed_ms": 0.0,
                "fallback_max_elapsed_ms": 0.0,
                "page_fallback_elapsed_ms": 0.0,
                "page_fallback_avg_elapsed_ms": 0.0,
                "page_fallback_max_elapsed_ms": 0.0,
                "char_score_threshold": float(char_score_threshold),
                "char_score_retry_scale": float(char_score_retry_scale),
                "char_score_retry_model": char_score_retry_model,
                "char_score_retry_chars": _format_char_score_retry_chars(char_score_retry_char_set),
                "char_score_retry_candidates": 0,
                "char_score_retry_used": 0,
                "char_score_retry_success": 0,
                "char_score_retry_failed": 0,
                "char_score_retry_elapsed_ms": 0.0,
                "char_score_retry_dump_enable": bool(char_score_retry_dump_enable),
                "char_score_retry_debug_dump_dir": str(CHAR_SCORE_RETRY_DEBUG_DUMP_DIR),
                "crop_dump_dir": crop_dump_dir,
                "save_block_crops": save_block_crops,
                "target_block_types": [],
                "target_block_type_counts": {},
                "included_types": [],
                "excluded_types": sorted({str(item.get("block_type", "")) for item in filtered_blocks if item.get("block_type")}),
                "skip_atom_score_block_types": sorted(SKIP_ATOM_SCORE_BLOCK_TYPES),
                "qwen_fallback_text_block_types": sorted(QWEN_FALLBACK_TEXT_BLOCK_TYPES),
                "page_block_summary": page_block_summary,
                "filtered_blocks": filtered_blocks,
                "passthrough_types": sorted({str(item.get("block_type", "")) for item in passthrough_blocks if item.get("block_type")}),
                "passthrough_blocks": passthrough_blocks,
                "enable_native_resize_preprocess": enable_native_resize_preprocess,
                "min_image_edge": int(min_image_edge),
                "max_image_edge_ratio": float(max_image_edge_ratio),
                "by_type": {},
            },
            filtered_debug_blocks,
            {},
        )
    raw_images = [item["raw_image"] for item in prepared_images]
    vlm_images = [item["final_image"] for item in prepared_images]
    preprocess_metas = [item["meta"] for item in prepared_images]
    crop_dump_started_at = time.perf_counter()
    crop_path_map = (
        _save_block_crops(
            file_name=file_name,
            targets=targets,
            raw_images=raw_images,
            final_images=vlm_images,
            metas=preprocess_metas,
            crop_dump_dir=crop_dump_dir,
        )
        if save_block_crops and crop_dump_dir
        else {}
    )
    crop_dump_elapsed_ms = (time.perf_counter() - crop_dump_started_at) * 1000.0
    if save_block_crops and crop_dump_dir:
        logger.info(
            "custom vlm layout saved block crops: total={}, elapsed_ms={:.2f}",
            len(crop_path_map),
            crop_dump_elapsed_ms,
        )
    vlm_types = [target.vlm_type for target in targets]
    parallel_infer_started_at = time.perf_counter()

    def _run_vlm_extract_with_timing() -> tuple[list[str | None], float]:
        started_at = time.perf_counter()
        contents = predictor.batch_content_extract(images=vlm_images, types=vlm_types)
        elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        return contents, elapsed_ms

    def _run_atom_scores_with_timing() -> tuple[list[dict[str, Any]], float]:
        started_at = time.perf_counter()
        infos = _run_atom_scores(
            targets=targets,
            images=vlm_images,
            lang=lang,
            formula_enable=formula_enable,
            table_enable=table_enable,
        )
        elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        return infos, elapsed_ms

    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="vlm-layout-stage") as executor:
        vlm_future = executor.submit(_run_vlm_extract_with_timing)
        atom_future = executor.submit(_run_atom_scores_with_timing)
        vlm_contents, vlm_extract_elapsed_ms = vlm_future.result()
        atom_infos, atom_score_elapsed_ms = atom_future.result()

    parallel_infer_elapsed_ms = (time.perf_counter() - parallel_infer_started_at) * 1000.0
    logger.info(
        "custom vlm layout batch_content_extract finished: total={}, elapsed_ms={:.2f}",
        len(vlm_contents),
        vlm_extract_elapsed_ms,
    )
    logger.info(
        "custom vlm layout run_atom_scores finished: total={}, elapsed_ms={:.2f}",
        len(atom_infos),
        atom_score_elapsed_ms,
    )
    logger.info(
        "custom vlm layout parallel infer finished: total={}, elapsed_ms={:.2f}",
        len(targets),
        parallel_infer_elapsed_ms,
    )

    char_score_retry_infos, char_score_retry_stats = _retry_low_char_score_text_blocks(
        targets=targets,
        vlm_contents=vlm_contents,
        vlm_images=vlm_images,
        predictor=predictor,
        atom_infos=atom_infos,
        lang=lang,
        char_score_threshold=char_score_threshold,
        char_score_retry_scale=char_score_retry_scale,
        char_score_retry_model=char_score_retry_model,
        char_score_retry_char_set=char_score_retry_char_set,
        char_score_retry_dump_enable=char_score_retry_dump_enable,
        fallback_runner=fallback_runner,
    )

    stats_by_type: dict[str, dict[str, int]] = {}
    debug_blocks: list[dict[str, Any]] = list(filtered_debug_blocks)
    final_map: dict[str, tuple[str, str]] = {}
    vlm_used = 0
    fallback_used = 0
    fallback_success = 0
    fallback_failed = 0
    pipeline_original_used = 0
    text_preserved = 0
    table_preserved = 0
    noise_suppressed = 0
    resized_count = 0
    padded_for_ratio_count = 0
    upscaled_for_min_edge_count = 0
    final_confidence_sum = 0.0
    final_confidence_count = 0
    fallback_index_to_pos: dict[int, int] = {}
    fallback_results: list[Any | None] = []
    fallback_candidate_indices: list[int] = []
    fallback_batch_elapsed_ms = 0.0
    fallback_elapsed_values: list[float] = []
    page_fallback_pages: set[int] = set()
    page_fallback_results: dict[int, Any] = {}
    page_fallback_elapsed_values: list[float] = []

    agreement_infos = [
        _compute_text_agreement(
            target=target,
            vlm_content=vlm_content,
            atom_info=atom_info,
        )
        for target, vlm_content, atom_info in zip(targets, vlm_contents, atom_infos)
    ]
    adjusted_atom_scores = [
        max(
            0.0,
            float(_coerce_float(atom_info.get("score")) or 0.0) - float(agreement_info["atom_penalty"]),
        )
        for atom_info, agreement_info in zip(atom_infos, agreement_infos)
    ]
    pre_fallback_final_confidences = [
        max(
            0.0,
            _fuse_confidence(
                pipeline_score_raw=float(target.score),
                atom_score=adjusted_atom_score,
                quality_score=_compute_quality_score(
                    vlm_type=target.vlm_type,
                    vlm_text=str(vlm_content).strip() if vlm_content is not None else "",
                    atom_content=str(atom_info.get("content", "")).strip(),
                    preprocess_meta=preprocess_meta,
                ),
            ) - float(agreement_info["final_penalty"]),
        )
        for target, vlm_content, atom_info, preprocess_meta, agreement_info, adjusted_atom_score in zip(
            targets,
            vlm_contents,
            atom_infos,
            preprocess_metas,
            agreement_infos,
            adjusted_atom_scores,
        )
    ]
    page_low_confidence_counts = _compute_page_low_confidence_counts(
        targets=targets,
        final_confidences=pre_fallback_final_confidences,
        threshold=PAGE_LOW_CONFIDENCE_THRESHOLD,
    )
    page_atom_stats = _compute_page_atom_stats(
        targets=targets,
        atom_scores=adjusted_atom_scores,
        low_confidence_counts=page_low_confidence_counts,
    )
    page_atom_score_avg_map = {
        page_idx: round(stats["avg_score"], 6) for page_idx, stats in page_atom_stats.items()
    }
    page_atom_score_avg = (
        sum(page_atom_score_avg_map.values()) / len(page_atom_score_avg_map)
        if page_atom_score_avg_map
        else 0.0
    )

    if (
        enable_fallback
        and fallback_backend == "qwen"
        and fallback_runner is not None
        and page_fallback_enable
    ):
        candidate_page_indices = [
            page_idx
            for page_idx, stats in page_atom_stats.items()
            if stats["count"] > 0 and float(stats["avg_score"]) < float(page_atom_score_threshold)
        ]
        if candidate_page_indices:
            page_images = [images_list[page_idx]["img_pil"] for page_idx in candidate_page_indices]
            page_started_at = time.perf_counter()
            page_results = fallback_runner.batch_extract(
                images=page_images,
                block_types=["page"] * len(page_images),
                lang=lang,
                custom_prompt=OCR_PROMPT,
            )
            page_elapsed_total_ms = (time.perf_counter() - page_started_at) * 1000.0
            logger.info(
                "custom vlm layout page fallback finished: total={}, elapsed_ms={:.2f}",
                len(page_results),
                page_elapsed_total_ms,
            )
            for page_idx, result in zip(candidate_page_indices, page_results):
                if result is None or not (result.text or "").strip():
                    continue
                page_fallback_pages.add(page_idx)
                page_fallback_results[page_idx] = result
                if result.elapsed_ms is not None:
                    page_fallback_elapsed_values.append(float(result.elapsed_ms))

    if enable_fallback and fallback_backend == "qwen" and fallback_runner is not None:
        for index, (target, vlm_content, atom_info, preprocess_meta) in enumerate(zip(targets, vlm_contents, atom_infos, preprocess_metas)):
            if target.page_idx in page_fallback_pages:
                continue
            if not _is_qwen_fallback_candidate(target):
                continue
            vlm_text = str(vlm_content).strip() if vlm_content is not None else ""
            atom_score = float(atom_info.get("score", 0.0))
            agreement_info = agreement_infos[index]
            adjusted_atom_score = adjusted_atom_scores[index]
            atom_content = str(atom_info.get("content", "")).strip()
            pipeline_score_raw = float(target.score)
            quality_score = _compute_quality_score(
                vlm_type=target.vlm_type,
                vlm_text=vlm_text,
                atom_content=atom_content,
                preprocess_meta=preprocess_meta,
            )
            final_confidence = pre_fallback_final_confidences[index]
            threshold = _get_score_threshold(target.vlm_type, text_score_threshold, table_score_threshold, equation_score_threshold)
            if final_confidence < threshold:
                fallback_candidate_indices.append(index)

        if fallback_candidate_indices:
            fallback_images = [vlm_images[index] for index in fallback_candidate_indices]
            fallback_block_types = [targets[index].block_type for index in fallback_candidate_indices]
            fallback_started_at = time.perf_counter()
            fallback_results = fallback_runner.batch_extract(
                images=fallback_images,
                block_types=fallback_block_types,
                lang=lang,
                custom_prompt=OCR_PROMPT,
            )
            fallback_batch_elapsed_ms = (time.perf_counter() - fallback_started_at) * 1000.0
            logger.info(
                "custom vlm layout qwen fallback finished: total={}, elapsed_ms={:.2f}",
                len(fallback_results),
                fallback_batch_elapsed_ms,
            )
            fallback_index_to_pos = {
                target_index: pos for pos, target_index in enumerate(fallback_candidate_indices)
            }
            fallback_elapsed_values = [
                _coerce_float(result.elapsed_ms)
                for result in fallback_results
                if result is not None and result.elapsed_ms is not None
            ]
            fallback_elapsed_values = [v for v in fallback_elapsed_values if v is not None]

    final_merge_started_at = time.perf_counter()
    for index, (target, vlm_content) in enumerate(zip(targets, vlm_contents)):
        preprocess_meta = preprocess_metas[index]
        resized = bool(preprocess_meta.get("resized", False))
        padded_for_ratio = bool(preprocess_meta.get("padded_for_ratio", False))
        upscaled_for_min_edge = bool(preprocess_meta.get("upscaled_for_min_edge", False))
        if resized:
            resized_count += 1
        if padded_for_ratio:
            padded_for_ratio_count += 1
        if upscaled_for_min_edge:
            upscaled_for_min_edge_count += 1

        atom_info = atom_infos[index]
        block_stats = stats_by_type.setdefault(
            target.vlm_type,
            {
                "total": 0,
                "vlm": 0,
                "fallback": 0,
                "pipeline_original": 0,
                "text_preserved": 0,
                "table_preserved": 0,
                "noise_suppressed": 0,
            },
        )
        block_stats["total"] += 1

        vlm_text = str(vlm_content).strip() if vlm_content is not None else ""
        original_text = target.original_content.strip()
        atom_score = float(atom_info.get("score", 0.0))
        agreement_info = agreement_infos[index]
        adjusted_atom_score = adjusted_atom_scores[index]
        atom_content = str(atom_info.get("content", "")).strip()
        pipeline_score_raw = float(target.score)
        quality_score = _compute_quality_score(
            vlm_type=target.vlm_type,
            vlm_text=vlm_text,
            atom_content=atom_content,
            preprocess_meta=preprocess_meta,
        )
        final_confidence = pre_fallback_final_confidences[index]
        final_confidence_sum += final_confidence
        final_confidence_count += 1
        threshold = _get_score_threshold(target.vlm_type, text_score_threshold, table_score_threshold, equation_score_threshold)
        low_score = final_confidence < threshold

        fallback_content = ""
        fallback_elapsed_ms = None
        if target.vlm_type == "table" and original_text and not _is_nontext_vlm_acceptable(vlm_text, original_text, table_preserve_min_ratio):
            final_content = original_text
            source = "pipeline_preserved_nontext"
            pipeline_original_used += 1
            table_preserved += 1
            block_stats["pipeline_original"] += 1
            block_stats["table_preserved"] += 1
        elif target.vlm_type == "text" and original_text and not _is_text_vlm_acceptable(vlm_text, original_text, text_preserve_min_ratio):
            final_content = original_text
            source = "pipeline_preserved_text"
            pipeline_original_used += 1
            text_preserved += 1
            block_stats["pipeline_original"] += 1
            block_stats["text_preserved"] += 1
        elif enable_fallback and low_score:
            if fallback_backend == "ocr" and atom_content:
                fallback_content = atom_content
                final_content = fallback_content
                source = "fallback_ocr"
                fallback_used += 1
                fallback_success += 1
                block_stats["fallback"] += 1
            elif fallback_backend == "qwen" and fallback_runner is not None and _is_qwen_fallback_candidate(target):
                fallback_result_pos = fallback_index_to_pos.get(index, -1)
                fallback_result = fallback_results[fallback_result_pos] if 0 <= fallback_result_pos < len(fallback_results) else None
                fallback_content = (fallback_result.text or "").strip() if fallback_result is not None else ""
                fallback_elapsed_ms = float(fallback_result.elapsed_ms) if fallback_result is not None and fallback_result.elapsed_ms is not None else None
                if fallback_content:
                    final_content = fallback_content
                    source = "fallback_qwen"
                    fallback_used += 1
                    fallback_success += 1
                    block_stats["fallback"] += 1
                else:
                    fallback_failed += 1
                    final_content = vlm_text or original_text
                    source = "fallback_qwen_empty"
            else:
                fallback_elapsed_ms = None
                fallback_failed += 1
                final_content = vlm_text or original_text
                source = "fallback_unavailable"
        elif vlm_text:
            fallback_elapsed_ms = None
            final_content = vlm_text
            source = "vlm"
            vlm_used += 1
            block_stats["vlm"] += 1
        else:
            fallback_elapsed_ms = None
            final_content = original_text
            source = "pipeline_original"
            pipeline_original_used += 1
            block_stats["pipeline_original"] += 1

        if target.vlm_type == "text" and not original_text and _is_low_information_text(final_content):
            final_content = ""
            source = "vlm_suppressed_noise"
            noise_suppressed += 1
            block_stats["noise_suppressed"] += 1

        _set_block_content(target.block_ref, final_content, target.vlm_type)
        final_map[target.key] = (final_content, target.vlm_type)
        char_score_retry_info = char_score_retry_infos.get(index, {})
        if debug:
            debug_blocks.append(
                {
                    "block_key": target.key,
                    "page_idx": target.page_idx,
                    "block_type": target.block_type,
                    "vlm_type": target.vlm_type,
                    "bbox": target.bbox,
                    "atom_score": atom_score,
                    "adjusted_atom_score": adjusted_atom_score,
                    "pipeline_score_raw": pipeline_score_raw,
                    "quality_score": quality_score,
                    "final_confidence": final_confidence,
                    "page_atom_score_avg": page_atom_score_avg_map.get(target.page_idx, 0.0),
                    "page_low_confidence_count": page_low_confidence_counts.get(target.page_idx, 0),
                    "page_low_confidence_penalty": round(
                        float(page_low_confidence_counts.get(target.page_idx, 0)) * PAGE_LOW_CONFIDENCE_PENALTY,
                        6,
                    ),
                    "page_fallback_triggered": target.page_idx in page_fallback_pages,
                    "page_fallback_skipped_block_fallback": target.page_idx in page_fallback_pages,
                    "score_threshold": threshold,
                    "low_score": low_score,
                    "source": source,
                    "char_score_retry_triggered": bool(char_score_retry_info.get("triggered", False)),
                    "char_score_min": char_score_retry_info.get("min_char_score"),
                    "char_score_low_count": int(char_score_retry_info.get("low_char_count", 0) or 0),
                    "char_score_low_chars": char_score_retry_info.get("low_chars", []),
                    "char_score_ignored_low_count": int(char_score_retry_info.get("ignored_low_char_count", 0) or 0),
                    "char_score_ignored_low_chars": char_score_retry_info.get("ignored_low_chars", []),
                    "char_score_skipped_by_retry_chars_count": int(char_score_retry_info.get("skipped_by_retry_chars_count", 0) or 0),
                    "char_score_skipped_by_retry_chars": char_score_retry_info.get("skipped_by_retry_chars", []),
                    "char_score_retry_model": char_score_retry_info.get("retry_model"),
                    "char_score_retry_scale": char_score_retry_info.get("retry_scale"),
                    "char_score_retry_chars": char_score_retry_info.get("retry_chars"),
                    "char_score_retry_success": bool(char_score_retry_info.get("success", False)),
                    "char_score_retry_elapsed_ms": char_score_retry_info.get("elapsed_ms"),
                    "char_score_retry_error": char_score_retry_info.get("error"),
                    "char_score_retry_image_path": char_score_retry_info.get("retry_image_path"),
                    "char_score_retry_image_transform": char_score_retry_info.get("retry_image_transform"),
                    "char_score_retry_image_input_size": char_score_retry_info.get("retry_image_input_size"),
                    "char_score_retry_image_crop_bbox": char_score_retry_info.get("retry_image_crop_bbox"),
                    "char_score_retry_image_crop_size": char_score_retry_info.get("retry_image_crop_size"),
                    "char_score_retry_image_size": char_score_retry_info.get("retry_image_size"),
                    "char_score_retry_groups": char_score_retry_info.get("retry_groups", []),
                    "char_score_retry_image_paths": char_score_retry_info.get("retry_image_paths", []),
                    "char_score_retry_native_atom_score": char_score_retry_info.get("native_atom_score"),
                    "vlm_content_before_char_retry_preview": _preview(
                        char_score_retry_info.get("vlm_content_before"),
                    ),
                    "char_score_retry_content_preview": _preview(
                        char_score_retry_info.get("retry_content"),
                    ),
                    "crop_path": crop_path_map.get(target.key, {}).get("final"),
                    "crop_raw_path": crop_path_map.get(target.key, {}).get("raw"),
                    "crop_final_path": crop_path_map.get(target.key, {}).get("final"),
                    "raw_bbox": preprocess_meta.get("raw_bbox"),
                    "pixel_bbox": preprocess_meta.get("pixel_bbox"),
                    "scale": preprocess_meta.get("scale"),
                    "raw_size": preprocess_meta.get("raw_size"),
                    "final_size": preprocess_meta.get("final_size"),
                    "resized": resized,
                    "padded_for_ratio": padded_for_ratio,
                    "upscaled_for_min_edge": upscaled_for_min_edge,
                    "atom_raw_scores": atom_info.get("raw_scores", []),
                    "atom_chars": atom_info.get("char_scores", []),
                    "atom_raw_texts_preview": [_preview(item, max_len=80) for item in atom_info.get("raw_texts", [])],
                    "agreement_score": agreement_info["agreement_score"],
                    "agreement_penalty": agreement_info["final_penalty"],
                    "agreement_atom_penalty": agreement_info["atom_penalty"],
                    "agreement_reason": agreement_info["reason"],
                    "atom_text_norm_preview": _preview(agreement_info["atom_norm"], max_len=80),
                    "vlm_text_norm_preview": _preview(agreement_info["vlm_norm"], max_len=80),
                    "agreement_edit_similarity": agreement_info["edit_similarity"],
                    "agreement_char_overlap_ratio": agreement_info["char_overlap_ratio"],
                    "agreement_numeric_match_ratio": agreement_info["numeric_match_ratio"],
                    "original_content_preview": _preview(target.original_content),
                    "vlm_content_preview": _preview(vlm_content),
                    "atom_content_preview": _preview(atom_content),
                    "fallback_content_preview": _preview(fallback_content),
                    "fallback_elapsed_ms": fallback_elapsed_ms,
                    "final_content_preview": _preview(final_content),
                }
            )

    for page_info in middle_json.get("pdf_info", []):
        page_idx = page_info["page_idx"]
        for block in _iter_candidate_blocks(page_info.get("discarded_blocks", [])):
            key = _block_key(page_idx, block)
            if key in final_map:
                final_content, vlm_type = final_map[key]
                _set_block_content(block, final_content, vlm_type)
    final_merge_elapsed_ms = (time.perf_counter() - final_merge_started_at) * 1000.0
    total_replace_elapsed_ms = (time.perf_counter() - replace_started_at) * 1000.0
    logger.info(
        "custom vlm layout final merge finished: total={}, elapsed_ms={:.2f}, total_replace_elapsed_ms={:.2f}",
        len(final_map),
        final_merge_elapsed_ms,
        total_replace_elapsed_ms,
    )

    page_md_overrides = {
        page_idx: str(result.text).strip()
        for page_idx, result in page_fallback_results.items()
        if result is not None and str(result.text).strip()
    }
    for page_info in middle_json.get("pdf_info", []):
        page_idx = int(page_info.get("page_idx", 0))
        if page_idx in page_md_overrides:
            continue
        if not _page_has_custom_image_text(page_info):
            continue
        custom_page_md = _build_custom_page_markdown(page_info, img_bucket_path="images").strip()
        if custom_page_md:
            page_md_overrides[page_idx] = custom_page_md

    return (
        {
            "total_targets": len(targets),
            "collected_target_count": collected_target_count,
            "seal_filtered_count": len(filtered_blocks),
            "seal_filter_elapsed_ms": seal_filter_elapsed_ms,
            "vlm_used": vlm_used,
            "fallback_used": fallback_used,
            "pipeline_original_used": pipeline_original_used,
            "text_preserved": text_preserved,
            "table_preserved": table_preserved,
            "noise_suppressed": noise_suppressed,
            "resized_count": resized_count,
            "padded_for_ratio_count": padded_for_ratio_count,
            "upscaled_for_min_edge_count": upscaled_for_min_edge_count,
            "final_confidence_avg": (final_confidence_sum / final_confidence_count) if final_confidence_count > 0 else 0.0,
            "atom_score_avg": _compute_atom_score_avg(atom_infos),
            "adjusted_atom_score_avg": _compute_atom_score_avg(atom_scores=adjusted_atom_scores),
            "page_atom_score_avg": page_atom_score_avg,
            "page_atom_score_avg_map": page_atom_score_avg_map,
            "page_low_confidence_threshold": PAGE_LOW_CONFIDENCE_THRESHOLD,
            "page_low_confidence_penalty": PAGE_LOW_CONFIDENCE_PENALTY,
            "page_low_confidence_count_map": page_low_confidence_counts,
            "agreement_penalty_max": MAX_AGREEMENT_FINAL_PENALTY,
            "agreement_penalty_enabled_block_types": sorted(AGREEMENT_TEXT_BLOCK_TYPES),
            "confidence_fusion_weights": {
                "pipeline_score_raw": 0.35,
                "atom_score": 0.45,
                "quality_score": 0.20,
            },
            "confidence_fusion_mode": "conservative_cap_by_atom",
            "fallback_model_name": fallback_runner.resolved_model_name if fallback_runner else None,
            "fallback_success": fallback_success,
            "fallback_failed": fallback_failed,
            "fallback_max_concurrency": int(fallback_max_concurrency),
            "page_fallback_enable": bool(page_fallback_enable),
            "page_atom_score_threshold": float(page_atom_score_threshold),
            "page_fallback_used": len(page_fallback_pages),
            "page_fallback_pages": sorted(page_fallback_pages),
            "fallback_batch_elapsed_ms": fallback_batch_elapsed_ms,
            "fallback_avg_elapsed_ms": (sum(fallback_elapsed_values) / len(fallback_elapsed_values)) if fallback_elapsed_values else 0.0,
            "fallback_max_elapsed_ms": max(fallback_elapsed_values) if fallback_elapsed_values else 0.0,
            "page_fallback_elapsed_ms": sum(page_fallback_elapsed_values) if page_fallback_elapsed_values else 0.0,
            "page_fallback_avg_elapsed_ms": (sum(page_fallback_elapsed_values) / len(page_fallback_elapsed_values)) if page_fallback_elapsed_values else 0.0,
            "page_fallback_max_elapsed_ms": max(page_fallback_elapsed_values) if page_fallback_elapsed_values else 0.0,
            "char_score_threshold": float(char_score_threshold),
            "char_score_retry_scale": float(char_score_retry_scale),
            "char_score_retry_model": char_score_retry_model,
            "char_score_retry_chars": _format_char_score_retry_chars(char_score_retry_char_set),
            "char_score_retry_candidates": int(char_score_retry_stats.get("candidates", 0)),
            "char_score_retry_used": int(char_score_retry_stats.get("success", 0)),
            "char_score_retry_success": int(char_score_retry_stats.get("success", 0)),
            "char_score_retry_failed": int(char_score_retry_stats.get("failed", 0)),
            "char_score_retry_elapsed_ms": float(char_score_retry_stats.get("elapsed_ms", 0.0)),
            "char_score_retry_dump_enable": bool(char_score_retry_dump_enable),
            "char_score_retry_debug_dump_dir": str(CHAR_SCORE_RETRY_DEBUG_DUMP_DIR),
            "collect_targets_elapsed_ms": collect_elapsed_ms,
            "prepare_block_images_elapsed_ms": prepare_elapsed_ms,
            "crop_dump_elapsed_ms": crop_dump_elapsed_ms,
            "batch_content_extract_elapsed_ms": vlm_extract_elapsed_ms,
            "run_atom_scores_elapsed_ms": atom_score_elapsed_ms,
            "parallel_infer_elapsed_ms": parallel_infer_elapsed_ms,
            "final_merge_elapsed_ms": final_merge_elapsed_ms,
            "replace_content_total_elapsed_ms": total_replace_elapsed_ms,
            "crop_dump_dir": crop_dump_dir,
            "save_block_crops": save_block_crops,
            "target_block_types": target_block_types,
            "target_block_type_counts": _count_target_types(targets),
            "included_types": sorted({target.block_type for target in targets}),
            "excluded_types": sorted({str(item.get("block_type", "")) for item in filtered_blocks if item.get("block_type")}),
            "skip_atom_score_block_types": sorted(SKIP_ATOM_SCORE_BLOCK_TYPES),
            "qwen_fallback_text_block_types": sorted(QWEN_FALLBACK_TEXT_BLOCK_TYPES),
            "page_block_summary": page_block_summary,
            "filtered_blocks": filtered_blocks,
            "passthrough_types": sorted({str(item.get("block_type", "")) for item in passthrough_blocks if item.get("block_type")}),
            "passthrough_blocks": passthrough_blocks,
            "text_score_threshold": text_score_threshold,
            "table_score_threshold": table_score_threshold,
            "equation_score_threshold": equation_score_threshold,
            "fallback_backend": fallback_backend,
            "enable_native_resize_preprocess": enable_native_resize_preprocess,
            "min_image_edge": int(min_image_edge),
            "max_image_edge_ratio": float(max_image_edge_ratio),
            "by_type": stats_by_type,
        },
        debug_blocks,
        page_md_overrides,
    )


def _collect_vlm_targets(
    middle_json: dict[str, Any],
) -> tuple[list[InferTarget], list[dict[str, Any]]]:
    targets: list[InferTarget] = []
    passthrough_blocks: list[dict[str, Any]] = []
    for page_info in middle_json.get("pdf_info", []):
        page_idx = page_info["page_idx"]
        for block in _iter_candidate_blocks(page_info.get("para_blocks", [])):
            target, passthrough_reason = _build_vlm_target(page_idx, block)
            if target is not None:
                targets.append(target)
            elif passthrough_reason is not None:
                passthrough_blocks.append(passthrough_reason)
        for block in _iter_candidate_blocks(page_info.get("discarded_blocks", [])):
            target, passthrough_reason = _build_vlm_target(page_idx, block)
            if target is not None:
                targets.append(target)
            elif passthrough_reason is not None:
                passthrough_blocks.append(passthrough_reason)
    return targets, passthrough_blocks


def _build_vlm_target(
    page_idx: int,
    block: dict[str, Any],
) -> tuple[InferTarget | None, dict[str, Any] | None]:
    block_type = str(block.get("type", ""))
    route = _route_block_type(block_type)
    if route["action"] != "extract":
        return None, {
            "page_idx": page_idx,
            "block_type": block_type,
            "reason": route["reason"],
            "bbox": block.get("bbox"),
        }
    vlm_type = route["vlm_type"]
    if vlm_type is None:
        return None, {
            "page_idx": page_idx,
            "block_type": block_type,
            "reason": "native_passthrough_unknown_type",
            "bbox": block.get("bbox"),
        }
    bbox = _normalize_bbox(block.get("bbox"))
    if bbox is None:
        return None, {
            "page_idx": page_idx,
            "block_type": block_type,
            "reason": "native_passthrough_invalid_bbox",
            "bbox": block.get("bbox"),
        }
    key = _block_key(page_idx, block)
    score = _extract_score(block)
    return (
        InferTarget(
            key=key,
            page_idx=page_idx,
            bbox=bbox,
            block_type=block_type,
            vlm_type=vlm_type,
            score=score,
            original_content="",
            block_ref=block,
        ),
        None,
    )


def _route_block_type(block_type: str) -> dict[str, str | None]:
    # 与 MinerU 原生 two-step 保持一致:
    # 默认跳过 list / equation_block / image_block。
    # image / image_body 也进入识别链路，避免扫描件被直接旁路成视觉块。
    if block_type in {"list", "equation_block", "image_block"}:
        return {"action": "passthrough", "vlm_type": None, "reason": "native_passthrough_container"}
    return {"action": "extract", "vlm_type": _infer_vlm_type(block_type), "reason": None}


def _infer_vlm_type(block_type: str) -> str | None:
    if block_type in {
        "text", "title", "ref_text", "list_item", "index", "discarded", "image", "image_body", "image_caption", "image_footnote",
        "table_caption", "table_footnote", "code_caption", "header", "footer", "page_number", "page_footnote", "aside_text",
        "code", "code_body", "algorithm", "phonetic", "unknown", "chart", "chart_body", "chart_caption", "chart_footnote",
    }:
        return "text"
    if block_type in {"table", "table_body"}:
        return "table"
    if block_type in {"interline_equation", "equation"}:
        return "equation"
    return None


def _extract_score(block: dict[str, Any]) -> float:
    score = block.get("score")
    if isinstance(score, (int, float)):
        return float(score)
    for line in block.get("lines", []):
        for span in line.get("spans", []):
            span_score = span.get("score")
            if isinstance(span_score, (int, float)):
                return float(span_score)
    return 1.0


def _normalize_bbox(raw_bbox: Any) -> list[float] | None:
    if raw_bbox is None:
        return None
    if isinstance(raw_bbox, np.ndarray):
        raw_bbox = raw_bbox.tolist()
    elif isinstance(raw_bbox, tuple):
        raw_bbox = list(raw_bbox)
    if not isinstance(raw_bbox, list) or len(raw_bbox) != 4:
        return None
    normalized: list[float] = []
    for value in raw_bbox:
        try:
            normalized.append(float(value))
        except (TypeError, ValueError):
            return None
    return normalized


def _run_atom_scores(
    targets: list[InferTarget],
    images: list[Image.Image],
    lang: str,
    formula_enable: bool,
    table_enable: bool,
) -> list[dict[str, Any]]:
    atom_started_at = time.perf_counter()
    results: list[dict[str, Any]] = [{"score": 1.0, "content": ""} for _ in targets]
    ocr_model_started_at = time.perf_counter()
    ocr_model = AtomModelSingleton().get_atom_model(
        atom_model_name=AtomicModel.OCR,
        det_db_box_thresh=0.3,
        lang=lang,
    )
    ocr_model_elapsed_ms = (time.perf_counter() - ocr_model_started_at) * 1000.0
    logger.info(
        "custom vlm layout atom init ocr model finished: lang={}, elapsed_ms={:.2f}",
        lang,
        ocr_model_elapsed_ms,
    )
    _log_atom_ocr_model_info(ocr_model, request_lang=lang)
    mfr_model_elapsed_ms = 0.0
    if formula_enable:
        mfr_model_started_at = time.perf_counter()
        mfr_model = _get_mfr_model()
        mfr_model_elapsed_ms = (time.perf_counter() - mfr_model_started_at) * 1000.0
        logger.info(
            "custom vlm layout atom init mfr model finished: enabled={}, elapsed_ms={:.2f}",
            formula_enable,
            mfr_model_elapsed_ms,
        )
    else:
        mfr_model = None

    text_indices = [
        index for index, target in enumerate(targets)
        if target.vlm_type == "text" and target.block_type not in SKIP_ATOM_SCORE_BLOCK_TYPES
    ]
    text_elapsed_ms = 0.0
    if text_indices:
        text_started_at = time.perf_counter()
        text_images = [images[index] for index in text_indices]
        text_outputs = _infer_text_scores_batch(ocr_model, text_images)
        for target_index, output in zip(text_indices, text_outputs):
            results[target_index] = output
        text_elapsed_ms = (time.perf_counter() - text_started_at) * 1000.0
    logger.info(
        "custom vlm layout atom text scoring finished: total={}, elapsed_ms={:.2f}",
        len(text_indices),
        text_elapsed_ms,
    )

    table_indices = [index for index, target in enumerate(targets) if target.vlm_type == "table"]
    table_elapsed_ms = 0.0
    if table_indices:
        table_started_at = time.perf_counter()
        table_images = [images[index] for index in table_indices]
        table_outputs = _infer_table_scores_batch(ocr_model, table_images, table_enable=table_enable)
        for target_index, output in zip(table_indices, table_outputs):
            results[target_index] = output
        table_elapsed_ms = (time.perf_counter() - table_started_at) * 1000.0
    logger.info(
        "custom vlm layout atom table scoring finished: total={}, table_enable={}, elapsed_ms={:.2f}",
        len(table_indices),
        table_enable,
        table_elapsed_ms,
    )

    equation_indices = [index for index, target in enumerate(targets) if target.vlm_type == "equation"]
    equation_elapsed_ms = 0.0
    equation_started_at = time.perf_counter()
    for target_index in equation_indices:
        score, content = _infer_equation_score(mfr_model, ocr_model, images[target_index])
        results[target_index] = {
            "score": score,
            "content": content,
            "raw_scores": [score] if score > 0 else [],
            "raw_texts": [content] if content else [],
        }
    if equation_indices:
        equation_elapsed_ms = (time.perf_counter() - equation_started_at) * 1000.0
    logger.info(
        "custom vlm layout atom equation scoring finished: total={}, formula_enable={}, elapsed_ms={:.2f}",
        len(equation_indices),
        formula_enable,
        equation_elapsed_ms,
    )

    atom_total_elapsed_ms = (time.perf_counter() - atom_started_at) * 1000.0
    logger.info(
        "custom vlm layout atom scoring total finished: total={}, ocr_model_elapsed_ms={:.2f}, mfr_model_elapsed_ms={:.2f}, text_elapsed_ms={:.2f}, table_elapsed_ms={:.2f}, equation_elapsed_ms={:.2f}, total_elapsed_ms={:.2f}",
        len(targets),
        ocr_model_elapsed_ms,
        mfr_model_elapsed_ms,
        text_elapsed_ms,
        table_elapsed_ms,
        equation_elapsed_ms,
        atom_total_elapsed_ms,
    )

    return results


_RETURN_CHAR_INFO_UNSUPPORTED_LOGGED = False


def _ocr_text_det_rec_with_optional_char_info(ocr_model, np_image: np.ndarray) -> Any:
    global _RETURN_CHAR_INFO_UNSUPPORTED_LOGGED
    try:
        return ocr_model.ocr(
            np_image,
            det=True,
            rec=True,
            return_char_info=True,
        )[0]
    except TypeError as exc:
        if "return_char_info" not in str(exc):
            raise
        if not _RETURN_CHAR_INFO_UNSUPPORTED_LOGGED:
            logger.warning(
                "current OCR atom model does not support return_char_info, "
                "fallback to legacy text score output without char_scores"
            )
            _RETURN_CHAR_INFO_UNSUPPORTED_LOGGED = True
        return ocr_model.ocr(np_image, det=True, rec=True)[0]


def _infer_text_score(ocr_model, image: Image.Image) -> tuple[float, str]:
    np_image = _pil_to_np_rgb(image)
    try:
        det_rec_res = _ocr_text_det_rec_with_optional_char_info(ocr_model, np_image)
    except Exception as exc:
        logger.warning("text atom infer failed: {}", exc)
        return 0.0, ""
    if not det_rec_res:
        return 0.0, ""
    pairs = _extract_det_rec_text_score_pairs(det_rec_res)
    if not pairs:
        return 0.0, ""
    texts = [text for text, _score, _char_info in pairs if text]
    scores = [score for _text, score, _char_info in pairs if score is not None]
    if not scores:
        return 0.0, ""
    return sum(scores) / len(scores), "\n".join(texts).strip()


def _infer_text_scores_batch(ocr_model, images: list[Image.Image]) -> list[dict[str, Any]]:
    if not images:
        return []
    results: list[dict[str, Any]] = []
    for image in images:
        np_image = _pil_to_np_rgb(image)
        try:
            det_rec_res = _ocr_text_det_rec_with_optional_char_info(ocr_model, np_image)
        except Exception as exc:
            logger.warning("text atom batch infer failed, fallback to empty: {}", exc)
            results.append({"score": 0.0, "content": "", "raw_scores": [], "raw_texts": [], "char_scores": []})
            continue

        if not det_rec_res:
            results.append({"score": 0.0, "content": "", "raw_scores": [], "raw_texts": [], "char_scores": []})
            continue
        pairs = _extract_det_rec_text_score_pairs(det_rec_res)
        texts = [text for text, _score, _char_info in pairs if text]
        raw_texts = list(texts)
        raw_scores = [score for _text, score, _char_info in pairs if score is not None]
        char_scores = [char_info for _text, _score, char_info in pairs if char_info]
        scores = list(raw_scores)
        if not scores:
            results.append({
                "score": 0.0,
                "content": "",
                "raw_scores": raw_scores,
                "raw_texts": raw_texts,
                "char_scores": char_scores,
            })
        else:
            results.append(
                {
                    "score": sum(scores) / len(scores),
                    "content": "\n".join(texts).strip(),
                    "raw_scores": raw_scores,
                    "raw_texts": raw_texts,
                    "char_scores": char_scores,
                }
            )
    return results


def _extract_det_rec_text_score_pairs(det_rec_res: Any) -> list[tuple[str, float | None, dict[str, Any] | None]]:
    pairs: list[tuple[str, float | None, dict[str, Any] | None]] = []
    if not isinstance(det_rec_res, list):
        return pairs
    for item in det_rec_res:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        dt_box = item[0]
        rec_result = item[1]
        text, score, char_info = _record_to_text_score_char_info(rec_result)
        if text is None:
            continue
        pairs.append((text, score, _normalize_atom_char_scores(text, score, char_info, dt_box)))
    return pairs


def _record_to_text_score_char_info(record: Any) -> tuple[str | None, float | None, Any]:
    if record is None:
        return None, None, None
    if isinstance(record, dict):
        text = record.get("text") or record.get("content")
        score = _coerce_float(record.get("score"))
        char_info = record.get("char_info")
        return (str(text), score, char_info) if text is not None else (None, None, None)
    if isinstance(record, (list, tuple)) and len(record) >= 2:
        text = record[0]
        score = _coerce_float(record[1])
        return (str(text), score, None) if text is not None else (None, None, None)
    return None, None, None


def _normalize_atom_char_scores(
    text: str,
    score: float | None,
    char_info: Any,
    dt_box: Any,
) -> dict[str, Any] | None:
    if not isinstance(char_info, dict):
        return None

    raw_chars = char_info.get("chars") or []
    chars: list[dict[str, Any]] = []
    for raw_char in raw_chars:
        if not isinstance(raw_char, dict):
            continue

        char_item: dict[str, Any] = {
            "index": raw_char.get("index"),
            "char": raw_char.get("char"),
            "score": _coerce_float(raw_char.get("score")),
            "timestep": raw_char.get("timestep"),
        }
        if raw_char.get("bbox") is not None:
            char_item["bbox"] = raw_char.get("bbox")
        if raw_char.get("polygon") is not None:
            char_item["polygon"] = raw_char.get("polygon")
        chars.append(char_item)

    return {
        "text": str(char_info.get("text") or text or ""),
        "score": _coerce_float(char_info.get("score")) or score,
        "bbox": dt_box,
        "chars": chars,
        "timesteps": char_info.get("timesteps") or [],
        "total_steps": char_info.get("total_steps"),
        "effective_col_num": char_info.get("effective_col_num"),
    }


def _infer_table_scores_batch(ocr_model, images: list[Image.Image], table_enable: bool) -> list[dict[str, Any]]:
    if not images:
        return []
    if not table_enable:
        return [{"score": 0.0, "content": "", "raw_scores": [], "raw_texts": []} for _ in images]
    try:
        return _infer_table_scores_with_native_pipeline(images=images, ocr_model=ocr_model)
    except Exception as exc:
        logger.warning("native table atom infer failed, fallback to text ocr scoring: {}", exc)
        return _infer_text_scores_batch(ocr_model, images)


def _infer_table_scores_with_native_pipeline(
    images: list[Image.Image],
    ocr_model,
) -> list[dict[str, Any]]:
    atom_model_manager = AtomModelSingleton()
    table_cls_model = atom_model_manager.get_atom_model(atom_model_name=AtomicModel.TableCls)
    wireless_table_model = atom_model_manager.get_atom_model(atom_model_name=AtomicModel.WirelessTable)

    table_items: list[dict[str, Any]] = []
    for image in images:
        rgb_image = image.convert("RGB")
        np_rgb = np.asarray(rgb_image)
        bgr_image = cv2.cvtColor(np_rgb, cv2.COLOR_RGB2BGR)
        ocr_res = ocr_model.ocr(bgr_image)[0]
        normalized_ocr = _normalize_table_ocr_result(ocr_res)
        table_items.append(
            {
                "table_img": np_rgb,
                "wired_table_img": rgb_image,
                "ocr_result": normalized_ocr,
                "table_res": {},
            }
        )

    table_cls_model.batch_predict(table_items, batch_size=min(16, max(1, len(table_items))))
    wireless_table_model.batch_predict(table_items)

    for item in table_items:
        cls_label = item["table_res"].get("cls_label")
        cls_score = float(item["table_res"].get("cls_score", 0.0) or 0.0)
        if (
            cls_label == AtomicModel.WiredTable
            or (cls_label == AtomicModel.WirelessTable and cls_score < 0.9)
        ) and item.get("ocr_result"):
            wired_table_model = atom_model_manager.get_atom_model(
                atom_model_name=AtomicModel.WiredTable,
            )
            item["table_res"]["html"] = wired_table_model.predict(
                item["wired_table_img"],
                item["ocr_result"],
                item["table_res"].get("html", None),
            )

        html_code = str(item["table_res"].get("html", "") or "")
        if "<table>" in html_code and "</table>" in html_code:
            start_index = html_code.find("<table>")
            end_index = html_code.rfind("</table>") + len("</table>")
            item["table_res"]["html"] = html_code[start_index:end_index]

    results: list[dict[str, Any]] = []
    for item in table_items:
        html_code = str(item["table_res"].get("html", "") or "").strip()
        cls_score = float(item["table_res"].get("cls_score", 0.0) or 0.0)
        score = _compute_native_table_score(
            html_code=html_code,
            cls_score=cls_score,
            ocr_result=item.get("ocr_result") or [],
        )
        raw_texts = [
            record[1]
            for record in item.get("ocr_result") or []
            if isinstance(record, list) and len(record) >= 2
        ]
        results.append(
            {
                "score": score,
                "content": html_code,
                "raw_scores": [cls_score] if cls_score > 0 else [],
                "raw_texts": raw_texts,
            }
        )
    return results


def _normalize_table_ocr_result(ocr_res: Any) -> list[list[Any]]:
    normalized: list[list[Any]] = []
    for item in _to_iterable_records(ocr_res):
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        dt_box = item[0]
        rec_info = item[1]
        if not isinstance(rec_info, (list, tuple)) or len(rec_info) < 2:
            continue
        text = html.escape(str(rec_info[0] or ""))
        score = _coerce_float(rec_info[1])
        if not text:
            continue
        normalized.append([dt_box, text, float(score or 0.0)])
    return normalized


def _compute_native_table_score(
    html_code: str,
    cls_score: float,
    ocr_result: list[list[Any]],
) -> float:
    if not html_code:
        return 0.0
    html_lower = html_code.lower()
    td_count = html_lower.count("<td") + html_lower.count("<th")
    tr_count = html_lower.count("<tr")
    ocr_count = len(ocr_result)

    structure_score = 0.0
    if "<table" in html_lower and "</table>" in html_lower:
        structure_score += 0.45
    if tr_count > 0:
        structure_score += 0.2
    if td_count > 0:
        structure_score += 0.2
    if ocr_count > 0 and td_count > 0:
        structure_score += min(0.15, 0.03 * min(ocr_count, td_count))

    blended = 0.35 * max(0.0, min(1.0, cls_score)) + 0.65 * min(1.0, structure_score)
    return max(0.0, min(1.0, blended))


def _infer_equation_score(mfr_model, ocr_model, image: Image.Image) -> tuple[float, str]:
    np_image = _pil_to_np_rgb(image)
    if mfr_model is not None:
        try:
            if MFR_MODEL == "pp_formulanet_plus_m" and hasattr(mfr_model, "predict"):
                formulas = mfr_model.predict([np_image], batch_size=1)
                if formulas:
                    latex = str(formulas[0]).strip()
                    if latex:
                        return 0.9, latex
        except Exception as exc:
            logger.warning("equation atom infer with mfr failed: {}", exc)
    return _infer_text_score(ocr_model, image)


def _get_mfr_model():
    mfr_model_path = ModelPath.unimernet_small if MFR_MODEL == "unimernet_small" else ModelPath.pp_formulanet_plus_m
    mfr_weight_dir = str(os.path.join(auto_download_and_get_model_root_path(mfr_model_path), mfr_model_path))
    return AtomModelSingleton().get_atom_model(
        atom_model_name=AtomicModel.MFR,
        mfr_weight_dir=mfr_weight_dir,
        device=os.getenv("MINERU_DEVICE_MODE", "cpu"),
    )


def _pil_to_np_rgb(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"))


def _get_score_threshold(vlm_type: str, text_threshold: float, table_threshold: float, equation_threshold: float) -> float:
    if vlm_type == "table":
        return table_threshold
    if vlm_type == "equation":
        return equation_threshold
    return text_threshold


def _prepare_crop_dump_dir(crop_dump_dir: str | None) -> str:
    base_dir = crop_dump_dir or os.path.join(".", "output", "custom_vlm_layout_crops")
    run_dir = os.path.join(base_dir, uuid4().hex)
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    logger.info("custom vlm layout crop dump dir: {}", run_dir)
    return run_dir


def _save_block_crops(
    file_name: str,
    targets: list[InferTarget],
    raw_images: list[Image.Image],
    final_images: list[Image.Image],
    metas: list[dict[str, Any]],
    crop_dump_dir: str,
) -> dict[str, dict[str, str]]:
    safe_name = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in file_name) or "unnamed"
    doc_dir = Path(crop_dump_dir) / safe_name
    doc_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = doc_dir / "manifest.json"
    manifest_items: list[dict[str, Any]] = []
    crop_path_map: dict[str, dict[str, str]] = {}
    for index, (target, raw_image, final_image, meta) in enumerate(zip(targets, raw_images, final_images, metas)):
        x0, y0, x1, y1 = [int(round(v)) if isinstance(v, (int, float)) else 0 for v in target.bbox]
        file_stem = f"block_{index:04d}_p{target.page_idx}_{target.vlm_type}_{x0}_{y0}_{x1}_{y1}"
        raw_path = doc_dir / f"{file_stem}_raw.png"
        final_path = doc_dir / f"{file_stem}_final.png"
        raw_image.save(raw_path)
        final_image.save(final_path)
        crop_path_map[target.key] = {"raw": str(raw_path), "final": str(final_path)}
        manifest_items.append(
            {
                "index": index,
                "raw_path": str(raw_path),
                "final_path": str(final_path),
                "page_idx": target.page_idx,
                "block_key": target.key,
                "block_type": target.block_type,
                "vlm_type": target.vlm_type,
                "raw_bbox": meta.get("raw_bbox"),
                "pixel_bbox": meta.get("pixel_bbox"),
                "scale": meta.get("scale"),
                "raw_size": meta.get("raw_size"),
                "final_size": meta.get("final_size"),
                "resized": bool(meta.get("resized", False)),
                "padded_for_ratio": bool(meta.get("padded_for_ratio", False)),
                "upscaled_for_min_edge": bool(meta.get("upscaled_for_min_edge", False)),
            }
        )
    manifest_path.write_text(json.dumps(manifest_items, ensure_ascii=False, indent=2), encoding="utf-8")
    return crop_path_map


def _prepare_block_image(
    image_dict: dict[str, Any],
    bbox: list[float] | list[int],
    vlm_type: str,
    min_image_edge: int,
    max_image_edge_ratio: float,
    enable_native_resize_preprocess: bool,
) -> dict[str, Any]:
    image = image_dict["img_pil"]
    scale = float(image_dict.get("scale", 1.0))
    raw_bbox = [float(v) for v in bbox]
    x0, y0, x1, y1 = _to_pixel_bbox(
        bbox=bbox,
        page_w=image.width,
        page_h=image.height,
        scale=scale,
    )
    if x1 <= x0 or y1 <= y0:
        pixel_bbox = [0, 0, image.width, image.height]
    else:
        pixel_bbox = [x0, y0, x1, y1]

    raw_image = _crop_block(image_dict=image_dict, bbox=bbox, vlm_type=vlm_type)
    final_image = raw_image
    resize_meta = {
        "resized": False,
        "padded_for_ratio": False,
        "upscaled_for_min_edge": False,
    }
    if enable_native_resize_preprocess:
        final_image, resize_meta = _resize_by_need(raw_image, min_image_edge=min_image_edge, max_image_edge_ratio=max_image_edge_ratio)

    return {
        "raw_image": raw_image,
        "final_image": final_image,
        "meta": {
            "raw_bbox": raw_bbox,
            "pixel_bbox": pixel_bbox,
            "scale": scale,
            "raw_size": [raw_image.width, raw_image.height],
            "final_size": [final_image.width, final_image.height],
            **resize_meta,
        },
    }


def _resize_by_need(
    image: Image.Image,
    min_image_edge: int,
    max_image_edge_ratio: float,
) -> tuple[Image.Image, dict[str, bool]]:
    output = image
    padded_for_ratio = False
    upscaled_for_min_edge = False

    safe_min_edge = max(1, int(min_image_edge))
    safe_ratio = max(1.0, float(max_image_edge_ratio))
    short_edge = max(1, min(output.size))
    edge_ratio = max(output.size) / short_edge
    if edge_ratio > safe_ratio:
        width, height = output.size
        if width > height:
            new_w, new_h = width, int(math.ceil(width / safe_ratio))
        else:
            new_w, new_h = int(math.ceil(height / safe_ratio)), height
        padded = Image.new(output.mode, (new_w, new_h), (255, 255, 255))
        padded.paste(output, (int((new_w - width) / 2), int((new_h - height) / 2)))
        output = padded
        padded_for_ratio = True

    if min(output.size) < safe_min_edge:
        scale = safe_min_edge / max(1, min(output.size))
        new_w = int(math.ceil(output.width * scale))
        new_h = int(math.ceil(output.height * scale))
        output = output.resize((new_w, new_h), Image.Resampling.BICUBIC)
        upscaled_for_min_edge = True

    return output, {
        "resized": padded_for_ratio or upscaled_for_min_edge,
        "padded_for_ratio": padded_for_ratio,
        "upscaled_for_min_edge": upscaled_for_min_edge,
    }


def _retry_low_char_score_text_blocks(
    targets: list[InferTarget],
    vlm_contents: list[str | None],
    vlm_images: list[Image.Image],
    predictor,
    atom_infos: list[dict[str, Any]],
    lang: str,
    char_score_threshold: float,
    char_score_retry_scale: float,
    char_score_retry_model: str,
    char_score_retry_char_set: set[str],
    char_score_retry_dump_enable: bool,
    fallback_runner: OpenAIFallbackRunner | None,
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    started_at = time.perf_counter()
    retry_infos: dict[int, dict[str, Any]] = {}
    candidate_indices: list[int] = []
    if char_score_threshold <= 0.0:
        return retry_infos, {
            "candidates": 0,
            "success": 0,
            "failed": 0,
            "elapsed_ms": 0.0,
        }

    for index, (target, atom_info) in enumerate(zip(targets, atom_infos)):
        if target.vlm_type != "text":
            continue
        low_char_info = _extract_low_char_score_info(
            atom_info=atom_info,
            threshold=char_score_threshold,
            retry_chars=char_score_retry_char_set,
        )
        if low_char_info is None:
            continue
        if not low_char_info.get("triggered", False):
            retry_infos[index] = {
                **low_char_info,
                "retry_model": char_score_retry_model,
                "retry_scale": float(char_score_retry_scale),
                "retry_chars": _format_char_score_retry_chars(char_score_retry_char_set),
                "success": False,
                "retry_content": "",
                "elapsed_ms": None,
                "error": "low_chars_not_matched_retry_chars",
                "vlm_content_before": str(vlm_contents[index] or ""),
            }
            continue
        retry_infos[index] = {
            **low_char_info,
            "retry_model": char_score_retry_model,
            "retry_scale": float(char_score_retry_scale),
            "retry_chars": _format_char_score_retry_chars(char_score_retry_char_set),
            "success": False,
            "retry_content": "",
            "elapsed_ms": None,
            "error": None,
            "vlm_content_before": str(vlm_contents[index] or ""),
        }
        candidate_indices.append(index)

    if not candidate_indices:
        return retry_infos, {
            "candidates": 0,
            "success": 0,
            "failed": 0,
            "elapsed_ms": (time.perf_counter() - started_at) * 1000.0,
        }

    success_count = 0
    try:
        infer_started_at = time.perf_counter()
        if char_score_retry_model == DEFAULT_CHAR_SCORE_RETRY_MODEL:
            retry_items = _build_line_char_score_retry_items(
                targets=targets,
                candidate_indices=candidate_indices,
                images=vlm_images,
                atom_infos=atom_infos,
                retry_infos=retry_infos,
                scale=char_score_retry_scale,
                dump_enable=char_score_retry_dump_enable,
            )
            if not retry_items:
                for target_index in candidate_indices:
                    retry_infos[target_index]["error"] = "no_inner_vlm_line_retry_item"
                infer_elapsed_ms = (time.perf_counter() - infer_started_at) * 1000.0
            else:
                retry_contents = predictor.batch_content_extract(
                    images=[item["image"] for item in retry_items],
                    types=[targets[int(item["target_index"])].vlm_type for item in retry_items],
                )
                infer_elapsed_ms = (time.perf_counter() - infer_started_at) * 1000.0
                success_count += _merge_line_retry_contents_into_blocks(
                    retry_items=retry_items,
                    retry_contents=retry_contents,
                    retry_infos=retry_infos,
                    vlm_contents=vlm_contents,
                    atom_infos=atom_infos,
                    avg_elapsed_ms=infer_elapsed_ms / max(1, len(retry_items)),
                    empty_result_error="empty_inner_vlm_result",
                )
        elif char_score_retry_model == CHAR_SCORE_RETRY_NATIVE_MODEL:
            native_retry_items = _build_line_char_score_retry_items(
                targets=targets,
                candidate_indices=candidate_indices,
                images=vlm_images,
                atom_infos=atom_infos,
                retry_infos=retry_infos,
                scale=char_score_retry_scale,
                dump_enable=char_score_retry_dump_enable,
            )
            if not native_retry_items:
                for target_index in candidate_indices:
                    retry_infos[target_index]["error"] = "no_native_line_retry_item"
                infer_elapsed_ms = (time.perf_counter() - infer_started_at) * 1000.0
            else:
                ocr_model = AtomModelSingleton().get_atom_model(
                    atom_model_name=AtomicModel.OCR,
                    det_db_box_thresh=0.3,
                    lang=lang,
                )
                retry_outputs = _infer_text_scores_batch(
                    ocr_model,
                    [item["image"] for item in native_retry_items],
                )
                infer_elapsed_ms = (time.perf_counter() - infer_started_at) * 1000.0
                avg_elapsed_ms = infer_elapsed_ms / max(1, len(native_retry_items))
                accepted_by_target: dict[int, int] = {}
                for pos, retry_item in enumerate(native_retry_items):
                    retry_output = retry_outputs[pos] if pos < len(retry_outputs) else {}
                    target_index = int(retry_item["target_index"])
                    group_index = int(retry_item["group_index"])
                    retry_info = retry_infos[target_index]
                    retry_info["elapsed_ms"] = avg_elapsed_ms
                    content = str(retry_output.get("content", "") if isinstance(retry_output, dict) else "").strip()
                    group_retry_info = retry_item["retry_info"]
                    group_retry_info["elapsed_ms"] = avg_elapsed_ms
                    group_retry_info["retry_content"] = content
                    if not content or not isinstance(retry_output, dict):
                        group_retry_info["error"] = "empty_native_atom_result"
                        continue

                    original_group = retry_item["group"]
                    accept_info = _evaluate_native_char_score_retry_output(
                        original_group=original_group,
                        retry_output=retry_output,
                        low_chars=retry_item["low_chars"],
                    )
                    group_retry_info.update(accept_info)
                    if not accept_info.get("accepted"):
                        group_retry_info["error"] = accept_info.get("reason") or "native_line_retry_rejected"
                        continue

                    updated_group = _build_native_retry_char_score_group(
                        original_group=original_group,
                        retry_output=retry_output,
                    )
                    if _replace_atom_char_score_group(atom_infos[target_index], group_index, updated_group):
                        accepted_by_target[target_index] = accepted_by_target.get(target_index, 0) + 1
                        group_retry_info["success"] = True
                        group_retry_info["native_atom_score"] = _coerce_float(retry_output.get("score"))
                    else:
                        group_retry_info["error"] = "native_line_group_replace_failed"

                for target_index, accepted_count in accepted_by_target.items():
                    _rebuild_text_atom_info_from_char_scores(atom_infos[target_index])
                    retry_info = retry_infos[target_index]
                    updated_content = str(atom_infos[target_index].get("content", "") or "").strip()
                    if updated_content:
                        vlm_contents[target_index] = updated_content
                        retry_info["retry_content"] = updated_content
                    retry_info["success"] = accepted_count > 0
                    retry_info["accepted_retry_group_count"] = accepted_count
                    success_count += 1
                for target_index in candidate_indices:
                    retry_info = retry_infos[target_index]
                    if not retry_info.get("success") and not retry_info.get("error"):
                        retry_info["error"] = "native_line_retry_not_accepted"
        else:
            retry_items = _build_line_char_score_retry_items(
                targets=targets,
                candidate_indices=candidate_indices,
                images=vlm_images,
                atom_infos=atom_infos,
                retry_infos=retry_infos,
                scale=char_score_retry_scale,
                dump_enable=char_score_retry_dump_enable,
            )
            if not retry_items:
                for target_index in candidate_indices:
                    retry_infos[target_index]["error"] = "no_fallback_line_retry_item"
                infer_elapsed_ms = (time.perf_counter() - infer_started_at) * 1000.0
            elif fallback_runner is None:
                for target_index in candidate_indices:
                    retry_infos[target_index]["error"] = "fallback_runner_unavailable"
                infer_elapsed_ms = (time.perf_counter() - infer_started_at) * 1000.0
            else:
                retry_results = fallback_runner.batch_extract(
                    images=[item["image"] for item in retry_items],
                    block_types=[targets[int(item["target_index"])].block_type for item in retry_items],
                    lang=lang,
                    custom_prompt=OCR_PROMPT,
                )
                infer_elapsed_ms = (time.perf_counter() - infer_started_at) * 1000.0
                avg_elapsed_ms = infer_elapsed_ms / max(1, len(retry_items))
                retry_contents: list[str | None] = []
                for pos, retry_result in enumerate(retry_results):
                    retry_contents.append((retry_result.text or "").strip() if retry_result is not None else "")
                    if pos < len(retry_items) and retry_result is not None and retry_result.elapsed_ms is not None:
                        retry_items[pos]["retry_info"]["elapsed_ms"] = float(retry_result.elapsed_ms)
                success_count += _merge_line_retry_contents_into_blocks(
                    retry_items=retry_items,
                    retry_contents=retry_contents,
                    retry_infos=retry_infos,
                    vlm_contents=vlm_contents,
                    atom_infos=atom_infos,
                    avg_elapsed_ms=avg_elapsed_ms,
                    empty_result_error="empty_fallback_model_result",
                )
    except Exception as exc:  # noqa: BLE001
        infer_elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        logger.warning(
            "custom vlm layout char score retry failed: model={}, total={}, error={}",
            char_score_retry_model,
            len(candidate_indices),
            exc,
        )
        for target_index in candidate_indices:
            retry_infos[target_index]["error"] = str(exc)

    total_elapsed_ms = (time.perf_counter() - started_at) * 1000.0
    failed_count = len(candidate_indices) - success_count
    if not char_score_retry_dump_enable:
        for retry_info in retry_infos.values():
            retry_info["retry_image_path"] = None
    logger.info(
        "custom vlm layout char score retry finished: model={}, candidates={}, success={}, failed={}, infer_elapsed_ms={:.2f}, total_elapsed_ms={:.2f}",
        char_score_retry_model,
        len(candidate_indices),
        success_count,
        failed_count,
        infer_elapsed_ms,
        total_elapsed_ms,
    )
    return retry_infos, {
        "candidates": len(candidate_indices),
        "success": success_count,
        "failed": failed_count,
        "elapsed_ms": total_elapsed_ms,
    }


def _extract_low_char_score_info(
    atom_info: dict[str, Any],
    threshold: float,
    retry_chars: set[str],
) -> dict[str, Any] | None:
    char_score_groups = atom_info.get("char_scores") or []
    if not isinstance(char_score_groups, list):
        return None

    min_char_score: float | None = None
    low_char_count = 0
    retry_low_chars: list[dict[str, Any]] = []
    low_chars: list[dict[str, Any]] = []
    ignored_low_char_count = 0
    ignored_low_chars: list[dict[str, Any]] = []
    skipped_by_retry_chars_count = 0
    skipped_by_retry_chars: list[dict[str, Any]] = []
    for group_index, char_score_group in enumerate(char_score_groups):
        if not isinstance(char_score_group, dict):
            continue
        text = str(char_score_group.get("text") or "")
        raw_chars = char_score_group.get("chars") or []
        if not isinstance(raw_chars, list):
            continue
        for raw_char in raw_chars:
            if not isinstance(raw_char, dict):
                continue
            score = _coerce_float(raw_char.get("score"))
            if score is None or not math.isfinite(score):
                continue
            min_char_score = score if min_char_score is None else min(min_char_score, score)
            if score >= threshold:
                continue
            char_value = str(raw_char.get("char") or "")
            low_char_item = {
                "group_index": group_index,
                "text": text,
                "index": raw_char.get("index"),
                "char": raw_char.get("char"),
                "score": score,
                "timestep": raw_char.get("timestep"),
            }
            if _should_ignore_low_char_score(char_value):
                ignored_low_char_count += 1
                if len(ignored_low_chars) < MAX_LOW_CHAR_DEBUG_ITEMS:
                    ignored_low_chars.append(low_char_item)
                continue
            if not _matches_char_score_retry_chars(char_value, retry_chars):
                skipped_by_retry_chars_count += 1
                if len(skipped_by_retry_chars) < MAX_LOW_CHAR_DEBUG_ITEMS:
                    skipped_by_retry_chars.append(low_char_item)
                continue
            low_char_count += 1
            retry_low_chars.append(low_char_item)
            if len(low_chars) < MAX_LOW_CHAR_DEBUG_ITEMS:
                low_chars.append(low_char_item)

    if min_char_score is None or low_char_count <= 0:
        if ignored_low_char_count <= 0 and skipped_by_retry_chars_count <= 0:
            return None
        return {
            "triggered": False,
            "min_char_score": min_char_score,
            "low_char_count": 0,
            "_retry_low_chars": [],
            "low_chars": [],
            "ignored_low_char_count": ignored_low_char_count,
            "ignored_low_chars": ignored_low_chars,
            "skipped_by_retry_chars_count": skipped_by_retry_chars_count,
            "skipped_by_retry_chars": skipped_by_retry_chars,
        }
    return {
        "triggered": True,
        "min_char_score": min_char_score,
        "low_char_count": low_char_count,
        "_retry_low_chars": retry_low_chars,
        "low_chars": low_chars,
        "ignored_low_char_count": ignored_low_char_count,
        "ignored_low_chars": ignored_low_chars,
        "skipped_by_retry_chars_count": skipped_by_retry_chars_count,
        "skipped_by_retry_chars": skipped_by_retry_chars,
    }


def _should_ignore_low_char_score(char_value: str) -> bool:
    if not char_value:
        return True
    for char in char_value:
        if char.isspace():
            continue
        if unicodedata.category(char).startswith(("P", "S", "Z")):
            continue
        if char in IGNORED_LOW_CHAR_SCORE_CHARS:
            continue
        return False
    return True


def _build_line_char_score_retry_items(
    targets: list[InferTarget],
    candidate_indices: list[int],
    images: list[Image.Image],
    atom_infos: list[dict[str, Any]],
    retry_infos: dict[int, dict[str, Any]],
    scale: float,
    dump_enable: bool,
) -> list[dict[str, Any]]:
    retry_items: list[dict[str, Any]] = []
    for target_index in candidate_indices:
        if target_index >= len(images) or target_index >= len(atom_infos):
            continue
        retry_info = retry_infos[target_index]
        group_items = _collect_low_char_score_group_items(
            atom_info=atom_infos[target_index],
            low_chars=retry_info.get("_retry_low_chars") or retry_info.get("low_chars", []),
        )
        retry_groups: list[dict[str, Any]] = []
        retry_info["retry_groups"] = retry_groups
        retry_info["retry_group_count"] = len(group_items)
        retry_info["retry_image_transform"] = "crop_low_char_text_line_then_scale"

        for group_item in group_items:
            group_index = int(group_item["group_index"])
            retry_image, retry_image_meta = _build_char_score_retry_image_for_group(
                image=images[target_index],
                atom_info=atom_infos[target_index],
                group_index=group_index,
                scale=scale,
            )
            if retry_image is None:
                retry_groups.append({
                    "group_index": group_index,
                    "success": False,
                    "error": "invalid_native_line_bbox",
                })
                continue

            group_retry_info = {
                "group_index": group_index,
                "source_text": group_item.get("text", ""),
                "low_chars": group_item.get("low_chars", []),
                "success": False,
                "retry_content": "",
                "elapsed_ms": None,
                "error": None,
                **retry_image_meta,
            }
            retry_groups.append(group_retry_info)
            retry_items.append({
                "target_index": target_index,
                "group_index": group_index,
                "group": group_item["group"],
                "low_chars": group_item.get("low_chars", []),
                "image": retry_image,
                "retry_info": group_retry_info,
            })

        retry_info["retry_image_count"] = len([item for item in retry_groups if not item.get("error")])

    if dump_enable:
        _dump_native_char_score_retry_images(
            targets=targets,
            retry_items=retry_items,
            retry_scale=scale,
        )
        for target_index in candidate_indices:
            retry_info = retry_infos[target_index]
            retry_image_paths = [
                group_info.get("retry_image_path")
                for group_info in retry_info.get("retry_groups", [])
                if isinstance(group_info, dict) and group_info.get("retry_image_path")
            ]
            retry_info["retry_image_paths"] = retry_image_paths
            retry_info["retry_image_path"] = retry_image_paths[0] if retry_image_paths else None

    return retry_items


def _merge_line_retry_contents_into_blocks(
    retry_items: list[dict[str, Any]],
    retry_contents: list[Any],
    retry_infos: dict[int, dict[str, Any]],
    vlm_contents: list[str | None],
    atom_infos: list[dict[str, Any]],
    avg_elapsed_ms: float,
    empty_result_error: str,
) -> int:
    accepted_by_target: dict[int, int] = {}
    for pos, retry_item in enumerate(retry_items):
        target_index = int(retry_item["target_index"])
        retry_info = retry_infos[target_index]
        group_retry_info = retry_item["retry_info"]
        if group_retry_info.get("elapsed_ms") is None:
            group_retry_info["elapsed_ms"] = avg_elapsed_ms
        retry_info["elapsed_ms"] = group_retry_info["elapsed_ms"]

        retry_content = retry_contents[pos] if pos < len(retry_contents) else None
        line_content = str(retry_content or "").strip()
        group_retry_info["retry_content"] = line_content
        if not line_content:
            group_retry_info["error"] = empty_result_error
            continue

        merge_info = _merge_retry_line_content_into_block(
            block_content=str(vlm_contents[target_index] or ""),
            source_line_text=str(retry_item["group"].get("text") or ""),
            retry_line_text=line_content,
            atom_info=atom_infos[target_index],
        )
        group_retry_info.update({
            key: value
            for key, value in merge_info.items()
            if key != "merged_content"
        })
        if not merge_info.get("accepted"):
            group_retry_info["error"] = merge_info.get("reason") or "line_retry_merge_rejected"
            continue

        vlm_contents[target_index] = str(merge_info.get("merged_content") or "")
        group_retry_info["success"] = True
        accepted_by_target[target_index] = accepted_by_target.get(target_index, 0) + 1

    for target_index, accepted_count in accepted_by_target.items():
        retry_info = retry_infos[target_index]
        retry_info["success"] = accepted_count > 0
        retry_info["accepted_retry_group_count"] = accepted_count
        retry_info["retry_content"] = str(vlm_contents[target_index] or "")

    for target_index, retry_info in retry_infos.items():
        if retry_info.get("success"):
            continue
        if retry_info.get("error"):
            continue
        retry_info["error"] = "line_retry_merge_not_accepted"

    return len(accepted_by_target)


def _merge_retry_line_content_into_block(
    block_content: str,
    source_line_text: str,
    retry_line_text: str,
    atom_info: dict[str, Any],
) -> dict[str, Any]:
    retry_line = retry_line_text.strip()
    source_line = source_line_text.strip()
    if not retry_line:
        return {"accepted": False, "reason": "empty_line_retry_result"}
    if _is_low_information_text(retry_line):
        return {
            "accepted": False,
            "reason": "low_information_line_retry_result",
            "source_line": source_line,
            "retry_line": retry_line,
        }
    if not source_line:
        return {"accepted": False, "reason": "empty_source_line_anchor", "retry_line": retry_line}

    current_block = str(block_content or "")
    if not current_block.strip():
        char_score_groups = atom_info.get("char_scores") or []
        valid_group_count = len([group for group in char_score_groups if isinstance(group, dict)])
        if valid_group_count <= 1:
            return {
                "accepted": True,
                "reason": "empty_block_single_line_retry",
                "merge_strategy": "replace_empty_block",
                "source_line": source_line,
                "retry_line": retry_line,
                "merged_content": retry_line,
            }
        return {
            "accepted": False,
            "reason": "empty_block_multi_line_reject",
            "source_line": source_line,
            "retry_line": retry_line,
        }

    exact_ranges = _find_all_occurrences(current_block, source_line)
    if len(exact_ranges) == 1:
        start, end = exact_ranges[0]
        return {
            "accepted": True,
            "reason": "exact_line_anchor_replaced",
            "merge_strategy": "exact",
            "source_line": source_line,
            "retry_line": retry_line,
            "matched_text": current_block[start:end],
            "match_range": [start, end],
            "merged_content": current_block[:start] + retry_line + current_block[end:],
        }
    if len(exact_ranges) > 1:
        return {
            "accepted": False,
            "reason": "ambiguous_exact_line_anchor",
            "source_line": source_line,
            "retry_line": retry_line,
            "match_count": len(exact_ranges),
        }

    approx_match = _find_best_normalized_line_window(
        block_content=current_block,
        source_line_text=source_line,
    )
    if approx_match is None:
        return {
            "accepted": False,
            "reason": "line_anchor_not_found",
            "source_line": source_line,
            "retry_line": retry_line,
        }

    start, end = approx_match["range"]
    matched_text = current_block[start:end]
    return {
        "accepted": True,
        "reason": "approx_line_anchor_replaced",
        "merge_strategy": "approx",
        "source_line": source_line,
        "retry_line": retry_line,
        "matched_text": matched_text,
        "match_range": [start, end],
        "match_score": approx_match["score"],
        "match_second_score": approx_match["second_score"],
        "merged_content": current_block[:start] + retry_line + current_block[end:],
    }


def _find_all_occurrences(text: str, needle: str) -> list[tuple[int, int]]:
    if not text or not needle:
        return []
    ranges: list[tuple[int, int]] = []
    start = 0
    while True:
        index = text.find(needle, start)
        if index < 0:
            break
        ranges.append((index, index + len(needle)))
        start = index + max(1, len(needle))
    return ranges


def _find_best_normalized_line_window(
    block_content: str,
    source_line_text: str,
) -> dict[str, Any] | None:
    source_norm = _normalize_compare_text(source_line_text)
    block_norm, index_map = _normalize_text_with_index_map(block_content)
    if not source_norm or not block_norm or not index_map:
        return None

    source_len = len(source_norm)
    min_len = max(1, int(math.floor(source_len * 0.65)))
    max_len = min(len(block_norm), max(min_len, int(math.ceil(source_len * 1.45))))

    best: dict[str, Any] | None = None
    second_score = 0.0
    distinct_start_gap = max(2, int(source_len * 0.5))
    for start in range(0, len(block_norm)):
        max_window_len = min(max_len, len(block_norm) - start)
        if max_window_len < min_len:
            break
        for window_len in range(min_len, max_window_len + 1):
            candidate = block_norm[start:start + window_len]
            score = SequenceMatcher(None, source_norm, candidate).ratio()
            if best is None or score > best["score"]:
                if best is not None and abs(start - int(best["norm_start"])) >= distinct_start_gap:
                    second_score = max(second_score, float(best["score"]))
                best = {
                    "norm_start": start,
                    "norm_end": start + window_len,
                    "score": score,
                }
            elif best is not None and abs(start - int(best["norm_start"])) >= distinct_start_gap and score > second_score:
                second_score = score

    if best is None:
        return None
    if float(best["score"]) < LINE_RETRY_MIN_MATCH_SCORE:
        return None
    if second_score > 0.0 and float(best["score"]) - second_score < LINE_RETRY_MIN_MATCH_GAP:
        return None

    norm_start = int(best["norm_start"])
    norm_end = int(best["norm_end"])
    start = index_map[norm_start]
    end = index_map[norm_end - 1] + 1
    if end <= start:
        return None
    return {
        "range": (start, end),
        "score": float(best["score"]),
        "second_score": float(second_score),
    }


def _normalize_text_with_index_map(text: str) -> tuple[str, list[int]]:
    normalized_chars: list[str] = []
    index_map: list[int] = []
    in_tag = False
    for index, char in enumerate(str(text or "")):
        if char == "<":
            in_tag = True
            continue
        if in_tag:
            if char == ">":
                in_tag = False
            continue
        if char.isspace():
            continue
        normalized = unicodedata.normalize("NFKC", char).lower()
        for normalized_char in normalized:
            if normalized_char.isspace():
                continue
            if re.match(r"[，,。；;：:、!！?？'\"“”‘’`~·\(\)\[\]\{\}<>\|\\/]", normalized_char):
                continue
            normalized_chars.append(normalized_char)
            index_map.append(index)
    return "".join(normalized_chars), index_map


def _collect_low_char_score_group_items(
    atom_info: dict[str, Any],
    low_chars: Any,
) -> list[dict[str, Any]]:
    char_score_groups = atom_info.get("char_scores") or []
    if not isinstance(char_score_groups, list):
        return []

    low_chars_by_group: dict[int, list[dict[str, Any]]] = {}
    if isinstance(low_chars, list):
        for low_char in low_chars:
            if not isinstance(low_char, dict):
                continue
            group_index = _coerce_int(low_char.get("group_index"))
            if group_index is None:
                continue
            low_chars_by_group.setdefault(group_index, []).append(low_char)

    group_items: list[dict[str, Any]] = []
    for group_index in sorted(low_chars_by_group):
        if group_index < 0 or group_index >= len(char_score_groups):
            continue
        group = char_score_groups[group_index]
        if not isinstance(group, dict):
            continue
        group_items.append({
            "group_index": group_index,
            "group": group,
            "text": str(group.get("text") or ""),
            "low_chars": low_chars_by_group[group_index],
        })
    return group_items


def _coerce_int(value: Any) -> int | None:
    try:
        if value is None:
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _build_char_score_retry_image_for_group(
    image: Image.Image,
    atom_info: dict[str, Any],
    group_index: int,
    scale: float,
) -> tuple[Image.Image | None, dict[str, Any]]:
    content_bbox = _extract_text_line_bbox_from_atom_info(
        atom_info=atom_info,
        group_index=group_index,
        image_w=image.width,
        image_h=image.height,
    )
    if content_bbox is None:
        return None, {
            "retry_image_transform": "crop_low_char_text_line_then_scale",
            "retry_image_input_size": [image.width, image.height],
            "retry_image_crop_bbox": None,
            "retry_image_crop_size": None,
            "retry_image_size": None,
        }

    x0, y0, x1, y1 = content_bbox
    crop_image = image.crop((x0, y0, x1, y1))
    retry_image = _scale_image_for_char_retry(crop_image, scale)
    return retry_image, {
        "retry_image_transform": "crop_low_char_text_line_then_scale",
        "retry_image_input_size": [image.width, image.height],
        "retry_image_crop_bbox": [x0, y0, x1, y1],
        "retry_image_crop_size": [crop_image.width, crop_image.height],
        "retry_image_size": [retry_image.width, retry_image.height],
    }


def _extract_text_line_bbox_from_atom_info(
    atom_info: dict[str, Any],
    group_index: int,
    image_w: int,
    image_h: int,
) -> tuple[int, int, int, int] | None:
    char_score_groups = atom_info.get("char_scores") or []
    if not isinstance(char_score_groups, list) or group_index < 0 or group_index >= len(char_score_groups):
        return None
    char_score_group = char_score_groups[group_index]
    if not isinstance(char_score_group, dict):
        return None

    bbox = _normalize_retry_content_bbox(
        char_score_group.get("bbox"),
        image_w=image_w,
        image_h=image_h,
    )
    if bbox is None:
        return None

    x0, y0, x1, y1 = bbox
    content_w = x1 - x0
    content_h = y1 - y0
    pad_x = max(2.0, content_w * 0.04)
    pad_y = max(2.0, content_h * 0.08)
    crop_x0 = max(0, int(math.floor(x0 - pad_x)))
    crop_y0 = max(0, int(math.floor(y0 - pad_y)))
    crop_x1 = min(image_w, int(math.ceil(x1 + pad_x)))
    crop_y1 = min(image_h, int(math.ceil(y1 + pad_y)))
    if crop_x1 <= crop_x0 or crop_y1 <= crop_y0:
        return None
    return crop_x0, crop_y0, crop_x1, crop_y1


def _evaluate_native_char_score_retry_output(
    original_group: dict[str, Any],
    retry_output: dict[str, Any],
    low_chars: list[dict[str, Any]],
) -> dict[str, Any]:
    original_text = str(original_group.get("text") or "")
    retry_text = str(retry_output.get("content") or "").strip()
    retry_group = _select_retry_char_score_group(retry_output)
    retry_chars = retry_group.get("chars", []) if isinstance(retry_group, dict) else []
    if not retry_text:
        return {"accepted": False, "reason": "empty_native_atom_result"}
    if retry_group is None or not isinstance(retry_chars, list):
        return {"accepted": False, "reason": "native_retry_missing_char_scores"}
    if len(retry_text) != len(original_text):
        return {
            "accepted": False,
            "reason": "native_retry_text_length_changed",
            "source_text": original_text,
            "retry_text": retry_text,
        }

    low_index_set: set[int] = set()
    for low_char in low_chars:
        index = _coerce_int(low_char.get("index")) if isinstance(low_char, dict) else None
        if index is not None:
            low_index_set.add(index)
    if not low_index_set:
        return {"accepted": False, "reason": "native_retry_missing_low_char_index"}

    changed_non_low_indices = [
        index
        for index, (source_char, retry_char) in enumerate(zip(original_text, retry_text))
        if index not in low_index_set and source_char != retry_char
    ]
    if changed_non_low_indices:
        return {
            "accepted": False,
            "reason": "native_retry_non_low_char_changed",
            "changed_non_low_indices": changed_non_low_indices[:MAX_LOW_CHAR_DEBUG_ITEMS],
            "source_text": original_text,
            "retry_text": retry_text,
        }

    retry_chars_by_index: dict[int, dict[str, Any]] = {}
    for retry_char in retry_chars:
        if not isinstance(retry_char, dict):
            continue
        index = _coerce_int(retry_char.get("index"))
        if index is not None:
            retry_chars_by_index[index] = retry_char

    comparisons: list[dict[str, Any]] = []
    original_scores: list[float] = []
    retry_scores: list[float] = []
    for low_char in low_chars:
        if not isinstance(low_char, dict):
            continue
        index = _coerce_int(low_char.get("index"))
        if index is None or index not in retry_chars_by_index:
            continue
        original_score = _coerce_float(low_char.get("score"))
        retry_char = retry_chars_by_index[index]
        retry_score = _coerce_float(retry_char.get("score"))
        if original_score is None or retry_score is None:
            continue
        original_scores.append(original_score)
        retry_scores.append(retry_score)
        comparisons.append({
            "index": index,
            "source_char": low_char.get("char"),
            "retry_char": retry_char.get("char"),
            "source_score": original_score,
            "retry_score": retry_score,
            "improved": retry_score > original_score,
        })

    if not comparisons:
        return {
            "accepted": False,
            "reason": "native_retry_no_comparable_low_char_score",
            "source_text": original_text,
            "retry_text": retry_text,
        }

    source_min_score = min(original_scores)
    retry_min_score = min(retry_scores)
    if retry_min_score <= source_min_score:
        return {
            "accepted": False,
            "reason": "native_retry_low_char_score_not_improved",
            "source_text": original_text,
            "retry_text": retry_text,
            "source_low_min_score": source_min_score,
            "retry_low_min_score": retry_min_score,
            "score_comparisons": comparisons[:MAX_LOW_CHAR_DEBUG_ITEMS],
        }

    return {
        "accepted": True,
        "reason": "native_retry_low_char_score_improved",
        "source_text": original_text,
        "retry_text": retry_text,
        "source_low_min_score": source_min_score,
        "retry_low_min_score": retry_min_score,
        "score_comparisons": comparisons[:MAX_LOW_CHAR_DEBUG_ITEMS],
    }


def _select_retry_char_score_group(retry_output: dict[str, Any]) -> dict[str, Any] | None:
    char_score_groups = retry_output.get("char_scores") or []
    if not isinstance(char_score_groups, list):
        return None
    valid_groups = [group for group in char_score_groups if isinstance(group, dict)]
    if not valid_groups:
        return None
    if len(valid_groups) == 1:
        return valid_groups[0]
    retry_content = str(retry_output.get("content") or "").strip()
    for group in valid_groups:
        if str(group.get("text") or "").strip() == retry_content:
            return group
    return max(valid_groups, key=lambda group: len(str(group.get("text") or "")))


def _build_native_retry_char_score_group(
    original_group: dict[str, Any],
    retry_output: dict[str, Any],
) -> dict[str, Any]:
    retry_group = _select_retry_char_score_group(retry_output) or {}
    updated_group = dict(original_group)
    updated_group["text"] = str(retry_output.get("content") or retry_group.get("text") or "").strip()
    updated_group["score"] = _coerce_float(retry_output.get("score")) or _coerce_float(retry_group.get("score"))
    updated_group["chars"] = retry_group.get("chars") or []
    updated_group["timesteps"] = retry_group.get("timesteps") or []
    updated_group["total_steps"] = retry_group.get("total_steps")
    updated_group["effective_col_num"] = retry_group.get("effective_col_num")
    # 保留原始文本行 bbox，避免把 retry crop 内的局部坐标误写回 block 坐标系。
    updated_group["bbox"] = original_group.get("bbox")
    return updated_group


def _replace_atom_char_score_group(
    atom_info: dict[str, Any],
    group_index: int,
    updated_group: dict[str, Any],
) -> bool:
    char_score_groups = atom_info.get("char_scores")
    if not isinstance(char_score_groups, list) or group_index < 0 or group_index >= len(char_score_groups):
        return False
    char_score_groups[group_index] = updated_group
    return True


def _rebuild_text_atom_info_from_char_scores(atom_info: dict[str, Any]) -> None:
    char_score_groups = atom_info.get("char_scores") or []
    if not isinstance(char_score_groups, list):
        return

    raw_texts: list[str] = []
    raw_scores: list[float] = []
    for group in char_score_groups:
        if not isinstance(group, dict):
            continue
        text = str(group.get("text") or "")
        if text:
            raw_texts.append(text)
        score = _coerce_float(group.get("score"))
        if score is not None:
            raw_scores.append(score)

    atom_info["raw_texts"] = raw_texts
    atom_info["raw_scores"] = raw_scores
    atom_info["content"] = "\n".join(raw_texts).strip()
    atom_info["score"] = sum(raw_scores) / len(raw_scores) if raw_scores else 0.0


def _build_char_score_retry_image(
    image: Image.Image,
    atom_info: dict[str, Any],
    scale: float,
) -> tuple[Image.Image, dict[str, Any]]:
    content_bbox = _extract_text_content_bbox_from_atom_info(
        atom_info=atom_info,
        image_w=image.width,
        image_h=image.height,
    )
    if content_bbox is not None:
        x0, y0, x1, y1 = content_bbox
        crop_image = image.crop((x0, y0, x1, y1))
        retry_image = _scale_image_for_char_retry(crop_image, scale)
        return retry_image, {
            "retry_image_transform": "crop_text_content_then_scale",
            "retry_image_input_size": [image.width, image.height],
            "retry_image_crop_bbox": [x0, y0, x1, y1],
            "retry_image_crop_size": [crop_image.width, crop_image.height],
            "retry_image_size": [retry_image.width, retry_image.height],
        }

    retry_image = _scale_image_for_char_retry(image, scale)
    return retry_image, {
        "retry_image_transform": "scale_full_block_fallback",
        "retry_image_input_size": [image.width, image.height],
        "retry_image_crop_bbox": None,
        "retry_image_crop_size": [image.width, image.height],
        "retry_image_size": [retry_image.width, retry_image.height],
    }


def _extract_text_content_bbox_from_atom_info(
    atom_info: dict[str, Any],
    image_w: int,
    image_h: int,
) -> tuple[int, int, int, int] | None:
    char_score_groups = atom_info.get("char_scores") or []
    if not isinstance(char_score_groups, list):
        return None

    bboxes: list[tuple[float, float, float, float]] = []
    for char_score_group in char_score_groups:
        if not isinstance(char_score_group, dict):
            continue
        bbox = _normalize_retry_content_bbox(
            char_score_group.get("bbox"),
            image_w=image_w,
            image_h=image_h,
        )
        if bbox is not None:
            bboxes.append(bbox)

    if not bboxes:
        return None

    x0 = min(item[0] for item in bboxes)
    y0 = min(item[1] for item in bboxes)
    x1 = max(item[2] for item in bboxes)
    y1 = max(item[3] for item in bboxes)
    if x1 <= x0 or y1 <= y0:
        return None

    content_w = x1 - x0
    content_h = y1 - y0
    pad_x = max(4.0, content_w * 0.12)
    pad_y = max(4.0, content_h * 0.35)
    crop_x0 = max(0, int(math.floor(x0 - pad_x)))
    crop_y0 = max(0, int(math.floor(y0 - pad_y)))
    crop_x1 = min(image_w, int(math.ceil(x1 + pad_x)))
    crop_y1 = min(image_h, int(math.ceil(y1 + pad_y)))
    if crop_x1 <= crop_x0 or crop_y1 <= crop_y0:
        return None
    return crop_x0, crop_y0, crop_x1, crop_y1


def _normalize_retry_content_bbox(
    bbox: Any,
    image_w: int,
    image_h: int,
) -> tuple[float, float, float, float] | None:
    if isinstance(bbox, np.ndarray):
        bbox = bbox.tolist()
    if not isinstance(bbox, (list, tuple)):
        return None

    if len(bbox) == 4 and all(isinstance(v, (int, float)) for v in bbox):
        x0, y0, x1, y1 = [float(v) for v in bbox]
        if max(x0, y0, x1, y1) <= 1.0:
            x0 *= image_w
            x1 *= image_w
            y0 *= image_h
            y1 *= image_h
        return _clamp_retry_content_bbox(x0, y0, x1, y1, image_w, image_h)

    points: list[tuple[float, float]] = []
    for item in bbox:
        if isinstance(item, np.ndarray):
            item = item.tolist()
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        x = _coerce_float(item[0])
        y = _coerce_float(item[1])
        if x is None or y is None:
            continue
        points.append((x, y))

    if not points:
        return None

    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    x0 = min(xs)
    y0 = min(ys)
    x1 = max(xs)
    y1 = max(ys)
    if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.0:
        x0 *= image_w
        x1 *= image_w
        y0 *= image_h
        y1 *= image_h
    return _clamp_retry_content_bbox(x0, y0, x1, y1, image_w, image_h)


def _clamp_retry_content_bbox(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    image_w: int,
    image_h: int,
) -> tuple[float, float, float, float] | None:
    x0 = max(0.0, min(float(image_w), x0))
    y0 = max(0.0, min(float(image_h), y0))
    x1 = max(0.0, min(float(image_w), x1))
    y1 = max(0.0, min(float(image_h), y1))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _scale_image_for_char_retry(image: Image.Image, scale: float) -> Image.Image:
    safe_scale = max(1.0, float(scale))
    if safe_scale <= 1.0:
        return image
    new_w = max(1, int(math.ceil(image.width * safe_scale)))
    new_h = max(1, int(math.ceil(image.height * safe_scale)))
    return image.resize((new_w, new_h), Image.Resampling.BICUBIC)


def _dump_char_score_retry_images(
    targets: list[InferTarget],
    candidate_indices: list[int],
    retry_images: list[Image.Image],
    retry_scale: float,
) -> dict[int, str]:
    dumped_paths: dict[int, str] = {}
    try:
        CHAR_SCORE_RETRY_DEBUG_DUMP_DIR.mkdir(parents=True, exist_ok=True)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "创建 char_score_retry 调试图片目录失败: dir={}, error={}",
            CHAR_SCORE_RETRY_DEBUG_DUMP_DIR,
            exc,
        )
        return dumped_paths

    run_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}"
    for pos, target_index in enumerate(candidate_indices):
        if pos >= len(retry_images) or target_index >= len(targets):
            continue
        target = targets[target_index]
        image = retry_images[pos]
        safe_key = _safe_filename_part(target.key, max_len=80)
        scale_text = str(float(retry_scale)).replace(".", "p")
        file_name = (
            f"char_retry_{run_id}_{pos:04d}_idx{target_index}_"
            f"p{target.page_idx}_{target.block_type}_{safe_key}_"
            f"{image.width}x{image.height}_scale{scale_text}.png"
        )
        output_path = CHAR_SCORE_RETRY_DEBUG_DUMP_DIR / file_name
        try:
            image.save(output_path)
            dumped_paths[target_index] = str(output_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "保存 char_score_retry 调试图片失败: path={}, error={}",
                output_path,
                exc,
            )

    if dumped_paths:
        logger.info(
            "custom vlm layout saved char score retry debug images: total={}, dir={}",
            len(dumped_paths),
            CHAR_SCORE_RETRY_DEBUG_DUMP_DIR,
        )
    return dumped_paths


def _dump_native_char_score_retry_images(
    targets: list[InferTarget],
    retry_items: list[dict[str, Any]],
    retry_scale: float,
) -> None:
    try:
        CHAR_SCORE_RETRY_DEBUG_DUMP_DIR.mkdir(parents=True, exist_ok=True)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "创建 char_score_retry 调试图片目录失败: dir={}, error={}",
            CHAR_SCORE_RETRY_DEBUG_DUMP_DIR,
            exc,
        )
        return

    run_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}"
    dumped_count = 0
    scale_text = str(float(retry_scale)).replace(".", "p")
    for pos, retry_item in enumerate(retry_items):
        target_index = int(retry_item.get("target_index", -1))
        group_index = int(retry_item.get("group_index", -1))
        if target_index < 0 or target_index >= len(targets):
            continue
        image = retry_item.get("image")
        retry_info = retry_item.get("retry_info")
        if not isinstance(image, Image.Image) or not isinstance(retry_info, dict):
            continue

        target = targets[target_index]
        safe_key = _safe_filename_part(target.key, max_len=80)
        file_name = (
            f"char_retry_{run_id}_{pos:04d}_idx{target_index}_g{group_index}_"
            f"p{target.page_idx}_{target.block_type}_{safe_key}_"
            f"{image.width}x{image.height}_scale{scale_text}.png"
        )
        output_path = CHAR_SCORE_RETRY_DEBUG_DUMP_DIR / file_name
        try:
            image.save(output_path)
            retry_info["retry_image_path"] = str(output_path)
            dumped_count += 1
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "保存 char_score_retry 调试图片失败: path={}, error={}",
                output_path,
                exc,
            )

    if dumped_count:
        logger.info(
            "custom vlm layout saved native char score retry debug images: total={}, dir={}",
            dumped_count,
            CHAR_SCORE_RETRY_DEBUG_DUMP_DIR,
        )


def _safe_filename_part(value: Any, max_len: int = 120) -> str:
    text = str(value or "").strip()
    safe_text = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in text)
    safe_text = safe_text.strip("_")
    if not safe_text:
        safe_text = "unnamed"
    return safe_text[:max(1, int(max_len))]


def _count_target_types(targets: list[InferTarget]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for target in targets:
        counts[target.block_type] = counts.get(target.block_type, 0) + 1
    return counts


def _filter_seal_targets(
    targets: list[InferTarget],
    prepared_images: list[dict[str, Any]],
) -> tuple[list[InferTarget], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    candidate_indices = [
        index
        for index, target in enumerate(targets)
        if target.block_type in SEAL_DETECT_TARGET_BLOCK_TYPES
    ]
    if not candidate_indices:
        return targets, prepared_images, [], []

    layout_model = _get_seal_detect_model()
    if layout_model is None:
        return targets, prepared_images, [], []
    batch_size = _get_seal_detect_batch_size()
    candidate_images = [prepared_images[index]["raw_image"] for index in candidate_indices]
    try:
        candidate_results = layout_model.batch_predict(
            candidate_images,
            batch_size=batch_size,
        )
    except Exception as exc:
        logger.warning("custom vlm layout seal detect failed, skip seal filtering: {}", exc)
        return targets, prepared_images, [], []

    filtered_index_set: set[int] = set()
    filtered_blocks: list[dict[str, Any]] = []
    filtered_debug_blocks: list[dict[str, Any]] = []
    for source_index, layout_res in zip(candidate_indices, candidate_results):
        target = targets[source_index]
        crop_image = prepared_images[source_index]["raw_image"]
        seal_summary = _summarize_seal_layout_result(layout_res, crop_image.size)
        if not seal_summary["is_seal"]:
            continue
        filtered_index_set.add(source_index)
        filtered_blocks.append(
            {
                "page_idx": target.page_idx,
                "block_type": target.block_type,
                "reason": "seal_detected",
                "bbox": list(target.bbox),
                "seal_score": seal_summary["score"],
                "seal_cover_ratio": seal_summary["cover_ratio"],
                "seal_bbox": seal_summary["bbox"],
            }
        )
        filtered_debug_blocks.append(
            {
                "block_key": target.key,
                "page_idx": target.page_idx,
                "block_type": target.block_type,
                "vlm_type": target.vlm_type,
                "bbox": target.bbox,
                "source": "filtered_seal",
                "seal_detected": True,
                "seal_score": seal_summary["score"],
                "seal_cover_ratio": seal_summary["cover_ratio"],
                "seal_bbox": seal_summary["bbox"],
                "seal_candidate_count": seal_summary["candidate_count"],
                "raw_size": [crop_image.width, crop_image.height],
                "final_content_preview": "",
            }
        )

    if not filtered_index_set:
        return targets, prepared_images, [], []

    kept_targets = [target for index, target in enumerate(targets) if index not in filtered_index_set]
    kept_images = [item for index, item in enumerate(prepared_images) if index not in filtered_index_set]
    return kept_targets, kept_images, filtered_blocks, filtered_debug_blocks


def _get_seal_detect_model():
    model_dir = _resolve_seal_detect_model_dir()
    if not model_dir:
        logger.warning("custom vlm layout seal detect skipped: PP-DocLayoutV2 model dir not found")
        return None
    atom_model_manager = AtomModelSingleton()
    try:
        return atom_model_manager.get_atom_model(
            atom_model_name=AtomicModel.Layout,
            pp_doclayout_v2_weights=model_dir,
            device=get_device(),
        )
    except Exception as exc:
        logger.warning("custom vlm layout seal detect skipped: failed to init PP-DocLayoutV2 from {}: {}", model_dir, exc)
        return None


def _resolve_seal_detect_model_dir() -> str | None:
    env_candidates = [
        os.getenv("MINERU_SEAL_DETECT_MODEL_DIR", "").strip(),
        os.getenv("MINERU_PP_DOCLAYOUT_V2_DIR", "").strip(),
    ]
    for candidate in env_candidates:
        if _is_valid_pp_doclayout_dir(candidate):
            return candidate

    try:
        default_dir = str(
            os.path.join(
                auto_download_and_get_model_root_path(ModelPath.pp_doclayout_v2),
                ModelPath.pp_doclayout_v2,
            )
        )
    except Exception as exc:
        logger.warning("custom vlm layout seal detect model path resolve failed: {}", exc)
        return None
    return default_dir if _is_valid_pp_doclayout_dir(default_dir) else None


def _is_valid_pp_doclayout_dir(model_dir: str | None) -> bool:
    if not model_dir:
        return False
    config_path = os.path.join(model_dir, "config.json")
    return os.path.isdir(model_dir) and os.path.isfile(config_path)


def _get_seal_detect_batch_size() -> int:
    device = str(get_device()).lower()
    if device.startswith("cpu"):
        return SEAL_DETECT_CPU_BATCH_SIZE
    return SEAL_DETECT_ACCEL_BATCH_SIZE


def _summarize_seal_layout_result(
    layout_res: list[dict[str, Any]],
    image_size: tuple[int, int],
) -> dict[str, Any]:
    image_w, image_h = image_size
    image_area = max(1.0, float(image_w * image_h))
    best_candidate: dict[str, Any] | None = None
    candidate_count = 0
    for item in layout_res or []:
        if str(item.get("label", "")) != "seal":
            continue
        bbox = item.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue
        score = float(_coerce_float(item.get("score")) or 0.0)
        cover_ratio = _bbox_area(bbox) / image_area
        candidate_count += 1
        candidate = {
            "bbox": bbox,
            "score": score,
            "cover_ratio": cover_ratio,
        }
        if best_candidate is None or (cover_ratio, score) > (
            float(best_candidate["cover_ratio"]),
            float(best_candidate["score"]),
        ):
            best_candidate = candidate

    if best_candidate is None:
        return {
            "is_seal": False,
            "score": 0.0,
            "cover_ratio": 0.0,
            "bbox": None,
            "candidate_count": 0,
        }

    cover_ratio = float(best_candidate["cover_ratio"])
    score = float(best_candidate["score"])
    is_seal = (
        cover_ratio >= SEAL_DETECT_MIN_COVER_RATIO
        or (score >= SEAL_DETECT_STRONG_SCORE_THRESHOLD and cover_ratio >= SEAL_DETECT_STRONG_MIN_COVER_RATIO)
    )
    return {
        "is_seal": is_seal,
        "score": round(score, 6),
        "cover_ratio": round(cover_ratio, 6),
        "bbox": best_candidate["bbox"],
        "candidate_count": candidate_count,
    }


def _bbox_area(bbox: list[float] | list[int]) -> float:
    if len(bbox) != 4:
        return 0.0
    x0, y0, x1, y1 = [float(v) for v in bbox]
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _log_atom_ocr_model_info(ocr_model: Any, request_lang: str) -> None:
    det_model_path = getattr(getattr(ocr_model, "text_detector", None), "weights_path", "")
    rec_model_path = getattr(getattr(ocr_model, "text_recognizer", None), "weights_path", "")
    rec_dict_path = getattr(getattr(ocr_model, "text_recognizer", None), "postprocess_op", None)
    dict_path = ""
    if rec_dict_path is not None:
        dict_path = str(getattr(rec_dict_path, "character_dict_path", "") or "")

    logger.info(
        "custom vlm layout atom ocr model info: request_lang={}, normalized_lang={}, detector={}, recognizer={}, dict_path={}",
        request_lang,
        getattr(ocr_model, "lang", request_lang),
        det_model_path,
        rec_model_path,
        dict_path,
    )


def _iter_candidate_blocks(blocks: list[dict[str, Any]]):
    for block in blocks:
        if isinstance(block, dict) and isinstance(block.get("blocks"), list):
            for sub_block in block["blocks"]:
                yield sub_block
        else:
            yield block


def _set_block_content(block: dict[str, Any], content: str, vlm_type: str) -> None:
    if vlm_type == "table":
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                if span.get("type") == ContentType.TABLE:
                    span["html"] = content
                    return
        return

    if vlm_type == "equation":
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                if span.get("type") == ContentType.INTERLINE_EQUATION:
                    span["content"] = content
                    return
        return

    text_span = None
    for line in block.get("lines", []):
        for span in line.get("spans", []):
            if span.get("type") == ContentType.TEXT:
                if text_span is None:
                    text_span = span
                    text_span["content"] = content
                else:
                    span["content"] = ""

    if text_span is None:
        lines = block.setdefault("lines", [])
        if not lines:
            lines.append({"bbox": block.get("bbox"), "spans": []})
        lines[0].setdefault("spans", []).append(
            {
                "type": ContentType.TEXT,
                "content": content,
                "bbox": block.get("bbox"),
            }
        )


def _block_key(page_idx: int, block: dict[str, Any]) -> str:
    bbox = block.get("bbox", [0, 0, 0, 0])
    x0, y0, x1, y1 = [int(round(v)) if isinstance(v, (float, int)) else 0 for v in bbox]
    return f"{page_idx}|{block.get('type', '')}|{x0},{y0},{x1},{y1}"


def _crop_block(
    image_dict: dict[str, Any],
    bbox: list[float] | list[int],
    vlm_type: str,
) -> Image.Image:
    image = image_dict["img_pil"]
    scale = image_dict.get("scale", 1.0)
    x0, y0, x1, y1 = _to_pixel_bbox(
        bbox=bbox,
        page_w=image.width,
        page_h=image.height,
        scale=scale,
    )
    if x1 <= x0 or y1 <= y0:
        logger.warning(
            "invalid bbox after scale transform: {}, scale={}, use full image as fallback crop",
            bbox,
            scale,
        )
        return image.copy()
    return image.crop((x0, y0, x1, y1))


def _to_pixel_bbox(
    bbox: list[float] | list[int],
    page_w: int,
    page_h: int,
    scale: float,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    if all(isinstance(v, (int, float)) and 0 <= float(v) <= 1 for v in bbox):
        return (
            max(0, int(float(x0) * page_w)),
            max(0, int(float(y0) * page_h)),
            min(page_w, int(float(x1) * page_w)),
            min(page_h, int(float(y1) * page_h)),
        )
    scaled_x0 = int(float(x0) * scale)
    scaled_y0 = int(float(y0) * scale)
    scaled_x1 = int(float(x1) * scale)
    scaled_y1 = int(float(y1) * scale)
    return (
        max(0, scaled_x0),
        max(0, scaled_y0),
        min(page_w, scaled_x1),
        min(page_h, scaled_y1),
    )


def _preview(content: Any, max_len: int = 120) -> str:
    if content is None:
        return ""
    text = str(content).replace("\n", "\\n")
    return text[:max_len]


def _compute_quality_score(
    vlm_type: str,
    vlm_text: str,
    atom_content: str,
    preprocess_meta: dict[str, Any],
) -> float:
    text = vlm_text.strip()
    atom_text = atom_content.strip()
    raw_size = preprocess_meta.get("raw_size") or [1, 1]
    final_size = preprocess_meta.get("final_size") or [1, 1]
    raw_w = max(1, int(raw_size[0]))
    raw_h = max(1, int(raw_size[1]))
    final_w = max(1, int(final_size[0]))
    final_h = max(1, int(final_size[1]))

    resize_penalty = 0.0
    if bool(preprocess_meta.get("padded_for_ratio", False)):
        resize_penalty += 0.08
    if bool(preprocess_meta.get("upscaled_for_min_edge", False)):
        resize_penalty += 0.06
    # 若缩放倍率过大，略微降低质量分，避免超小块“高置信幻觉”。
    scale_ratio = (final_w * final_h) / max(1.0, float(raw_w * raw_h))
    if scale_ratio > 4.0:
        resize_penalty += 0.06

    if vlm_type == "text":
        candidate = text or atom_text
        if not candidate:
            return 0.0
        meaningful = sum(
            1
            for ch in candidate
            if ch.isdigit() or ch.isalpha() or ("\u4e00" <= ch <= "\u9fff")
        )
        content_quality = min(1.0, meaningful / max(1.0, len(candidate)))
        low_info_penalty = 0.2 if _is_low_information_text(candidate) else 0.0
        base = content_quality
        return max(0.0, min(1.0, base - low_info_penalty - resize_penalty))

    if vlm_type == "table":
        candidate = text or atom_text
        has_table_struct = "<table" in candidate.lower() and "</table>" in candidate.lower()
        content_quality = 1.0 if has_table_struct else (0.65 if candidate else 0.0)
        base = content_quality
        return max(0.0, min(1.0, base - resize_penalty))

    if vlm_type == "equation":
        candidate = text or atom_text
        latex_markers = ["\\frac", "\\sqrt", "\\sum", "\\int", "=", "{", "}"]
        marker_hits = sum(marker in candidate for marker in latex_markers)
        content_quality = 1.0 if marker_hits >= 2 else (0.6 if candidate else 0.0)
        base = content_quality
        return max(0.0, min(1.0, base - resize_penalty))

    return max(0.0, min(1.0, 1.0 - resize_penalty))


def _fuse_confidence(
    pipeline_score_raw: float,
    atom_score: float,
    quality_score: float,
) -> float:
    # 保守融合：pipeline/quality 只做降权纠偏，不允许比 atom_score 更高。
    p = max(0.0, min(1.0, float(pipeline_score_raw)))
    a = max(0.0, min(1.0, float(atom_score)))
    q = max(0.0, min(1.0, float(quality_score)))
    weighted = (0.35 * p) + (0.45 * a) + (0.20 * q)
    fused = min(a, weighted)
    return max(0.0, min(1.0, fused))


def _is_qwen_fallback_candidate(target: InferTarget) -> bool:
    return target.vlm_type == "text" and target.block_type in QWEN_FALLBACK_TEXT_BLOCK_TYPES


def _normalize_compare_text(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", "", text)
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[，,。；;：:、!！?？'\"“”‘’`~·\(\)\[\]\{\}<>\|\\/]+", "", text)
    return text


def _extract_numeric_tokens(text: str) -> list[str]:
    if not text:
        return []
    return re.findall(r"\d+(?:\.\d+)?", text)


def _compute_char_overlap_ratio(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    left_counter = Counter(left)
    right_counter = Counter(right)
    overlap = sum(min(left_counter[ch], right_counter[ch]) for ch in (left_counter.keys() & right_counter.keys()))
    base = max(1, max(sum(left_counter.values()), sum(right_counter.values())))
    return max(0.0, min(1.0, overlap / base))


def _compute_numeric_match_ratio(left: str, right: str) -> float:
    left_tokens = _extract_numeric_tokens(left)
    right_tokens = _extract_numeric_tokens(right)
    if not left_tokens and not right_tokens:
        return 1.0
    if not left_tokens or not right_tokens:
        return 0.0
    left_counter = Counter(left_tokens)
    right_counter = Counter(right_tokens)
    overlap = sum(min(left_counter[token], right_counter[token]) for token in (left_counter.keys() & right_counter.keys()))
    base = max(1, max(sum(left_counter.values()), sum(right_counter.values())))
    return max(0.0, min(1.0, overlap / base))


def _resolve_agreement_penalty(score: float) -> tuple[float, str]:
    if score >= 0.85:
        return 0.0, "high_match"
    if score >= 0.55:
        return 0.05, "partial_match"
    return MAX_AGREEMENT_FINAL_PENALTY, "strong_mismatch"


def _compute_text_agreement(
    target: InferTarget,
    vlm_content: Any,
    atom_info: dict[str, Any],
) -> dict[str, Any]:
    if target.vlm_type != "text" or target.block_type not in AGREEMENT_TEXT_BLOCK_TYPES:
        return {
            "agreement_score": 1.0,
            "final_penalty": 0.0,
            "atom_penalty": 0.0,
            "reason": "not_applicable",
            "vlm_norm": "",
            "atom_norm": "",
            "edit_similarity": 1.0,
            "char_overlap_ratio": 1.0,
            "numeric_match_ratio": 1.0,
        }

    raw_texts = atom_info.get("raw_texts", [])
    atom_source = ""
    if isinstance(raw_texts, list):
        atom_source = "".join(str(item or "") for item in raw_texts if str(item or "").strip())
    if not atom_source:
        atom_source = str(atom_info.get("content", "") or "")
    vlm_source = str(vlm_content or "")
    atom_norm = _normalize_compare_text(atom_source)
    vlm_norm = _normalize_compare_text(vlm_source)
    if not atom_norm and not vlm_norm:
        return {
            "agreement_score": 1.0,
            "final_penalty": 0.0,
            "atom_penalty": 0.0,
            "reason": "both_empty",
            "vlm_norm": vlm_norm,
            "atom_norm": atom_norm,
            "edit_similarity": 1.0,
            "char_overlap_ratio": 1.0,
            "numeric_match_ratio": 1.0,
        }
    if not atom_norm or not vlm_norm:
        return {
            "agreement_score": 0.0,
            "final_penalty": MAX_AGREEMENT_FINAL_PENALTY,
            "atom_penalty": MAX_AGREEMENT_ATOM_PENALTY,
            "reason": "one_side_empty",
            "vlm_norm": vlm_norm,
            "atom_norm": atom_norm,
            "edit_similarity": 0.0,
            "char_overlap_ratio": 0.0,
            "numeric_match_ratio": 0.0,
        }

    edit_similarity = SequenceMatcher(None, atom_norm, vlm_norm).ratio()
    char_overlap_ratio = _compute_char_overlap_ratio(atom_norm, vlm_norm)
    numeric_match_ratio = _compute_numeric_match_ratio(atom_norm, vlm_norm)
    agreement_score = (
        (0.5 * edit_similarity)
        + (0.2 * char_overlap_ratio)
        + (0.3 * numeric_match_ratio)
    )

    len_ratio = min(len(atom_norm), len(vlm_norm)) / max(1, max(len(atom_norm), len(vlm_norm)))
    penalty, reason = _resolve_agreement_penalty(agreement_score)
    if len_ratio < 0.35 and agreement_score < 0.75:
        penalty = MAX_AGREEMENT_FINAL_PENALTY
        reason = "length_gap_large"
    elif numeric_match_ratio == 0.0 and _extract_numeric_tokens(atom_norm) and _extract_numeric_tokens(vlm_norm):
        penalty = MAX_AGREEMENT_FINAL_PENALTY
        reason = "numeric_mismatch"

    return {
        "agreement_score": round(max(0.0, min(1.0, agreement_score)), 6),
        "final_penalty": float(penalty),
        "atom_penalty": float(min(MAX_AGREEMENT_ATOM_PENALTY, penalty)),
        "reason": reason,
        "vlm_norm": vlm_norm,
        "atom_norm": atom_norm,
        "edit_similarity": round(edit_similarity, 6),
        "char_overlap_ratio": round(char_overlap_ratio, 6),
        "numeric_match_ratio": round(numeric_match_ratio, 6),
    }


def _coerce_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _compute_atom_score_avg(
    atom_infos: list[dict[str, Any]] | None = None,
    atom_scores: list[float] | None = None,
) -> float:
    if atom_scores is not None:
        scores = [float(score) for score in atom_scores if score is not None]
    else:
        scores = [
            float(score)
            for info in (atom_infos or [])
            for score in [_coerce_float(info.get("score"))]
            if score is not None
        ]
    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def _compute_page_low_confidence_counts(
    targets: list[InferTarget],
    final_confidences: list[float],
    threshold: float,
) -> dict[int, int]:
    page_counts: dict[int, int] = {}
    threshold = float(threshold)
    for target, final_confidence in zip(targets, final_confidences):
        if target.block_type in SKIP_ATOM_SCORE_BLOCK_TYPES:
            continue
        if float(final_confidence) < threshold:
            page_counts[target.page_idx] = int(page_counts.get(target.page_idx, 0)) + 1
    return page_counts


def _compute_page_atom_stats(
    targets: list[InferTarget],
    atom_scores: list[float],
    low_confidence_counts: dict[int, int] | None = None,
) -> dict[int, dict[str, float | int]]:
    page_stats: dict[int, dict[str, float | int]] = {}
    for target, score in zip(targets, atom_scores):
        if target.block_type in SKIP_ATOM_SCORE_BLOCK_TYPES:
            continue
        page_info = page_stats.setdefault(target.page_idx, {"score_sum": 0.0, "count": 0})
        page_info["score_sum"] = float(page_info["score_sum"]) + float(score)
        page_info["count"] = int(page_info["count"]) + 1
    for page_idx, info in page_stats.items():
        count = int(info.get("count", 0))
        score_sum = float(info.get("score_sum", 0.0))
        avg_score = (score_sum / count) if count > 0 else 0.0
        low_conf_count = int((low_confidence_counts or {}).get(page_idx, 0))
        page_penalty = low_conf_count * PAGE_LOW_CONFIDENCE_PENALTY
        info["low_confidence_count"] = low_conf_count
        info["low_confidence_penalty"] = page_penalty
        info["avg_score_raw"] = avg_score
        info["avg_score"] = max(0.0, avg_score - page_penalty)
        page_stats[page_idx] = info
    return page_stats


def _build_markdown_with_page_overrides(
    pdf_info_list: list[dict[str, Any]],
    page_md_overrides: dict[int, str],
    img_bucket_path: str = "images",
) -> str:
    parts: list[str] = []
    for page_info in pdf_info_list:
        page_idx = int(page_info.get("page_idx", len(parts)))
        override_md = str(page_md_overrides.get(page_idx, "")).strip()
        if override_md:
            parts.append(override_md)
            continue
        page_md = vlm_union_make([page_info], MakeMode.MM_MD, img_buket_path=img_bucket_path)
        if isinstance(page_md, str) and page_md.strip():
            parts.append(page_md.strip())
    return "\n\n".join(parts)


def _build_image_body_markdown(block: dict[str, Any], img_bucket_path: str) -> str:
    text_lines: list[str] = []
    image_markdown = ""
    for line in block.get("lines", []):
        line_parts: list[str] = []
        for span in line.get("spans", []):
            if span.get("type") == ContentType.TEXT and span.get("content"):
                line_parts.append(str(span["content"]))
            elif not image_markdown and span.get("type") == ContentType.IMAGE and span.get("image_path"):
                image_markdown = f"![]({img_bucket_path}/{span['image_path']})"
        if line_parts:
            text_lines.append("".join(line_parts).strip())
    text_content = "\n".join(item for item in text_lines if item).strip()
    return text_content or image_markdown


def _build_custom_image_block_markdown(para_block: dict[str, Any], img_bucket_path: str) -> str:
    caption_parts: list[str] = []
    footnote_parts: list[str] = []
    body_parts: list[str] = []

    has_image_footnote = any(block.get("type") == BlockType.IMAGE_FOOTNOTE for block in para_block.get("blocks", []))
    for block in para_block.get("blocks", []):
        block_type = block.get("type")
        if block_type == BlockType.IMAGE_CAPTION:
            caption = _extract_block_content(block, "text")
            if caption:
                caption_parts.append(caption)
        elif block_type == BlockType.IMAGE_BODY:
            body = _build_image_body_markdown(block, img_bucket_path=img_bucket_path)
            if body:
                body_parts.append(body)
        elif block_type == BlockType.IMAGE_FOOTNOTE:
            footnote = _extract_block_content(block, "text")
            if footnote:
                footnote_parts.append(footnote)

    parts: list[str] = []
    if has_image_footnote and caption_parts:
        parts.extend(caption_parts)
    parts.extend(body_parts)
    if has_image_footnote and footnote_parts:
        parts.extend(footnote_parts)
    if not has_image_footnote and caption_parts:
        parts.extend(caption_parts)
    return "\n\n".join(part.strip() for part in parts if part and part.strip())


def _page_has_custom_image_text(page_info: dict[str, Any]) -> bool:
    for para_block in page_info.get("para_blocks", []):
        if para_block.get("type") != BlockType.IMAGE:
            continue
        for block in para_block.get("blocks", []):
            if block.get("type") != BlockType.IMAGE_BODY:
                continue
            if _extract_block_content(block, "text"):
                return True
    return False


def _build_custom_page_markdown(page_info: dict[str, Any], img_bucket_path: str) -> str:
    parts: list[str] = []
    page_idx = int(page_info.get("page_idx", 0))
    for para_block in page_info.get("para_blocks", []):
        if para_block.get("type") == BlockType.IMAGE:
            block_md = _build_custom_image_block_markdown(para_block, img_bucket_path=img_bucket_path)
        else:
            single_page_info = {
                "page_idx": page_idx,
                "para_blocks": [para_block],
                "discarded_blocks": [],
            }
            block_md = vlm_union_make([single_page_info], MakeMode.MM_MD, img_buket_path=img_bucket_path)
            block_md = str(block_md).strip() if block_md is not None else ""
        if block_md:
            parts.append(block_md)
    return "\n\n".join(parts)


def _extract_text_score_pairs(rec_res: Any) -> list[tuple[str, float | None]]:
    pairs: list[tuple[str, float | None]] = []
    for item in _to_iterable_records(rec_res):
        text, score = _record_to_text_score(item)
        if text is None:
            continue
        pairs.append((text, score))
    return pairs


def _extract_table_score_pairs(table_res: Any) -> list[tuple[str, float | None]]:
    pairs: list[tuple[str, float | None]] = []
    for item in _to_iterable_records(table_res):
        if isinstance(item, dict):
            rec_info = item.get("rec") or item.get("text")
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            rec_info = item[1]
        else:
            rec_info = None
        text, score = _record_to_text_score(rec_info)
        if text is None:
            continue
        pairs.append((text, score))
    return pairs


def _to_iterable_records(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        if len(value) == 2 and not isinstance(value[0], (list, tuple, dict)):
            return [value]
        return list(value)
    return [value]


def _record_to_text_score(record: Any) -> tuple[str | None, float | None]:
    if record is None:
        return None, None
    if isinstance(record, dict):
        text = record.get("text") or record.get("content")
        score = _coerce_float(record.get("score"))
        return (str(text), score) if text is not None else (None, None)
    if isinstance(record, (list, tuple)) and len(record) >= 2:
        text = record[0]
        score = _coerce_float(record[1])
        return (str(text), score) if text is not None else (None, None)
    return None, None


def _write_doc_summary(
    base_dir: str,
    file_name: str,
    middle_json: dict[str, Any],
    stats: dict[str, Any],
) -> None:
    safe_name = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in file_name) or "unnamed"
    doc_dir = Path(base_dir) / safe_name
    doc_dir.mkdir(parents=True, exist_ok=True)
    summary_path = doc_dir / "summary.json"
    summary_payload = {
        "file_name": file_name,
        "stats": stats,
        "page_block_summary": _summarize_page_blocks(middle_json),
        "filtered_blocks": stats.get("filtered_blocks", []),
    }
    summary_path.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _summarize_page_blocks(middle_json: dict[str, Any]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for page_info in middle_json.get("pdf_info", []):
        para_types: list[str] = []
        discarded_types: list[str] = []
        for block in page_info.get("para_blocks", []):
            para_types.append(str(block.get("type", "")))
            if isinstance(block.get("blocks"), list):
                para_types.extend(str(sub_block.get("type", "")) for sub_block in block["blocks"])
        for block in page_info.get("discarded_blocks", []):
            discarded_types.append(str(block.get("type", "")))
        summaries.append(
            {
                "page_idx": page_info.get("page_idx"),
                "para_block_types": para_types,
                "discarded_block_types": discarded_types,
            }
        )
    return summaries


def _extract_block_content(block: dict[str, Any], vlm_type: str) -> str:
    if vlm_type == "table":
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                if span.get("type") == ContentType.TABLE and span.get("html"):
                    return str(span["html"])
        return ""

    if vlm_type == "equation":
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                if span.get("type") == ContentType.INTERLINE_EQUATION and span.get("content"):
                    return str(span["content"])
        return ""

    parts: list[str] = []
    for line in block.get("lines", []):
        line_parts: list[str] = []
        for span in line.get("spans", []):
            if span.get("type") == ContentType.TEXT and span.get("content"):
                line_parts.append(str(span["content"]))
        if line_parts:
            parts.append("".join(line_parts))
    return "\n".join(parts).strip()


def _is_nontext_vlm_acceptable(vlm_text: str, original_text: str, min_ratio: float) -> bool:
    vlm_len = len(vlm_text.strip())
    original_len = len(original_text.strip())
    if original_len == 0:
        return vlm_len > 0
    if vlm_len == 0:
        return False
    ratio = max(0.0, min(1.0, min_ratio))
    return vlm_len >= max(16, int(original_len * ratio))


def _is_text_vlm_acceptable(vlm_text: str, original_text: str, min_ratio: float) -> bool:
    original = original_text.strip()
    candidate = vlm_text.strip()
    if not original:
        return bool(candidate)
    if not candidate:
        return False

    original_len = len(original)
    candidate_len = len(candidate)
    ratio = max(0.0, min(1.0, min_ratio))
    if candidate_len < max(2, int(original_len * ratio)):
        return False

    original_digit_count = sum(ch.isdigit() for ch in original)
    candidate_digit_count = sum(ch.isdigit() for ch in candidate)
    if original_digit_count >= 4 and candidate_digit_count == 0:
        return False

    original_cjk_count = sum("\u4e00" <= ch <= "\u9fff" for ch in original)
    candidate_cjk_count = sum("\u4e00" <= ch <= "\u9fff" for ch in candidate)
    if original_cjk_count >= 2 and candidate_cjk_count == 0:
        return False

    formula_markers = ["\\(", "\\)", "\\frac", "{", "}", "="]
    candidate_formula_hits = sum(marker in candidate for marker in formula_markers)
    original_formula_hits = sum(marker in original for marker in formula_markers)
    if candidate_formula_hits >= 2 and original_formula_hits == 0:
        return False

    return True


def _is_low_information_text(text: str) -> bool:
    normalized = "".join(ch for ch in text.strip() if not ch.isspace())
    if not normalized:
        return True
    if len(normalized) <= 1:
        return True

    meaningful_count = 0
    for ch in normalized:
        is_cjk = "\u4e00" <= ch <= "\u9fff"
        if ch.isdigit() or ch.isalpha() or is_cjk:
            meaningful_count += 1
    if meaningful_count <= 1:
        return True

    punctuation_only = all(
        not (ch.isdigit() or ch.isalpha() or ("\u4e00" <= ch <= "\u9fff"))
        for ch in normalized
    )
    return punctuation_only
