from __future__ import annotations

from collections import defaultdict
import os
import json
from pathlib import Path
from uuid import uuid4
from typing import Any

from PIL import Image
from loguru import logger

from mineru.backend.pipeline.model_json_to_middle_json import result_to_middle_json
from mineru.backend.pipeline.para_split import para_split
from mineru.backend.pipeline.pipeline_analyze import doc_analyze as pipeline_doc_analyze
from mineru.backend.pipeline.pipeline_middle_json_mkcontent import union_make as pipeline_union_make
from mineru.backend.vlm.vlm_analyze import ModelSingleton as VLMModelSingleton
from mineru.data.data_reader_writer import DummyDataWriter
from mineru.utils.engine_utils import get_vlm_engine
from mineru.utils.enum_class import ContentType, MakeMode

from .fallback_runner import OpenAIFallbackRunner
from .schemas import DocumentParseResult, FallbackConfig, InferTarget


TEXT_BLOCK_TYPES = {
    "text",
    "title",
    "ref_text",
    "list",
    "index",
    "discarded",
    "image_caption",
    "image_footnote",
    "table_caption",
    "table_footnote",
    "code_caption",
    "header",
    "footer",
    "page_number",
    "page_footnote",
    "aside_text",
}

TABLE_BLOCK_TYPES = {"table_body"}
EQUATION_BLOCK_TYPES = {"interline_equation"}


def run_pipeline_vlm_parse(
    pdf_file_names: list[str],
    pdf_bytes_list: list[bytes],
    lang_list: list[str],
    parse_method: str = "auto",
    formula_enable: bool = True,
    table_enable: bool = True,
    vlm_backend: str = "auto-engine",
    vlm_model_path: str | None = None,
    vlm_server_url: str | None = None,
    pipeline_score_threshold: float = 0.3,
    fallback_score_threshold: float | None = None,
    enable_fallback: bool = False,
    fallback_model_url: str | None = None,
    fallback_api_key: str | None = None,
    fallback_model_name: str | None = None,
    fallback_timeout: float = 60.0,
    debug: bool = False,
    return_md: bool = True,
    return_middle_json: bool = True,
    enable_table_blocks: bool = True,
    enable_equation_blocks: bool = True,
    enable_table_region_merge: bool = True,
    save_block_crops: bool = False,
    crop_dump_dir: str | None = None,
    vlm_kwargs: dict[str, Any] | None = None,
) -> list[DocumentParseResult]:
    """
    执行自定义解析链路:
    pipeline(layout) -> block裁图 -> VLM二阶段识别 -> 低分fallback -> 回填 -> markdown
    """
    vlm_kwargs = vlm_kwargs or {}
    resolved_fallback_score_threshold = (
        float(fallback_score_threshold)
        if fallback_score_threshold is not None
        else float(pipeline_score_threshold)
    )

    infer_results, all_image_lists, all_pdf_docs, langs, ocr_enabled_list = pipeline_doc_analyze(
        pdf_bytes_list=pdf_bytes_list,
        lang_list=lang_list,
        parse_method=parse_method,
        formula_enable=formula_enable,
        table_enable=table_enable,
    )

    normalized_backend = _normalize_vlm_backend(vlm_backend)
    fallback_runner = None
    if enable_fallback:
        if not fallback_model_url:
            raise ValueError("启用 fallback 时必须提供 fallback_model_url")
        fallback_runner = OpenAIFallbackRunner(
            FallbackConfig(
                model_url=fallback_model_url,
                api_key=fallback_api_key,
                model_name=fallback_model_name,
                timeout=fallback_timeout,
            )
        )
    logger.info(
        "custom pipeline_vlm_parse init vlm predictor, backend={}, model_path={}, server_url={}, model_source={}, fallback_enabled={}, fallback_model_url={}, fallback_model_name={}",
        normalized_backend,
        vlm_model_path,
        vlm_server_url if normalized_backend.endswith("client") else None,
        os.getenv("MINERU_MODEL_SOURCE", "huggingface"),
        enable_fallback,
        fallback_model_url,
        fallback_model_name,
    )

    if normalized_backend.endswith("client") and not vlm_server_url:
        raise ValueError("当 vlm_backend 为 http-client 或 vlm-http-client 时，必须提供 vlm_server_url")

    try:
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

    results: list[DocumentParseResult] = []
    request_crop_dir = _prepare_crop_dump_dir(crop_dump_dir) if save_block_crops else None
    for idx, file_name in enumerate(pdf_file_names):
        model_list = infer_results[idx]
        images_list = all_image_lists[idx]
        pdf_doc = all_pdf_docs[idx]
        lang = langs[idx]
        ocr_enable = ocr_enabled_list[idx]

        middle_json = result_to_middle_json(
            model_list,
            images_list,
            pdf_doc,
            DummyDataWriter(),
            lang=lang,
            ocr_enable=ocr_enable,
            formula_enabled=formula_enable,
        )

        # 明确丢弃 pipeline 已填入的 content，仅保留 layout 结构、
        # bbox/type/score/reading order 等中间信息。
        _clear_pipeline_content(middle_json)

        stats, debug_blocks = _replace_content_with_vlm_and_fallback(
            middle_json=middle_json,
            images_list=images_list,
            predictor=predictor,
            fallback_runner=fallback_runner,
            file_name=file_name,
            lang=lang,
            fallback_score_threshold=resolved_fallback_score_threshold,
            enable_fallback=enable_fallback,
            enable_table_blocks=enable_table_blocks,
            enable_equation_blocks=enable_equation_blocks,
            enable_table_region_merge=enable_table_region_merge,
            save_block_crops=save_block_crops,
            crop_dump_dir=request_crop_dir,
            debug=debug,
        )

        # 重新分段，确保 markdown 生成使用的是回填后的 preproc_blocks。
        para_split(middle_json["pdf_info"])

        md = None
        if return_md:
            md = pipeline_union_make(
                middle_json["pdf_info"],
                MakeMode.MM_MD,
                img_buket_path="images",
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


def _clear_pipeline_content(middle_json: dict[str, Any]) -> None:
    for page_info in middle_json.get("pdf_info", []):
        for block in page_info.get("preproc_blocks", []):
            _clear_block_content_recursive(block)
        for block in page_info.get("discarded_blocks", []):
            _clear_block_content_recursive(block)
        # para_blocks 是由 preproc_blocks 派生出的旧结果，直接丢弃，
        # 后续会基于新的 content 重新 para_split。
        page_info["para_blocks"] = []


def _clear_block_content_recursive(block: dict[str, Any]) -> None:
    if isinstance(block.get("blocks"), list):
        for sub_block in block["blocks"]:
            _clear_block_content_recursive(sub_block)

    for line in block.get("lines", []):
        for span in line.get("spans", []):
            _clear_span_payload(span)


def _clear_span_payload(span: dict[str, Any]) -> None:
    span_type = span.get("type")
    if span_type == ContentType.TEXT:
        span["content"] = ""
        return
    if span_type == ContentType.TABLE:
        span["html"] = ""
        return
    if span_type == ContentType.INTERLINE_EQUATION:
        span["content"] = ""
        return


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
            " 可选值示例: auto-engine / vlm-auto-engine / http-client / vlm-http-client / vllm-engine / lmdeploy-engine / transformers"
        )
    if backend.endswith("async-engine"):
        raise ValueError(f"backend `{backend}` 不支持同步 batch_content_extract，请使用非 async 引擎")
    return backend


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


def _replace_content_with_vlm_and_fallback(
    middle_json: dict[str, Any],
    images_list: list[dict[str, Any]],
    predictor,
    fallback_runner: OpenAIFallbackRunner | None,
    file_name: str,
    lang: str,
    fallback_score_threshold: float,
    enable_fallback: bool,
    enable_table_blocks: bool,
    enable_equation_blocks: bool,
    enable_table_region_merge: bool,
    save_block_crops: bool,
    crop_dump_dir: str | None,
    debug: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    targets: list[InferTarget] = []

    # 只从 preproc/discarded 收集候选，确保 layout 来自 pipeline，
    # 而不是使用已经混入 pipeline content 的 para_blocks。
    for page_info in middle_json.get("pdf_info", []):
        page_idx = page_info["page_idx"]
        for block in _iter_candidate_blocks(page_info.get("preproc_blocks", [])):
            target = _build_target(
                page_idx=page_idx,
                block=block,
                enable_table_blocks=enable_table_blocks,
                enable_equation_blocks=enable_equation_blocks,
            )
            if target is not None:
                targets.append(target)
        for block in _iter_candidate_blocks(page_info.get("discarded_blocks", [])):
            target = _build_target(
                page_idx=page_idx,
                block=block,
                enable_table_blocks=enable_table_blocks,
                enable_equation_blocks=enable_equation_blocks,
            )
            if target is not None:
                targets.append(target)

    if not targets:
        return (
            {
                "total_targets": 0,
                "vlm_used": 0,
                "fallback_model_used": 0,
                "table_merge_used": 0,
                "fallback_triggered": 0,
                "fallback_success": 0,
                "fallback_failed": 0,
                "crop_dump_dir": crop_dump_dir,
                "pipeline_score_threshold": fallback_score_threshold,
                "fallback_score_threshold": fallback_score_threshold,
                "fallback_enabled": enable_fallback,
                "fallback_model_name": fallback_runner.resolved_model_name if fallback_runner else None,
                "enable_table_region_merge": enable_table_region_merge,
                "table_merge_groups": 0,
                "enabled_block_groups": _enabled_block_groups(enable_table_blocks, enable_equation_blocks),
                "by_type": {},
            },
            [],
        )

    vlm_images = [
        _crop_block(
            image_dict=images_list[target.page_idx],
            bbox=target.bbox,
            vlm_type=target.vlm_type,
        )
        for target in targets
    ]
    if save_block_crops and crop_dump_dir:
        _dump_block_crops(
            base_dir=crop_dump_dir,
            file_name=file_name,
            targets=targets,
            images=vlm_images,
            tag="block",
        )
    vlm_types = [target.vlm_type for target in targets]
    vlm_contents = predictor.batch_content_extract(images=vlm_images, types=vlm_types)
    vlm_text_map: dict[int, str] = {}
    for index, content in enumerate(vlm_contents):
        if content is None:
            continue
        normalized = str(content).strip()
        if normalized:
            vlm_text_map[index] = normalized

    table_merge_jobs, table_merge_meta = _plan_table_merge_jobs(targets, enable_table_region_merge)
    table_merge_result_map: dict[int, str] = {}
    if table_merge_jobs:
        merge_images = [
            _crop_block(
                image_dict=images_list[job["page_idx"]],
                bbox=job["bbox"],
                vlm_type="table",
            )
            for job in table_merge_jobs
        ]
        if save_block_crops and crop_dump_dir:
            _dump_table_merge_crops(
                base_dir=crop_dump_dir,
                file_name=file_name,
                merge_jobs=table_merge_jobs,
                merge_images=merge_images,
            )
        merge_contents = predictor.batch_content_extract(images=merge_images, types=["table"] * len(merge_images))
        for job, merged in zip(table_merge_jobs, merge_contents):
            if merged is None:
                continue
            merged_text = str(merged).strip()
            if merged_text:
                table_merge_result_map[int(job["group_id"])] = merged_text

    final_map: dict[str, tuple[str, str]] = {}
    stats_by_type: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "total": 0,
            "vlm": 0,
            "fallback_model": 0,
            "table_merge": 0,
            "fallback_triggered": 0,
            "fallback_success": 0,
            "fallback_failed": 0,
        }
    )
    debug_blocks: list[dict[str, Any]] = []
    vlm_used = 0
    fallback_model_used = 0
    table_merge_used = 0
    fallback_triggered_count = 0
    fallback_success_count = 0
    fallback_failed_count = 0

    fallback_index_to_pos: dict[int, int] = {}
    fallback_results: list[Any | None] = []
    if enable_fallback and fallback_runner:
        fallback_candidate_indices = [
            index
            for index, target in enumerate(targets)
            if target.vlm_type == "text" and target.score < fallback_score_threshold
        ]
        if fallback_candidate_indices:
            fallback_images = [vlm_images[index] for index in fallback_candidate_indices]
            fallback_block_types = [targets[index].block_type for index in fallback_candidate_indices]
            fallback_results = fallback_runner.batch_extract(
                images=fallback_images,
                block_types=fallback_block_types,
                lang=lang,
            )
            fallback_index_to_pos = {
                target_index: result_pos
                for result_pos, target_index in enumerate(fallback_candidate_indices)
            }

    for index, (target, vlm_content) in enumerate(zip(targets, vlm_contents)):
        stats_by_type[target.vlm_type]["total"] += 1
        score_low = target.score < fallback_score_threshold
        fallback_triggered = index in fallback_index_to_pos
        merge_meta = table_merge_meta.get(index)
        table_group_id = int(merge_meta["group_id"]) if merge_meta else None
        table_role = str(merge_meta["role"]) if merge_meta else None

        if table_group_id is not None and table_group_id in table_merge_result_map:
            if table_role == "anchor":
                final_content = table_merge_result_map[table_group_id]
                source = "table_merge"
                table_merge_used += 1
                stats_by_type[target.vlm_type]["table_merge"] += 1
            else:
                final_content = ""
                source = "table_merge_member_suppressed"
            _set_block_content(target.block_ref, final_content, target.vlm_type)
            final_map[target.key] = (final_content, target.vlm_type)
            if debug:
                debug_blocks.append(
                    {
                        "block_key": target.key,
                        "page_idx": target.page_idx,
                        "block_type": target.block_type,
                        "vlm_type": target.vlm_type,
                        "score": target.score,
                        "pipeline_score_threshold": fallback_score_threshold,
                        "fallback_score_threshold": fallback_score_threshold,
                        "fallback_triggered": fallback_triggered,
                        "fallback_model_name": fallback_runner.resolved_model_name if fallback_runner else None,
                        "source": source,
                        "final_source": source,
                        "bbox": target.bbox,
                        "table_merge_group_id": table_group_id,
                        "table_merge_role": table_role,
                        "vlm_content_preview": _preview(vlm_content),
                        "fallback_content_preview": "",
                        "final_content_preview": _preview(final_content),
                        "fallback_eligible": target.vlm_type == "text" and score_low,
                    }
                )
            continue

        vlm_text = vlm_text_map.get(index)
        if vlm_text:
            final_content = vlm_text
            source = "vlm"
            vlm_used += 1
            stats_by_type[target.vlm_type]["vlm"] += 1
        else:
            final_content = ""
            source = "vlm_empty"

        fallback_content = ""
        if fallback_triggered:
            fallback_triggered_count += 1
            stats_by_type[target.vlm_type]["fallback_triggered"] += 1
            fallback_result_pos = fallback_index_to_pos[index]
            fallback_result = fallback_results[fallback_result_pos] if fallback_result_pos < len(fallback_results) else None
            if fallback_result and fallback_result.text.strip():
                fallback_content = fallback_result.text.strip()
                final_content = fallback_content
                source = "fallback"
                fallback_model_used += 1
                fallback_success_count += 1
                stats_by_type[target.vlm_type]["fallback_model"] += 1
                stats_by_type[target.vlm_type]["fallback_success"] += 1
            else:
                fallback_failed_count += 1
                stats_by_type[target.vlm_type]["fallback_failed"] += 1

        _set_block_content(target.block_ref, final_content, target.vlm_type)
        final_map[target.key] = (final_content, target.vlm_type)
        if debug:
            debug_blocks.append(
                {
                    "block_key": target.key,
                    "page_idx": target.page_idx,
                    "block_type": target.block_type,
                    "vlm_type": target.vlm_type,
                    "score": target.score,
                    "pipeline_score_threshold": fallback_score_threshold,
                    "fallback_score_threshold": fallback_score_threshold,
                    "fallback_triggered": fallback_triggered,
                    "fallback_model_name": fallback_runner.resolved_model_name if fallback_runner else None,
                    "source": source,
                    "final_source": source,
                    "bbox": target.bbox,
                    "table_merge_group_id": table_group_id,
                    "table_merge_role": table_role,
                    "vlm_content_preview": _preview(vlm_content),
                    "fallback_content_preview": _preview(fallback_content),
                    "final_content_preview": _preview(final_content),
                    "fallback_eligible": target.vlm_type == "text" and score_low,
                }
            )

    # 同步回填 discarded_blocks，并清空旧 para_blocks，确保后续 para_split
    # 完全基于新的 preproc/discarded content 重新生成结构。
    for page_info in middle_json.get("pdf_info", []):
        page_info["para_blocks"] = []
        page_idx = page_info["page_idx"]
        for block in _iter_candidate_blocks(page_info.get("discarded_blocks", [])):
            key = _block_key(page_idx, block)
            if key in final_map:
                final_content, vlm_type = final_map[key]
                _set_block_content(block, final_content, vlm_type)

    return (
        {
            "total_targets": len(targets),
            "vlm_used": vlm_used,
            "fallback_model_used": fallback_model_used,
            "table_merge_used": table_merge_used,
            "fallback_triggered": fallback_triggered_count,
            "fallback_success": fallback_success_count,
            "fallback_failed": fallback_failed_count,
            "crop_dump_dir": crop_dump_dir,
            "pipeline_score_threshold": fallback_score_threshold,
            "fallback_score_threshold": fallback_score_threshold,
            "fallback_enabled": enable_fallback,
            "fallback_model_name": fallback_runner.resolved_model_name if fallback_runner else None,
            "enable_table_region_merge": enable_table_region_merge,
            "table_merge_groups": len(table_merge_jobs),
            "enabled_block_groups": _enabled_block_groups(enable_table_blocks, enable_equation_blocks),
            "by_type": dict(stats_by_type),
        },
        debug_blocks,
    )


def _plan_table_merge_jobs(
    targets: list[InferTarget],
    enable_table_region_merge: bool,
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    if not enable_table_region_merge:
        return [], {}

    table_indices_by_page: dict[int, list[int]] = defaultdict(list)
    for index, target in enumerate(targets):
        if target.vlm_type == "table":
            table_indices_by_page[target.page_idx].append(index)

    jobs: list[dict[str, Any]] = []
    meta: dict[int, dict[str, Any]] = {}
    group_id = 0

    for page_idx, indices in table_indices_by_page.items():
        if len(indices) <= 1:
            continue
        sorted_indices = sorted(indices, key=lambda i: (targets[i].bbox[1], targets[i].bbox[0]))
        groups: list[list[int]] = []
        for index in sorted_indices:
            placed = False
            for group in groups:
                if _is_table_neighbor(targets[index].bbox, _group_bbox_union(group, targets)):
                    group.append(index)
                    placed = True
                    break
            if not placed:
                groups.append([index])

        for group in groups:
            if len(group) <= 1:
                continue
            group_id += 1
            union_bbox = _group_bbox_union(group, targets)
            anchor_index = sorted(group, key=lambda i: (targets[i].bbox[1], targets[i].bbox[0]))[0]
            jobs.append(
                {
                    "group_id": group_id,
                    "page_idx": page_idx,
                    "indices": group,
                    "bbox": union_bbox,
                }
            )
            for index in group:
                meta[index] = {
                    "group_id": group_id,
                    "role": "anchor" if index == anchor_index else "member",
                }

    return jobs, meta


def _group_bbox_union(indices: list[int], targets: list[InferTarget]) -> list[float]:
    x0 = min(float(targets[i].bbox[0]) for i in indices)
    y0 = min(float(targets[i].bbox[1]) for i in indices)
    x1 = max(float(targets[i].bbox[2]) for i in indices)
    y1 = max(float(targets[i].bbox[3]) for i in indices)
    return [x0, y0, x1, y1]


def _is_table_neighbor(bbox_a: list[float] | list[int], bbox_b: list[float] | list[int]) -> bool:
    ax0, ay0, ax1, ay1 = [float(v) for v in bbox_a]
    bx0, by0, bx1, by1 = [float(v) for v in bbox_b]

    width_a = max(1.0, ax1 - ax0)
    width_b = max(1.0, bx1 - bx0)
    height_a = max(1.0, ay1 - ay0)
    height_b = max(1.0, by1 - by0)

    x_overlap = min(ax1, bx1) - max(ax0, bx0)
    x_overlap_ratio = max(0.0, x_overlap) / max(1.0, min(width_a, width_b))
    center_x_a = (ax0 + ax1) / 2.0
    center_x_b = (bx0 + bx1) / 2.0
    center_x_gap = abs(center_x_a - center_x_b)
    width_ratio = min(width_a, width_b) / max(width_a, width_b)

    # 横向几乎不重叠且中心差异大，通常是左右并排的独立表，不合并。
    if x_overlap_ratio < 0.35 and center_x_gap > max(width_a, width_b) * 0.3:
        return False

    # 宽度差异过大时保守处理，避免把窄小摘要表并入宽主表。
    if width_ratio < 0.45 and x_overlap_ratio < 0.6:
        return False

    y_overlap = min(ay1, by1) - max(ay0, by0)
    if y_overlap > 0 and x_overlap_ratio >= 0.35:
        return True

    vertical_gap = max(by0 - ay1, ay0 - by1)
    max_gap = max(20.0, min(height_a, height_b) * 0.35)
    if vertical_gap > max_gap:
        return False

    return x_overlap_ratio >= 0.45 or center_x_gap <= min(width_a, width_b) * 0.2


def _enabled_block_groups(enable_table_blocks: bool, enable_equation_blocks: bool) -> list[str]:
    enabled = ["text"]
    if enable_table_blocks:
        enabled.append("table")
    if enable_equation_blocks:
        enabled.append("equation")
    return enabled


def _iter_candidate_blocks(blocks: list[dict[str, Any]]):
    for block in blocks:
        # 两层结构（例如 image/table/code）优先处理子块。
        if isinstance(block, dict) and isinstance(block.get("blocks"), list):
            for sub_block in block["blocks"]:
                yield sub_block
        else:
            yield block


def _build_target(
    page_idx: int,
    block: dict[str, Any],
    enable_table_blocks: bool,
    enable_equation_blocks: bool,
) -> InferTarget | None:
    block_type = str(block.get("type", ""))
    vlm_type = _infer_vlm_type(
        block_type,
        enable_table_blocks=enable_table_blocks,
        enable_equation_blocks=enable_equation_blocks,
    )
    if vlm_type is None:
        return None

    bbox = block.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        return None

    score = _extract_block_score(block)
    key = _block_key(page_idx, block)
    return InferTarget(
        key=key,
        page_idx=page_idx,
        bbox=bbox,
        block_type=block_type,
        vlm_type=vlm_type,
        score=score,
        original_content="",
        block_ref=block,
    )


def _infer_vlm_type(
    block_type: str,
    enable_table_blocks: bool,
    enable_equation_blocks: bool,
) -> str | None:
    if block_type in TEXT_BLOCK_TYPES:
        return "text"
    if enable_table_blocks and block_type in TABLE_BLOCK_TYPES:
        return "table"
    if enable_equation_blocks and block_type in EQUATION_BLOCK_TYPES:
        return "equation"
    return None


def _extract_block_score(block: dict[str, Any]) -> float:
    score = block.get("score")
    if isinstance(score, (float, int)):
        return float(score)
    for line in block.get("lines", []):
        for span in line.get("spans", []):
            span_score = span.get("score")
            if isinstance(span_score, (float, int)):
                return float(span_score)
    return 1.0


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


def _prepare_crop_dump_dir(crop_dump_dir: str | None) -> str:
    base_dir = crop_dump_dir or os.path.join(".", "output", "custom_api_crops")
    run_dir = os.path.join(base_dir, uuid4().hex)
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    logger.info("custom api crop dump dir: {}", run_dir)
    return run_dir


def _dump_block_crops(
    base_dir: str,
    file_name: str,
    targets: list[InferTarget],
    images: list[Image.Image],
    tag: str,
) -> None:
    safe_name = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in file_name) or "unnamed"
    doc_dir = Path(base_dir) / safe_name
    doc_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = doc_dir / "manifest.json"

    existing_items: list[dict[str, Any]] = []
    if manifest_path.exists():
        try:
            existing_items = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            existing_items = []

    new_items: list[dict[str, Any]] = []
    for idx, (target, image) in enumerate(zip(targets, images)):
        x0, y0, x1, y1 = [int(round(v)) if isinstance(v, (int, float)) else 0 for v in target.bbox]
        file_stem = f"{tag}_{idx:04d}_p{target.page_idx}_{target.vlm_type}_{x0}_{y0}_{x1}_{y1}"
        file_path = doc_dir / f"{file_stem}.png"
        image.save(file_path)
        new_items.append(
            {
                "kind": tag,
                "index": idx,
                "path": str(file_path),
                "page_idx": target.page_idx,
                "block_key": target.key,
                "block_type": target.block_type,
                "vlm_type": target.vlm_type,
                "score": target.score,
                "bbox": target.bbox,
            }
        )

    manifest_path.write_text(
        json.dumps(existing_items + new_items, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _dump_table_merge_crops(
    base_dir: str,
    file_name: str,
    merge_jobs: list[dict[str, Any]],
    merge_images: list[Image.Image],
) -> None:
    safe_name = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in file_name) or "unnamed"
    doc_dir = Path(base_dir) / safe_name
    doc_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = doc_dir / "manifest.json"

    existing_items: list[dict[str, Any]] = []
    if manifest_path.exists():
        try:
            existing_items = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            existing_items = []

    new_items: list[dict[str, Any]] = []
    for idx, (job, image) in enumerate(zip(merge_jobs, merge_images)):
        bbox = job.get("bbox", [0, 0, 0, 0])
        x0, y0, x1, y1 = [int(v) for v in bbox]
        group_id = int(job.get("group_id", 0))
        page_idx = int(job.get("page_idx", 0))
        file_stem = f"merge_{idx:04d}_g{group_id}_p{page_idx}_{x0}_{y0}_{x1}_{y1}"
        file_path = doc_dir / f"{file_stem}.png"
        image.save(file_path)
        new_items.append(
            {
                "kind": "table_merge",
                "index": idx,
                "path": str(file_path),
                "group_id": group_id,
                "page_idx": page_idx,
                "bbox": bbox,
                "indices": job.get("indices", []),
            }
        )

    manifest_path.write_text(
        json.dumps(existing_items + new_items, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
