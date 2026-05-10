from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class FallbackConfig:
    """外部 fallback 模型配置。"""

    model_url: str
    api_key: str | None = None
    model_name: str | None = None
    timeout: float = 60.0
    max_completion_tokens: int = 2048
    temperature: float = 0.0
    max_concurrency: int = 4


@dataclass
class InferTarget:
    """待识别 block 的统一描述。"""

    key: str
    page_idx: int
    bbox: list[float] | list[int]
    block_type: str
    vlm_type: str
    score: float
    original_content: str
    block_ref: dict[str, Any]


@dataclass
class DocumentParseResult:
    """单文档解析输出。"""

    file_name: str
    md: str | None
    middle_json: dict[str, Any] | None
    stats: dict[str, Any]
    debug_blocks: list[dict[str, Any]] | None = None





