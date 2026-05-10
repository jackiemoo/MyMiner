from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import re
import time
from typing import Any

from loguru import logger
from openai import OpenAI
from PIL import Image

from hybridocr.utils.pdf_reader import image_to_b64str

from .schemas import FallbackConfig


@dataclass
class FallbackResult:
    """单个 block 的 fallback 结果。"""

    text: str
    elapsed_ms: float | None = None
    raw_response: Any | None = None


class OpenAIFallbackRunner:
    """基于 OpenAI 兼容接口的 block 级 fallback 识别器。"""

    def __init__(self, config: FallbackConfig) -> None:
        self.config = FallbackConfig(
            model_url=self._normalize_base_url(config.model_url),
            api_key=config.api_key,
            model_name=config.model_name,
            timeout=float(config.timeout),
            max_completion_tokens=int(config.max_completion_tokens),
            temperature=float(config.temperature),
            max_concurrency=max(1, int(config.max_concurrency)),
        )
        self._client = OpenAI(
            api_key=self.config.api_key or "EMPTY",
            base_url=self.config.model_url,
            timeout=self.config.timeout,
        )
        self._resolved_model_name = self.config.model_name

    @property
    def resolved_model_name(self) -> str | None:
        return self._resolved_model_name

    def batch_extract(
        self,
        images: list[Image.Image],
        block_types: list[str],
        lang: str | None = None,
        custom_prompt: str | None = None,
    ) -> list[FallbackResult | None]:
        if not images:
            return []

        # 先在主线程解析模型名，避免并发线程重复探测 /v1/models。
        self._get_model_name()
        results: list[FallbackResult | None] = [None] * len(images)
        max_workers = min(len(images), max(1, int(self.config.max_concurrency)))
        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="fallback") as executor:
            future_to_index = {
                executor.submit(
                    self.extract,
                    image=image,
                    block_type=block_type,
                    lang=lang,
                    custom_prompt=custom_prompt,
                ): index
                for index, (image, block_type) in enumerate(zip(images, block_types))
            }
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                try:
                    results[index] = future.result()
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "fallback 识别失败, block_type={}, model={}, error={}",
                        block_types[index],
                        self.resolved_model_name or self.config.model_name or "",
                        exc,
                    )
                    results[index] = None
        return results

    def extract(
        self,
        image: Image.Image,
        block_type: str,
        lang: str | None = None,
        custom_prompt: str | None = None,
    ) -> FallbackResult:
        started_at = time.perf_counter()
        model_name = self._get_model_name()
        prompt = custom_prompt.strip() if isinstance(custom_prompt, str) and custom_prompt.strip() else self._build_prompt(block_type=block_type, lang=lang)
        image_data_url = self._build_image_data_url(image)
        response = self._client.chat.completions.create(
            model=model_name,
            max_tokens=self.config.max_completion_tokens,
            temperature=self.config.temperature,
            extra_body={
                "chat_template_kwargs": {
                    "enable_thinking": False,
                },
            },
            stream=False,
            messages=[
                {
                    "role": "system",
                    "content": "你是一个文档 OCR 助手。只识别图片内容并返回识别结果本身，不要解释，不要添加额外说明。",
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": image_data_url},
                        },
                    ],
                },
            ],
        )
        text = self._extract_response_text(response).strip()
        text = self._strip_thinking_content(text)
        elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        return FallbackResult(text=text, elapsed_ms=elapsed_ms, raw_response=response)

    def _get_model_name(self) -> str:
        if self._resolved_model_name:
            return self._resolved_model_name

        try:
            models = self._client.models.list()
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                f"无法从 fallback 服务 {self.config.model_url} 获取模型列表，请显式传入 fallback_model_name。原始错误: {exc}"
            ) from exc

        data = getattr(models, "data", None) or []
        for item in data:
            model_id = getattr(item, "id", None)
            if model_id:
                self._resolved_model_name = str(model_id)
                logger.info("fallback 自动探测到模型: {}", self._resolved_model_name)
                return self._resolved_model_name

        raise ValueError(
            f"fallback 服务 {self.config.model_url} 未返回可用模型，请检查服务地址或显式传入 fallback_model_name"
        )

    @staticmethod
    def _normalize_base_url(model_url: str) -> str:
        normalized = model_url.strip().rstrip("/")
        if not normalized:
            raise ValueError("fallback_model_url 不能为空")
        if normalized.endswith("/v1"):
            return normalized
        return f"{normalized}/v1"

    @staticmethod
    def _build_prompt(block_type: str, lang: str | None) -> str:
        language_hint = lang or "auto"
        return (
            "请识别这张文档块图片中的正文内容，并严格只输出识别文本。\n"
            f"块类型: {block_type}\n"
            f"语言提示: {language_hint}\n"
            "要求：\n"
            "1. 按自然阅读顺序输出。\n"
            "2. 保留必要换行。\n"
            "3. 不要补充图片中不存在的内容。\n"
            "4. 如果无法识别或图片基本为空，请返回空字符串。\n"
            "5. 不要输出解释、标签或 Markdown 代码块。"
        )

    @staticmethod
    def _extract_response_text(response: Any) -> str:
        choices = getattr(response, "choices", None) or []
        if not choices:
            return ""

        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)
        if isinstance(content, str):
            return content

        if isinstance(content, list):
            text_parts: list[str] = []
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text")
                    if text:
                        text_parts.append(str(text))
                    continue
                text = getattr(item, "text", None)
                if text:
                    text_parts.append(str(text))
            return "".join(text_parts)

        return ""

    @staticmethod
    def _strip_thinking_content(text: str) -> str:
        if not text:
            return ""
        cleaned = text
        cleaned = re.sub(r"<think>[\s\S]*?</think>", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"<\|begin_of_thought\|>[\s\S]*?<\|end_of_thought\|>", "", cleaned, flags=re.IGNORECASE)
        return cleaned.strip()

    @staticmethod
    def _build_image_data_url(image: Image.Image) -> str:
        data_url = image_to_b64str(image, image_format="JPEG")
        if isinstance(data_url, str) and data_url.startswith("data:image/"):
            return data_url
        return f"data:image/jpeg;base64,{data_url}"





