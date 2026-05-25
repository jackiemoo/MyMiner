from __future__ import annotations

import argparse
import json
from pathlib import Path

import requests


def main() -> None:
    parser = argparse.ArgumentParser(description="调用 mineru-custom-vlm-layout-api 示例脚本")
    parser.add_argument("--url", default="http://127.0.0.1:8002/custom/vlm_layout_atom_parse", help="接口地址")
    parser.add_argument("--file", required=True, help="输入 pdf/图片路径")
    parser.add_argument("--lang", default="ch", help="语言")
    parser.add_argument(
        "--vlm-backend",
        default="http-client",
        choices=["auto-engine", "http-client", "vllm-engine", "lmdeploy-engine"],
        help="VLM backend",
    )
    parser.add_argument("--vlm-model-path", default=None, help="本地 VLM 模型目录")
    parser.add_argument("--vlm-server-url", default="http://127.0.0.1:8001", help="远程 VLM 服务地址，仅 http-client 生效")
    parser.add_argument("--text-score-threshold", type=float, default=0.8, help="文本块 atom score 阈值")
    parser.add_argument("--table-score-threshold", type=float, default=0.7, help="表格块 atom score 阈值")
    parser.add_argument("--equation-score-threshold", type=float, default=0.5, help="公式块 atom score 阈值")
    parser.add_argument("--char-score-threshold", type=float, default=0.9, help="字符级 atom score 阈值")
    parser.add_argument("--char-score-retry-scale", type=float, default=2.0, help="字符低分触发后的 block 图片放大倍数")
    parser.add_argument("--char-score-retry-chars", default="0,O,o,1,I,l", help="字符低分重试触发字符集合，使用英文逗号分隔；为空表示任意有效低分字符都触发")
    parser.add_argument(
        "--char-score-retry-model",
        default="inner_vlm",
        choices=["inner_vlm", "fallback_model", "native"],
        help="字符低分重识别模型",
    )
    parser.add_argument("--char-score-retry-dump-enable", action="store_true", help="保存字符低分重识别临时图片")
    parser.add_argument("--enable-fallback", action="store_true", help="启用低分 fallback")
    parser.add_argument("--fallback-backend", default="none", help="fallback backend，支持 none / ocr / qwen")
    parser.add_argument("--fallback-model-url", default=None, help="Qwen 兼容 fallback 服务地址")
    parser.add_argument("--fallback-api-key", default=None, help="fallback 服务 API Key")
    parser.add_argument("--fallback-model-name", default=None, help="fallback 模型名，可选")
    parser.add_argument("--fallback-timeout", type=float, default=900.0, help="fallback 请求超时（秒）")
    parser.add_argument("--fallback-max-completion-tokens", type=int, default=2048, help="fallback 最大输出 token")
    parser.add_argument("--fallback-temperature", type=float, default=0.0, help="fallback temperature")
    parser.add_argument("--fallback-max-concurrency", type=int, default=4, help="fallback 并发数")
    parser.add_argument("--save-block-crops", action="store_true", help="保存送入 VLM 前的裁剪子图")
    parser.add_argument("--crop-dump-dir", default=None, help="裁剪子图输出目录")
    parser.add_argument("--disable-native-resize-preprocess", action="store_true", help="关闭原生 resize_by_need 预处理")
    parser.add_argument("--min-image-edge", type=int, default=28, help="block 子图最短边下限")
    parser.add_argument("--max-image-edge-ratio", type=float, default=50.0, help="block 子图最大长宽比")
    parser.add_argument("--debug", action="store_true", help="返回 block 级调试信息")
    parser.add_argument("--return-middle-json", action="store_true", help="返回 middle_json")
    args = parser.parse_args()

    file_path = Path(args.file)
    if not file_path.exists():
        raise FileNotFoundError(f"file not found: {file_path}")

    with open(file_path, "rb") as f:
        files = [("files", (file_path.name, f, "application/octet-stream"))]
        data = {
            "lang": args.lang,
            "formula_enable": "true",
            "table_enable": "true",
            "vlm_backend": args.vlm_backend,
            "vlm_model_path": args.vlm_model_path or "",
            "vlm_server_url": args.vlm_server_url or "",
            "text_score_threshold": str(args.text_score_threshold),
            "table_score_threshold": str(args.table_score_threshold),
            "equation_score_threshold": str(args.equation_score_threshold),
            "char_score_threshold": str(args.char_score_threshold),
            "char_score_retry_scale": str(args.char_score_retry_scale),
            "char_score_retry_model": args.char_score_retry_model,
            "char_score_retry_chars": args.char_score_retry_chars,
            "char_score_retry_dump_enable": "true" if args.char_score_retry_dump_enable else "false",
            "enable_fallback": "true" if args.enable_fallback else "false",
            "fallback_backend": args.fallback_backend,
            "fallback_model_url": args.fallback_model_url or "",
            "fallback_api_key": args.fallback_api_key or "",
            "fallback_model_name": args.fallback_model_name or "",
            "fallback_timeout": str(args.fallback_timeout),
            "fallback_max_completion_tokens": str(args.fallback_max_completion_tokens),
            "fallback_temperature": str(args.fallback_temperature),
            "fallback_max_concurrency": str(args.fallback_max_concurrency),
            "save_block_crops": "true" if args.save_block_crops else "false",
            "crop_dump_dir": args.crop_dump_dir or "",
            "enable_native_resize_preprocess": "false" if args.disable_native_resize_preprocess else "true",
            "min_image_edge": str(args.min_image_edge),
            "max_image_edge_ratio": str(args.max_image_edge_ratio),
            "debug": "true" if args.debug else "false",
            "return_md": "true",
            "return_middle_json": "true" if args.return_middle_json else "false",
        }
        resp = requests.post(args.url, files=files, data=data, timeout=900)
    resp.raise_for_status()

    payload = resp.json()
    print(json.dumps({"code": payload.get("code"), "message": payload.get("message")}, ensure_ascii=False, indent=2))
    for item in payload.get("results", []):
        print("=" * 72)
        print(f"file_name: {item.get('file_name')}")
        print("stats:")
        print(json.dumps(item.get("stats", {}), ensure_ascii=False, indent=2))
        debug_blocks = item.get("debug_blocks") or []
        print(f"debug_blocks: {len(debug_blocks)}")
        md = item.get("markdown") or ""
        print(f"markdown_preview: {md[:300].replace(chr(10), ' ')}")


if __name__ == "__main__":
    main()
