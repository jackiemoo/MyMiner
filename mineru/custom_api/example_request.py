from __future__ import annotations

import argparse
import json
from pathlib import Path

import requests


def main() -> None:
    parser = argparse.ArgumentParser(description="调用 mineru-custom-api 示例脚本")
    parser.add_argument("--url", default="http://127.0.0.1:8001/custom/pipeline_vlm_parse", help="接口地址")
    parser.add_argument("--file", required=True, help="输入 pdf/图片路径")
    parser.add_argument("--lang", default="ch", help="语言")
    parser.add_argument("--pipeline-score-threshold", type=float, default=0.3, help="pipeline 分数阈值")
    parser.add_argument("--fallback-score-threshold", type=float, default=None, help="fallback 触发阈值，默认复用 pipeline-score-threshold")
    parser.add_argument("--vlm-backend", default="auto-engine", help="VLM backend")
    parser.add_argument("--vlm-model-path", default=None, help="本地 VLM 模型目录")
    parser.add_argument("--vlm-server-url", default=None, help="远程 VLM 服务地址，仅 http-client 生效")
    parser.add_argument("--enable-fallback", action="store_true", help="启用低分 fallback")
    parser.add_argument("--fallback-model-url", default=None, help="fallback OpenAI 兼容服务地址")
    parser.add_argument("--fallback-api-key", default=None, help="fallback 服务 API Key，可为空")
    parser.add_argument("--fallback-model-name", default=None, help="fallback 模型名，可为空")
    parser.add_argument("--fallback-timeout", type=float, default=60.0, help="fallback 请求超时")
    parser.add_argument("--disable-table-region-merge", action="store_true", help="关闭表格区域合并识别")
    parser.add_argument("--save-block-crops", action="store_true", help="保存送入 VLM 前的裁剪子图")
    parser.add_argument("--crop-dump-dir", default=None, help="裁剪子图输出目录")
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
            "parse_method": "auto",
            "formula_enable": "true",
            "table_enable": "true",
            "vlm_backend": args.vlm_backend,
            "vlm_model_path": args.vlm_model_path or "",
            "vlm_server_url": args.vlm_server_url or "",
            "pipeline_score_threshold": str(args.pipeline_score_threshold),
            "enable_fallback": "true" if args.enable_fallback else "false",
            "fallback_model_url": args.fallback_model_url or "",
            "fallback_api_key": args.fallback_api_key or "",
            "fallback_model_name": args.fallback_model_name or "",
            "fallback_timeout": str(args.fallback_timeout),
            "enable_table_region_merge": "false" if args.disable_table_region_merge else "true",
            "save_block_crops": "true" if args.save_block_crops else "false",
            "crop_dump_dir": args.crop_dump_dir or "",
            "debug": "true" if args.debug else "false",
            "return_md": "true",
            "return_middle_json": "true" if args.return_middle_json else "false",
        }
        if args.fallback_score_threshold is not None:
            data["fallback_score_threshold"] = str(args.fallback_score_threshold)
        resp = requests.post(args.url, files=files, data=data, timeout=600)
    resp.raise_for_status()

    payload = resp.json()
    print(json.dumps({"code": payload.get("code"), "message": payload.get("message")}, ensure_ascii=False, indent=2))

    results = payload.get("results", [])
    for item in results:
        print("=" * 72)
        print(f"file_name: {item.get('file_name')}")
        print("stats:")
        print(json.dumps(item.get("stats", {}), ensure_ascii=False, indent=2))
        debug_blocks = item.get("debug_blocks") or []
        print(f"debug_blocks: {len(debug_blocks)}")
        md = item.get("md") or item.get("markdown") or ""
        print(f"markdown_preview: {md[:300].replace(chr(10), ' ')}")


if __name__ == "__main__":
    main()
