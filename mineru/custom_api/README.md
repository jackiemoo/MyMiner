# mineru-custom-api

自定义解析服务（独立于原 `mineru-api`）：

- 第一步：`pipeline` 产出 layout + score
- 第二步：不信任 pipeline content，仅复用其 layout 结构
- 第三步：清空 `middle_json` 中由 pipeline 写入的文本/html 内容
- 第四步：从 `preproc_blocks/discarded_blocks` 抽取 block 子图，按 MinerU 原生 `scale` 坐标体系裁图后统一送入 VLM `batch_content_extract`，不额外做固定 padding
- 第五步：当文本类 block 的 `pipeline score` 低于阈值时，可选调用一个 OpenAI 兼容 fallback 模型覆盖 VLM 结果
- 第六步：将最终 content 回填到 MinerU 结构化中间结果，再复用 `para_split + union_make` 生成 markdown

## 启动

```bash
mineru-custom-api --host 0.0.0.0 --port 8001
```

健康检查：

```bash
curl http://127.0.0.1:8001/healthz
```

## 接口

- `POST /custom/pipeline_vlm_parse`

关键参数：

- `files`: pdf/图片文件
- `lang` / `lang_list`: 语言
- `vlm_backend`: `auto-engine` / `vllm-engine` / `transformers` / `lmdeploy-engine` / `http-client`
- `vlm_model_path`: 本地 VLM 模型目录。离线环境下，非 `http-client` 后端建议显式传入
- `vlm_server_url`: 远程 VLM 服务地址。仅 `http-client` / `vlm-http-client` 生效
- `pipeline_score_threshold`: pipeline score 阈值，兼容旧参数
- `fallback_score_threshold`: 低于该 score 时触发 fallback；未传时默认复用 `pipeline_score_threshold`
- `enable_fallback`: 是否启用外部 fallback，默认关闭
- `fallback_model_url`: OpenAI 兼容 fallback 服务地址
- `fallback_api_key`: fallback 服务 API Key，可为空
- `fallback_model_name`: fallback 模型名，可为空；为空时会尝试从 `/v1/models` 自动探测
- `fallback_timeout`: fallback 请求超时，默认 `60`
- `enable_table_region_merge`: 是否启用表格相邻块合并后再识别（默认开启）
- `save_block_crops`: 是否保存送入 VLM 前的裁剪子图（默认 `false`）
- `crop_dump_dir`: 子图保存目录（默认 `./output/custom_api_crops/<run_id>/`）
- `debug`: 是否返回 block 级调试信息

## 示例脚本

```bash
python -m mineru.custom_api.example_request \
  --file /path/to/demo.pdf \
  --url http://127.0.0.1:8001/custom/pipeline_vlm_parse \
  --vlm-model-path /path/to/local/mineru-vlm \
  --pipeline-score-threshold 0.3 \
  --save-block-crops \
  --crop-dump-dir /path/to/crop_dump \
  --debug
```

如果你需要启用低分 block 的外部 fallback，可以改成：

```bash
python -m mineru.custom_api.example_request \
  --file /path/to/demo.pdf \
  --url http://127.0.0.1:8001/custom/pipeline_vlm_parse \
  --vlm-backend vlm-http-client \
  --vlm-server-url http://127.0.0.1:30000 \
  --enable-fallback \
  --fallback-score-threshold 0.3 \
  --fallback-model-url http://127.0.0.1:8002/v1 \
  --fallback-model-name your-fallback-model
```
