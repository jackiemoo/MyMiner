# mineru-custom-vlm-layout-api

独立于原 `mineru-api` 与现有 `mineru-custom-api` 的新接口：

- 第一步：使用 MinerU 原生 `layout_detect` 获取整页 layout / reading order / block 结构
- 第二步：按 VLM layout 的 bbox 裁 block 子图
- 第三步：block 子图同时送入
  - VLM `batch_content_extract`
  - pipeline atom model（OCR / table OCR / formula 保底）获取 score
- 第四步：融合 `pipeline_score_raw + atom_score + quality_score` 得到 `final_confidence`，按阈值决定是否触发 fallback
- 第五步：回填到 VLM middle_json，再复用 MinerU 原生 VLM 版面组装逻辑生成 markdown

融合公式（当前默认，保守模式）：

`weighted = 0.35 * pipeline_score_raw + 0.45 * atom_score + 0.20 * quality_score`

`final_confidence = min(atom_score, weighted)`

## 启动

```bash
uvicorn mineru.custom_vlm_layout_api.app:app --host 0.0.0.0 --port 30001 --workers 4
```

如需单进程热重载开发，可使用：

```bash
uvicorn mineru.custom_vlm_layout_api.app:app --host 0.0.0.0 --port 30001 --reload
```

如果仍希望保留模块方式启动，也支持：

```bash
python -m mineru.custom_vlm_layout_api.app --host 0.0.0.0 --port 30001 --workers 4
```

### 启动时排队与并发配置

`custom_vlm_layout_api` 会在启动时读取以下环境变量，用于控制请求进入 MinerU VLM 之前的排队与并发行为：

- `VLM_LAYOUT_API_ENABLE_QUEUE`：是否启用排队机制，默认 `true`
- `VLM_LAYOUT_API_MAX_CONCURRENT_REQUESTS`：同时允许进入 MinerU VLM 的最大并发数，默认 `3`
- `VLM_LAYOUT_API_MAX_QUEUE_SIZE`：最大排队长度，默认 `0`，表示不限制
- `VLM_LAYOUT_API_SYNC_WAIT_TIMEOUT_SECONDS`：同步等待任务完成的超时时间，默认 `0`，表示不限制

默认行为与原生 `mineru-api` 保持一致：非 macOS 默认并发数为 `3`，macOS 上默认并发数为 `1`。

示例：

```bash
VLM_LAYOUT_API_ENABLE_QUEUE=true \
VLM_LAYOUT_API_MAX_CONCURRENT_REQUESTS=3 \
VLM_LAYOUT_API_MAX_QUEUE_SIZE=20 \
VLM_LAYOUT_API_SYNC_WAIT_TIMEOUT_SECONDS=900 \
uvicorn mineru.custom_vlm_layout_api.app:app --host 0.0.0.0 --port 30001 --workers 4
```

## Linux 统一运维命令

推荐使用仓库内脚本统一管理启动、停止、重启与状态查看：

```bash
cd /path/to/MinerU/mineru/custom_vlm_layout_api
bash manage_uvicorn.sh restart
```

常用命令：

```bash
bash manage_uvicorn.sh start
bash manage_uvicorn.sh stop
bash manage_uvicorn.sh restart
bash manage_uvicorn.sh status
```

默认配置：

- 服务地址：`0.0.0.0`
- 服务端口：`30001`
- worker 数：`2`
- 日志文件：`mineru/custom_vlm_layout_api/logs/api.log`
- PID 文件：`mineru/custom_vlm_layout_api/logs/api.pid`

如需临时覆盖配置，可通过环境变量传入：

```bash
HOST=0.0.0.0 PORT=30001 WORKERS=2 LOG_FILE=/data/logs/api.log bash manage_uvicorn.sh restart
```

查看日志：

```bash
tail -f logs/api.log
```

说明：

- 该脚本会优先读取 `api.pid`，并结合进程命令行兜底查找已有服务。
- `restart` 会先优雅停止已有进程，若超时未退出，会自动执行强制停止。
- 日志采用 `>> api.log 2>&1` 方式追加写入，不再使用 `| head -n 5000`，避免日志链路被管道截断导致 `api.log` 无输出。

## 接口

- `POST /custom/vlm_layout_atom_parse`

关键参数：

- `files`: pdf/图片文件
- `lang` / `lang_list`: 语言；其中 `lang_list` 支持 JSON 数组字符串或逗号分隔字符串
- `vlm_backend`: 当前可选 `auto-engine` / `http-client` / `vllm-engine` / `lmdeploy-engine`，默认 `http-client`
- `vlm_model_path`: 本地 VLM 模型目录
- `vlm_server_url`: 远程 VLM 服务地址，默认 `http://127.0.0.1:8001`
- `text_score_threshold`: 文本块低分阈值
- `table_score_threshold`: 表格块低分阈值
- `equation_score_threshold`: 公式块低分阈值
- `char_score_threshold`: 文本 OCR 字符级低分阈值，任一字符低于该值会触发 block 放大重识别（默认 `0.9`）
- `char_score_retry_scale`: 字符低分触发后 block 图片额外放大倍数（默认 `2.0`）
- `char_score_retry_model`: 字符低分重识别模型，支持 `inner_vlm` / `fallback_model` / `native`（默认 `inner_vlm`）；`fallback_model` 使用 `fallback_model_url` 等外部模型配置，`native` 继续使用 pipeline atom OCR
- `char_score_retry_chars`: 字符低分重试触发字符集合，使用英文逗号分隔（默认 `0,O,o,1,I,l`）；为空表示任意有效低分字符都触发
- `char_score_retry_dump_enable`: 是否保存字符低分重识别的临时放大图到 `/tmp/char_score_retry_image`（默认 `false`）
- `enable_fallback`: 是否启用 fallback
- `fallback_backend`: 当前支持 `none` / `ocr` / `qwen`
- `fallback_model_url`: Qwen 兼容 fallback 服务地址（`fallback_backend=qwen` 时必填）
- `fallback_api_key`: fallback 服务 API Key，可为空
- `fallback_model_name`: fallback 模型名，可为空（为空时自动探测）
- `fallback_timeout`: fallback 请求超时（秒，默认 `900`，即 15 分钟）
- `fallback_max_completion_tokens`: fallback 最大输出 token（默认 `2048`）
- `fallback_temperature`: fallback temperature（默认 `0.0`）
- `fallback_max_concurrency`: fallback 并发数（默认 `4`）

说明：当 `fallback_backend=qwen` 时，当前实现会使用 `custom_vlm_layout_api/prompts.py` 中的 `OCR_PROMPT` 作为 fallback 提示词。
默认策略：
- `header/footer/page_number/page_footnote` 不参与原子 OCR 评分，也不会进入 qwen fallback。
- qwen fallback 默认仅对 `text/title/ref_text/list/index` 这类正文相关块生效。
- 字符级低分放大重识别第一版仅对文本 OCR 生效；当 `char_score_retry_model=inner_vlm` 时复用当前内置 VLM，当设置为 `fallback_model` 时复用 OpenAI 兼容 fallback 模型配置，当设置为 `native` 时继续使用 pipeline atom OCR。
- 原子 OCR 评分已改为批处理，减少逐块串行开销。
- 当前实现不再先执行原生完整 two-step，而是先做 layout_detect，再由自定义链路执行 block content 提取与打分。
返回的 `stats` 会附带 fallback 耗时统计：`fallback_batch_elapsed_ms`、`fallback_avg_elapsed_ms`、`fallback_max_elapsed_ms`；也会附带字符级放大重识别统计：`char_score_retry_candidates`、`char_score_retry_success`、`char_score_retry_elapsed_ms`。`debug_blocks` 会附带每个 block 的 `fallback_elapsed_ms` 以及字符级重识别触发信息。
- `save_block_crops`: 是否保存送入 VLM 前的裁剪子图
- `crop_dump_dir`: 子图保存目录
- `enable_native_resize_preprocess`: 是否启用与 MinerU 原生一致的 `resize_by_need`
- `min_image_edge`: block 子图最短边下限（默认 `28`）
- `max_image_edge_ratio`: block 子图最大长宽比（默认 `50.0`）
- `debug`: 是否返回 block 级调试信息

## 示例

```bash
python -m mineru.custom_vlm_layout_api.example_request \
  --file /path/to/demo.pdf \
  --url http://127.0.0.1:8002/custom/vlm_layout_atom_parse \
  --vlm-model-path /path/to/local/mineru-vlm \
  --text-score-threshold 0.8 \
  --table-score-threshold 0.7 \
  --char-score-threshold 0.9 \
  --char-score-retry-scale 2.0 \
  --char-score-retry-model inner_vlm \
  --min-image-edge 28 \
  --max-image-edge-ratio 50 \
  --save-block-crops \
  --crop-dump-dir /path/to/crop_dump \
  --debug
```

如需关闭该预处理，可在示例脚本中追加 `--disable-native-resize-preprocess`。

启用外部模型 fallback 示例：

```bash
python -m mineru.custom_vlm_layout_api.example_request \
  --file /path/to/demo.pdf \
  --url http://127.0.0.1:8002/custom/vlm_layout_atom_parse \
  --vlm-model-path /path/to/local/mineru-vlm \
  --enable-fallback \
  --fallback-backend qwen \
  --fallback-model-url http://127.0.0.1:9000 \
  --fallback-api-key sk-xxxx \
  --fallback-model-name qwen2.5-vl \
  --fallback-max-completion-tokens 2048 \
  --fallback-temperature 0 \
  --fallback-max-concurrency 4 \
  --debug
```
