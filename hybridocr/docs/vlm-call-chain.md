# VLM 调用链路与并发控制

## 请求入口

`POST /custom/vlm_layout_atom_parse` 进入 `hybridocr.app.custom_vlm_layout_atom_parse`。

当队列启用时，所有解析请求都会进入 `CustomVLMTaskManager`：

- `HYBRIDOCR_QUEUE_ENABLE` 控制是否启用队列
- `HYBRIDOCR_MAX_CONCURRENT_REQUESTS` 控制同时处理的解析请求数
- `HYBRIDOCR_MAX_QUEUE_SIZE` 控制等待队列长度
- `HYBRIDOCR_SYNC_WAIT_TIMEOUT_SECONDS` 控制同步等待超时

## VLM 调用链路

接口层会调用：

```text
hybridocr.app.custom_vlm_layout_atom_parse
-> hybridocr.app._parse_request_impl
-> hybridocr.service.run_vlm_layout_atom_parse
```

PDF 输入会继续进入：

```text
run_vlm_layout_atom_parse
-> _build_vlm_middle_json
-> predictor.batch_layout_detect
-> hybridocr.vl_utils.HybridOCRClient
```

后续 block 内容识别会进入：

```text
_replace_content_with_vlm_and_atom
-> predictor.batch_content_extract
-> hybridocr.vl_utils.HybridOCRClient
```

## http-client 模式

当 `vlm_backend=http-client` 时，`hybridocr.service._build_http_client_predictor` 会创建：

```text
HybridOCRClient(backend="http-client", server_url=..., max_concurrency=...)
```

最终请求由 `hybridocr.vl_utils` 的 HTTP client 发送到 OpenAI-compatible `/v1/chat/completions`。

## 并发层级

当前有两层并发控制：

- API 请求级并发：`CustomVLMTaskManager` 通过 `asyncio.Semaphore` 控制同时进入解析链路的请求数
- VLM batch 内部并发：`hybridocr.vl_utils.HybridOCRClient.max_concurrency` 控制一次 batch 内同时请求远端 VLM 的图片/块数量

这两个并发不是同一个维度：

- `HYBRIDOCR_MAX_CONCURRENT_REQUESTS=3` 表示最多 3 个解析请求同时跑
- `vlm_kwargs.max_concurrency=100` 表示单个解析请求内部最多 100 个 VLM 子请求并发

## 当前验证状态

当前 `.venv2` 中加载的 `hybridocr.vl_utils` 路径是：

```text
D:\work\opensource\MinerU\hybridocr\hybridocr\vl_utils\__init__.py
```

也就是说，当前验证环境使用的是迁入 `hybridocr` 源码树的 `hybridocr.vl_utils`，不再依赖外部 VLM 工具包。

相关源代码已迁入 `hybridocr/hybridocr/vl_utils`。

