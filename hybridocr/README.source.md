# HybridOCR API

`hybridocr` 提供独立的 VLM layout + atom score + fallback 文档解析接口。

## 启动服务

```bash
uvicorn hybridocr.app:app --host 0.0.0.0 --port 30001 --workers 4
```

开发调试：

```bash
uvicorn hybridocr.app:app --host 0.0.0.0 --port 30001 --reload
```

也可以使用模块入口：

```bash
python -m hybridocr.app --host 0.0.0.0 --port 30001 --workers 4
```

## 请求接口

主接口：

```text
POST /custom/vlm_layout_atom_parse
```

任务查询：

```text
GET /custom/tasks/{task_id}
```

健康检查：

```text
GET /healthz
```

## 运行配置

- `HYBRIDOCR_LOG_LEVEL`
- `HYBRIDOCR_QUEUE_ENABLE`
- `HYBRIDOCR_MAX_CONCURRENT_REQUESTS`
- `HYBRIDOCR_MAX_QUEUE_SIZE`
- `HYBRIDOCR_SYNC_WAIT_TIMEOUT_SECONDS`
- `HYBRIDOCR_MODEL_SOURCE`
- `HYBRIDOCR_DEVICE_MODE`
- `HYBRIDOCR_SEAL_DETECT_MODEL_DIR`
- `HYBRIDOCR_PP_DOCLAYOUT_V2_DIR`

默认配置文件为 `~/hybridocr.json`。
