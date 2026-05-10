# HybridOCR

`hybridocr` 是独立的文档解析服务项目。

当前仓库状态：

- 已复制 `custom_vlm_layout_api` 的应用层代码到 `hybridocr/`
- 第一轮迁移已完成：新仓库、新包名、独立入口、独立项目元数据已经就位
- 第二轮迁移已完成：`utils`、`data`、`backend`、`model` 的直接依赖代码已经迁入 `hybridocr`
- VLM 工具链已内置到 `hybridocr.vl_utils`
- 当前代码树中已经没有 `from mineru...` 的 Python 级 import
- 第三、第四轮已完成：配置命名兼容层、最小 smoke tests、接口层测试和启动链路验证已经补齐

## 当前目录

- `hybridocr/`: 新包代码
- `docs/round-1-migration.md`: 第一轮迁移方案
- `docs/round-2-migration.md`: 第二轮迁移方案
- `docs/vlm-call-chain.md`: VLM 调用链路与并发控制说明
- `README.source.md`: 当前接口与启动方式说明

## 当前启动方式

```bash
uvicorn hybridocr.app:app --host 0.0.0.0 --port 30001
```

或：

```bash
python -m hybridocr.app --host 0.0.0.0 --port 30001
```

## 当前迁移策略

第一轮：

- 先把应用层完整迁入新仓库
- 替换包名、入口、文档与项目元数据
- 保留原接口协议和主要参数，先建立新的迁移主线

第二轮：

- 已迁出 `backend/vlm`、`backend/pipeline`、`backend/office`、`utils`、`data`、`model` 等直接依赖
- 已将 `mineru.*` import 收敛到 `hybridocr.*`
- 已移除 `pyproject.toml` 中对 `mineru` 包的硬依赖

## 配置兼容

- 新前缀优先：`HYBRIDOCR_*`
- 队列与同步等待配置优先使用：
  `HYBRIDOCR_QUEUE_ENABLE`、`HYBRIDOCR_MAX_CONCURRENT_REQUESTS`、`HYBRIDOCR_MAX_QUEUE_SIZE`、`HYBRIDOCR_SYNC_WAIT_TIMEOUT_SECONDS`
- 默认配置文件优先读取 `~/hybridocr.json`

## 最小验证

```powershell
cd hybridocr
powershell -ExecutionPolicy Bypass -File .\scripts\setup_test_env.ps1
powershell -ExecutionPolicy Bypass -File .\scripts\run_smoke_test.ps1
```

当前已验证通过：

- `pytest`：`15 passed`
- `hybridocr.app` 导入成功
- `lifespan` 初始化后 `/healthz` 返回 `healthy`
- 默认测试虚拟环境：`.venv2`
- `tests/data` 样例文件已接入接口回归测试，覆盖真实 PDF 上传与真实图片上传转 PDF

