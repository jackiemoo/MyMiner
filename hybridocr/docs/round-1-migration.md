# 第一轮迁移方案

## 目标

在不改动原 `mineru/custom_vlm_layout_api` 的前提下，创建一个新的 `hybridocr` 项目，并让它具备独立仓库的最小形态。

## 范围

- 新建 `hybridocr` 项目根目录
- 复制以下模块到新包：
  - `app.py`
  - `service.py`
  - `schemas.py`
  - `fallback_runner.py`
  - `prompts.py`
  - `example_request.py`
- 新建独立的 `pyproject.toml`
- 新建 `hybridocr.version`
- 将启动入口改为 `hybridocr.app:app`

## 本轮保留项

- 保留接口路径 `POST /custom/vlm_layout_atom_parse`
- 初始阶段保留旧 API 环境变量命名
- 保留对 `mineru` 的直接 import
- 保留现有运行行为与大多数日志语义

## 验收标准

- 可以从 `hybridocr` 目录完成包安装
- `uvicorn hybridocr.app:app` 可以成功导入应用
- 原项目 `mineru/custom_vlm_layout_api` 不发生变更

## 完成状态

- 已完成
- 新项目根目录、包结构、启动入口、基础文档均已落地
- 原 `mineru/custom_vlm_layout_api` 未被修改

