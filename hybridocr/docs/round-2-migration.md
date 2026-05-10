# 第二轮迁移方案

## 目标

把 `hybridocr` 从“应用层独立、运行时依赖 MinerU”推进到“核心链路逐步内聚到新仓库”。

## 迁移优先级

1. `utils` 与 `data` 轻依赖模块先迁
2. `backend/vlm` 与 `backend/office` 中被 `service.py` 直接调用的模块再迁
3. `backend/pipeline/model_init.py` 与相关模型初始化链路后迁
4. 深层模型实现与资源目录最后迁

## 实际落地

### 2.1 基础依赖下沉

- 迁出 `mineru.utils.pdf_reader`
- 迁出 `mineru.utils.pdfium_guard`
- 迁出 `mineru.utils.pdf_image_tools`
- 迁出 `mineru.utils.enum_class`
- 迁出 `mineru.utils.engine_utils`
- 迁出 `mineru.utils.config_reader`
- 迁出 `mineru.data.data_reader_writer`

完成结果：

- `fallback_runner.py` 和 `service.py` 已切到 `hybridocr.utils.*` / `hybridocr.data.*`

### 2.2 VLM 组装链路下沉

- 迁出 `mineru.backend.vlm.model_output_to_middle_json`
- 迁出 `mineru.backend.vlm.vlm_middle_json_mkcontent`
- 迁出 `mineru.backend.vlm.vlm_analyze`
- 迁出 `mineru.backend.office.docx_analyze`
- 迁出 `mineru.backend.office.office_middle_json_mkcontent`

完成结果：

- `service.py` 的核心内容生成逻辑已走 `hybridocr.backend.*`

### 2.3 原子模型与模型初始化链路下沉

- 迁出 `mineru.backend.pipeline.model_init`
- 迁出 `mineru.backend.pipeline.model_list`
- 逐步迁出被 `model_init.py` 拉起的 layout、ocr、table、formula 模型实现

完成结果：

- `AtomModelSingleton` 与 `VLMModelSingleton` 的直接代码入口已迁入 `hybridocr`
- 为满足第二轮代码闭环，相关 `model` 子树也已迁入 `hybridocr.model.*`

## 后续收口

- 第三、第四轮继续在此基础上完成了 `HYBRIDOCR_*` 配置兼容层
- `app` 层已加入延迟导入，避免导入阶段拉起重型解析依赖
- 已补充 smoke tests 与接口级测试

## 代码改造方式

- 先复制，再做 import 重写
- 每一批只改一层依赖
- 每迁一层就跑一次导入验证
- 保留兼容层，直到新老路径都验证通过后再删除旧引用

## 验收标准

- `rg "from mineru\\.|import mineru\\." hybridocr\\hybridocr -g "*.py"` 已无结果
- `hybridocr.app` 与 `hybridocr.service` 不再依赖 `mineru` 顶层应用模块
- `pyproject.toml` 已移除 `mineru` 依赖

