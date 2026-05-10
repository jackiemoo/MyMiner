# 直接依赖清单

当前 `hybridocr` 已完成前两轮迁移，原来直接依赖 `mineru` 的这批模块已经迁入新仓库。

## 当前入口依赖

- `hybridocr.app`
  - `hybridocr.io_utils`
  - `hybridocr.utils.check_sys_env`
  - `hybridocr.utils.guess_suffix_or_lang`

## 服务层

- `hybridocr.service`
  - `hybridocr.backend.office.docx_analyze`
  - `hybridocr.backend.office.office_middle_json_mkcontent`
  - `hybridocr.backend.pipeline.model_init`
  - `hybridocr.backend.pipeline.model_list`
  - `hybridocr.backend.vlm.model_output_to_middle_json`
  - `hybridocr.backend.vlm.vlm_analyze`
  - `hybridocr.backend.vlm.vlm_middle_json_mkcontent`
  - `hybridocr.data.data_reader_writer`
  - `hybridocr.utils.config_reader`
  - `hybridocr.utils.engine_utils`
  - `hybridocr.utils.enum_class`
  - `hybridocr.utils.models_download_utils`
  - `hybridocr.utils.pdf_image_tools`
  - `hybridocr.utils.pdfium_guard`
  - `hybridocr.vl_utils`

## 回退层

- `hybridocr.fallback_runner`
  - `hybridocr.utils.pdf_reader`
  - `openai`

## 当前剩余外部依赖

- 第三方运行库，例如 `openai`、`torch`、`fastapi`
- 业务配置统一使用 `HYBRIDOCR_*`

