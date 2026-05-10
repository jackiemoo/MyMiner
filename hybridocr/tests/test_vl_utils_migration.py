import importlib
from pathlib import Path


def test_vl_utils_is_internal_package():
    module = importlib.import_module("hybridocr.vl_utils")

    assert module.__name__ == "hybridocr.vl_utils"
    assert module.HybridOCRClient.__module__.startswith("hybridocr.vl_utils")
    assert module.__lazy_attrs__["HybridOCRLogitsProcessor"][0].startswith(".logits_processor")


def test_hybridocr_uses_internal_vl_utils_imports():
    root = Path(__file__).resolve().parents[1]
    service_source = (root / "hybridocr" / "service.py").read_text(encoding="utf-8")
    vlm_analyze_source = (
        root / "hybridocr" / "backend" / "vlm" / "vlm_analyze.py"
    ).read_text(encoding="utf-8")

    assert "from hybridocr.vl_utils import HybridOCRClient" in service_source
    assert "from hybridocr.vl_utils import HybridOCRClient" in vlm_analyze_source
    assert "from hybridocr.vl_utils import HybridOCRLogitsProcessor" in vlm_analyze_source
    legacy_package_name = "mineru" + "_vl_utils"
    assert legacy_package_name not in service_source
    assert legacy_package_name not in vlm_analyze_source

