def test_app_imports_without_service_side_effects():
    from hybridocr.app import app

    assert app.title == "HybridOCR API"

