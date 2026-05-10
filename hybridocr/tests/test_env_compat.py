from hybridocr.utils.env import get_env, env_name


def test_get_compat_env_prefers_hybridocr(monkeypatch):
    monkeypatch.setenv("HYBRIDOCR_LOG_LEVEL", "WARNING")
    monkeypatch.setenv("HYBRIDOCR_LOG_LEVEL", "DEBUG")

    assert get_env("HYBRIDOCR_LOG_LEVEL", "INFO") == "DEBUG"


def test_get_compat_env_returns_default_when_missing(monkeypatch):
    monkeypatch.delenv("HYBRIDOCR_MODEL_SOURCE", raising=False)

    assert get_env("HYBRIDOCR_MODEL_SOURCE", "huggingface") == "huggingface"


def test_resolve_compat_env_name_prefers_hybridocr(monkeypatch):
    monkeypatch.setenv("HYBRIDOCR_PDF_RENDER_THREADS", "8")

    assert env_name("HYBRIDOCR_PDF_RENDER_THREADS") == "HYBRIDOCR_PDF_RENDER_THREADS"

