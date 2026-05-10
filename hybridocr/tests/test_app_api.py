from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

import hybridocr.app as app_mod

DATA_DIR = Path(__file__).parent / "data"


def test_create_app_prefers_hybridocr_queue_env(monkeypatch):
    monkeypatch.setenv("HYBRIDOCR_MAX_CONCURRENT_REQUESTS", "5")
    monkeypatch.setenv("HYBRIDOCR_MAX_QUEUE_SIZE", "7")
    monkeypatch.setenv("HYBRIDOCR_SYNC_WAIT_TIMEOUT_SECONDS", "11")
    monkeypatch.setenv("HYBRIDOCR_QUEUE_ENABLE", "false")

    test_app = app_mod.create_app()

    assert test_app.state.custom_max_concurrent_requests == 5
    assert test_app.state.custom_max_queue_size == 7
    assert test_app.state.custom_wait_timeout_seconds == 11
    assert test_app.state.custom_queue_enabled is False


def test_healthz_returns_healthy():
    with TestClient(app_mod.app) as client:
        response = client.get("/healthz")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "healthy"
    assert payload["protocol_version"] == app_mod.API_PROTOCOL_VERSION


def test_parse_endpoint_returns_stubbed_result(monkeypatch):
    async def fake_parse_request_impl(**kwargs):
        return [
            {
                "file_name": "demo",
                "md": "# ok",
                "markdown": "# ok",
                "middle_json": None,
                "stats": {"pages": 1},
                "debug_blocks": None,
            }
        ]

    monkeypatch.setattr(app_mod, "_parse_request_impl", fake_parse_request_impl)

    with TestClient(app_mod.app) as client:
        response = client.post(
            "/custom/vlm_layout_atom_parse",
            files={"files": ("demo.pdf", BytesIO(b"%PDF-1.4\n%stub").read(), "application/pdf")},
            data={"vlm_backend": "auto-engine"},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["code"] == 0
    assert payload["results"][0]["file_name"] == "demo"
    assert "task_id" in payload


def test_parse_endpoint_can_bypass_queue_when_disabled(monkeypatch):
    async def fake_parse_request_impl(**kwargs):
        return [
            {
                "file_name": "direct",
                "md": "# direct",
                "markdown": "# direct",
                "middle_json": None,
                "stats": {},
                "debug_blocks": None,
            }
        ]

    monkeypatch.setattr(app_mod, "_parse_request_impl", fake_parse_request_impl)
    monkeypatch.setattr(app_mod.app.state, "custom_queue_enabled", False)

    try:
        with TestClient(app_mod.app) as client:
            response = client.post(
                "/custom/vlm_layout_atom_parse",
                files={"files": ("demo.pdf", BytesIO(b"%PDF-1.4\n%stub").read(), "application/pdf")},
                data={"vlm_backend": "auto-engine"},
            )
    finally:
        monkeypatch.setattr(app_mod.app.state, "custom_queue_enabled", True)

    assert response.status_code == 200
    payload = response.json()
    assert payload["code"] == 0
    assert payload["results"][0]["file_name"] == "direct"
    assert "task_id" not in payload


def test_task_status_404():
    with TestClient(app_mod.app) as client:
        response = client.get("/custom/tasks/not-found")

    assert response.status_code == 404


def test_parse_endpoint_uses_real_pdf_sample(monkeypatch):
    captured: dict[str, object] = {}

    def fake_runner(**kwargs):
        captured.update(kwargs)
        return [
            SimpleNamespace(
                file_name=kwargs["pdf_file_names"][0],
                md="# ok",
                middle_json=None,
                stats={"pages": 1},
                debug_blocks=None,
            )
        ]

    monkeypatch.setattr(app_mod, "get_parse_runner", lambda: fake_runner)

    sample_path = DATA_DIR / "检测报告.pdf"
    with TestClient(app_mod.app) as client:
        with open(sample_path, "rb") as sample_file:
            response = client.post(
                "/custom/vlm_layout_atom_parse",
                files={"files": (sample_path.name, sample_file.read(), "application/pdf")},
                data={"vlm_backend": "auto-engine", "lang": "ch"},
            )

    assert response.status_code == 200
    assert captured["file_suffix_list"] == ["pdf"]
    assert captured["pdf_file_names"] == ["检测报告"]
    assert captured["lang_list"] == ["ch"]
    assert captured["pdf_bytes_list"][0].startswith(b"%PDF")


def test_parse_endpoint_converts_real_images_to_pdf_bytes(monkeypatch):
    captured: dict[str, object] = {}

    def fake_runner(**kwargs):
        captured.update(kwargs)
        return [
            SimpleNamespace(
                file_name=file_name,
                md="# ok",
                middle_json=None,
                stats={"pages": 1},
                debug_blocks=None,
            )
            for file_name in kwargs["pdf_file_names"]
        ]

    monkeypatch.setattr(app_mod, "get_parse_runner", lambda: fake_runner)

    png_path = DATA_DIR / "银行回单.png"
    jpg_path = DATA_DIR / "fp.jpg"
    with TestClient(app_mod.app) as client:
        with open(png_path, "rb") as png_file, open(jpg_path, "rb") as jpg_file:
            response = client.post(
                "/custom/vlm_layout_atom_parse",
                files=[
                    ("files", (png_path.name, png_file.read(), "image/png")),
                    ("files", (jpg_path.name, jpg_file.read(), "image/jpeg")),
                ],
                data={"vlm_backend": "auto-engine", "lang_list": "ch,en"},
            )

    assert response.status_code == 200
    assert captured["file_suffix_list"] == ["png", "jpeg"]
    assert captured["pdf_file_names"] == ["银行回单", "fp"]
    assert captured["lang_list"] == ["ch", "en"]
    for item in captured["pdf_bytes_list"]:
        assert item.startswith(b"%PDF")

