import json
from pathlib import Path

from hybridocr.utils import config_reader


def test_read_config_prefers_hybridocr_json(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("HYBRIDOCR_TOOLS_CONFIG_JSON", raising=False)

    config_path = tmp_path / "hybridocr.json"
    config_path.write_text(json.dumps({"models-dir": {"vlm": "x"}}), encoding="utf-8")

    monkeypatch.setattr(config_reader, "CONFIG_FILE_NAME", "hybridocr.json")

    assert config_reader.read_config()["models-dir"]["vlm"] == "x"


def test_read_config_ignores_non_hybridocr_json(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("HYBRIDOCR_TOOLS_CONFIG_JSON", raising=False)

    other_config_path = tmp_path / "other.json"
    other_config_path.write_text(json.dumps({"models-dir": {"pipeline": "other"}}), encoding="utf-8")

    monkeypatch.setattr(config_reader, "CONFIG_FILE_NAME", "hybridocr.json")

    assert config_reader.read_config() is None

