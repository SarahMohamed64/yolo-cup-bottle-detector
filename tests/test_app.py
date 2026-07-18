import importlib
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def app_module(monkeypatch, tmp_path):
    fake_model_file = tmp_path / "best.pt"
    fake_model_file.write_bytes(b"fake")

    monkeypatch.setenv("MODEL_PATH", str(fake_model_file))

    fake_yolo = MagicMock()
    monkeypatch.setattr("ultralytics.YOLO", lambda _path: fake_yolo)

    if "app" in sys.modules:
        del sys.modules["app"]

    module = importlib.import_module("app")
    module.app.config.update(TESTING=True)

    return module


def test_home_page_loads(app_module):
    client = app_module.app.test_client()
    response = client.get("/")

    assert response.status_code == 200
    assert b"Cup &amp; Bottle Detector" in response.data


def test_health_endpoint(app_module):
    client = app_module.app.test_client()
    response = client.get("/health")
    data = response.get_json()

    assert response.status_code == 200
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["classes"] == ["Bottle", "Cup"]


def test_missing_upload_returns_message(app_module):
    client = app_module.app.test_client()
    response = client.post("/", data={})

    assert response.status_code == 200
    assert b"Please choose an image" in response.data
