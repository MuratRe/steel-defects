import os
from collections.abc import Callable, Iterator
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from steel_defects.api.app import Settings, create_app
from steel_defects.detector.base import Detection
from steel_defects.detector.fake_detector import FakeDetector


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith(("STEEL_", "POSTGRES_")):
            monkeypatch.delenv(key)


@pytest.fixture
def png_bytes() -> bytes:
    array = np.zeros((160, 100, 3), dtype=np.uint8)
    ok, buff = cv2.imencode(".png", array)
    assert ok
    return buff.tobytes()


@pytest.fixture
def fake_detector() -> FakeDetector:
    return FakeDetector(
        [
            Detection(class_id=4, class_name="b", confidence=0.9, x1=7.0, y1=10, x2=50, y2=100),
            Detection(class_id=3, class_name="a", confidence=0.5, x1=5.0, y1=20, x2=50, y2=100),
        ]
    )


@pytest.fixture
def make_settings(test_settings: Settings) -> Callable[..., Settings]:

    def _make(**overrides: Any) -> Settings:
        return Settings(
            _env_file=None,
            db_host=test_settings.db_host,
            db_port=test_settings.db_port,
            POSTGRES_USER=test_settings.db_user,
            POSTGRES_PASSWORD=test_settings.db_password.get_secret_value(),
            POSTGRES_DB=test_settings.db_name,
            **overrides,
        )

    return _make


@pytest.fixture
def client(clean_db, make_settings, fake_detector: FakeDetector) -> Iterator[TestClient]:
    app = create_app(make_settings(detector="fake"), detector=fake_detector)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def db_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POSTGRES_USER", "u")
    monkeypatch.setenv("POSTGRES_PASSWORD", "p@ss")
    monkeypatch.setenv("POSTGRES_DB", "d")
