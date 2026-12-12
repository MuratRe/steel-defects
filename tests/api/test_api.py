from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from steel_defects.api.app import create_app
from steel_defects.api.factory import build_detector
from steel_defects.api.settings import Settings
from steel_defects.detector.fake_detector import FakeDetector
from steel_defects.detector.yolo_detector import YoloDetector
from steel_defects.paths import ROOT


def load() -> Settings:
    return Settings(_env_file=None, POSTGRES_PASSWORD="test")


def test_default() -> None:
    s = load()
    assert s.weights == ROOT / "models" / "yolo26s-gc10-l1.pt"
    assert s.imgsz == 640
    assert s.conf_threshold == 0.3
    assert s.detector == "yolo"
    assert s.device == "cpu"
    assert s.max_image_bytes == 10 * 1024 * 1024


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STEEL_CONF_THRESHOLD", "0.5")
    monkeypatch.setenv("STEEL_DETECTOR", "fake")
    monkeypatch.setenv("STEEL_WEIGHTS", "/tmp/other.pt")
    s = load()
    assert s.conf_threshold == 0.5
    assert s.detector == "fake"
    assert s.weights == Path("/tmp/other.pt")


def test_prefix_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONF_THRESHOLD", "0.9")
    assert load().conf_threshold == 0.3


@pytest.mark.parametrize(
    ("var", "value", "field"),
    [
        ("STEEL_CONF_THRESHOLD", "1.5", "conf_threshold"),
        ("STEEL_CONF_THRESHOLD", "abc", "conf_threshold"),
        ("STEEL_DETECTOR", "rfdetr", "detector"),
        ("STEEL_MAX_IMAGE_BYTES", "0", "max_image_bytes"),
    ],
)
def test_invalid_values_raise(
    monkeypatch: pytest.MonkeyPatch, var: str, value: str, field: str
) -> None:
    monkeypatch.setenv(var, value)
    with pytest.raises(ValidationError, match=field):
        load()


def test_read_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("STEEL_DEVICE=cuda:0\n")
    assert Settings(_env_file=env_file, POSTGRES_PASSWORD="test").device == "cuda:0"


def test_env_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("STEEL_DEVICE=cuda:0\n")
    monkeypatch.setenv("STEEL_DEVICE", "cpu")
    assert Settings(_env_file=env_file, POSTGRES_PASSWORD="test").device == "cpu"


def test_build_fake_detector() -> None:
    s = Settings(detector="fake", _env_file=None, POSTGRES_PASSWORD="test")
    assert isinstance(build_detector(s), FakeDetector)


@pytest.mark.slow
def test_build_yolo_detector() -> None:
    s = Settings(detector="yolo", _env_file=None, POSTGRES_PASSWORD="test")
    if not s.weights.is_file():
        pytest.skip(f"weights not found in {s.weights}")
    assert isinstance(build_detector(s), YoloDetector)


def test_yolo_missing_weights_raises(tmp_path: Path) -> None:
    s = Settings(
        detector="yolo", weights=tmp_path / "a.pt", _env_file=None, POSTGRES_PASSWORD="test"
    )
    with pytest.raises(FileNotFoundError, match="weights not found"):
        build_detector(s)


def test_health(client) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_lifespan_uses_detector(make_settings) -> None:
    fake = FakeDetector()
    app = create_app(
        make_settings(detector="fake"),
        detector=fake,
    )
    with TestClient(app):
        assert app.state.detector is fake


def test_happy_way(client: TestClient, fake_detector: FakeDetector, png_bytes: bytes) -> None:

    response = client.post("/predict", files={"file": ("test.png", png_bytes, "image/png")})
    assert response.status_code == 200
    assert len(fake_detector.calls) == 1
    assert response.json()["width"] == 100
    assert response.json()["height"] == 160

    assert response.json()["detections"] == [
        {
            "class_id": 4,
            "class_name": "b",
            "confidence": 0.9,
            "x1": 7.0,
            "y1": 10.0,
            "x2": 50.0,
            "y2": 100.0,
        },
        {
            "class_id": 3,
            "class_name": "a",
            "confidence": 0.5,
            "x1": 5.0,
            "y1": 20.0,
            "x2": 50.0,
            "y2": 100.0,
        },
    ]


def test_error_400(client: TestClient, fake_detector: FakeDetector) -> None:
    response = client.post("/predict", files={"file": ("nope.png", b"", "image/png")})
    assert response.status_code == 400
    assert response.json()["detail"] == "cannot decode image: empty image data"
    response2 = client.post("/predict", files={"file": ("nope.png", b"no-data", "image/png")})
    assert response2.status_code == 400
    assert response2.json()["detail"] == "cannot decode image: cannot decode image data"


def test_error_422(client: TestClient, fake_detector: FakeDetector) -> None:
    response = client.post("/predict")
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "file"]


def test_error_413(fake_detector: FakeDetector, make_settings) -> None:
    app = create_app(
        make_settings(detector="fake", max_image_bytes=1000),
        detector=FakeDetector(),
    )
    big = b"x" * 2000
    with TestClient(app) as client:
        response = client.post("/predict", files={"file": ("big_png", big, "image/png")})
        assert response.status_code == 413


def test_settings_db_names(db_env, monkeypatch) -> None:
    monkeypatch.setenv("STEEL_DB_HOST", "db")
    monkeypatch.setenv("STEEL_DB_PORT", "5432")
    assert (
        Settings(_env_file=None).database_url().render_as_string(hide_password=False)
        == "postgresql+asyncpg://u:p%40ss@db:5432/d"
    )


def test_settings_hidden_password(db_env):
    settings = Settings(_env_file=None)
    assert "p@ss" not in repr(settings)
    assert "p@ss" not in str(settings)
    assert "p@ss" not in repr(settings.database_url())
    assert "p%40ss" not in repr(settings)


def test_predict_saved_inspection(client: TestClient, png_bytes: bytes) -> None:
    response = client.post("/predict", files={"file": ("a.jpg", png_bytes, "image/png")})

    assert response.json()["inspection_id"] == 1

    response2 = client.get("/history/1")
    assert response2.status_code == 200
    res = response2.json()

    detections = [
        {
            "class_id": 4,
            "class_name": "b",
            "confidence": 0.9,
            "x1": 7.0,
            "y1": 10,
            "x2": 50,
            "y2": 100,
        },
        {
            "class_id": 3,
            "class_name": "a",
            "confidence": 0.5,
            "x1": 5.0,
            "y1": 20,
            "x2": 50,
            "y2": 100,
        },
    ]

    assert res["filename"] == "a.jpg"
    assert res["detections"] == detections


def test_history_new_first(client: TestClient, png_bytes: bytes) -> None:
    first = client.post("/predict", files={"file": ("a.jpg", png_bytes, "image/png")}).json()[
        "inspection_id"
    ]
    second = client.post("/predict", files={"file": ("b.jpg", png_bytes, "image/png")}).json()[
        "inspection_id"
    ]

    items = client.get("/history").json()
    assert [item["id"] for item in items] == [second, first]
    assert [item["num_detections"] for item in items] == [2, 2]

    limited = client.get("/history", params={"limit": 1}).json()
    assert [i["id"] for i in limited] == [second]


def test_history_missing_returns_404(client: TestClient) -> None:
    assert client.get("/history/999").status_code == 404
