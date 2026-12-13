import dataclasses
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray
from ultralytics.utils.patches import imread

from steel_defects.data.classes import NAMES
from steel_defects.detector.base import Detection, to_detections, validate_image
from steel_defects.detector.fake_detector import FakeDetector
from steel_defects.detector.yolo_detector import YoloDetector
from steel_defects.paths import ROOT
from steel_defects.preprocess import decode_image

WEIGHTS = ROOT / "models" / "yolo26s-gc10-l1.pt"
FIXTURES = Path(__file__).parents[1] / "fixtures"


THRESHOLD = 0.3


VALID: dict[str, Any] = {
    "class_id": 3,
    "class_name": "a",
    "confidence": 0.5,
    "x1": 5.0,
    "y1": 20,
    "x2": 50,
    "y2": 100,
}


IMAGE = np.zeros((100, 200, 3), dtype=np.uint8)


def det(confidence: float) -> Detection:
    return Detection(
        class_id=0,
        class_name="b",
        confidence=confidence,
        x1=1.0,
        y1=1.0,
        x2=10.0,
        y2=10.0,
    )


def test_valid_detection() -> None:
    d = Detection(**VALID)
    assert dataclasses.asdict(d) == VALID


def test_frozen() -> None:
    d = Detection(**VALID)
    with pytest.raises(dataclasses.FrozenInstanceError):
        d.x1 = 0.0  # type: ignore[misc]


@pytest.mark.parametrize(
    ("wrong_data", "match"),
    [
        ({"class_id": -5}, "class_id"),
        ({"class_name": ""}, "class_name"),
        ({"class_name": "     \t\n"}, "class_name"),
        ({"confidence": 100}, "confidence"),
        ({"confidence": -5}, "confidence"),
        ({"confidence": float("nan")}, "confidence"),
        ({"confidence": float("inf")}, "confidence"),
        ({"x1": -5}, "x1"),
        ({"x1": float("nan")}, "coordinates must be finite"),
        ({"x1": float("inf")}, "coordinates must be finite"),
        ({"x2": 3}, "x2"),
        ({"x2": 5}, "x2"),
        ({"x2": float("inf")}, "coordinates must be finite"),
        ({"y1": -5}, "y1"),
        ({"y1": float("nan")}, "coordinates must be finite"),
        ({"y2": 10}, "y2"),
        ({"y2": 20}, "y2"),
    ],
)
def test_raise_error(wrong_data: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Detection(**(VALID | wrong_data))


@pytest.mark.parametrize(
    "edge_values",
    [
        {"class_id": 0},
        {"confidence": 0},
        {"confidence": 1},
        {"x1": 0},
        {"x2": 5.001},
        {"y1": 0},
    ],
)
def test_edge_values(edge_values: dict[str, float]) -> None:
    d = Detection(**(VALID | edge_values))
    for field, value in edge_values.items():
        assert getattr(d, field) == value


def test_valid_image() -> None:
    validate_image(np.zeros((100, 200, 3), dtype=np.uint8))


@pytest.mark.parametrize(
    ("invalid_image", "match"),
    [
        (np.zeros((100, 200)), "dimensions"),
        (np.zeros((100, 200, 10)), "3 channels"),
        (np.zeros((100, 200, 3), dtype=np.float32), "dtype"),
        (np.zeros((0, 200, 3), dtype=np.uint8), "non-empty"),
    ],
)
def test_invalid_image(invalid_image: NDArray[np.uint8], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        validate_image(invalid_image)


def test_sorted_by_confidence() -> None:
    fake_d = FakeDetector([det(0.5), det(0.2), det(0.1)])
    assert [f.confidence for f in fake_d.predict(IMAGE)] == [0.5, 0.2, 0.1]


def test_empty_detected() -> None:
    assert FakeDetector().predict(IMAGE) == []


def test_invalid_image_in_detector() -> None:
    fake_d = FakeDetector([det(0.5)])
    with pytest.raises(ValueError, match="3 channels"):
        fake_d.predict(np.zeros((100, 200, 4), dtype=np.uint8))
    assert fake_d.calls == []


def test_input_list_mutation_ignored() -> None:
    dets = [det(0.5)]
    fake_d = FakeDetector(dets)
    dets.append(det(0.9))
    assert len(fake_d.predict(IMAGE)) == 1


def test_output_list_mutation_ignored() -> None:
    fake = FakeDetector([det(0.5)])
    fake.predict(IMAGE).clear()
    assert len(fake.predict(IMAGE))


def test_records_copy_of_image() -> None:
    fake = FakeDetector()
    image = IMAGE.copy()
    fake.predict(image)
    image[0, 0] = 255
    assert len(fake.calls) == 1
    assert fake.calls[0][0, 0].tolist() == [0, 0, 0]


def test_empty_detections() -> None:
    assert to_detections([], [], [], NAMES, 100, 200) == []


@pytest.mark.parametrize(
    "bbox",
    [
        [10.0, 10.0, 10.0, 20.0],
        [100.0, 10.0, 100.0, 20.0],
        [120.0, 10.0, 150.0, 50.0],
        [10.0, 30.0, 20.0, 30.0],
    ],
)
def test_box_degenerated_dropped(bbox: list[float]) -> None:
    assert to_detections([bbox], [0.9], [1.0], NAMES, 100, 100) == []


def test_box_clipped_to_image() -> None:
    d = to_detections([[-1.0, -5.0, 120, 110]], [0.9], [0.0], NAMES, 100, 100)
    assert (d[0].x1, d[0].y1, d[0].x2, d[0].y2) == (0.0, 0.0, 100, 100)


def test_box_sorted_by_confidence() -> None:
    boxes = [[1.0, 1.0, 10.0, 10.0]] * 3
    dets = to_detections(boxes, [0.1, 0.9, 0.8], [0.0, 0.0, 0.0], NAMES, width=100, height=100)
    assert [d.confidence for d in dets] == [0.9, 0.8, 0.1]


def test_name_from_names() -> None:
    d = to_detections([[1.0, 1.0, 10.0, 10.0]], [0.9], [4.0], NAMES, width=100, height=100)
    assert d[0].class_id == 4
    assert type(d[0].class_id) is int
    assert d[0].class_name == "oil_spot"


def test_unknown_class() -> None:
    with pytest.raises(ValueError, match="unknown class"):
        to_detections([[0.0, 0.0, 10.0, 10.0]], [0.9], [15.0], NAMES, width=100, height=100)


@pytest.fixture(scope="module")
def detector() -> YoloDetector:
    if not WEIGHTS.is_file():
        pytest.skip(f"weights not found: {WEIGHTS}")
    return YoloDetector(WEIGHTS, device="cpu", threshold=THRESHOLD)


@pytest.fixture(scope="module")
def defect_image() -> NDArray[np.uint8]:
    return decode_image((FIXTURES / "welding_line.jpg").read_bytes())


@pytest.mark.slow
def test_finds_defect(detector: YoloDetector, defect_image: NDArray[np.uint8]) -> None:
    detections = detector.predict(defect_image)
    assert "welding_line" in {d.class_name for d in detections}


@pytest.mark.slow
def test_output_contract(detector: YoloDetector, defect_image: NDArray[np.uint8]) -> None:
    detections = detector.predict(defect_image)
    assert detections, "model found nothing on the defect image"
    h, w = defect_image.shape[:2]
    assert all(type(d.class_id) is int for d in detections)
    assert all(type(d.confidence) is float for d in detections)
    assert all(type(c) is float for d in detections for c in (d.x1, d.y1, d.x2, d.y2))

    confidences = [d.confidence for d in detections]
    assert confidences == sorted(confidences, reverse=True)
    assert all(d.confidence >= THRESHOLD for d in detections)
    assert all(d.x2 <= w and d.y2 <= h for d in detections)
    assert {d.class_name for d in detections} <= set(NAMES.values())


def test_missing_weights_raise(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="weights not found"):
        YoloDetector(tmp_path / "a.pt")


def test_bad_threshold_raises(tmp_path: Path) -> None:
    fake_weights = tmp_path / "a.pt"
    fake_weights.write_bytes(b"")
    with pytest.raises(ValueError, match="threshold"):
        YoloDetector(fake_weights, threshold=1.5)


@pytest.mark.slow
def test_threshold_is_applied(detector: YoloDetector, defect_image: NDArray[np.uint8]) -> None:
    detections = detector.predict(defect_image)
    assert detections, "model found nothing on the defect image"

    top = detections[0].confidence
    if top >= 0.999:
        pytest.skip(f"top confidence {top:.4f} too close to 1 to pick a higher threshold")

    strict = YoloDetector(WEIGHTS, device="cpu", threshold=(top + 1) / 2)
    assert strict.predict(defect_image) == []


def encode_png(rgb: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert ok
    return buf.tobytes()


def test_roundtrip_png() -> None:
    rgb = np.random.default_rng(0).integers(0, 256, (20, 30, 3), dtype=np.uint8)
    assert np.array_equal(decode_image(encode_png(rgb)), rgb)


def test_channel_order_is_rgb() -> None:
    red = np.zeros((10, 10, 3), dtype=np.uint8)
    red[..., 0] = 255
    assert decode_image(encode_png(red))[0, 0].tolist() == [255, 0, 0]


def test_grayscale_expanded() -> None:
    ok, buf = cv2.imencode(".png", np.full((10, 20), 128, dtype=np.uint8))
    image = decode_image(buf.tobytes())
    assert ok
    assert image.shape == (10, 20, 3)
    assert image.dtype == np.uint8


@pytest.mark.parametrize("data", [b"", b"definitely not an image"])
def test_invalid_data(data: bytes) -> None:
    with pytest.raises(ValueError, match="image data"):
        decode_image(data)


def test_train_image_parity() -> None:
    decoded_image = decode_image((FIXTURES / "welding_line.jpg").read_bytes())
    ultralytics_decoded = imread(FIXTURES / "welding_line.jpg")
    assert np.array_equal(decoded_image, np.asarray(ultralytics_decoded, dtype=np.uint8))
