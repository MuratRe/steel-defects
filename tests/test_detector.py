import dataclasses
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from steel_defects.detector.base import Detection, validate_image
from steel_defects.detector.fake_detector import FakeDetector

VALID: dict[str, Any] = {
    "class_id": 3,
    "class_name": "oil_spot",
    "confidence": 0.5,
    "x1": 5.0,
    "y1": 20,
    "x2": 50,
    "y2": 100,
}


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
    ],
)
def test_invalid_image(invalid_image: NDArray[np.uint8], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        validate_image(invalid_image)


IMAGE = np.zeros((100, 200, 3), dtype=np.uint8)


def det(confidence: float) -> Detection:
    return Detection(
        class_id=0,
        class_name="crease",
        confidence=confidence,
        x1=1.0,
        y1=1.0,
        x2=10.0,
        y2=10.0,
    )


def test_sorted_by_confidence() -> None:
    fake_d = FakeDetector([det(0.5), det(0.2), det(0.1)])
    assert [f.confidence for f in fake_d.predict(IMAGE)] == [0.1, 0.2, 0.5]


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
