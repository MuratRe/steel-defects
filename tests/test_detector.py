import dataclasses
from typing import Any

import pytest

from steel_defects.detector.base import Detection

VALID: dict[str, Any] = {
    "class_id": 3,
    "class_name": "oil_spot",
    "confidence": 0.5,
    "x1": 5.0,
    "y1": 20,
    "x2": 50,
    "y2": 100,
}


def test_correct_detection() -> None:
    d = Detection(**VALID)
    assert d.class_id == 3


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
