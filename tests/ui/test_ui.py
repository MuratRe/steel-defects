import copy
from typing import Any

import pytest

from steel_defects.ui import TABLE_HEADERS, to_annotations, to_rows, visible

DETS: list[dict[str, Any]] = [
    {
        "class_id": 4,
        "class_name": "oil_spot",
        "confidence": 0.9,
        "x1": 10.4,
        "y1": 20.6,
        "x2": 50.0,
        "y2": 60.0,
    },
    {
        "class_id": 1,
        "class_name": "welding_line",
        "confidence": 0.5,
        "x1": 0.0,
        "y1": 60.0,
        "x2": 200.0,
        "y2": 80.0,
    },
]


def test_visible_thresholds() -> None:
    assert [d["class_name"] for d in visible(DETS, 0.5)] == ["oil_spot", "welding_line"]
    assert [d["class_name"] for d in visible(DETS, 0.51)] == ["oil_spot"]


def test_visible_above_all_is_empty() -> None:
    assert visible(DETS, 0.95) == []


def test_visible_does_not_modify_input() -> None:
    before = copy.deepcopy(DETS)
    visible(DETS, 0.6)
    assert before == DETS


def test_annotations_boxes_rounded_to_int() -> None:
    (box, label), _ = to_annotations(DETS, 0.0)
    assert box == (10, 21, 50, 60)
    assert all(type(v) is int for v in box)
    assert label == "oil_spot"


def test_rows_equal_headers() -> None:
    (row, _) = to_rows(DETS, 0.0)
    assert len(row) == len(TABLE_HEADERS)
    assert dict(zip(TABLE_HEADERS, row, strict=True)) == {
        "class": "oil_spot",
        "confidence": 0.9,
        "x1": 10,
        "y1": 21,
        "x2": 50,
        "y2": 60,
    }


@pytest.mark.parametrize("threshold", [0.0, 0.5, 0.51, 0.9, 1.0])
def test_image_and_table_show_same_detections(threshold: float) -> None:
    labels = [label for _, label in to_annotations(DETS, threshold)]
    classes = [row[0] for row in to_rows(DETS, threshold)]
    assert labels == classes


def test_empty_detections() -> None:
    assert to_annotations([], 0.3) == []
    assert to_rows([], 0.3) == []
