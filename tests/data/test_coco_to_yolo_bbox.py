import pytest

from steel_defects.data.coco_to_yolo import clip_bbox, coco_bbox_to_yolo


def test_image_bbox() -> None:
    assert coco_bbox_to_yolo([0, 0, 2048, 1000], 2048, 1000) == pytest.approx((0.5, 0.5, 1.0, 1.0))


def test_simple_example() -> None:
    assert coco_bbox_to_yolo([100, 200, 300, 100], 2048, 1000) == pytest.approx(
        (0.122070, 0.25, 0.146484, 0.1), abs=1e-6
    )


@pytest.mark.parametrize(
    "bbox", [[10, 20, 30, 30], [1000, 500, 500, 500], [2000, 0, 48, 1000], [1565.5, 500, 165, 207]]
)
def test_output_in_range(bbox) -> None:
    assert all(0 <= b <= 1 for b in coco_bbox_to_yolo(bbox, 2048, 1000))


@pytest.mark.parametrize(
    "wrong_bbox",
    [
        [0, 0, 0, 10],
        [0, 0, 10, 0],
        [500, 500, 1000, 1000],
        [-500, -500, 3000, 3000],
    ],
)
def test_wrong_bbox_raises_error(wrong_bbox) -> None:
    with pytest.raises(ValueError, match="invalid bbox"):
        clip_bbox(wrong_bbox, 2048, 1000)


def test_edge() -> None:
    assert coco_bbox_to_yolo([950, 950, 50, 50], 1000, 1000) == pytest.approx(
        (0.975, 0.975, 0.05, 0.05)
    )


@pytest.mark.parametrize(
    ("bbox", "expected"),
    [
        ([10, 10, 991, 990], (0.505, 0.505, 0.99, 0.99)),
        ([10, 10, 990, 991], (0.505, 0.505, 0.99, 0.99)),
        ([-0.5, 0, 100, 100], (0.04975, 0.05, 0.0995, 0.1)),
    ],
)
def test_clip(bbox, expected) -> None:
    assert coco_bbox_to_yolo(clip_bbox(bbox, 1000, 1000), 1000, 1000) == pytest.approx(expected)
