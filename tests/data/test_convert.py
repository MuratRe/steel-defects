import json
from pathlib import Path

import pytest

from steel_defects.data.coco_to_yolo import coco_bbox_to_yolo, convert_coco_file, yolo_to_coco_bbox


@pytest.fixture
def fake_coco(tmp_path: Path) -> Path:
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.jpg").write_bytes(b"")
    (src / "b.jpg").write_bytes(b"")
    coco = {
        "images": [
            {"id": 1, "file_name": "a.jpg", "width": 100, "height": 100},
            {"id": 2, "file_name": "b.jpg", "width": 100, "height": 100},
        ],
        "categories": [{"id": 5, "name": "5_youban"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 5, "bbox": [0, 0, 50, 50]},
            {"id": 2, "image_id": 1, "category_id": 5, "bbox": [0, 0, 100.5, 50]},
            {"id": 3, "image_id": 1, "category_id": 5, "bbox": [90, 0, 20, 20]},
        ],
    }
    json_path = src / "_annotations.coco.json"
    json_path.write_text(json.dumps(coco), encoding="utf-8")
    return json_path


def test_stats(fake_coco: Path, tmp_path: Path) -> None:
    stats = convert_coco_file(fake_coco, tmp_path / "images", tmp_path / "labels")
    assert stats["images"] == 2
    assert stats["boxes"] == 2
    assert stats["clipped"] == 1
    assert stats["dropped"] == 1
    assert stats["empty"] == 1


def test_label_content(fake_coco: Path, tmp_path: Path) -> None:
    convert_coco_file(fake_coco, tmp_path / "images", tmp_path / "labels")
    assert (tmp_path / "labels" / "a.txt").read_text() == (
        "4 0.250000 0.250000 0.500000 0.500000\n4 0.500000 0.250000 1.000000 0.500000\n"
    )
    assert (tmp_path / "labels" / "b.txt").read_text() == ""


def test_image_copy(fake_coco: Path, tmp_path: Path) -> None:
    convert_coco_file(fake_coco, tmp_path / "images", tmp_path / "labels")
    assert sorted(p.name for p in (tmp_path / "images").iterdir()) == ["a.jpg", "b.jpg"]
    assert sorted(p.name for p in (tmp_path / "labels").iterdir()) == ["a.txt", "b.txt"]


def test_second_run_fail(fake_coco: Path, tmp_path: Path) -> None:
    convert_coco_file(fake_coco, tmp_path / "images", tmp_path / "labels")
    with pytest.raises(FileExistsError):
        convert_coco_file(fake_coco, tmp_path / "images", tmp_path / "labels")


def test_missing_image_fail(fake_coco: Path, tmp_path: Path) -> None:
    (fake_coco.parent / "b.jpg").unlink()
    with pytest.raises(FileNotFoundError):
        convert_coco_file(fake_coco, tmp_path / "images", tmp_path / "labels")


@pytest.mark.parametrize(
    "bbox", [[10, 10, 90, 90], [0, 0, 50, 50], [10, 10, 90, 10], [20, 10, 10, 90]]
)
def test_round_trip(bbox) -> None:
    yolo = coco_bbox_to_yolo(bbox, 2048, 1000)
    assert yolo_to_coco_bbox(yolo, 2048, 1000) == pytest.approx(bbox)


def test_yolo_to_coco_full_image() -> None:
    assert yolo_to_coco_bbox((0.5, 0.5, 1.0, 1.0), 2048, 1000) == pytest.approx((0, 0, 2048, 1000))


def test_yolo_to_coco_non_square() -> None:
    assert yolo_to_coco_bbox((0.5, 0.5, 0.1, 0.5), 1000, 200) == pytest.approx((450, 50, 100, 100))
