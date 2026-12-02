import json
import shutil
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

from steel_defects.data.classes import CLASSES


def clip_bbox(
    bbox: Sequence[float], im_w: int, im_h: int, tol: float = 1
) -> tuple[float, float, float, float]:
    x, y, w, h = bbox
    if x + w > im_w + tol or y + h > im_h + tol or x < -tol or y < -tol or w <= 0 or h <= 0:
        raise ValueError(f"invalid bbox {bbox} for image {im_w}x{im_h}")
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(im_w, x + w), min(im_h, y + h)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"invalid bbox {bbox} for image {im_w}x{im_h}")
    return x1, y1, x2 - x1, y2 - y1


def coco_bbox_to_yolo(
    bbox: Sequence[float], im_w: int, im_h: int
) -> tuple[float, float, float, float]:
    x, y, w, h = bbox
    cx = (x + w / 2) / im_w
    cy = (y + h / 2) / im_h
    yolo_w = w / im_w
    yolo_h = h / im_h
    return (cx, cy, yolo_w, yolo_h)


def convert_coco_file(json_path: Path, images_out: Path, labels_out: Path) -> Counter:
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)
    data = json.loads(json_path.read_text(encoding="utf-8"))
    cat_name = {c["id"]: c["name"] for c in data["categories"]}
    by_image = defaultdict(list)
    for a in data["annotations"]:
        by_image[a["image_id"]].append(a)

    stats: Counter[str] = Counter()
    for im in data["images"]:
        im_w, im_h = im["width"], im["height"]
        src = json_path.parent / im["file_name"]
        dst = images_out / src.name

        if not src.exists():
            raise FileNotFoundError(src)
        if dst.exists():
            raise FileExistsError(f"{dst} already exists - clean output folder")
        shutil.copy2(src, dst)

        lines: list[str] = []
        for a in by_image[im["id"]]:
            class_id = CLASSES[cat_name[a["category_id"]]][0]
            try:
                bbox = clip_bbox(a["bbox"], im_w, im_h)
            except ValueError as e:
                stats["dropped"] += 1
                print(f"skip {im['file_name']}: {e}")
                continue
            if bbox != tuple(a["bbox"]):
                stats["clipped"] += 1
            cx, cy, w, h = coco_bbox_to_yolo(bbox, im_w, im_h)
            lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

        label_path = labels_out / f"{src.stem}.txt"
        label_path.write_text("".join(lines), encoding="utf-8")

        stats["images"] += 1
        stats["boxes"] += len(lines)
        if not lines:
            stats["empty"] += 1
    return stats


def yolo_to_coco_bbox(
    yolo_bbox: Sequence[float], im_w: int, im_h: int
) -> tuple[float, float, float, float]:
    cx, cy, w, h = yolo_bbox
    w_coco = w * im_w
    h_coco = h * im_h
    x = im_w * cx - w_coco / 2
    y = im_h * cy - h_coco / 2
    return x, y, w_coco, h_coco
