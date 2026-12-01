from collections.abc import Sequence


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
