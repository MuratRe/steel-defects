import json
import shutil
from collections import Counter
from pathlib import Path

from steel_defects.data.coco_to_yolo import convert_coco_file

RAW = Path("data/raw")
OUT = Path("data/yolo")

shutil.rmtree(OUT, ignore_errors=True)

stats_total = Counter()
annotations = 0
for json_path in sorted(RAW.rglob("_annotations.coco.json")):
    stats = convert_coco_file(json_path, OUT / "images", OUT / "labels")
    stats_total += stats
    annotations += len(json.loads(json_path.read_text(encoding="utf-8"))["annotations"])
    print(json_path.parent.name, dict(stats))

images_num = sum(1 for _ in (OUT / "images").rglob("*") if _.is_file())
labels_num = sum(1 for _ in (OUT / "images").rglob("*") if _.is_file())

assert images_num == stats["images"], f"total images: {images_num}, processed: {stats['images']}"
assert labels_num == stats["images"], f"total labels: {labels_num}, processed: {stats['images']}"
assert stats["boxes"] + stats["dropped"], "lost annotations"
