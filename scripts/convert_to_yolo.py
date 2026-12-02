import shutil
from pathlib import Path

from steel_defects.data.coco_to_yolo import convert_coco_file

RAW = Path("data/raw")
OUT = Path("data/yolo")

shutil.rmtree(OUT, ignore_errors=True)

for json_path in sorted(RAW.rglob("_annotations.coco.json")):
    stats = convert_coco_file(json_path, OUT / "images", OUT / "labels")
    print(json_path.parent.name, dict(stats))
