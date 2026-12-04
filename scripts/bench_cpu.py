"""CPU latency of YOLO26 n/s at imgsz=640"""

from pathlib import Path

from ultralytics import YOLO

imgs = sorted(Path("data/yolo/images").glob("*.jpg"))[:20]
for w in ("yolo26n.pt", "yolo26s.pt"):
    m = YOLO(w)
    m.predict(imgs[0], imgsz=640, device="cpu", verbose=False)
    res = m.predict(imgs, imgsz=640, device="cpu", verbose=False)
    ms = [sum(r.speed.values()) for r in res]
    print(w, f"{sum(ms) / len(ms):.0f} мс/кадр")
